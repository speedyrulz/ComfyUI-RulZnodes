"""Regression tests for the 2026-12-13 audit: image loaders, Person Select,
De-Skin Texture and Resize Image Advanced."""
import contextlib
import math
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import load


# ---------------------------------------------------------------- B1: batch loader
def test_undecodable_image_does_not_block_the_batch(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state_file = tmp_path / "batch_state.json"
    monkeypatch.setattr(mod, "STATE_FILE", str(state_file))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "no-legacy.json"))
    folder = tmp_path / "pics"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"this is not a png")
    Image.fromarray(np.full((4, 4, 3), 90, np.uint8)).save(folder / "b.png")

    node = mod.LoadImageBatchSimple()
    with pytest.raises(Exception) as err:
        node.load(str(folder), False, True)
    assert "a.png" in str(err.value) and "next" in str(err.value).lower()

    # The next run moves on to b.png instead of failing on a.png forever.
    out = node.load(str(folder), False, True)
    assert out["result"][1] == "b.png"


def _batch_node(tmp_path, monkeypatch):
    mod = load("load_image_batch")
    monkeypatch.setattr(mod, "STATE_FILE", str(tmp_path / "batch_state.json"))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "no-legacy.json"))
    folder = tmp_path / "pics"
    folder.mkdir()
    return mod, folder


def test_other_errors_do_not_skip_the_image(dirs, tmp_path, monkeypatch):
    # Out of memory while converting a good image: raise it as it is and stay on that image.
    mod, folder = _batch_node(tmp_path, monkeypatch)
    for name in ("a.png", "b.png"):
        Image.fromarray(np.full((4, 4, 3), 90, np.uint8)).save(folder / name)
    real = mod._load_image

    def oom(path):
        raise MemoryError("out of memory")

    monkeypatch.setattr(mod, "_load_image", oom)
    node = mod.LoadImageBatchSimple()
    with pytest.raises(MemoryError):
        node.load(str(folder), False, True)
    monkeypatch.setattr(mod, "_load_image", real)
    assert node.load(str(folder), False, True)["result"][1] == "a.png"


def test_undecodable_last_image_without_loop_does_not_promise_to_move_on(dirs, tmp_path, monkeypatch):
    mod, folder = _batch_node(tmp_path, monkeypatch)
    Image.fromarray(np.full((4, 4, 3), 90, np.uint8)).save(folder / "a.png")
    (folder / "b.png").write_bytes(b"this is not a png")
    node = mod.LoadImageBatchSimple()
    node.load(str(folder), False, False)
    with pytest.raises(RuntimeError) as err:
        node.load(str(folder), False, False)
    assert "b.png" in str(err.value) and "moves on" not in str(err.value)


# ---------------------------------------------------------------- P1: HEIC list
def test_list_images_filters_and_sorts(dirs):
    mod = load("load_image_heic")
    d = dirs["input"]
    for name in ("b.png", "A.JPG", "c.txt", "d.gif"):
        open(os.path.join(d, name), "wb").close()
    os.mkdir(os.path.join(d, "folder.png"))  # a directory with an image extension
    assert mod._list_images() == sorted(["b.png", "A.JPG", "d.gif"])


# ---------------------------------------------------------------- A10 / P4: to_float_rgb
def test_float_tiff_mode_f_is_not_clipped_to_black():
    iu = load("image_utils")
    arr = np.array([[0.0, 0.25], [0.5, 1.0]], np.float32)
    out = iu.to_float_rgb(Image.fromarray(arr, mode="F"))
    assert out.shape == (2, 2, 3) and out.dtype == np.float32
    assert np.allclose(out[..., 0], arr) and np.array_equal(out[..., 0], out[..., 2])


def test_rgb_conversion_is_unchanged():
    iu = load("image_utils")
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
    old = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    new = iu.to_float_rgb(img)
    assert new.dtype == np.float32 and np.array_equal(old, new)


# ---------------------------------------------------------------- A2: first frame only
def _animated_gif(path, n, size=(24, 16)):
    frames = [Image.fromarray(np.full((size[1], size[0], 3), 20 * i + 10, np.uint8)) for i in range(n)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50, loop=0)


def test_first_frame_only_matches_frame_zero_and_skips_the_rest(dirs, monkeypatch):
    mod = load("load_image_heic")
    _animated_gif(os.path.join(dirs["input"], "anim.gif"), 6)
    loader = mod.LoadImageWithFilenameHEIC()
    all_img, all_mask, _ = loader.load_image("anim.gif")
    assert all_img.shape[0] == 6

    converted = []
    iu = load("image_utils")  # the decoder converts frames through image_utils
    real = iu.to_float_rgb
    monkeypatch.setattr(iu, "to_float_rgb", lambda f: converted.append(1) or real(f))
    img, mask, _ = loader.load_image("anim.gif", first_frame_only=True)
    assert len(converted) == 1, "other frames were decoded"
    assert img.shape[0] == 1 and mask.shape[0] == 1
    assert torch.equal(img[0], all_img[0]) and torch.equal(mask[0], all_mask[0])


# ---------------------------------------------------------------- A2 / A3: Person Select
@pytest.fixture
def person_select(monkeypatch):
    for name in ("comfy.ops", "comfy.sd"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    comfy = sys.modules["comfy"]
    for sub in ("ops", "sd"):
        if not hasattr(comfy, sub):
            monkeypatch.setattr(comfy, sub, sys.modules[f"comfy.{sub}"], raising=False)
    return load("person_select")


def test_person_select_decodes_only_the_first_frame(dirs, person_select, monkeypatch):
    _animated_gif(os.path.join(dirs["input"], "anim.gif"), 6)
    iu = load("image_utils")  # the decoder converts frames through image_utils
    converted = []
    real = iu.to_float_rgb
    monkeypatch.setattr(iu, "to_float_rgb", lambda f: converted.append(1) or real(f))
    person_select._images.clear()
    path = os.path.join(dirs["input"], "anim.gif")
    cached, loaded = person_select._cached_image(path, "anim.gif")
    assert len(converted) == 1
    assert loaded.shape == (1, 16, 24, 3)
    expect = torch.from_numpy(real(Image.open(path)))[None]
    assert torch.equal(loaded, expect)
    person_select._images.clear()


def test_explicit_cuda_device_cache_is_emptied_on_that_device(person_select, monkeypatch):
    events = []

    @contextlib.contextmanager
    def fake_device(dev):
        events.append(("enter", str(dev)))
        try:
            yield
        finally:
            events.append(("exit", str(dev)))

    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append(("empty", None)))
    monkeypatch.setattr(person_select, "_resolve_on", lambda *a, **k: "ok")
    target = torch.device("cuda:1")
    assert person_select._resolve("img", "model", target, "person", 5, 0.5, []) == "ok"
    # the cache is emptied inside a context of the explicit device
    assert events[-3:] == [("enter", "cuda:1"), ("empty", None), ("exit", "cuda:1")]


# ---------------------------------------------------------------- A1: De-Skin auto mode
def test_auto_band_ignores_empty_mask_frames():
    dk = load("deskin_texture")
    torch.manual_seed(0)
    H = W = 192
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    honey = 0.03 * (torch.cos(2 * math.pi * xx / 10.0) * torch.cos(2 * math.pi * yy / 10.0))
    frame = (0.55 + 0.02 * torch.randn(H, W) + honey).clamp(0, 1)
    rgb = frame[None, None].repeat(3, 3, 1, 1)
    mask = torch.cat([torch.ones(1, 1, H, W), torch.zeros(2, 1, H, W)])
    out, _, _, _ = dk.deskin(rgb, mask, auto_threshold=1.3)
    assert float((out[0] - rgb[0]).abs().max()) > 0.01, "batch with empty-mask frames passed through"
    assert torch.equal(out[1], rgb[1]) and torch.equal(out[2], rgb[2])


def test_frame_coverage_not_batch_mean_decides_empty_mask():
    # Frame 0 has 1.2% mask coverage, frames 1 and 2 none: the batch mean (0.4%) is below the
    # 0.5% empty-mask cut-off, but frame 0 is masked and must be processed.
    dk = load("deskin_texture")
    torch.manual_seed(0)
    H = W = 64
    rgb = (0.55 + 0.02 * torch.randn(3, 3, H, W)).clamp(0, 1)
    mask = torch.zeros(3, 1, H, W)
    mask[0, :, 20:27, 20:27] = 1.0
    out, _, _, info = dk.deskin(rgb, mask, period_px=8.0)
    assert "mask is empty" not in info
    assert torch.equal(out[1:], rgb[1:])


# ---------------------------------------------------------------- A6: resize masks
def _resize(image, mask, **overrides):
    mod = load("resize_image_advanced")
    args = dict(
        image_1=image, use_input_size="off", width=8, height=8, upscale_mode="disabled",
        upscale_by=1.0, total_megapixels=1.0, keep_proportion="stretch", upscale_method="nearest-exact",
        divisible_by=1, pad_color="0, 0, 0", crop_position="center", unique_id="1", device="cpu",
        image_2=None, mask=mask,
    )
    args.update(overrides)
    out = mod.ResizeImageV2Advanced().resize(**args)
    return out["result"] if isinstance(out, dict) else out


def test_2d_mask_is_accepted():
    image = torch.rand(1, 8, 8, 3)
    mask = torch.ones(8, 8)
    result = _resize(image, mask, keep_proportion="pad", width=8, height=16)
    assert result[3].shape == (1, 16, 8)


def test_short_mask_batch_cycles_over_chunks():
    image = torch.rand(5, 8, 8, 3)
    mask = torch.stack([torch.zeros(8, 8), torch.ones(8, 8)])
    result = _resize(image, mask, per_batch=2)
    out_mask = result[3]
    assert out_mask.shape[0] == 5
    assert [float(m.mean()) for m in out_mask] == [0.0, 1.0, 0.0, 1.0, 0.0]
