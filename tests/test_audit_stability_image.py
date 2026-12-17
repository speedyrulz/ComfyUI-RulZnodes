"""Regression tests for the stability audit: Save Image, the image loaders, image_utils and
the Image Browser import."""
import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import DIRS, load


def _save(**kw):
    mod = load("save_image")
    args = dict(images=torch.rand(1, 4, 4, 3), filename="x")
    args.update(kw)
    return mod.RulZSaveImage().save(**args)


# A1: bad shapes give one clear message.
@pytest.mark.parametrize("shape", [(4, 4, 3), (1, 4, 4, 0), (1, 0, 4, 3), (1, 4, 0, 3)])
def test_a1_bad_shapes_raise_clear_error(dirs, shape):
    with pytest.raises(ValueError, match=r"Save Image: expected images shaped \[batch, height, width, channels\]"):
        _save(images=torch.zeros(shape))


def test_a1_more_than_four_channels_still_saves(dirs):
    assert _save(images=torch.rand(1, 4, 4, 5))["result"] == ("x.png",)


# A13: an empty batch says so and does not raise.
def test_a13_empty_batch_prints_and_returns(dirs, capsys):
    out = _save(images=torch.zeros(0, 4, 4, 3))
    assert out["result"] == ("",) and out["ui"]["images"] == []
    assert "no images to save" in capsys.readouterr().out


# A2: overwrite removes stale captions.
def test_a2_overwrite_removes_stale_caption(dirs):
    out = dirs["output"]
    _save(caption="hello", caption_extension=".txt")
    _save(caption="hello", caption_extension=".caption")  # add number: x (1)
    assert os.path.isfile(os.path.join(out, "x.txt"))
    _save(on_exists="overwrite")  # no caption: a .txt next to the image may be the user's own, kept
    assert os.path.isfile(os.path.join(out, "x.txt"))
    _save(caption="a", caption_extension=".txt", on_exists="overwrite")
    _save(caption="b", caption_extension=".caption", on_exists="overwrite")
    assert not os.path.exists(os.path.join(out, "x.txt"))
    assert os.path.isfile(os.path.join(out, "x.caption"))


def test_a2_add_number_keeps_other_captions(dirs):
    out = dirs["output"]
    _save(caption="hello")
    _save()  # add number: new name, old caption untouched
    assert os.path.isfile(os.path.join(out, "x.txt"))


def test_a2_overwrite_leaves_a_directory_named_like_a_caption(dirs):
    os.makedirs(os.path.join(dirs["output"], "x.txt"))
    _save(on_exists="overwrite")
    assert os.path.isdir(os.path.join(dirs["output"], "x.txt"))


# A3: a too-long name is a clear error.
def test_a3_name_too_long_is_wrapped(dirs):
    with pytest.raises(OSError, match=r"Save Image: cannot write '"):
        _save(filename="a" * 300)


# A4 / A5 / A7: batch loader.
def test_a4_infinite_state_value_starts_at_first_image(dirs):
    mod = load("load_image_batch")
    d = os.path.join(dirs["input"], "b")
    os.makedirs(d)
    for n in ("a.png", "b.png"):
        Image.new("RGB", (2, 2)).save(os.path.join(d, n))
    os.makedirs(os.path.dirname(mod.STATE_FILE), exist_ok=True)
    with open(mod.STATE_FILE, "w") as f:
        f.write('{"%s": 1e999}' % d.replace("\\", "\\\\"))
    out = mod.LoadImageBatchSimple().load(d, False, True)
    assert out["result"][1] == "a.png"


def test_a5_unreadable_folder_is_a_message_not_an_exception(dirs, monkeypatch):
    mod = load("load_image_batch")

    def boom(*a, **k):
        raise PermissionError(13, "Permission denied")

    d = dirs["input"]
    monkeypatch.setattr(mod.os, "scandir", boom)
    msg = mod.LoadImageBatchSimple.VALIDATE_INPUTS(d, False, True)
    assert isinstance(msg, str) and msg.startswith("Cannot read ") and d in msg
    with pytest.raises(RuntimeError, match="cannot read the folder"):
        mod.LoadImageBatchSimple().load(d, False, True)


def test_a7_unreadable_progress_is_noted_in_the_ui_text(dirs, monkeypatch):
    mod = load("load_image_batch")
    d = os.path.join(dirs["input"], "b")
    os.makedirs(d)
    Image.new("RGB", (2, 2)).save(os.path.join(d, "a.png"))
    monkeypatch.setattr(mod, "_load_state", lambda: None)
    out = mod.LoadImageBatchSimple().load(d, False, True)
    assert "progress is not saved" in out["ui"]["text"][0]


# A6: a missing input folder must not break INPUT_TYPES.
def test_a6_missing_input_folder_gives_empty_list(dirs, monkeypatch):
    heic = load("load_image_heic")
    missing = os.path.join(dirs["input"], "nope")
    monkeypatch.setitem(DIRS, "input", missing)
    assert heic._list_images() == []
    assert heic.LoadImageWithFilenameHEIC.INPUT_TYPES()["required"]["image"][0] == []
    ref = load("load_image_reference")
    ref.LoadImageReferenceHEIC.INPUT_TYPES()


# A8: NaN in a float TIFF becomes 0.
def test_a8_nan_float_image_gives_zero():
    utils = load("image_utils")
    arr = np.array([[np.nan, 0.5], [1.0, 2.0]], np.float32)
    out = utils.to_float_rgb(Image.fromarray(arr, "F"))
    assert not np.isnan(out).any()
    assert out[0, 0, 0] == 0.0 and out[0, 1, 0] == 0.5 and out[1, 1, 0] == 1.0


# A9: a GIF cut off after the first frame keeps the first frames.
def _gif_bytes(frames=3):
    # a multi-page uncompressed TIFF: cutting it leaves the first page whole
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    ims = [Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)) for i in range(frames)]
    ims[0].save(buf, format="TIFF", save_all=True, append_images=ims[1:], compression=None)
    return buf.getvalue()


def test_a9_truncated_animation_keeps_frames_read(tmp_path, capsys):
    utils = load("image_utils")
    data = _gif_bytes()
    full = tmp_path / "full.tif"
    full.write_bytes(data)
    assert utils.decode_image_file(str(full))[0].shape[0] == 3
    cut = tmp_path / "cut.tif"
    cut.write_bytes(data[: int(len(data) * 0.8)])
    images, masks = utils.decode_image_file(str(cut))
    assert 1 <= images.shape[0] < 3 and masks.shape[0] == images.shape[0]
    assert "cut.tif" in capsys.readouterr().out


def test_a9_first_frame_failure_still_raises(tmp_path):
    utils = load("image_utils")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"junk")
    with pytest.raises((OSError, SyntaxError, ValueError)):
        utils.decode_image_file(str(bad))


# A10: HEIC without pillow-heif says so.
def test_a10_heic_without_pillow_heif(tmp_path, monkeypatch):
    utils = load("image_utils")
    monkeypatch.setattr(utils, "HEIF_AVAILABLE", False)
    f = tmp_path / "p.heic"
    f.write_bytes(b"not really")
    with pytest.raises(RuntimeError, match="need pillow-heif"):
        utils.decode_image_file(str(f))


def test_a10_browser_refusal_names_pillow_heif(dirs, tmp_path, monkeypatch):
    utils = load("image_utils")
    mod = load("image_browser")
    monkeypatch.setattr(utils, "HEIF_AVAILABLE", False)
    f = tmp_path / "p.heic"
    f.write_bytes(b"x")
    result = mod._import_all([str(f)])
    assert result["files"] == [] and "pillow-heif" in result["errors"][0]


# A11: a directory with the target name is a taken name.
def test_a11_directory_with_target_name_is_skipped(dirs, tmp_path):
    mod = load("image_browser")
    folder = os.path.join(dirs["input"], "pic.png")
    os.makedirs(folder)
    src = tmp_path / "pic.png"
    src.write_bytes(b"x" * os.path.getsize(folder))  # same size as the directory: the old hash path
    result = mod._import_all([str(src)])
    assert result["errors"] == [] and result["files"] == ["pic (1).png"]


# A12: an unusable input folder is an error entry, not an exception.
def test_a12_unusable_input_folder_returns_errors(dirs, tmp_path, monkeypatch):
    mod = load("image_browser")
    blocker = tmp_path / "blocker"
    blocker.write_text("file")
    monkeypatch.setitem(DIRS, "input", str(blocker / "sub"))
    result = mod._import_all([str(tmp_path / "x.png")])
    assert result["files"] == [] and len(result["errors"]) == 1
