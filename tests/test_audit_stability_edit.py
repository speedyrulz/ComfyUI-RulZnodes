"""Stability audit (branch audit/stability), findings B1-B15 for DeSkin Texture, Resize Image Advanced,
Mask Intelligent Crop, Mask Stitch, Qwen Sparse Sage and Person Select."""
import logging
import sys
import types

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
from conftest import load

sys.modules.setdefault("comfy.patcher_extension", types.ModuleType("comfy.patcher_extension"))

deskin = load("deskin_texture")
qsa = load("qwen_sparse_attention")


def run_deskin(image, mask=None, mask_mode="auto_skin", detect="auto"):
    return deskin.DeSkinTexture().run(image, detect, 8.0, 1.0, 1.0, 0.5, mask_mode, 0, mask=mask)


# ---------------------------------------------------------------- DeSkin Texture
@pytest.mark.parametrize("mode", ["auto_skin", "whole_image"])
def test_b1_empty_batch_is_returned_unchanged(mode):
    """B1: [0,H,W,3] used to raise ZeroDivisionError / empty max()."""
    image = torch.zeros(0, 32, 32, 3)
    out, removed, mask, info = run_deskin(image, mask_mode=mode)
    assert out.shape == (0, 32, 32, 3) and removed.shape == (0, 32, 32, 3) and mask.shape == (0, 32, 32)
    assert "empty" in info


def test_b4_one_channel_image_in_auto_skin_mode():
    """B4: a grey [B,H,W,1] image gives a grey image back."""
    out, removed, mask, info = run_deskin(torch.rand(1, 48, 48, 1))
    assert out.shape == (1, 48, 48, 1)
    assert mask.shape == (1, 48, 48)


def test_b4_two_channel_image_is_a_clear_error():
    """B4: 2 channels -> ValueError naming the node and shape."""
    with pytest.raises(ValueError, match="RulZ DeskinTexture.*2 channels"):
        run_deskin(torch.rand(1, 48, 48, 2))


def test_b4_four_channels_keep_alpha():
    """B4: RGBA keeps working and keeps its alpha."""
    image = torch.rand(1, 48, 48, 4)
    out = run_deskin(image)[0]
    assert out.shape == (1, 48, 48, 4)
    assert torch.equal(out[..., 3], image[..., 3])


@pytest.mark.parametrize("shape", [(1, 1, 48, 48), (1, 48, 48, 1), (48, 48), (1, 48, 48)])
def test_b5_deskin_accepts_mask_shapes(shape):
    """B5: [B,H,W,1] masks used to give a cryptic error."""
    out = run_deskin(torch.rand(1, 48, 48, 3), mask=torch.ones(shape))[0]
    assert out.shape == (1, 48, 48, 3)


def test_b5_deskin_rejects_odd_mask():
    """B5: a mask that is not a mask is a clear error."""
    with pytest.raises(ValueError, match="RulZ DeskinTexture"):
        deskin._prep_mask(torch.ones(1, 3, 48, 48), 1, 48, 48, "cpu")


def test_b6_tiny_image_has_no_absurd_ratio():
    """B6: empty radial bins were data (log 1e-9) -> ratios of 1e12+ on images of ~64 px or less."""
    for n in (16, 32, 64):
        f0, sigma, excess = deskin.detect_band(torch.rand(n, n) * 255)
        assert excess < 10.0


def test_b6_radial_profile_marks_empty_bins():
    """B6: bins nobody falls in are NaN, not 0."""
    f, p = deskin.radial_profile(torch.ones(16, 9), 16, 16)
    assert np.isnan(p).any() and not np.isnan(p[~np.isnan(p)]).any()


def test_b6_normal_size_unchanged():
    """B6: a 256 px image still gets a finite, normal detection (values checked against the old code by hand)."""
    g = torch.Generator().manual_seed(1)
    f0, sigma, excess = deskin.detect_band(torch.rand(128, 128, generator=g) * 255)
    assert (f0, round(excess, 4)) == (0.0325, 0.9733)


def test_b3_cufft_runtime_error_is_treated_as_oom(monkeypatch):
    """B3: RuntimeError('cuFFT error: CUFFT_ALLOC_FAILED') retries with a smaller chunk; other RuntimeErrors propagate."""
    real = deskin.deskin
    calls = []

    def flaky(*a, **kw):
        calls.append(kw["chunk"])
        if len(calls) == 1:
            raise RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")
        return real(*a, **kw)

    monkeypatch.setattr(deskin, "deskin", flaky)
    monkeypatch.setattr(deskin, "_first_chunk", lambda *a: 2)
    out = run_deskin(torch.rand(2, 40, 40, 3))[0]
    assert out.shape == (2, 40, 40, 3)
    assert calls == [2, 1]

    def broken(*a, **kw):
        raise RuntimeError("something else")

    monkeypatch.setattr(deskin, "deskin", broken)
    with pytest.raises(RuntimeError, match="something else"):
        run_deskin(torch.rand(2, 40, 40, 3))


# ---------------------------------------------------------------- Mask Intelligent Crop / Stitch
def test_b7_crop_matches_mask_batch_to_image_batch():
    """B7: image batch 4 with mask batch 2 returned different batch sizes."""
    crop = load("mask_intelligent_crop")
    image = torch.rand(4, 64, 64, 3)
    mask = torch.zeros(2, 64, 64)
    mask[:, 20:40, 20:40] = 1.0
    c_image, c_mask, _ = crop.MaskIntelligentCrop().crop(10.0, "crop", "off", 1, 0.0, image=image, mask=mask)
    assert c_image.shape[0] == c_mask.shape[0] == 4


def test_b8_crop_warns_on_empty_mask(caplog):
    """B8: an empty mask returns the full frame, now with a warning."""
    crop = load("mask_intelligent_crop")
    with caplog.at_level(logging.WARNING):
        out = crop.MaskIntelligentCrop().crop(10.0, "crop", "off", 1, 0.0, image=torch.rand(1, 32, 32, 3),
                                              mask=torch.zeros(1, 32, 32))
    assert out[0].shape == (1, 32, 32, 3)
    assert "the mask is empty" in caplog.text


@pytest.mark.parametrize("empty", ["original", "edited", "crop_box", "blend"])
def test_b9_stitch_names_the_empty_input(empty):
    """B9: an empty list input gave IndexError."""
    stitch = load("mask_stitch").RulZMaskStitch()
    args = {"original": [torch.rand(1, 32, 32, 3)], "edited": [torch.rand(1, 8, 8, 3)],
            "crop_box": [{"x0": 0, "y0": 0, "x1": 8, "y1": 8, "width": 32, "height": 32}],
            "blend": ["mask"]}
    args[empty] = []
    with pytest.raises(ValueError, match=f"Mask Stitch: no {empty} received"):
        stitch.stitch(**args)


# ---------------------------------------------------------------- Resize Image Advanced
def test_b5_resize_accepts_4d_masks():
    """B5: [B,H,W,1] and [B,1,H,W] masks."""
    node = load("resize_image_advanced").ResizeImageV2Advanced()
    for shape in [(2, 30, 50, 1), (2, 1, 30, 50)]:
        out = node.resize(torch.rand(2, 30, 50, 3), "off", 64, 64, "disabled", 1.0, 1.0, "stretch", "bilinear", 8,
                          "0, 0, 0", "center", None, mask=torch.ones(shape))["result"]
        assert out[3].shape == (2, 64, 64)
    with pytest.raises(ValueError, match="Resize Image Advanced"):
        node.resize(torch.rand(2, 30, 50, 3), "off", 64, 64, "disabled", 1.0, 1.0, "stretch", "bilinear", 8,
                    "0, 0, 0", "center", None, mask=torch.ones(2, 3, 30, 50))


def test_b15_nvvfx_context_is_exited_when_load_fails(monkeypatch):
    """B15: a failing nvvfx load() leaked the effect (no __exit__)."""
    log = []

    class SR:
        def load(self):
            raise RuntimeError("load failed")

    class Ctx:
        def __enter__(self):
            log.append("enter")
            return SR()

        def __exit__(self, *a):
            log.append("exit")

    fake = types.ModuleType("nvvfx")
    fake.VideoSuperRes = lambda level: Ctx()
    fake.effects = types.SimpleNamespace(QualityLevel=types.SimpleNamespace(ULTRA=1))
    monkeypatch.setitem(sys.modules, "nvvfx", fake)
    node = load("resize_image_advanced").ResizeImageV2Advanced()
    with pytest.raises(RuntimeError, match="load failed"):
        node.resize(torch.rand(1, 30, 50, 3), "off", 64, 64, "disabled", 1.0, 1.0, "stretch", "nvidia_rtx_vsr", 8,
                    "0, 0, 0", "center", None)
    assert log == ["enter", "exit"]


# ---------------------------------------------------------------- Qwen Sparse Sage
def test_b10_parse_layers_clamps_huge_ranges():
    """B10: '0-999999999' built a huge set."""
    layers = qsa.parse_layers("0-999999999, 7")
    assert max(layers) == 4095 and len(layers) == 4096
    assert qsa.parse_layers("0, 30-31") == {0, 30, 31}


def test_b11_forward_with_short_args_runs_dense():
    """B11: fewer than 6 positional args used to raise IndexError."""
    patch = qsa.SparsePatch(0.99, set(), None)
    assert patch.forward(lambda *a, **k: ("dense", a, k), (1, 2), {"x": 3}) == ("dense", (1, 2), {"x": 3})
    assert patch.forward(lambda *a, **k: "dense", (1, 2, 3, 4, 5, "not a dict"), {}) == "dense"


def _qkv(device_cuda):
    q = torch.zeros(1, 16, 128, dtype=torch.float16)
    return q, q, q, 2


def test_b2_sage_dense_needs_cuda(monkeypatch):
    """B2: CPU tensors never go to sageattn."""
    calls = []
    monkeypatch.setattr(qsa, "sageattn", object())
    monkeypatch.setattr(qsa, "sage_dense", lambda *a, **k: calls.append("sage"))
    q, k, v, heads = _qkv(False)
    out = qsa.SparsePatch(0.99, set(), None).attention(lambda *a, **kw: "func", q, k, v, heads, None, {})
    assert out == "func" and calls == []


def test_b2_sage_failure_falls_back_for_all_later_calls(monkeypatch, caplog):
    """B2: an exception from sage_dense warns once and the patch uses func from then on."""
    calls = []

    def boom(*a, **k):
        calls.append("sage")
        raise RuntimeError("unsupported GPU")

    monkeypatch.setattr(qsa, "sageattn", object())
    monkeypatch.setattr(qsa, "sage_dense", boom)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q, k, v, heads = _qkv(True)
    patch = qsa.SparsePatch(0.99, set(), None)
    with caplog.at_level(logging.WARNING):
        assert patch.attention(lambda *a, **kw: "func", q, k, v, heads, None, {}) == "func"
        assert patch.attention(lambda *a, **kw: "func", q, k, v, heads, None, {}) == "func"
    assert calls == ["sage"]
    assert caplog.text.count("Sage attention failed") == 1


def test_b2_sage_out_of_memory_is_not_swallowed(monkeypatch):
    """B2: running out of memory in sage_dense is raised as is and does not turn Sage off."""
    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(qsa, "sageattn", object())
    monkeypatch.setattr(qsa, "sage_dense", oom)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q, k, v, heads = _qkv(True)
    patch = qsa.SparsePatch(0.99, set(), None)
    with pytest.raises(torch.OutOfMemoryError):
        patch.attention(lambda *a, **kw: "func", q, k, v, heads, None, {})
    assert patch.sage_failed is False


# ---------------------------------------------------------------- Person Select
def test_b13_cached_float_image_is_not_shared(monkeypatch):
    """B13: an in-place edit of the returned float image must not change the cache."""
    for sub in ("ops", "sd"):       # person_select imports them; the shared conftest does not stub them
        name = f"comfy.{sub}"
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        if not hasattr(sys.modules["comfy"], sub):
            monkeypatch.setattr(sys.modules["comfy"], sub, sys.modules[name], raising=False)
    ps = load("person_select")
    image = torch.rand(1, 8, 8, 3) * 0.37       # not 8-bit values -> kept as float
    cached = ps._CachedImage(image)
    assert cached.pixels.dtype == torch.float32
    out = cached.image()
    before = cached.pixels.clone()
    out.zero_()
    assert torch.equal(cached.pixels, before)
