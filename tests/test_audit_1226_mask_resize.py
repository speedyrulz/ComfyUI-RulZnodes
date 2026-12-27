"""Mask Stitch and Resize Image Advanced: grow speed, warnings, one-channel images, chunk size,
Cancel, float error in total_pixels, hex colours without a #."""
import logging
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from conftest import InterruptProcessingException, load
from test_audit_1217_memory import _FakeVSR
from test_resize_image_advanced import _resize

crop_mod = load("mask_intelligent_crop")
stitch = load("mask_stitch")
resize_mod = load("resize_image_advanced")


# ---------------------------------------------------------------- Mask Stitch: grow and shrink
def _grow_with_one_window(mask, px):
    k, m = 2 * abs(px) + 1, mask.unsqueeze(1)
    if px > 0:
        return F.max_pool2d(m, k, stride=1, padding=px)[:, 0]
    return -F.max_pool2d(-F.pad(m, (-px,) * 4, mode="replicate"), k, stride=1)[:, 0]


@pytest.mark.parametrize("px", [1, 5, 20, 40, -1, -5, -20, -40])
def test_grow_is_bit_identical_to_one_square_window(px):
    torch.manual_seed(0)
    soft, dots = torch.rand(2, 37, 61), (torch.rand(2, 37, 61) > 0.98).float()
    for mask in (soft, dots, 1.0 - dots):
        before = mask.clone()
        assert torch.equal(stitch._grow(mask, px), _grow_with_one_window(mask, px))
        assert torch.equal(mask, before)


@pytest.mark.parametrize("px", [128, -128])
def test_grow_does_not_scan_a_square_window(px, monkeypatch):
    """A 257 x 257 window took 13 s on a 512 x 512 mask."""
    windows = []

    def record(m, kernel, *args, **kwargs):
        kh, kw = kernel if isinstance(kernel, tuple) else (kernel, kernel)
        windows.append(kh * kw)
        return m

    monkeypatch.setattr(stitch.F, "max_pool2d", record)
    stitch._grow(torch.zeros(1, 16, 16), px)
    assert windows and sum(windows) <= 2 * 257


# ---------------------------------------------------------------- Mask Stitch: warnings
def _warnings(caplog, mask_box=(100, 200, 50, 120), size=(400, 400), edit=None, crop_mask=True, **kw):
    """Crop, edit (a white picture of size `edit`, or of the crop's size), stitch: the texts Mask Stitch logged."""
    image, mask = torch.zeros(1, *size, 3), torch.zeros(1, *size)
    if mask_box is not None:
        y0, y1, x0, x1 = mask_box
        mask[:, y0:y1, x0:x1] = 1.0
    cropped, cropped_mask, box = crop_mod.MaskIntelligentCrop().crop(
        10.0, "crop", "2:3 / 3:2", 1, 0.0, image=image, mask=mask)
    edited = torch.ones(1, *(edit or cropped.shape[1:3]), 3)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        out, blend = stitch._stitch_one(image, edited, box, mask=cropped_mask if crop_mask else mask, **kw)
    texts = [r.getMessage() for r in caplog.records]
    assert all(t.startswith("RulZ Mask Stitch: ") for t in texts)
    return texts, blend


def test_an_ordinary_stitch_logs_nothing(caplog):
    for kw in ({}, {"blend": "whole crop"}, {"feather_px": 0}, {"grow_px": 8}, {"grow_px": -8},
               {"edit": (1024, 704)}, {"edit": (640, 448)}):  # the 126x88 crop, rounded to a multiple of 64
        assert _warnings(caplog, **kw)[0] == [], kw


@pytest.mark.parametrize("edit", [(1024, 1024), (512, 1024)])
def test_an_edit_of_another_shape_warns(caplog, edit):
    (text,), _ = _warnings(caplog, edit=edit)
    assert f"the edit is {edit[1]}x{edit[0]}, but the crop is 88x126" in text
    assert "keep_proportion to resize or stretch" in text


def test_an_empty_mask_warns_that_nothing_is_pasted(caplog):
    (text,), blend = _warnings(caplog, mask_box=None)
    assert "the mask is empty, so nothing of the edit is pasted" in text and blend.max() == 0.0
    # shrunk to nothing
    (text,), blend = _warnings(caplog, grow_px=-60, feather_px=0)
    assert "the mask is empty with grow_px at -60" in text and blend.max() == 0.0
    # the whole crop needs no mask
    assert _warnings(caplog, mask_box=None, blend="whole crop")[0] == []


def test_the_uncropped_mask_warns(caplog):
    (text,), _ = _warnings(caplog, crop_mask=False, feather_px=0)
    assert "the mask is 400x400, the size of the whole image, but the crop is 88x126" in text
    # An edit as large as the image may have been upscaled together with its mask: only its shape is off here.
    texts, _ = _warnings(caplog, crop_mask=False, feather_px=0, edit=(400, 400))
    assert len(texts) == 1 and "a different shape" in texts[0]


def test_a_feather_that_swallows_the_edit_warns(caplog):
    for blend in ("mask", "whole crop"):
        (text,), blend_mask = _warnings(caplog, mask_box=(100, 116, 100, 116), blend=blend)
        assert "feather_px 16 is too wide" in text and "20x20" in text
        assert f"at most {blend_mask.max().item():.0%} strong" in text
        assert _warnings(caplog, mask_box=(100, 116, 100, 116), blend=blend, feather_px=2)[0] == []
    # a mask that is only half strong by itself is not the feather's doing
    image, box = torch.zeros(1, 200, 200, 3), crop_mod.make_crop_box(20, 20, 120, 120, 200, 200)
    caplog.clear()
    stitch._stitch_one(image, torch.ones(1, 100, 100, 3), box, mask=torch.full((1, 100, 100), 0.5))
    assert not caplog.records


@pytest.mark.parametrize("settings", [{}, {"grow_px": 8}, {"grow_px": -8, "feather_px": 0}])
def test_a_mask_without_frames_pastes_nothing(caplog, settings):
    """SAM3 Detect gives one with individual_masks on when it finds nothing."""
    image, box = torch.rand(1, 64, 64, 3), crop_mod.make_crop_box(8, 8, 40, 40, 64, 64)
    out = stitch._stitch_one(image, torch.ones(1, 32, 32, 3), box, mask=torch.zeros(0, 32, 32), **settings)
    assert torch.equal(out[0], image)
    assert "the mask is empty" in caplog.text


# ---------------------------------------------------------------- one-channel images with lanczos
def _comfyui_lanczos(real, version):
    """What ComfyUI's common_upscale did with one channel and lanczos in this range of versions."""
    def upscale(samples, width, height, method, crop):
        if method != "lanczos" or samples.shape[1] != 1:
            return real(samples, width, height, method, crop)
        if version == "before 0.9.2":
            raise TypeError("Cannot handle this data type: (1, 1, 1), |u1")  # what Pillow says there
        out = real(samples.repeat(1, 3, 1, 1), width, height, method, crop)[:, 0]
        return out.movedim(-1, 1) if version == "0.9.2 to 0.22.3" else out  # width and height swapped, then fixed
    return upscale


COMFYUI = pytest.mark.parametrize("version", ["before 0.9.2", "0.9.2 to 0.22.3", "since 0.23"])


@COMFYUI
def test_a_grey_edit_is_resized_upright(version, monkeypatch):
    """ComfyUI's lanczos returns [B, H, W] for one channel; the paste came out transposed."""
    utils = stitch.comfy.utils
    monkeypatch.setattr(utils, "common_upscale", _comfyui_lanczos(utils.common_upscale, version))
    edited = torch.zeros(1, 80, 120, 1)
    edited[:, :40] = 1.0  # white on top, black below
    small = stitch._resize_image(edited, 40, 60, "lanczos")
    assert tuple(small.shape) == (1, 40, 60, 1)
    assert small[:, :18].min() > 0.98 and small[:, 22:].max() < 0.02


@pytest.mark.parametrize("mode", resize_mod.ResizeImageV2Advanced.keep_proportion_modes)
def test_a_grey_image_resizes_like_one_channel_of_a_colour_image(mode):
    torch.manual_seed(0)
    grey, mask = torch.rand(2, 40, 60, 1), torch.rand(2, 40, 60)
    settings = dict(width=128, height=64, upscale_method="lanczos", keep_proportion=mode)
    out = _resize(grey, mask, **settings)
    colour = _resize(grey.repeat(1, 1, 1, 3), mask, **settings)
    assert out[0].shape[-1] == 1 and out[1:3] == colour[1:3]
    if mode == "pillarbox_blur":  # its fill mixes the colour channels, which rounds differently
        assert torch.allclose(out[0], colour[0][..., :1], atol=1e-6)
    else:
        assert torch.equal(out[0], colour[0][..., :1])


@COMFYUI
def test_a_lanczos_mask_is_the_same_on_every_comfyui(version, monkeypatch):
    torch.manual_seed(0)
    image, mask = torch.rand(2, 40, 60, 3), torch.zeros(2, 40, 60)
    mask[:, :10, 45:] = torch.rand(2, 10, 15)  # top right
    as_colour = _resize(mask[..., None].repeat(1, 1, 1, 3), width=48, height=48, upscale_method="lanczos")[0]
    monkeypatch.setattr(resize_mod, "common_upscale", _comfyui_lanczos(resize_mod.common_upscale, version))
    out = _resize(image, mask, width=48, height=48, upscale_method="lanczos")  # square: a swap would not show in the shape
    assert torch.equal(out[3], as_colour[..., 0]) and out[3][0, 0, -1] > 0
    grey = _resize(mask[..., None], width=48, height=48, upscale_method="lanczos")[0]
    assert torch.equal(grey, as_colour[..., :1])


def test_a_lanczos_mask_is_resized_as_one_channel():
    torch.manual_seed(0)
    image, mask = torch.rand(3, 40, 60, 3), torch.rand(3, 40, 60)
    out_mask = _resize(image, mask, upscale_method="lanczos")[3]
    as_colour = _resize(mask[..., None].repeat(1, 1, 1, 3), upscale_method="lanczos")[0]
    assert torch.equal(out_mask, as_colour[..., 0])  # the same values as before
    # It was one channel of a three-channel result, which kept all three alive in ComfyUI's cache.
    assert out_mask.untyped_storage().nbytes() == out_mask.numel() * out_mask.element_size()


# ---------------------------------------------------------------- Resize Image Advanced: chunk size
def _record_frames(monkeypatch):
    """The number of frames in each resize call (masks as "mask")."""
    calls, real = [], resize_mod.common_upscale

    def record(samples, *args, **kwargs):
        calls.append(("mask" if samples.shape[1] == 1 else "image", samples.shape[0]))
        return real(samples, *args, **kwargs)

    monkeypatch.setattr(resize_mod, "common_upscale", record)
    return calls


def test_large_frames_go_through_a_few_at_a_time(monkeypatch):
    monkeypatch.setattr(resize_mod, "_CHUNK_PIXELS", 2 * 64 * 64, raising=False)
    calls = _record_frames(monkeypatch)
    image = torch.rand(5, 32, 32, 3)
    _resize(image, width=64, height=64, upscale_method="lanczos")
    assert calls == [("image", 2), ("image", 2), ("image", 1)]
    calls.clear()
    _resize(torch.rand(5, 64, 64, 3), width=16, height=16, upscale_method="lanczos")  # a large input counts too
    assert calls == [("image", 2), ("image", 2), ("image", 1)]
    calls.clear()
    _resize(image, width=256, height=256, upscale_method="lanczos")  # larger than a chunk: one by one
    assert calls == [("image", 1)] * 5
    calls.clear()
    _resize(image, width=32, height=32, upscale_method="lanczos")
    assert calls == [("image", 5)]
    # A plain interpolation on the CPU writes the output directly: small chunks would only cost time.
    calls.clear()
    _resize(image, width=64, height=64, upscale_method="bilinear")
    assert calls == [("image", 5)]


def test_the_default_chunk_keeps_batches_of_small_images_together():
    assert resize_mod._CHUNK_PIXELS // (512 * 512) == 64
    assert resize_mod._CHUNK_PIXELS // (1024 * 1024) == 16


@pytest.mark.parametrize("mode", ["stretch", "crop", "pad", "pad_edge", "pad_edge_pixel", "pillarbox_blur"])
def test_any_chunk_size_gives_the_same_output(mode, monkeypatch):
    torch.manual_seed(0)
    image, masks = torch.rand(5, 30, 50, 3), torch.rand(5, 30, 50)
    for mask in (None, masks, masks[:1]):
        for method in ("lanczos", "bicubic"):
            settings = dict(width=64, height=64, upscale_method=method, keep_proportion=mode)
            whole = _resize(image, mask, per_batch=0, **settings)
            for frames in (1, 2):
                monkeypatch.setattr(resize_mod, "_CHUNK_PIXELS", frames * 64 * 64, raising=False)
                chunked = _resize(image, mask, **settings)
                assert whole[1:3] == chunked[1:3]
                assert torch.equal(whole[0], chunked[0]) and torch.equal(whole[3], chunked[3])


def test_one_mask_for_a_batch_is_resized_once(monkeypatch):
    monkeypatch.setattr(resize_mod, "_CHUNK_PIXELS", 64 * 64, raising=False)
    calls, real = [], resize_mod._upscale
    monkeypatch.setattr(resize_mod, "_upscale", lambda samples, *args: (
        calls.append(("mask" if samples.shape[1] == 1 else "image", samples.shape[0])), real(samples, *args))[1])
    out = _resize(torch.rand(4, 64, 64, 3), torch.rand(1, 64, 64), width=32, height=32, upscale_method="lanczos")
    assert calls.count(("mask", 1)) == 1 and calls.count(("image", 1)) == 4
    assert out[3].shape == (1, 32, 32)


# ---------------------------------------------------------------- Resize Image Advanced: Cancel
def _cancel_after(monkeypatch, checks):
    """The user presses Cancel while the node works: its `checks`-th look at the flag raises."""
    left = [checks]

    def check():
        left[0] -= 1
        if left[0] <= 0:
            raise InterruptProcessingException()

    monkeypatch.setattr(resize_mod.model_management, "throw_exception_if_processing_interrupted", check)


def test_cancel_stops_between_chunks(monkeypatch):
    calls = _record_frames(monkeypatch)
    _cancel_after(monkeypatch, 3)
    with pytest.raises(InterruptProcessingException):
        _resize(torch.rand(10, 8, 8, 3), width=16, height=16, per_batch=2)
    assert calls == [("image", 2), ("image", 2)]


def test_cancel_stops_between_vsr_frames(monkeypatch):
    frames, closed = [], []

    class VSR(_FakeVSR):
        def run(self, frame):
            frames.append(1)
            return super().run(frame)

        def __exit__(self, *exc):
            closed.append(1)

    monkeypatch.setitem(sys.modules, "nvvfx", types.SimpleNamespace(
        VideoSuperRes=VSR, effects=types.SimpleNamespace(QualityLevel=types.SimpleNamespace(ULTRA=0))))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self, raising=False)
    _cancel_after(monkeypatch, 4)  # the chunk, then two frames
    with pytest.raises(InterruptProcessingException):
        _resize(torch.rand(6, 24, 32, 3), width=64, height=48, upscale_method="nvidia_rtx_vsr")
    assert len(frames) == 2
    assert closed == [1]  # the effect is released


# ---------------------------------------------------------------- Resize Image Advanced: sizes and colours
def _size(image_width, image_height, **settings):
    out = _resize(torch.zeros(1, 1, 1, 3).expand(1, image_height, image_width, 3), keep_proportion="total_pixels",
                  **settings)
    return out[1:3]


@pytest.mark.parametrize("size", [(256, 784), (1100, 500), (258, 494)])
def test_total_pixels_leaves_an_image_that_has_the_size_alone(size):
    assert _size(*size, use_input_size="image_1") == size  # was one pixel short on one side
    assert _size(*size, use_input_size="image_1", divisible_by=2) == size


def test_total_pixels_still_rounds_down_otherwise():
    assert _size(400, 300, width=100, height=100) == (115, 86)  # exactly 115.47 x 86.60


@pytest.mark.parametrize("text, colour", [
    ("808080", [128, 128, 128]), ("333333", [51, 51, 51]), ("202020", [32, 32, 32]), ("80808040", [128, 128, 128, 64]),
    (" red", [255, 0, 0]), ("#ff8800 ", [255, 136, 0]),
])
def test_pad_color_reads_hex_digits_and_spaces(text, colour):
    assert resize_mod.string_to_color(text) == colour


@pytest.mark.parametrize("text, colour", [
    ("0", [0] * 3), ("1", [255] * 3), ("0.5", [127] * 3), ("128", [128] * 3), (" 128 ", [128] * 3), ("255", [255] * 3),
    ("300", [255] * 3), ("1000", [255] * 3), ("000000", [0] * 3), ("000128", [128] * 3), ("ff8800", [255, 136, 0]),
    ("#808080", [128] * 3), ("#80808040", [128, 128, 128, 64]), ("#fff", [255] * 3), ("255, 128, 0", [255, 128, 0]),
    ("0.5, 0.5, 0.5", [127] * 3), ("white", [255] * 3), ("nonsense", [0] * 3), ("", [0] * 3), ("-5", [0] * 3),
])
def test_other_pad_colors_read_as_before(text, colour):
    assert resize_mod.string_to_color(text) == colour


def test_the_resolution_text_is_sent_again_from_the_cache():
    """ComfyUI re-sends a cached node's ui text only when the class asks for it."""
    assert resize_mod.ResizeImageV2Advanced.HAS_INTERMEDIATE_OUTPUT is True
    assert not getattr(resize_mod.ResizeImageV2Advanced, "OUTPUT_NODE", False)
