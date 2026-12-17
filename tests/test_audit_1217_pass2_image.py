"""Audit of 2026-12-17, pass 2: image nodes stop doing full-frame work they don't need. Each test
checks the saving and that the result is the same as before."""
import io

import pytest
import torch
from PIL import Image, ImageOps

from conftest import load

stitch = load("mask_stitch")
crop = load("mask_intelligent_crop")
utils = load("image_utils")
heic = load("heic_preview")


# ---------------------------------------------------------------- Mask Stitch combine_list
def _box(x0, y0, x1, y1, w, h):
    return crop.make_crop_box(x0, y0, x1, y1, w, h)


def _old_combine(original, edited, boxes, masks):
    """The old behaviour: a full-frame mask per crop, torch.maximum over the whole frame."""
    image, total = original, None
    for i, (e, b, mk) in enumerate(zip(edited, boxes, masks)):
        image, m = stitch._stitch_one(image, e, b, mask=mk, inplace=i > 0)
        total = m if total is None else torch.maximum(total, m)
    return image, total


def _run(original, edited, boxes, masks):
    out = stitch.RulZMaskStitch().stitch(
        [original], edited, boxes, mask=masks, combine_list=(True,))
    return out[0][0], out[1][0]


def _scene(batches, size=96):
    torch.manual_seed(1)
    original = torch.rand(1, size, size, 3)
    boxes = [_box(4 + 20 * i, 6 + 10 * i, 36 + 20 * i, 38 + 10 * i, size, size) for i in range(len(batches))]
    edited = [torch.rand(b, 32, 32, 3) for b in batches]
    masks = [torch.rand(b, 32, 32) for b in batches]
    return original, edited, boxes, masks


@pytest.mark.parametrize("batches", [[1, 1, 1], [1, 3, 1], [3, 1, 3], [1, 2, 2]])
def test_combine_matches_old_full_frame_max(batches):
    original, edited, boxes, masks = _scene(batches)
    ref_img, ref_mask = _old_combine(original.clone(), edited, boxes, masks)
    img, total = _run(original.clone(), edited, boxes, masks)
    assert torch.equal(total, ref_mask)
    assert torch.equal(img, ref_img)


def test_combine_mismatched_batches_still_error():
    original, edited, boxes, masks = _scene([2, 3])
    with pytest.raises((RuntimeError, ValueError)):
        _run(original, edited, boxes, masks)


def test_combine_allocates_one_full_frame_mask(monkeypatch):
    original, edited, boxes, masks = _scene([1, 1, 1, 1])
    full = original.shape[1:3]
    big = []
    real_zeros = torch.zeros

    def zeros(*a, **k):
        t = real_zeros(*a, **k)
        if tuple(t.shape[-2:]) == tuple(full):
            big.append(t.shape)
        return t
    monkeypatch.setattr(stitch.torch, "zeros", zeros)
    maxes = []
    real_max = torch.maximum
    monkeypatch.setattr(stitch.torch, "maximum",
                        lambda a, b: (maxes.append(a.shape[-2:]), real_max(a, b))[1])
    _run(original, edited, boxes, masks)
    assert len(big) == 1  # was one per crop
    assert all(tuple(s) != tuple(full) for s in maxes)  # the max only touches the box


def test_non_combine_still_returns_full_frame_masks():
    original, edited, boxes, masks = _scene([1, 1])
    out = stitch.RulZMaskStitch().stitch([original], edited, boxes, mask=masks)
    for m in out[1]:
        assert m.shape == (1, 96, 96)


# ---------------------------------------------------------------- _resize_mask shared
def test_stitch_uses_the_crop_nodes_resize_mask():
    assert stitch._resize_mask is crop._resize_mask
    m = torch.rand(2, 8, 8)
    assert crop._resize_mask(m, 8, 8) is m
    assert crop._resize_mask(m, 16, 12).shape == (2, 16, 12)


# ---------------------------------------------------------------- Intelligent Crop mask storage
def test_cropped_mask_does_not_hold_the_resized_frame():
    node = crop.MaskIntelligentCrop()
    image = torch.rand(1, 500, 500, 3)
    mask = torch.zeros(1, 50, 50)
    mask[:, 20:30, 20:30] = 1.0
    _, cropped, box = node.crop(10.0, "crop", "off", 1, 0.0, image=image, mask=mask)
    assert cropped.untyped_storage().nbytes() == cropped.numel() * cropped.element_size()
    # same values as slicing the resized mask directly
    ref = crop._resize_mask(mask, 500, 500)[:, box["y0"]:box["y1"], box["x0"]:box["x1"]]
    assert torch.equal(cropped, ref)


# ---------------------------------------------------------------- image decoding
def _save(path, orientation=None, size=(40, 24), fmt="PNG"):
    img = Image.effect_noise(size, 60).convert("RGB")
    img.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    img.save(path, format=fmt, exif=exif.tobytes() if orientation is not None else None)
    return img


def _old_decode(path):
    img = Image.open(path)
    frame = ImageOps.exif_transpose(img)
    return utils.to_float_rgb(frame)


@pytest.mark.parametrize("orientation", [None, 1, 6, 3, 8])
def test_decode_matches_exif_transpose(tmp_path, monkeypatch, orientation):
    p = str(tmp_path / "a.png")
    _save(p, orientation)
    expected = _old_decode(p)
    calls = []
    real = ImageOps.exif_transpose
    monkeypatch.setattr(utils.ImageOps, "exif_transpose", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    image, mask = utils.decode_image_file(p)
    assert torch.equal(image[0], torch.from_numpy(expected))
    assert mask.shape == image.shape[:3]
    assert bool(calls) == (orientation in (3, 6, 8))  # nothing to rotate -> no copy
    if orientation == 6:
        assert image.shape[1:3] == (40, 24)  # 40x24 turned a quarter


def test_to_float_rgb_does_not_convert_rgb(monkeypatch):
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    monkeypatch.setattr(Image.Image, "convert", lambda *a, **k: pytest.fail("converted an RGB image"))
    out = utils.to_float_rgb(img)
    assert out.shape == (4, 4, 3) and out[0, 0, 0] == pytest.approx(10 / 255)
    monkeypatch.undo()
    rgba = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
    assert utils.to_float_rgb(rgba).shape == (4, 4, 3)


# ---------------------------------------------------------------- heic_preview extensions
def test_heic_preview_uses_image_utils_extensions():
    assert not hasattr(heic, "HEIF_EXTENSIONS") or heic.HEIF_EXTENSIONS is utils.HEIF_EXTENSIONS
    assert "def _heif_ext" not in open(heic.__file__).read()


def test_truncated_file_still_loads_through_comfys_retry(tmp_path, monkeypatch):
    # ComfyUI's node_helpers.pillow retries in Pillow's lenient mode; the first decode must happen inside it.
    from PIL import ImageFile

    def pillow(fn, arg):
        try:
            return fn(arg)
        except (OSError, ValueError):
            old, ImageFile.LOAD_TRUNCATED_IMAGES = ImageFile.LOAD_TRUNCATED_IMAGES, True
            try:
                return fn(arg)
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES = old
    monkeypatch.setattr(utils.node_helpers, "pillow", pillow)
    buf = io.BytesIO()
    Image.effect_noise((200, 200), 64).convert("RGB").save(buf, "JPEG", quality=95)
    path = tmp_path / "cut.jpg"
    path.write_bytes(buf.getvalue()[: int(len(buf.getvalue()) * 0.6)])
    image, _mask = utils.decode_image_file(str(path))
    assert image.shape == (1, 200, 200, 3)
