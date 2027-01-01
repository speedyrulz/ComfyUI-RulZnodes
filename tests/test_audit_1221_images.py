"""2026-12-21 audit: image loading, the Image Browser routes and the image editing nodes."""
import asyncio
import io
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from conftest import load
from test_person_select_browser import _Get, _Post, ib, ps  # noqa: F401  (ib and ps are fixtures)
from test_resize_image_advanced import _resize

utils = load("image_utils")


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- linked inputs reach VALIDATE_INPUTS as None
def test_batch_loader_accepts_a_linked_directory_and_recursive():
    batch = load("load_image_batch").LoadImageBatchSimple
    assert batch.VALIDATE_INPUTS(directory=None) is True


def test_batch_loader_with_linked_recursive_counts_images_in_subfolders(tmp_path):
    batch = load("load_image_batch").LoadImageBatchSimple
    (tmp_path / "sub").mkdir()
    Image.new("RGB", (4, 4)).save(tmp_path / "sub" / "a.png")
    assert batch.VALIDATE_INPUTS(directory=str(tmp_path), recursive=None) is True
    assert "No images" in batch.VALIDATE_INPUTS(directory=str(tmp_path), recursive=False)


def test_reference_loader_with_linked_inputs_checks_only_what_is_known(monkeypatch):
    ref = load("load_image_reference")
    import folder_paths
    monkeypatch.setattr(folder_paths, "exists_annotated_filepath", lambda name: name == "ok.png", raising=False)
    v = ref.LoadImageReferenceHEIC.VALIDATE_INPUTS
    assert "Image 1: no image file selected" in v(count=None)  # count is linked, but it is never less than 1
    assert v(count=None, image_1="ok.png") is True
    # image_2 may be a hidden slot with an old file name in it, so it must not stop the run; load_images() checks it
    assert v(count=None, image_1="ok.png", image_2="gone.png") is True
    assert v(count=2, image_1="ok.png", image_2=None) is True  # a linked slot
    assert "Image 2: no image file selected" in v(count=2, image_1="ok.png")  # unset and not linked
    with pytest.raises(ValueError, match="Image 2: no image file selected"):  # the linked slot brought no file name
        ref.LoadImageReferenceHEIC().load_images(count=2, image_1="ok.png", image_2=None)
    changed = ref.LoadImageReferenceHEIC.IS_CHANGED
    assert isinstance(changed(count=None, image_1="ok.png"), str)  # the 15 other slots are absent (None)
    # A linked slot: its file may have been replaced under the same name, so the node must run again (NaN != NaN).
    linked = changed(count=2, image_1="ok.png", image_2=None)
    assert linked != linked and changed(count=None, image_1=None) != changed(count=None, image_1=None)
    assert isinstance(changed(count=1, image_1="ok.png", image_2=None), str)  # linked, but hidden: not used


def test_batch_loader_skips_hidden_files_such_as_macos_resource_forks(tmp_path):
    batch = load("load_image_batch")
    Image.new("RGB", (4, 4)).save(tmp_path / "photo.jpg")
    (tmp_path / "._photo.jpg").write_bytes(b"\x00\x05\x16\x07 AppleDouble")  # not an image
    (tmp_path / ".hidden").mkdir()
    Image.new("RGB", (4, 4)).save(tmp_path / ".hidden" / "x.png")
    assert list(batch._iter_images(str(tmp_path))) == ["photo.jpg"]
    assert list(batch._iter_images(str(tmp_path), recursive=True)) == ["photo.jpg"]


# ---------------------------------------------------------------- EXIF turns without a full-size copy
def _photo(path, orientation, size=(60, 40), fmt=None):
    rng = np.random.default_rng(orientation)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112] = orientation
    image.save(path, exif=exif.tobytes(), **({"format": fmt} if fmt else {}))
    return str(path)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_turn_matches_exif_transpose(tmp_path, orientation):
    path = _photo(tmp_path / "a.png", orientation)
    with Image.open(path) as img:
        turn = utils.exif_turn(img)
        ours = img.transpose(turn) if turn is not None else img.copy()
        assert np.array_equal(np.asarray(ours), np.asarray(ImageOps.exif_transpose(img)))


def _quadrants(path, orientation, size=(600, 400)):
    """A picture of four solid quarters (red, green / blue, white) with an EXIF orientation."""
    w, h = size
    pixels = np.zeros((h, w, 3), dtype=np.uint8)
    pixels[:h // 2, :w // 2] = (255, 0, 0)
    pixels[:h // 2, w // 2:] = (0, 255, 0)
    pixels[h // 2:, :w // 2] = (0, 0, 255)
    pixels[h // 2:, w // 2:] = (255, 255, 255)
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.fromarray(pixels).save(path, exif=exif.tobytes())
    return str(path)


def _corners(image):
    a = np.asarray(image.convert("RGB"), dtype=np.int16)
    h, w = a.shape[:2]
    return [tuple(a[y, x] // 64) for y, x in ((h // 4, w // 4), (h // 4, 3 * w // 4), (3 * h // 4, w // 4),
                                               (3 * h // 4, 3 * w // 4))]


@pytest.mark.parametrize("orientation", range(1, 9))
def test_thumbnail_is_turned_upright(ib, tmp_path, orientation):  # noqa: F811
    path = _quadrants(tmp_path / "a.png", orientation)
    thumb = Image.open(io.BytesIO(ib._make_thumb(path)))
    expected = ImageOps.exif_transpose(Image.open(path))
    expected.thumbnail((ib.THUMB_SIZE, ib.THUMB_SIZE))
    assert thumb.size == expected.size
    assert _corners(thumb) == _corners(expected)


@pytest.mark.parametrize("orientation", [1, 6])
def test_heic_preview_bytes_are_unchanged(tmp_path, orientation, monkeypatch):
    preview = load("heic_preview")
    path = _photo(tmp_path / "a.png", orientation)
    with Image.open(path) as img:
        old = io.BytesIO()
        ImageOps.exif_transpose(img).convert("RGB").save(old, format="JPEG", quality=90)
    assert preview._convert(path) == old.getvalue()


def test_heic_preview_converts_other_modes(tmp_path):
    preview = load("heic_preview")
    path = tmp_path / "grey.png"
    Image.new("LA", (8, 8), (100, 255)).save(path)
    assert Image.open(io.BytesIO(preview._convert(str(path)))).mode == "RGB"


# ---------------------------------------------------------------- the browser routes
def test_cross_site_requests_are_refused(ib, tmp_path):  # noqa: F811
    _photo(tmp_path / "a.png", 1)
    cross = {"Sec-Fetch-Site": "cross-site"}
    assert run(ib.list_directory(_Get(headers=cross, path=str(tmp_path)))).status == 403
    assert run(ib.thumbnail(_Get(headers=cross, path=str(tmp_path / "a.png")))).status == 403
    assert run(ib.import_images(_Post({"paths": []}, headers=cross))).status == 403
    # The pane itself, a typed URL, and a page of another port on this PC, which gets ComfyUI's own folders only.
    for site, status in (("same-origin", 200), ("none", 200), ("same-site", 403)):
        assert run(ib.list_directory(_Get(headers={"Sec-Fetch-Site": site}, path=str(tmp_path)))).status == status
    assert run(ib.list_directory(_Get(path=str(tmp_path)))).status == 200  # no header (not a browser)


def test_a_path_with_a_null_byte_is_a_bad_request(ib):  # noqa: F811
    response = run(ib.list_directory(_Get(path="~\x00x")))
    assert response.status == 400 and "Invalid" in json.loads(response.text)["error"]
    assert run(ib.thumbnail(_Get(path="~\x00x.png"))).status == 404  # not an image path: same as before
    assert run(ib.thumbnail(_Get(path="~root\x00/a.png"))).status == 404


# ---------------------------------------------------------------- the alpha mask in one buffer
@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_mask_is_bit_identical_to_the_old_formula(mode):
    rng = np.random.default_rng(3)
    if mode == "P":
        frame = Image.fromarray(rng.integers(0, 8, (16, 12), dtype=np.uint8), "L").convert("P")
        frame.info["transparency"] = 3
        alpha = np.array(frame.convert("RGBA").getchannel("A"))
    else:
        frame = Image.fromarray(rng.integers(0, 256, (16, 12, len(mode)), dtype=np.uint8), mode)
        alpha = np.array(frame.getchannel("A"))
    old = 1.0 - torch.from_numpy(alpha.astype(np.float32) / 255.0)
    new = utils._mask_of(frame, 12, 16)
    assert new.dtype == torch.float32 and torch.equal(new, old)


# ---------------------------------------------------------------- Resize Image Advanced
def test_a_thin_strip_resizes_to_at_least_one_pixel():
    for width, height in ((0, 100), (100, 100)):
        out = _resize(torch.rand(1, 4000, 10, 3), width=width, height=height, keep_proportion="resize")[0]
        assert tuple(out.shape) == (1, 100, 1, 3)
    out = _resize(torch.rand(1, 10, 4000, 3), width=100, height=0, keep_proportion="resize")[0]
    assert tuple(out.shape) == (1, 1, 100, 3)


def test_pillarbox_blur_keeps_an_opaque_image_opaque():
    image = torch.rand(2, 64, 32, 4)
    image[..., 3] = 1.0
    out = _resize(image, width=128, height=64, keep_proportion="pillarbox_blur")[0]
    assert out[..., 3].min().item() > 0.999  # was about 0.17..0.35 in the padding
    assert out[..., :3].max().item() <= 1.0


def test_pillarbox_blur_rgb_is_unchanged():
    torch.manual_seed(1)
    image = torch.rand(2, 48, 40, 3)
    out = _resize(image, width=96, height=48, keep_proportion="pillarbox_blur")[0]
    # the old darkening, recomputed: clamp(blurred * 0.35); the picture itself is pasted unchanged
    assert torch.equal(out[:, :, 28:68], image)
    assert out[:, :, :28].max().item() <= 0.35 + 1e-6


# ---------------------------------------------------------------- Mask Stitch
stitch = load("mask_stitch")
BOX = {"x0": 4, "y0": 3, "x1": 20, "y1": 15, "height": 24, "width": 28}


def test_in_place_blend_is_bit_identical_to_the_old_formula():
    torch.manual_seed(0)
    original = torch.rand(2, 24, 28, 3)
    edited = torch.rand(2, 12, 16, 3)
    mask = torch.rand(2, 12, 16)
    out, blend = stitch._stitch_one(original, edited, BOX, mask=mask, feather_px=4, resize_method="bilinear")
    m = blend[:, 3:15, 4:20][..., None]
    expected = original.clone()
    expected[:, 3:15, 4:20] = edited * m + original[:, 3:15, 4:20] * (1.0 - m)
    assert torch.equal(out, expected)
    assert not torch.equal(out, original)  # and the caller's original is untouched
    out2, _ = stitch._stitch_one(original.clone(), edited, BOX, mask=mask, feather_px=4, resize_method="bilinear",
                                 inplace=True)
    assert torch.equal(out2, expected)


def test_a_greyscale_edit_stays_grey():
    original = torch.zeros(1, 24, 28, 3)
    original[..., 1] = 1.0  # a green picture
    edited = torch.full((1, 12, 16, 1), 0.5)
    out, _ = stitch._stitch_one(original, edited, BOX, blend="box", feather_px=0, resize_method="nearest-exact")
    region = out[0, 3:15, 4:20]
    assert torch.allclose(region, torch.full_like(region, 0.5))  # was red 0.5 with the original's green and blue


def test_a_greyscale_edit_on_rgba_keeps_the_alpha():
    original = torch.rand(1, 24, 28, 4)
    edited = torch.full((1, 12, 16, 1), 0.25)
    out, _ = stitch._stitch_one(original, edited, BOX, blend="box", feather_px=0, resize_method="nearest-exact")
    assert torch.allclose(out[0, 3:15, 4:20, :3], torch.full((12, 16, 3), 0.25))
    assert torch.equal(out[0, 3:15, 4:20, 3], original[0, 3:15, 4:20, 3])


@pytest.mark.parametrize("edit_channels", [3, 4])
@pytest.mark.parametrize("inplace", [False, True])
def test_a_colour_edit_on_a_one_channel_image_keeps_its_colours(edit_channels, inplace):
    original = torch.rand(1, 24, 28, 1)
    before = original.clone()
    edited = torch.rand(1, 12, 16, edit_channels)
    out, _ = stitch._stitch_one(original, edited, BOX, blend="box", feather_px=0, resize_method="nearest-exact",
                                inplace=inplace)
    expected = before.repeat(1, 1, 1, 3)
    expected[:, 3:15, 4:20] = edited[..., :3]
    assert out.shape == expected.shape and torch.allclose(out, expected)  # was one channel, only the edit's red
    assert torch.equal(original, before)


@pytest.mark.parametrize("px", [1, 4, 16, 40])
def test_strip_blur_matches_one_convolution(px, monkeypatch):
    torch.manual_seed(px)
    mask = (torch.rand(2, 300, 410) > 0.5).float()
    monkeypatch.setattr(stitch, "_STRIP_ELEMENTS", 1 << 60)
    whole = stitch._blur(mask, px)
    monkeypatch.setattr(stitch, "_STRIP_ELEMENTS", 1 << 15)  # many strips
    strips = stitch._blur(mask, px)
    assert strips.shape == whole.shape
    assert torch.allclose(strips, whole, atol=1e-6, rtol=0)  # float rounding at most


def test_strip_blur_bounds_its_buffer(monkeypatch):
    calls = []
    real = stitch.F.conv2d
    monkeypatch.setattr(stitch.F, "conv2d", lambda x, w, *a, **k: calls.append(x.numel() * w.numel()) or real(x, w, *a, **k))
    stitch._blur(torch.rand(1, 2000, 3600), 16)
    assert max(calls) <= stitch._STRIP_ELEMENTS + 3700 * 33  # one strip's unfold, not the whole mask's
    assert len(calls) > 2


# ---------------------------------------------------------------- Mask Intelligent Crop: threshold 1.0
def test_mask_threshold_one_means_fully_masked():
    crop = load("mask_intelligent_crop")
    mask = torch.zeros(1, 20, 30)
    mask[0, 5:8, 10:14] = 1.0
    mask[0, 15, 25] = 0.9
    assert crop.compute_crop_box(mask, 0, 1, 1.0) == (10, 5, 14, 8)
    assert crop.compute_crop_box(mask, 0, 1, 0.5) == (10, 5, 26, 16)
    assert crop.compute_crop_box(mask * 0.99, 0, 1, 1.0) is None


# ---------------------------------------------------------------- DeskinTexture on a tiny image
def test_deskin_says_when_an_image_is_too_small_to_measure():
    deskin = load("deskin_texture")
    node = deskin.DeskinTexture() if hasattr(deskin, "DeskinTexture") else next(
        v for v in vars(deskin).values() if isinstance(v, type) and hasattr(v, "run") and hasattr(v, "INPUT_TYPES"))()
    image = torch.rand(1, 4, 4, 3)
    out = node.run(image, "auto", 8.0, 1.0, 1.0, 0.5, "whole_image", 0)
    assert "too small to measure" in out[-1] and "period_px=4.0" not in out[-1]
    assert torch.equal(out[0], image)


# ---------------------------------------------------------------- Person Select: the cache is never handed out
def test_a_16_bit_image_is_handed_out_as_a_copy(ps, tmp_path, monkeypatch):  # noqa: F811
    path = tmp_path / "deep.png"
    path.write_bytes(b"x")
    deep = torch.rand(1, 6, 5, 3)  # not 8-bit values: cached as this float tensor
    monkeypatch.setattr(ps, "_images", type(ps._images)())
    monkeypatch.setattr(ps, "LoadImageWithFilenameHEIC",
                        lambda: type("L", (), {"load_image": lambda self, name, first_frame_only: (deep.clone(),)})())
    cached, loaded = ps._cached_image(str(path), "deep.png")
    assert loaded is None or loaded is not cached.pixels
    image = cached.image() if loaded is None else loaded
    image.mul_(0)  # a downstream node editing its input in place
    again, _ = ps._cached_image(str(path), "deep.png")
    assert again.image().abs().sum() > 0  # the cache still holds the picture
