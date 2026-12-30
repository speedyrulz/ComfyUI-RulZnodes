"""Interface audit of 2026-12-30, image nodes: errors that say what to do, and texts that match the code."""
import errno
import inspect
import os
import sys
import types

import pytest
import torch
from PIL import Image

from conftest import ROOT, InterruptProcessingException, load

ADVICE = "replace it or pick another file."


@pytest.fixture
def reference(monkeypatch, dirs):
    def progress(total):
        return types.SimpleNamespace(update=lambda n: None)

    monkeypatch.setattr(sys.modules["comfy.utils"], "ProgressBar", progress, raising=False)
    return load("load_image_reference")


@pytest.fixture
def batch_node(tmp_path, monkeypatch):
    mod = load("load_image_batch")
    monkeypatch.setattr(mod, "STATE_FILE", str(tmp_path / "state" / "batch_state.json"))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "no-legacy.json"))
    for name in ("_unsaved", "_known", "_blind"):
        monkeypatch.setattr(mod, name, {})
    return mod


def _png(folder, name):
    path = os.path.join(str(folder), name)
    Image.new("RGB", (4, 3), (10, 20, 30)).save(path)
    return path


def _text_file(folder, name):
    path = os.path.join(str(folder), name)
    with open(path, "wb") as f:
        f.write(b"this is not a picture")
    return path


def _tip(cls, name):
    spec = cls.INPUT_TYPES()
    return {**spec["required"], **spec.get("optional", {})}[name][1]["tooltip"]


# H1
def test_a_wired_count_is_not_refused_and_every_slot_is_checked_before_loading(reference, dirs, monkeypatch):
    node = reference.LoadImageReferenceHEIC
    _png(dirs["input"], "a.png")
    assert node.VALIDATE_INPUTS(count=None, image_1="a.png") is True
    # count cannot be lower than 1
    assert node.VALIDATE_INPUTS(count=None) == "Image 1: no image file selected. Pick or upload one."

    heic = load("load_image_heic")
    monkeypatch.setattr(heic, "decode_image_file", lambda *a: pytest.fail("loaded before every slot was checked"))
    start = r"^RulZ Load Image \(HEIC\) - Reference: Image 2: "
    with pytest.raises(ValueError, match=start + "no image file selected. Pick or upload one, or lower count."):
        node().load_images(count=2, image_1="a.png")
    with pytest.raises(ValueError, match=start + "'gone.png' was not found"):
        node().load_images(count=2, image_1="a.png", image_2="gone.png")


def test_a_wired_count_looks_at_the_content_of_every_slot(reference, dirs):
    node = reference.LoadImageReferenceHEIC
    _png(dirs["input"], "a.png")
    _png(dirs["input"], "b.png")
    slots = dict(count=None, image_1="a.png", image_2="b.png")
    before = node.IS_CHANGED(**slots)
    Image.new("RGB", (4, 3), (200, 0, 0)).save(os.path.join(dirs["input"], "b.png"))
    assert node.IS_CHANGED(**slots) != before


# T3
@pytest.mark.parametrize("data", [b"not a picture", b""])
def test_a_file_that_is_no_picture_says_what_to_do(tmp_path, data):
    (tmp_path / "photo.jpg").write_bytes(data)
    with pytest.raises(ValueError) as err:
        load("image_utils").decode_image_file(str(tmp_path / "photo.jpg"))
    assert str(err.value).startswith("photo.jpg could not be read as an image. The file is damaged, incomplete or "
                                     "not really an image: " + ADVICE)
    assert str(tmp_path) not in str(err.value)
    assert isinstance(err.value.__cause__, OSError)


def test_interrupt_out_of_memory_and_file_system_errors_are_not_reworded(tmp_path, monkeypatch):
    utils = load("image_utils")
    with pytest.raises(FileNotFoundError):
        utils.decode_image_file(str(tmp_path / "gone.png"))
    for error in (InterruptProcessingException(), MemoryError(), RuntimeError("CUDA out of memory")):
        def fail(*args, error=error):
            raise error

        monkeypatch.setattr(utils.node_helpers, "pillow", fail)
        with pytest.raises(type(error)) as err:
            utils.decode_image_file(str(tmp_path / "a.png"))
        assert err.value is error
    monkeypatch.undo()
    _text_file(tmp_path, "x.png")
    with pytest.raises(utils.ImageReadError):
        utils.decode_image_file(str(tmp_path / "x.png"))


def test_the_heic_loaders_name_themselves(reference, dirs):
    heic = load("load_image_heic")
    _png(dirs["input"], "a.png")
    _text_file(dirs["input"], "bad.jpg")
    with pytest.raises(ValueError, match=r"^RulZ Load Image \(HEIC\): bad\.jpg could not be read"):
        heic.LoadImageWithFilenameHEIC().load_image("bad.jpg")
    with pytest.raises(ValueError, match=r"^RulZ Load Image Batch \(HEIC\): bad\.jpg could not be read"):
        heic.LoadImageBatchHEIC().load_image("bad.jpg")
    with pytest.raises(ValueError, match=r"^RulZ Load Image \(HEIC\) - Reference: Image 2: bad\.jpg could not be read"):
        reference.LoadImageReferenceHEIC().load_images(count=2, image_1="a.png", image_2="bad.jpg")


def test_the_folder_loader_gives_the_advice_once(batch_node, tmp_path):
    pics = tmp_path / "pics"
    pics.mkdir()
    _text_file(pics, "a.png")
    _png(pics, "b.png")
    with pytest.raises(RuntimeError) as err:
        batch_node.LoadImageBatchSimple().load(str(pics), False, False)
    message = str(err.value)
    assert message.startswith("Could not load image 1/2 'a.png': cannot identify image file")
    assert message.endswith(". The next run moves on to the next image.")
    assert "could not be read as an image" not in message and ADVICE not in message


# M1
def test_a_missing_image_is_named_by_stitch_and_save(dirs):
    stitch = load("mask_stitch").RulZMaskStitch()
    image = torch.zeros(1, 8, 8, 3)
    box = {"x0": 0, "y0": 0, "x1": 8, "y1": 8, "width": 8, "height": 8}
    for name, original, edited in (("original", [None], [image]), ("edited", [image], [None])):
        with pytest.raises(ValueError, match=f"^RulZ Mask Stitch: no image arrived on '{name}'. The node "
                                             "connected to it gave none: RulZ Mask Intelligent Crop, for example"):
            stitch.stitch(original, edited, [box])

    save = load("save_image").RulZSaveImage
    expected = "^RulZ Save Image: no image arrived. The node connected to 'images' gave none"
    for images in (None, [None], [image, None]):
        with pytest.raises(ValueError, match=expected):
            save().save_items(images)
    with pytest.raises(ValueError, match=expected):
        save().save(None)

    crop = load("mask_intelligent_crop").MaskIntelligentCrop
    assert crop.OUTPUT_TOOLTIPS[0] == ("Cropped image. Empty when no image is connected: connect one before you use "
                                       "this output.")


# M2
def test_a_folder_that_was_not_typed_in_full_gets_a_hint(batch_node, tmp_path):
    node = batch_node.LoadImageBatchSimple
    hint = ". Type the full path of the folder."
    assert node.VALIDATE_INPUTS("no-such-folder").endswith("no-such-folder" + hint)
    assert node.VALIDATE_INPUTS('"no-such-folder"').endswith(hint)
    with pytest.raises(FileNotFoundError, match="Folder not found: .*no-such-folder" + hint.replace(".", r"\.")):
        node().load("no-such-folder", False, False)
    full = str(tmp_path / "gone")
    for typed in (full, f'"{full}"'):
        assert node.VALIDATE_INPUTS(typed) == f"Folder not found: {full}"
    tip = _tip(node, "directory")
    assert tip.startswith("Folder to read, as a full path. Empty = ComfyUI's input folder.")
    assert tip.endswith("not from input. ~ and quoted paths work.")


# M3, M5, M6, L1, L2, L3, L10, L11, L12
@pytest.mark.parametrize("module, cls_name, name, text", [
    ("mask_intelligent_crop", "MaskIntelligentCrop", "aspect_limit", "The crop only grows. It can still pass"),
    ("mask_stitch", "RulZMaskStitch", "grow_px", "Only used with blend on mask and a mask connected."),
    ("deskin_texture", "DeSkinTexture", "screen_door", "it is skipped too when no pattern is found"),
    ("deskin_texture", "DeSkinTexture", "edge_protect", "0 turns the protection off. Above 0, a lower number"),
    ("deskin_texture", "DeSkinTexture", "band_width", "1 is the normal width"),
    ("save_image", "RulZSaveImage", "caption_prefix", "comma, semicolon, colon or full stop."),
    ("dataset_check", "RulZDatasetCheck", "min_sharpness", "Reject an image whose sharpness is below this."),
    ("load_image_batch", "LoadImageBatchSimple", "recursive", "sorted together by name, with img2 before img10."),
])
def test_tooltips_match_the_code(dirs, module, cls_name, name, text):
    assert text in _tip(getattr(load(module), cls_name), name)


def test_the_mask_outputs_are_described_in_plain_words(dirs):
    text = "The image's mask: white where the image is transparent. All black when it has no transparency."
    assert load("load_image_heic").LoadImageWithFilenameHEIC.OUTPUT_TOOLTIPS[1] == text
    assert load("load_image_batch").LoadImageBatchSimple.OUTPUT_TOOLTIPS[4] == text


def test_subfolders_are_read_in_the_order_the_tooltip_says(tmp_path):
    for name in ("b.png", "a/a.png", "a/c.png", "a/b/x.png", "img10/q.png", "img2/q.png", "img3.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    assert load("load_image_batch")._list_images(str(tmp_path), True) == [
        "a/a.png", "a/b/x.png", "a/c.png", "b.png", "img2/q.png", "img3.png", "img10/q.png"]


# M4
def test_a_zero_width_or_height_does_what_the_tooltip_says():
    cls = load("resize_image_advanced").ResizeImageV2Advanced
    for side in ("width", "height"):
        assert (f"Only with keep_proportion on stretch or crop and upscale_mode disabled does it keep image_1's own "
                f"{side} instead.") in _tip(cls, side)
    image = torch.rand(1, 40, 80, 3)  # image_1 is 80 wide, 40 high
    for mode in cls.keep_proportion_modes:
        for upscale in cls.upscale_modes:
            for width, height in ((0, 20), (20, 0)):
                out = cls().resize(
                    image_1=image, use_input_size="off", width=width, height=height, upscale_mode=upscale,
                    upscale_by=1.0, total_megapixels=800 / (1024 * 1024), keep_proportion=mode,
                    upscale_method="bilinear", divisible_by=1, pad_color="0, 0, 0", crop_position="center",
                    unique_id=None)["result"]
                got = (out[1], out[2])
                if mode in ("stretch", "crop") and upscale == "disabled":
                    expected = (80, 20) if width == 0 else (20, 40)
                elif upscale == "total_megapixels":
                    expected = (40, 20)  # 800 pixels in image_1's shape
                else:
                    expected = (40, 20) if width == 0 else (20, 10)
                assert got == expected, (mode, upscale, width, height)


# U18
def test_the_resize_help_has_no_blank_lines_around_it():
    text = load("resize_image_advanced").ResizeImageV2Advanced.DESCRIPTION
    assert text == inspect.cleandoc(text) and text == text.strip()


# T1
def test_lanczos_takes_an_empty_mask_batch_like_bilinear():
    cls = load("resize_image_advanced").ResizeImageV2Advanced
    shapes = []
    for method in ("bilinear", "lanczos"):
        out = cls().resize(
            image_1=torch.rand(2, 32, 32, 3), use_input_size="off", width=16, height=16, upscale_mode="disabled",
            upscale_by=1.0, total_megapixels=1.0, keep_proportion="stretch", upscale_method=method, divisible_by=1,
            pad_color="0, 0, 0", crop_position="center", unique_id=None, mask=torch.zeros(0, 32, 32))["result"]
        shapes.append((tuple(out[0].shape), tuple(out[3].shape)))
    assert shapes[0] == shapes[1] == ((2, 16, 16, 3), (0, 16, 16))


# T2
def test_a_subfolder_that_cannot_be_made_is_explained(dirs):
    node = load("save_image").RulZSaveImage()
    _text_file(dirs["output"], "taken")
    with pytest.raises(OSError, match=r"^RulZ Save Image: could not make the folder 'taken' in ComfyUI's output "
                                      r"folder \(.+\)\. Check that no file has that name and that ComfyUI may write "
                                      r"there\.$") as err:
        node.save(torch.zeros(1, 4, 4, 3), subfolder="taken")
    assert isinstance(err.value.__cause__, OSError)


def test_an_output_folder_that_cannot_be_made_is_named(dirs, monkeypatch):
    mod = load("save_image")

    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(mod.os, "makedirs", refuse)
    with pytest.raises(OSError, match=r"^RulZ Save Image: could not make ComfyUI's output folder \(Permission denied\)"):
        mod.RulZSaveImage().save(torch.zeros(1, 4, 4, 3))


# L15
def test_a_name_that_is_too_long_is_said_so(dirs):
    node = load("save_image").RulZSaveImage()
    with pytest.raises(OSError) as err:
        node.save(torch.zeros(1, 4, 4, 3), filename="p" * 300)
    assert str(err.value) == (f"RulZ Save Image: cannot write '{'p' * 60}...'. The file name is too long "
                              "(304 characters): shorten filename or suffix.")


@pytest.mark.parametrize("code, expected", [
    (errno.ENAMETOOLONG, "The file name is too long"),
    (errno.EACCES, "cannot write 'a.png': "),
])
def test_only_length_errors_are_called_too_long(dirs, monkeypatch, code, expected):
    mod = load("save_image")

    def refuse(*args, **kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(mod, "_save", refuse)
    name = "\u00e9" * 200 if code == errno.ENAMETOOLONG else "a"  # Linux counts bytes: 404 of them
    with pytest.raises(OSError, match=expected) as err:
        mod.RulZSaveImage().save(torch.zeros(1, 4, 4, 3), filename=name)
    assert ("too long" in str(err.value)) == (code == errno.ENAMETOOLONG)


# L13
def test_console_lines_use_the_names_people_see():
    for name in ("image_utils", "heic_preview", "load_image_heic", "load_image_batch"):
        with open(os.path.join(ROOT, f"{name}.py"), encoding="utf-8") as f:
            source = f.read()
        assert "[ImageLoadFilenameHEIC]" not in source and "[LoadImageBatchSimple]" not in source, name
        assert "[RulZ Load Image (HEIC)]" in source or "[RulZ Simple Load Image Batch]" in source, name
    for name, old in (("deskin_texture", "[DeskinTexture]"), ("resize_image_advanced", "[ResizeImageV2Advanced]")):
        with open(os.path.join(ROOT, f"{name}.py"), encoding="utf-8") as f:
            assert old not in f.read(), name


def test_mask_crop_with_nothing_connected_names_the_node(dirs):
    with pytest.raises(ValueError, match="^RulZ Mask Intelligent Crop needs an image, a mask, or both."):
        node = load("mask_intelligent_crop").MaskIntelligentCrop()
        node.crop(10.0, "crop", "none", 8, 0.5)
