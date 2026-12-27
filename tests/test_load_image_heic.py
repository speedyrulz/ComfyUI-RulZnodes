"""RulZ Load Image (HEIC): masks from PNG transparency."""
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import load


@pytest.fixture(autouse=True)
def progress_bar(monkeypatch):
    progress = types.SimpleNamespace(update=lambda n: None)
    monkeypatch.setattr(sys.modules["comfy.utils"], "ProgressBar", lambda total: progress, raising=False)


def _save_png_with_trns(path, mode):
    if mode == "RGB":
        pixels = np.zeros((4, 4, 3), np.uint8)
        pixels[:, :2] = (10, 20, 30)  # left half: the transparent colour
        pixels[:, 2:] = (200, 100, 50)
        Image.fromarray(pixels, "RGB").save(path, transparency=(10, 20, 30))
    else:
        pixels = np.zeros((4, 4), np.uint8)
        pixels[:, :2] = 7
        pixels[:, 2:] = 180
        Image.fromarray(pixels, "L").save(path, transparency=7)


def test_rgb_and_grey_png_transparency_gives_a_mask(dirs):
    mod = load("load_image_heic")
    for mode in ("RGB", "L"):
        name = f"trns_{mode}.png"
        _save_png_with_trns(os.path.join(dirs["input"], name), mode)
        with Image.open(os.path.join(dirs["input"], name)) as img:
            assert "transparency" in img.info and img.mode == mode  # the case under test
        _, mask, _ = mod.LoadImageWithFilenameHEIC().load_image(name)
        # ComfyUI masks are 1 where the image is transparent.
        assert mask.shape == (1, 4, 4)
        assert mask[0, :, :2].min().item() == 1.0, f"{mode}: transparent pixels not masked"
        assert mask[0, :, 2:].max().item() == 0.0, f"{mode}: opaque pixels masked"


def _save_rgb(dirs, name, w, h, value):
    Image.fromarray(np.full((h, w, 3), value, np.uint8), "RGB").save(os.path.join(dirs["input"], name))


def test_batch_list_mode_returns_lists_with_own_sizes(dirs):
    mod = load("load_image_heic")
    _save_rgb(dirs, "a.png", 4, 6, 10)
    _save_rgb(dirs, "b.png", 8, 2, 200)
    node = mod.LoadImageBatchHEIC()
    # Blank lines are skipped; names are used exactly as given.
    images, masks, names = node.load_image("a.png", True, "a.png\r\nb.png\n  \n\n")
    assert len(images) == len(masks) == len(names) == 2
    assert tuple(images[0].shape) == (1, 6, 4, 3)
    assert tuple(images[1].shape) == (1, 2, 8, 3)
    assert tuple(masks[0].shape) == (1, 6, 4) and tuple(masks[1].shape) == (1, 2, 8)
    assert names == ["a", "b"]


def test_batch_single_mode_wraps_one_item_lists(dirs):
    mod = load("load_image_heic")
    _save_rgb(dirs, "a.png", 4, 6, 10)
    _save_rgb(dirs, "b.png", 8, 2, 200)
    plain = mod.LoadImageWithFilenameHEIC().load_image("a.png")
    # image_list is ignored when the toggle is off
    images, masks, names = mod.LoadImageBatchHEIC().load_image("a.png", False, "b.png")
    assert len(images) == len(masks) == len(names) == 1
    assert torch.equal(images[0], plain[0]) and torch.equal(masks[0], plain[1])
    assert names == [plain[2]]


def test_batch_list_mode_empty_list_falls_back_to_image(dirs):
    mod = load("load_image_heic")
    _save_rgb(dirs, "a.png", 4, 6, 10)
    images, _, names = mod.LoadImageBatchHEIC().load_image("a.png", True, "")
    assert len(images) == 1 and names == ["a"]


def test_batch_validate_inputs_names_missing_file(dirs):
    mod = load("load_image_heic")
    _save_rgb(dirs, "a.png", 4, 6, 10)
    cls = mod.LoadImageBatchHEIC
    assert cls.VALIDATE_INPUTS("a.png", True, "a.png") is True
    result = cls.VALIDATE_INPUTS("a.png", True, "a.png\nmissing.png")
    assert isinstance(result, str) and "missing.png" in result
    # In single mode the list is not checked.
    assert cls.VALIDATE_INPUTS("a.png", False, "missing.png") is True
    assert "gone.png" in cls.VALIDATE_INPUTS("gone.png")


def test_batch_is_changed_covers_every_file_in_list_mode(dirs):
    mod = load("load_image_heic")
    _save_rgb(dirs, "a.png", 4, 6, 10)
    _save_rgb(dirs, "b.png", 8, 2, 200)
    cls = mod.LoadImageBatchHEIC
    before = cls.IS_CHANGED("a.png", True, "a.png\nb.png")
    single = cls.IS_CHANGED("a.png", False, "a.png\nb.png")
    assert single == mod.LoadImageWithFilenameHEIC.IS_CHANGED("a.png")
    _save_rgb(dirs, "b.png", 8, 2, 100)
    assert cls.IS_CHANGED("a.png", True, "a.png\nb.png") != before
    assert cls.IS_CHANGED("a.png", False, "a.png\nb.png") == single


def test_batch_output_is_list_only_on_the_batch_node(dirs):
    mod = load("load_image_heic")
    assert mod.LoadImageBatchHEIC.OUTPUT_IS_LIST == (True, True, True)
    assert len(mod.LoadImageBatchHEIC.RETURN_TYPES) == 3
    assert not hasattr(mod.LoadImageWithFilenameHEIC, "OUTPUT_IS_LIST")
    optional = mod.LoadImageBatchHEIC.INPUT_TYPES()["optional"]
    assert optional["output_mode"][1]["default"] is False
    assert optional["image_list"][1]["default"] == ""
