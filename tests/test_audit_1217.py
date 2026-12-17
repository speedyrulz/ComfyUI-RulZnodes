"""Regression tests for the 2026-12-17 audit: Mask Stitch, Resize Image Advanced, Save Image,
the Image Browser thumbnails and the OpenRouter / Claude vision nodes."""
import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import DIRS, load


# ---------------------------------------------------------------- Mask Stitch
def test_stitch_takes_a_mask_batch_for_a_single_frame_original():
    stitch = load("mask_stitch")
    crop = load("mask_intelligent_crop")
    image = torch.rand(1, 64, 64, 3)
    mask = torch.zeros(3, 64, 64)
    mask[:, 20:40, 20:40] = 1.0
    c_image, c_mask, box = crop.MaskIntelligentCrop().crop(10.0, "crop", "off", 1, 0.0, image=image, mask=mask)
    edited = torch.ones_like(c_image)
    out, blend = stitch.RulZMaskStitch().stitch(
        [image], [edited], [box], ["mask"], [0], [0], ["bilinear"], mask=[c_mask])
    assert out[0].shape == (3, 64, 64, 3)
    assert blend[0].shape == (3, 64, 64)
    # Inside the mask every frame took the edit; outside the box the original is untouched.
    assert torch.allclose(out[0][:, 30, 30], torch.ones(3, 3))
    assert torch.equal(out[0][:, 0, 0], image[0, 0, 0].expand(3, 3))


# ---------------------------------------------------------------- Resize Image Advanced
@pytest.mark.parametrize("keep", ["pillarbox_blur", "pad", "crop", "stretch"])
def test_resize_cuts_a_longer_mask_batch_to_the_images(keep):
    node = load("resize_image_advanced").ResizeImageV2Advanced()
    image = torch.rand(2, 30, 50, 3)
    out = node.resize(image, "off", 64, 64, "disabled", 1.0, 1.0, keep, "bilinear", 8, "0, 0, 0", "center",
                      None, mask=torch.ones(3, 30, 50))["result"]
    assert out[0].shape[0] == 2
    assert out[3].shape[0] == 2


# ---------------------------------------------------------------- Save Image
@pytest.mark.parametrize("name", ["CON", "nul", "Com1", "LPT9", "aux.backup", "PRN"])
def test_windows_device_names_are_not_used_as_file_names(name):
    clean = load("save_image").clean_name(name)
    assert clean == "_" + name


@pytest.mark.parametrize("name", ["CONTRACT", "console", "COM10", "nullable", "my CON"])
def test_names_that_only_start_like_a_device_name_are_kept(name):
    assert load("save_image").clean_name(name) == name


def test_reserved_subfolder_is_renamed(dirs):
    folder, rel = load("save_image").output_folder("dataset/nul")
    assert rel == "dataset/_nul"


@pytest.mark.parametrize("fmt", ["png", "jpeg", "webp"])
def test_grey_plus_alpha_image_saves(dirs, fmt):
    node = load("save_image").RulZSaveImage()
    image = torch.zeros(1, 4, 4, 2)
    image[..., 0] = 0.5
    image[..., 1] = 1.0
    paths = node.save(image, "grey", format=fmt)["result"][0]
    with Image.open(os.path.join(DIRS["output"], paths)) as saved:
        rgb = np.asarray(saved.convert("RGB"))
    assert abs(int(rgb[0, 0, 0]) - 128) <= 3


# ---------------------------------------------------------------- Image Browser
def test_float_tiff_thumbnail_is_not_black(dirs):
    browser = load("image_browser")
    path = os.path.join(DIRS["input"], "float.tif")
    Image.fromarray(np.full((32, 32), 0.8, dtype=np.float32), "F").save(path)
    with Image.open(io.BytesIO(browser._make_thumb(path))) as thumb:
        mean = np.asarray(thumb.convert("L")).mean()
    assert 190 <= mean <= 220


# ---------------------------------------------------------------- vision nodes
def test_openrouter_cache_hit_needs_no_key(dirs, monkeypatch):
    vision = load("openrouter_vision")
    cache = load("llm_cache")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(vision, "KEY_FILE", os.path.join(DIRS["user"], "missing.txt"))

    def no_list(**kwargs):
        raise AssertionError("a cache hit must not wait for the model list")

    monkeypatch.setattr(vision, "get_models", no_list)
    fields = dict(model="a/b", thinking="off", system="", prompt="hi", max_tokens=10, temperature=-1.0, seed=0,
                  data_policy="any provider")
    cache.put(cache.make_key("openrouter", [], **fields), "stored", "", "ok")
    out = vision.RulZOpenRouterVision().ask(["a/b"], ["off"], [""], ["hi"], [10], [-1.0], [0],
                                            data_policy=["any provider"], cache=["read and write"])
    assert out["result"][0] == ["stored"]


def test_openrouter_without_key_still_says_so(dirs, monkeypatch):
    vision = load("openrouter_vision")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(vision, "KEY_FILE", os.path.join(DIRS["user"], "missing.txt"))
    with pytest.raises(RuntimeError, match="No OpenRouter API key"):
        vision.RulZOpenRouterVision().ask(["a/b"], ["off"], [""], ["hi"], [10], [-1.0], [0])


def test_claude_image_block_from_grey_plus_alpha():
    vision = load("claude_vision")
    frame = torch.zeros(4, 4, 2)
    frame[..., 0] = 1.0
    image = vision._to_pil(frame)
    assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)
