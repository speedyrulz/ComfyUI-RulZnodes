"""RulZ Load Image (HEIC): masks from PNG transparency."""
import os

import numpy as np
from PIL import Image

from conftest import load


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
