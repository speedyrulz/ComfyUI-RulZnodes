"""RulZ Save Image."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import load


@pytest.fixture
def mod(dirs):
    return load("save_image")


def _save(mod, images=None, **kw):
    if images is None:
        images = torch.rand(1, 8, 12, 3)
    return mod.RulZSaveImage().save(images, **kw)


PROMPT = {"3": {"class_type": "KSampler", "inputs": {"seed": 5}}}
EXTRA = {"workflow": {"nodes": [{"id": 3}], "links": []}}


def test_saves_png_under_the_given_name_with_metadata(mod, dirs):
    out = _save(mod, filename="IMG_0042", suffix="_edit", prompt=PROMPT, extra_pnginfo=EXTRA)
    path = os.path.join(dirs["output"], "IMG_0042_edit.png")
    assert out["result"] == ("IMG_0042_edit.png",)
    assert out["ui"]["images"] == [{"filename": "IMG_0042_edit.png", "subfolder": "", "type": "output"}]
    with Image.open(path) as img:
        assert json.loads(img.info["prompt"]) == PROMPT
        assert json.loads(img.info["workflow"]) == EXTRA["workflow"]
        assert img.size == (12, 8)


def test_pixels_round_trip_in_png(mod, dirs):
    images = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (1, 5, 7, 3)).astype(np.float32) / 255)
    _save(mod, images, filename="exact")
    with Image.open(os.path.join(dirs["output"], "exact.png")) as img:
        assert np.array_equal(np.asarray(img), np.round(images[0].numpy() * 255).astype(np.uint8))


def test_embed_off_writes_no_metadata(mod, dirs):
    _save(mod, filename="plain", embed_workflow=False, prompt=PROMPT, extra_pnginfo=EXTRA)
    with Image.open(os.path.join(dirs["output"], "plain.png")) as img:
        assert "prompt" not in img.info and "workflow" not in img.info


def test_disable_metadata_flag_is_respected(mod, dirs, monkeypatch):
    monkeypatch.setattr(mod, "_comfy_args", type("A", (), {"disable_metadata": True})())
    _save(mod, filename="flag", prompt=PROMPT, extra_pnginfo=EXTRA)
    with Image.open(os.path.join(dirs["output"], "flag.png")) as img:
        assert "prompt" not in img.info


@pytest.mark.parametrize("fmt,ext,pil", [("jpeg", ".jpg", "JPEG"), ("webp", ".webp", "WEBP")])
def test_jpeg_and_webp_with_workflow_in_exif(mod, dirs, fmt, ext, pil):
    _save(mod, filename="pic", format=fmt, quality=80, prompt=PROMPT, extra_pnginfo=EXTRA)
    with Image.open(os.path.join(dirs["output"], "pic" + ext)) as img:
        assert img.format == pil
        exif = img.getexif()
        assert exif[0x0110] == "prompt:" + json.dumps(PROMPT)
        assert exif[0x010F] == "workflow:" + json.dumps(EXTRA["workflow"])


def test_jpeg_quality_changes_the_file(mod, dirs):
    images = torch.rand(1, 64, 64, 3)
    _save(mod, images, filename="low", format="jpeg", quality=10, embed_workflow=False)
    _save(mod, images, filename="high", format="jpeg", quality=95, embed_workflow=False)
    size = lambda n: os.path.getsize(os.path.join(dirs["output"], n))
    assert size("low.jpg") < size("high.jpg")


def test_webp_at_100_is_lossless(mod, dirs):
    images = torch.from_numpy(np.random.default_rng(1).integers(0, 256, (1, 9, 9, 3)).astype(np.float32) / 255)
    _save(mod, images, filename="ll", format="webp", quality=100, embed_workflow=False)
    with Image.open(os.path.join(dirs["output"], "ll.webp")) as img:
        assert np.array_equal(np.asarray(img.convert("RGB")), np.round(images[0].numpy() * 255).astype(np.uint8))


def test_workflow_too_big_for_jpeg_still_saves(mod, dirs):
    huge = {"workflow": {"blob": "x" * 70000}}
    _save(mod, filename="big", format="jpeg", extra_pnginfo=huge)
    with Image.open(os.path.join(dirs["output"], "big.jpg")) as img:
        assert img.format == "JPEG"
        assert 0x010F not in img.getexif()  # skipped: a JPEG's EXIF block holds at most 64 KB


def test_rgba_png_keeps_alpha_and_jpeg_drops_it(mod, dirs):
    images = torch.rand(1, 4, 4, 4)
    _save(mod, images, filename="a", format="png")
    _save(mod, images, filename="a", format="jpeg")
    with Image.open(os.path.join(dirs["output"], "a.png")) as img:
        assert img.mode == "RGBA"
    with Image.open(os.path.join(dirs["output"], "a.jpg")) as img:
        assert img.mode == "RGB"


def test_batch_numbers_and_existing_files_get_a_number(mod, dirs):
    out = _save(mod, torch.rand(3, 4, 4, 3), filename="b")
    assert out["result"][0].split("\n") == ["b_01.png", "b_02.png", "b_03.png"]
    again = _save(mod, filename="b_01")
    assert again["result"] == ("b_01 (1).png",)
    assert _save(mod, filename="b_01")["result"] == ("b_01 (2).png",)


def test_overwrite_replaces(mod, dirs):
    _save(mod, torch.zeros(1, 4, 4, 3), filename="o")
    out = _save(mod, torch.ones(1, 4, 4, 3), filename="o", on_exists="overwrite")
    assert out["result"] == ("o.png",)
    with Image.open(os.path.join(dirs["output"], "o.png")) as img:
        assert np.asarray(img).min() == 255


def test_subfolder_is_created_and_reported(mod, dirs):
    out = _save(mod, filename="s", subfolder="dataset\\v1/")
    assert out["result"] == ("dataset/v1/s.png",)
    assert out["ui"]["images"][0]["subfolder"] == "dataset/v1"
    assert os.path.isfile(os.path.join(dirs["output"], "dataset", "v1", "s.png"))


@pytest.mark.parametrize("bad", ["..", "a/../..", "/etc", "C:\\Windows", "../outside"])
def test_subfolder_cannot_leave_the_output_folder(mod, dirs, bad):
    with pytest.raises(ValueError, match="subfolder"):
        _save(mod, filename="x", subfolder=bad)


def test_file_name_is_cleaned(mod, dirs):
    out = _save(mod, filename='a/b:c*?"<>|.', suffix=" ")
    assert out["result"] == ("a_b_c______.png",)
    assert _save(mod, filename="   ")["result"] == ("ComfyUI.png",)


def test_caption_with_prefix_is_written_next_to_each_image(mod, dirs):
    _save(mod, torch.rand(2, 4, 4, 3), filename="c", caption="a red fox in snow", caption_prefix="ohwx")
    for n in ("c_01", "c_02"):
        with open(os.path.join(dirs["output"], n + ".txt"), encoding="utf-8") as f:
            assert f.read() == "ohwx, a red fox in snow\n"


@pytest.mark.parametrize("prefix,caption,want", [
    ("", "  fox  ", "fox"),
    ("ohwx", "", "ohwx"),
    ("ohwx,", "fox", "ohwx, fox"),
    ("ohwx, ", "fox", "ohwx, fox"),
    ("ohwx ", "fox", "ohwx fox"),
    ("", None, ""),
])
def test_join_caption(mod, prefix, caption, want):
    assert mod.join_caption(prefix, caption) == want


def test_no_caption_file_without_text_and_caption_extension(mod, dirs):
    _save(mod, filename="n")
    assert not os.path.exists(os.path.join(dirs["output"], "n.txt"))
    _save(mod, filename="k", caption="hello", caption_extension=".caption")
    assert open(os.path.join(dirs["output"], "k.caption"), encoding="utf-8").read() == "hello\n"


def test_existing_caption_also_triggers_a_new_number(mod, dirs):
    open(os.path.join(dirs["output"], "t.txt"), "w").close()
    assert _save(mod, filename="t", caption="x")["result"] == ("t (1).png",)
    assert _save(mod, filename="u")["result"] == ("u.png",)  # no caption: only the image name counts


@pytest.mark.parametrize("extension", ["/../../custom_nodes/evil.py", ".py", "", None])
def test_a_connected_caption_extension_cannot_choose_another_file(mod, dirs, extension):
    os.mkdir(os.path.join(dirs["output"], "ok"))
    with pytest.raises(ValueError, match="caption_extension"):
        _save(mod, filename="ok", caption="print(1)", caption_extension=extension)
    assert os.listdir(dirs["output"]) == ["ok"]


@pytest.mark.parametrize("lists", [False, True])
def test_a_connected_number_is_ignored(mod, dirs, lists):
    wrap = (lambda v: [v]) if lists else (lambda v: v)
    node = mod.RulZSaveImage()
    node.save_items(wrap(torch.zeros(1, 8, 8, 3)), filename=wrap("ok"), caption=wrap("text"),
                    number=wrap("/../../escape"))
    assert sorted(os.listdir(dirs["output"])) == ["ok.png", "ok.txt"]
