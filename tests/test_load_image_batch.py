"""RulZ Simple Load Image Batch: progress file handling."""
import json
import os
import builtins

import numpy as np
import pytest
from PIL import Image

from conftest import load


def _folder_with_images(path, n):
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        Image.fromarray(np.full((4, 4, 3), i * 20, np.uint8)).save(os.path.join(path, f"img{i}.png"))
    return path


def _positions(state_file):
    """The saved position of each folder, without the file names stored next to it."""
    with open(state_file, encoding="utf-8") as f:
        return {key: value for key, value in json.load(f).items() if not key.endswith("|names")}


def test_corrupt_progress_file_is_kept_not_overwritten(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state_file = os.path.join(dirs["user"], "rulznodes", "batch_state.json")
    monkeypatch.setattr(mod, "STATE_FILE", state_file)
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", os.path.join(str(tmp_path), "no-legacy.json"))
    for name in ("_unsaved", "_known", "_blind"):
        monkeypatch.setattr(mod, name, {})
    os.makedirs(os.path.dirname(state_file))
    broken = '{"C:/other/folder": 7, "D:/third": '  # cut off mid-write
    with open(state_file, "w", encoding="utf-8") as f:
        f.write(broken)

    folder = _folder_with_images(str(tmp_path / "pics"), 3)
    mod.LoadImageBatchSimple().load(folder, reset=False, loop=True)

    # The damaged file's contents must survive somewhere next to it, so the bookmarks
    # of the other folders can be recovered instead of silently reset.
    kept = [name for name in os.listdir(os.path.dirname(state_file)) if name.startswith("batch_state.json.corrupt")]
    assert kept, "the unreadable progress file was overwritten without a copy"
    with open(os.path.join(os.path.dirname(state_file), kept[0]), encoding="utf-8") as f:
        assert f.read() == broken
    # And the run still worked and saved fresh progress.
    assert _positions(state_file) == {os.path.abspath(folder): 1}


def test_missing_progress_does_not_create_corrupt_file(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state = tmp_path / "batch_state.json"
    monkeypatch.setattr(mod, "STATE_FILE", str(state))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "missing.json"))
    folder = _folder_with_images(str(tmp_path / "pics"), 2)
    mod.LoadImageBatchSimple().load(folder, False, True)
    assert state.exists()
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_unreadable_progress_is_not_overwritten(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state = tmp_path / "batch_state.json"
    state.write_text('{"other": 7}', encoding="utf-8")
    monkeypatch.setattr(mod, "STATE_FILE", str(state))
    original_open = builtins.open
    def locked(path, *args, **kwargs):
        if str(path) == str(state):
            raise PermissionError("locked")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(mod, "open", locked, raising=False)
    folder = _folder_with_images(str(tmp_path / "pics"), 2)
    mod.LoadImageBatchSimple().load(folder, False, True)
    assert state.read_text(encoding="utf-8") == '{"other": 7}'
    assert not list(tmp_path.glob("*.corrupt-*"))


def test_save_uses_unique_temporary_files_and_cleans_up(tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state = tmp_path / "batch_state.json"
    monkeypatch.setattr(mod, "STATE_FILE", str(state))
    paths = []
    replace = mod.os.replace
    def record(src, dst):
        paths.append(src)
        replace(src, dst)
    monkeypatch.setattr(mod.os, "replace", record)
    mod._save_state({"a": 1})
    mod._save_state({"b": 2})
    assert len(set(paths)) == 2
    assert all(os.path.basename(p).startswith("batch_state.") and p.endswith(".tmp") for p in paths)
    assert not list(tmp_path.glob("*.tmp"))


def test_damaged_folder_entry_starts_from_the_first_image(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state = tmp_path / "batch_state.json"
    monkeypatch.setattr(mod, "STATE_FILE", str(state))
    folder = os.path.abspath(_folder_with_images(str(tmp_path / "pics"), 3))
    for bad in ("not a number", None, -99):
        state.write_text(json.dumps({folder: bad}), encoding="utf-8")
        out = mod.LoadImageBatchSimple().load(folder, False, True)
        assert out["result"][3] == 0, f"entry {bad!r} did not restart at the first image"


# ---------------------------------------------------------------- 1.21.0: HEIC decoder, mask, name, subfolders
def _node(mod, tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "STATE_FILE", str(tmp_path / "batch_state.json"))
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", str(tmp_path / "no-legacy.json"))
    for name in ("_unsaved", "_known", "_blind"):
        monkeypatch.setattr(mod, name, {})
    return mod.LoadImageBatchSimple()


def test_outputs_keep_their_order_with_mask_and_name_last(dirs):
    mod = load("load_image_batch")
    cls = mod.LoadImageBatchSimple
    assert cls.RETURN_NAMES[:4] == ("image", "filename", "total_images", "current_index")
    assert cls.RETURN_NAMES[4:] == ("mask", "name")
    assert cls.RETURN_TYPES == ("IMAGE", "STRING", "INT", "INT", "MASK", "STRING")
    assert list(cls.INPUT_TYPES()["required"]) == ["directory", "reset", "loop"]
    assert list(cls.INPUT_TYPES()["optional"]) == ["recursive"]


def test_mask_from_alpha_and_name_without_extension(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    folder = tmp_path / "pics"
    folder.mkdir()
    rgba = np.zeros((4, 6, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[0, 0, 3] = 0  # one transparent pixel
    Image.fromarray(rgba, "RGBA").save(folder / "shot.one.png")
    node = _node(mod, tmp_path, monkeypatch)
    image, filename, total, index, mask, name = node.load(str(folder), False, True)["result"]
    assert filename == "shot.one.png" and name == "shot.one"
    assert image.shape == (1, 4, 6, 3) and mask.shape == (1, 4, 6)
    assert mask[0, 0, 0] == 1.0 and mask.sum() == 1.0


def test_exif_rotation_is_applied(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    folder = tmp_path / "pics"
    folder.mkdir()
    img = Image.fromarray(np.zeros((4, 8, 3), np.uint8))  # 8 wide, 4 high
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    img.save(folder / "phone.jpg", exif=exif)
    image = _node(mod, tmp_path, monkeypatch).load(str(folder), False, True)["result"][0]
    assert image.shape == (1, 8, 4, 3)


def test_jfif_and_heic_are_listed(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    iu = load("image_utils")
    folder = tmp_path / "pics"
    folder.mkdir()
    for name in ("a.jfif", "b.heic", "c.txt"):
        (folder / name).write_bytes(b"x")
    monkeypatch.setattr(iu, "HEIF_AVAILABLE", True)
    assert mod._list_images(str(folder)) == ["a.jfif", "b.heic"]
    monkeypatch.setattr(iu, "HEIF_AVAILABLE", False)
    assert mod._list_images(str(folder)) == ["a.jfif"]


def test_heic_file_loads_when_pillow_heif_is_installed(dirs, tmp_path, monkeypatch):
    pillow_heif = pytest.importorskip("pillow_heif")
    mod = load("load_image_batch")
    folder = tmp_path / "pics"
    folder.mkdir()
    pillow_heif.from_pillow(Image.fromarray(np.full((8, 8, 3), 128, np.uint8))).save(str(folder / "IMG_1.heic"))
    image, filename, _, _, mask, name = _node(mod, tmp_path, monkeypatch).load(str(folder), False, True)["result"]
    assert filename == "IMG_1.heic" and name == "IMG_1" and image.shape == (1, 8, 8, 3)


def _tree(root):
    for rel in ("img10.png", "img2.png", "b/x.png", "a/img10.png", "a/img2.png", ".hidden/no.png",
                "$RECYCLE.BIN/no.png", "a/notes.txt"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".png"):
            Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(path)
        else:
            path.write_text("x")


def test_recursive_lists_subfolders_in_natural_path_order(dirs, tmp_path):
    mod = load("load_image_batch")
    _tree(tmp_path / "pics")
    assert mod._list_images(str(tmp_path / "pics")) == ["img2.png", "img10.png"]
    assert mod._list_images(str(tmp_path / "pics"), recursive=True) == [
        "a/img2.png", "a/img10.png", "b/x.png", "img2.png", "img10.png",
    ]


def test_recursive_run_outputs_path_and_name(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    _tree(tmp_path / "pics")
    node = _node(mod, tmp_path, monkeypatch)
    out = node.load(str(tmp_path / "pics"), False, True, True)
    _, filename, total, index, _, name = out["result"]
    assert (filename, total, index, name) == ("a/img2.png", 5, 0, "img2")
    assert out["ui"]["text"] == ["1 / 5  —  a/img2.png"]
    assert node.VALIDATE_INPUTS(str(tmp_path / "pics"), False, True, True) is True


def test_recursive_keeps_its_own_progress_and_old_progress_carries_over(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    _tree(tmp_path / "pics")
    folder = os.path.abspath(str(tmp_path / "pics"))
    state = tmp_path / "batch_state.json"
    # progress saved by 1.20.x: the plain folder, 1 image done
    state.write_text(json.dumps({folder: 1}), encoding="utf-8")
    node = _node(mod, tmp_path, monkeypatch)
    assert node.load(folder, False, True)["result"][1] == "img10.png"
    assert node.load(folder, False, True, True)["result"][1] == "a/img2.png"
    assert node.load(folder, False, True, True)["result"][1] == "a/img10.png"
    assert _positions(state) == {folder: 0, folder + "|recursive": 2}


def test_empty_subfolder_tree_fails_validation(dirs, tmp_path):
    mod = load("load_image_batch")
    (tmp_path / "empty" / "sub").mkdir(parents=True)
    msg = mod.LoadImageBatchSimple.VALIDATE_INPUTS(str(tmp_path / "empty"), False, True, True)
    assert msg.startswith("No images found")
