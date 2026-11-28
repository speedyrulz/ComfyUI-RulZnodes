"""RulZ Simple Load Image Batch: progress file handling."""
import json
import os
import builtins

import numpy as np
from PIL import Image

from conftest import load


def _folder_with_images(path, n):
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        Image.fromarray(np.full((4, 4, 3), i * 20, np.uint8)).save(os.path.join(path, f"img{i}.png"))
    return path


def test_corrupt_progress_file_is_kept_not_overwritten(dirs, tmp_path, monkeypatch):
    mod = load("load_image_batch")
    state_file = os.path.join(dirs["user"], "rulznodes", "batch_state.json")
    monkeypatch.setattr(mod, "STATE_FILE", state_file)
    monkeypatch.setattr(mod, "_LEGACY_STATE_FILE", os.path.join(str(tmp_path), "no-legacy.json"))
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
    with open(state_file, encoding="utf-8") as f:
        assert json.load(f) == {os.path.abspath(folder): 1}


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
