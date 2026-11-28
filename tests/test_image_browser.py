"""RulZ Image Browser backend: importing files into ComfyUI's input folder."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import load


def _photo(path, value=50):
    Image.fromarray(np.full((8, 8, 3), value, np.uint8)).save(path)
    return path


def test_failed_copy_leaves_no_partial_file_in_input(dirs, tmp_path, monkeypatch):
    mod = load("image_browser")
    src = _photo(str(tmp_path / "holiday.png"))

    def broken_copy(src_path, dst_path, *args, **kwargs):
        with open(dst_path, "wb") as f:  # part of the file, then the disk "fills up"
            f.write(b"\x89PNG partial")
        raise OSError(28, "No space left on device")

    # Whatever copy call the module uses (copy2 or copyfile), it fails halfway.
    monkeypatch.setattr(shutil, "copy2", broken_copy)
    monkeypatch.setattr(shutil, "copyfile", broken_copy)
    result = mod._import_all([src])
    assert result["files"] == [] and len(result["errors"]) == 1
    assert os.listdir(dirs["input"]) == [], "a truncated copy was left in the input folder"


def test_reimport_of_same_file_reuses_it(dirs, tmp_path):
    mod = load("image_browser")
    src = _photo(str(tmp_path / "cat.png"))
    first = mod._import_all([src])["files"]
    _photo(os.path.join(dirs["input"], "cat (1).png"), value=99)  # a different file with the next name
    second = mod._import_all([src])["files"]
    assert first == second == ["cat.png"]
    assert sorted(os.listdir(dirs["input"])) == ["cat (1).png", "cat.png"]


def test_source_is_hashed_only_once(dirs, tmp_path, monkeypatch):
    mod = load("image_browser")
    src = _photo(str(tmp_path / "cat.png"))
    for name in ("cat.png", "cat (1).png"):
        _photo(os.path.join(dirs["input"], name), value=99)
        assert os.path.getsize(src) == os.path.getsize(os.path.join(dirs["input"], name))
    original = mod._sha256
    calls = []
    def record(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(mod, "_sha256", record)
    mod._import_one(src, dirs["input"])
    assert calls.count(src) == 1


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the frontend helper")
def test_browser_non_json_error_shows_http_status():
    source = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
    helper = source[source.index("async function responseData(resp) {"):source.index("\nasync function open(path) {")]
    script = helper + "\nresponseData({ok:false,status:500,statusText:'Server Error',json:async()=>{throw Error('bad JSON')}}).catch(e=>console.log(e.message));"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "500 Server Error"
