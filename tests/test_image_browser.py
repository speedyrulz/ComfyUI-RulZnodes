"""RulZ Image Browser backend: importing files into ComfyUI's input folder."""
import asyncio
import json
import os
import shutil
import subprocess
import types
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


def _frontend_function(name, end_marker):
    source = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
    start = source.index(f"function {name}(")
    return source[start:source.index(end_marker, start)]


def _run_node(script):
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


_FAKE_APP = "const app = {graph: {setDirtyCanvas(){}}};\n"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the frontend helper")
def test_directory_widget_gets_the_folder_and_refuses_linked_inputs():
    helper = _frontend_function("setDirectoryWidget", "\n// Where \"Send\"")
    folder = json.dumps("D:\\Photos\\set 1")
    script = _FAKE_APP + helper + f"""
const w = {{name: "directory", value: "old", callback(v) {{ this.got = v; }}}};
setDirectoryWidget({{inputs: [], widgets: [w]}}, {folder});
const ok = {{value: w.value, got: w.got}};
function tryIt(node) {{
  try {{ setDirectoryWidget(node, "x"); return "no error"; }} catch (e) {{ return e.message; }}
}}
const w2 = {{name: "directory", value: "old"}};
const linked = {{inputs: [{{name: "directory", link: 5}}], widgets: [w2]}};
console.log(JSON.stringify({{
  ok,
  noWidget: tryIt({{inputs: [], widgets: []}}),
  linked: tryIt(linked),
  linkedValue: w2.value,
  nullLink: tryIt({{inputs: [{{name: "directory", link: null}}], widgets: [w2]}}),
  nullLinkValue: w2.value,
}}));
"""
    out = _run_node(script)
    assert out["ok"] == {"value": "D:\\Photos\\set 1", "got": "D:\\Photos\\set 1"}
    assert "no directory input" in out["noWidget"]
    assert "connected node" in out["linked"]
    assert out["linkedValue"] == "old"
    assert out["nullLink"] == "no error"
    assert out["nullLinkValue"] == "x"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the frontend helper")
@pytest.mark.parametrize("setup, expect_sent, expect_toasts", [
    ("", True, ["success"]),
    ("dir = pathInput.value = \"\";", False, []),
    ("busy = true;", False, []),
    ("opening = true;", False, []),
    # typed but not opened yet: opened first, and nothing is sent when that fails
    ("dir = \"D:/Old\";", True, ["success"]),
    ("dir = \"D:/Old\"; open = async () => false;", False, []),
    ("listing = [];", True, ["success", "warn"]),
    ("target.send = () => { throw new Error(\"boom\"); };", False, ["error"]),
])
def test_use_folder_sends_the_folder_and_reports(setup, expect_sent, expect_toasts):
    helper = "async " + _frontend_function("useFolder", "\n// ---- events")
    folder = json.dumps("D:\\Photos\\set 1")
    script = f"""
const out = [];
const sent = [];
const toast = (severity, detail) => out.push([severity, detail]);
let dir = {folder};
let busy = false;
let opening = false;
const pathInput = {{value: {folder}}};
let open = async (path) => {{ dir = path; return true; }};
let listing = [{{name: "a.png"}}];
let target = {{title: "RulZ Simple Load Image Batch", send(node, f) {{ sent.push([node, f]); }}}};
function targetNode(t) {{ return {{node: "N", note: ""}}; }}
{helper}
{setup}
useFolder().then(() => console.log(JSON.stringify({{sent, out}})));
"""
    result = _run_node(script)
    if expect_sent:
        assert result["sent"] == [["N", "D:\\Photos\\set 1"]]
    else:
        assert result["sent"] == []
    assert [severity for severity, _ in result["out"]] == expect_toasts
    if "error" in expect_toasts:
        assert result["out"][0][1] == "Could not set the folder: boom"
    if "success" in expect_toasts:
        assert result["out"][0][1].startswith("RulZ Simple Load Image Batch now reads D:\\Photos\\set 1")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the frontend helper")
def test_folder_button_is_off_while_a_folder_loads():
    """Until the new folder has loaded, `dir` is the old one, so the button must not send it."""
    count = _frontend_function("updateCount", "\n}\n") + "}"
    opener = "async " + _frontend_function("open", "\n}\n") + "}"
    script = f"""
const el = () => ({{dataset: {{}}, replaceChildren() {{}}, contains: () => false}});
const dirList = el(), list = el(), document = {{activeElement: null}}, focusLost = () => false;
const ask = (url) => api.fetchApi(url);
const h = el, count = el(), loadButton = el(), noneButton = el(), allButton = el(), upButton = el();
const reason = el(), showPathEnd = () => {{}};
const pathInput = {{value: ""}};
const selected = new Map(), shown = [], shownPaths = new Set(), ROUTE = "", STORE_DIR = "";
let unreadable = 0;
const placeFocus = () => {{}};
let dir = "D:/A", parent = null, images = [], listing = [], busy = false, opening = false, requestId = 0;
let subfolders = false, searching = false, searchId = 0;
const searchSubfolders = () => {{}};
let target = {{title: "T", verb: "Use this folder", folder: true}};
const setInfo = () => {{}}, store = () => {{}}, sortImages = () => {{}}, renderDirs = () => {{}}, showCount = () => {{}};
const renderImages = () => updateCount();
const responseData = async (r) => {{ if (r.error) throw new Error(r.error); return r; }};
const waiting = [];
const api = {{fetchApi: () => new Promise((done) => waiting.push(done))}};
{count}
{opener}
(async () => {{
  const seen = [];
  const note = () => seen.push([loadButton.disabled, dir]);
  updateCount(); note();
  const first = open("D:/B"); note();
  const second = open("D:/C");
  waiting[0]({{path: "D:/B", parent: null, images: [], dirs: []}}); await first; note();
  waiting[1]({{path: "D:/C", parent: null, images: [], dirs: []}}); await second; note();
  const bad = open("D:/missing"); note();
  waiting[2]({{error: "Folder not found"}}); await bad; note();
  console.log(JSON.stringify(seen));
}})();
"""
    assert _run_node(script) == [
        [False, "D:/A"], [True, "D:/A"], [True, "D:/A"], [False, "D:/C"], [True, "D:/C"], [False, "D:/C"]]


def test_simple_batch_target_matches_the_backend():
    source = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
    entry = source[source.index('type: "LoadImageBatchSimple"'):]
    entry = entry[:entry.index("},")]
    assert "send: setDirectoryWidget" in entry and "folder: true" in entry
    mod = load("load_image_batch")
    assert "LoadImageBatchSimple" in mod.NODE_CLASS_MAPPINGS
    assert "directory" in mod.LoadImageBatchSimple.INPUT_TYPES()["required"]


def test_thumbnail_rows_fit_their_tiles():
    """When the list itself scrolls (a fixed height), `auto` grid rows share out only that
    height, and tall thumbnails then overlap the tiles below them."""
    source = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
    rule = source[source.index(".rulz-ib-list {"):]
    rule = rule[:rule.index("}")]
    assert "grid-auto-rows: max-content" in rule


# ---- who may open what ----

class _Request:
    def __init__(self, peer="127.0.0.1", own="127.0.0.1", host="127.0.0.1:8188", query=None, body=None, **headers):
        self.headers = {"Host": host, **{k.replace("_", "-"): v for k, v in headers.items()}}
        ends = {"peername": (peer, 5000), "sockname": (own, 8188)}
        self.transport = types.SimpleNamespace(get_extra_info=ends.get)
        self.rel_url = types.SimpleNamespace(query=query or {})
        self.body = body

    async def json(self):
        return self.body


@pytest.mark.parametrize("request_, here", [
    (_Request(), True),
    (_Request(peer="::1", host="[::1]:8188"), True),
    (_Request(peer="::ffff:127.0.0.1", host="localhost:8188", Origin="http://localhost:8188"), True),
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188", Referer="http://192.168.1.5:8188/"), True),
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188", Origin="http://192.168.1.5:8188"), True),
    (_Request(host="0.0.0.0:8188", Referer="http://0.0.0.0:8188/"), True),  # the link ComfyUI prints with --listen
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188"), False),  # a browser does not say that another website asks
    (_Request(host="0.0.0.0:8188"), False),
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188", Origin="http://203.0.113.9"), False),  # a website without a name
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188", Referer="http://203.0.113.9/x"), False),
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.5:8188", Referer="http://[bad"), False),
    (_Request(peer="192.168.1.5", own="192.168.1.5", host="192.168.1.6:8188", Referer="http://192.168.1.6:8188/"), False),
    (_Request(host="203.0.113.50:8188", Referer="http://203.0.113.50:8188/"), False),  # a tunnel to this PC
    (_Request(Origin="http://127.0.0.1:9999"), False),  # another program on this PC
    (_Request(Sec_Fetch_Site="same-site"), False),
    (_Request(Sec_Fetch_Site="same-origin", Referer="http://127.0.0.1:8188/"), True),
    (_Request(Sec_Fetch_Site="none"), True),
    (_Request(peer="192.168.1.9", own="192.168.1.5", host="192.168.1.5:8188"), False),
    (_Request(peer="192.168.1.9", own="192.168.1.5"), False),  # a made-up Host
    (_Request(host="evil.example:8188"), False),  # a website whose DNS points to this PC
    (_Request(host="127.0.0.1.evil.example"), False),
    (_Request(host=""), False),
    (_Request(host="[bad"), False),
    (_Request(Origin="https://evil.example"), False),  # ComfyUI started with --enable-cors-header
    (_Request(Origin="null"), False),
    (_Request(Sec_Fetch_Site="cross-site"), False),
    (_Request(X_Forwarded_For="8.8.8.8"), False),  # a tunnel or proxy on this PC
    (_Request(CF_Connecting_IP="8.8.8.8"), False),
])
def test_only_a_page_opened_on_this_pc_counts_as_this_pc(request_, here):
    assert load("image_browser")._from_this_pc(request_) is here


def test_a_request_without_a_connection_is_not_from_this_pc():
    request = _Request()
    request.transport = None
    assert load("image_browser")._from_this_pc(request) is False


@pytest.fixture
def places(dirs, tmp_path, monkeypatch):
    """A private folder, one whose name starts like the input folder's, and an image in each."""
    monkeypatch.delenv("RULZ_IMAGE_BROWSER_FOLDERS", raising=False)
    found = {"private": tmp_path / "private", "like": Path(dirs["input"] + "-private"), "input": Path(dirs["input"])}
    for folder in found.values():
        folder.mkdir(exist_ok=True)
        _photo(str(folder / f"{folder.name}.png"))
    return {name: str(folder) for name, folder in found.items()}


def _elsewhere(**kwargs):
    return _Request(peer="192.168.1.9", own="192.168.1.5", host="192.168.1.5:8188", **kwargs)


def _status(monkeypatch, mod, handler, request):
    """(status, JSON body) of a route."""
    monkeypatch.setattr(mod, "web", types.SimpleNamespace(
        json_response=lambda data, status=200: (status, data),
        Response=lambda status=200, **_: (status, None)))
    return asyncio.run(handler(request))


def test_another_device_gets_only_comfyuis_folders(places, dirs, monkeypatch):
    mod = load("image_browser")
    outside = [places["private"], places["like"], os.path.join(places["input"], "..", "private"), "~", "/",
               f'"{places["private"]}"', os.path.dirname(places["input"])]
    for path in outside:
        status, body = _status(monkeypatch, mod, mod.list_directory, _elsewhere(query={"path": path}))
        assert status == 403 and "RULZ_IMAGE_BROWSER_FOLDERS" in body["error"], path
    for name in ("private", "like"):
        image = os.path.join(places[name], os.path.basename(places[name]) + ".png")
        assert _status(monkeypatch, mod, mod.thumbnail, _elsewhere(query={"path": image}))[0] == 403
        _, body = _status(monkeypatch, mod, mod.import_images, _elsewhere(body={"paths": [image]}))
        assert body["files"] == [] and body["failed"] == [image]
    assert os.listdir(places["input"]) == ["input.png"]

    status, start = _status(monkeypatch, mod, mod.list_directory, _elsewhere(query={"path": ""}))
    assert status == 200 and start["limited"] and start["images"] == []
    assert places["input"] in [d["path"] for d in start["dirs"]] and places["private"] not in str(start)
    status, body = _status(monkeypatch, mod, mod.list_directory, _elsewhere(query={"path": places["input"]}))
    assert status == 200 and [i["name"] for i in body["images"]] == ["input.png"]
    assert body["parent"] == "", "Up leads to the start, not to a folder that is refused"
    image = os.path.join(places["input"], "input.png")
    assert _status(monkeypatch, mod, mod.thumbnail, _elsewhere(query={"path": image}))[0] == 200


def test_a_refused_path_is_never_looked_at(places, monkeypatch):
    """A network path would otherwise make Windows log in to the server it names."""
    mod = load("image_browser")
    folders = mod._allowed_folders(_elsewhere())

    def touched(path, *args):
        raise AssertionError(f"looked at {path}")

    for name in ("isdir", "isfile", "exists"):
        monkeypatch.setattr(os.path, name, touched)
    with pytest.raises(PermissionError):
        mod._list(places["private"], places["private"], folders)
    with pytest.raises(PermissionError):
        mod._import_one(os.path.join(places["private"], "private.png"), places["input"], folders)


@pytest.mark.parametrize("setting", ["{private}", " {private} " + os.pathsep, "/nowhere" + os.pathsep + "{private}", "*"])
def test_the_setting_opens_more_folders_to_other_devices(places, monkeypatch, setting):
    mod = load("image_browser")
    monkeypatch.setenv("RULZ_IMAGE_BROWSER_FOLDERS", setting.format(**places))
    image = os.path.join(places["private"], "private.png")
    assert _status(monkeypatch, mod, mod.list_directory, _elsewhere(query={"path": places["private"]}))[0] == 200
    assert _status(monkeypatch, mod, mod.thumbnail, _elsewhere(query={"path": image}))[0] == 200
    assert _status(monkeypatch, mod, mod.import_images, _elsewhere(body={"paths": [image]}))[1]["files"] == ["private.png"]
    expected = 200 if setting == "*" else 403
    assert _status(monkeypatch, mod, mod.list_directory, _elsewhere(query={"path": places["like"]}))[0] == expected


def test_this_pc_still_opens_every_folder(places, monkeypatch):
    mod = load("image_browser")
    image = os.path.join(places["private"], "private.png")
    status, body = _status(monkeypatch, mod, mod.list_directory, _Request(query={"path": places["private"]}))
    assert status == 200 and body["parent"] == os.path.dirname(places["private"])
    assert _status(monkeypatch, mod, mod.thumbnail, _Request(query={"path": image}))[0] == 200
    assert _status(monkeypatch, mod, mod.import_images, _Request(body={"paths": [image]}))[1]["files"] == ["private.png"]
