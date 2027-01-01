"""Interface audit of 2026-12-30: the Image Browser pane.

The pane's script is run whole in Node, on a small stand-in for the page, and driven the way a person would."""
import asyncio
import json
import re
import shutil
import subprocess
import types
from pathlib import Path

import pytest

from conftest import load

SOURCE = (Path(__file__).resolve().parents[1] / "web" / "image_browser.js").read_text(encoding="utf-8")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the pane's script")

PAGE = r"""
class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.nodes = []; this.attrs = {}; this.dataset = {}; this.listeners = {};
    this.className = ""; this.title = ""; this.value = ""; this.disabled = false; this.parentNode = null;
    this.scrollLeft = 0; this.scrollWidth = 900; this.scrollTop = 0; this.text = "";
    this.style = { setProperty() {} };
  }
  get children() { return this.nodes.filter((n) => n instanceof El); }
  get textContent() { return this.text + this.nodes.map((n) => (n instanceof El ? n.textContent : n)).join(""); }
  set textContent(v) { this.nodes = []; this.text = String(v); }
  get classList() {
    const all = () => this.className.split(" ").filter(Boolean);
    const toggle = (c, on = !all().includes(c)) => {
      this.className = [...all().filter((x) => x !== c), ...(on ? [c] : [])].join(" ");
    };
    return { toggle, add: (c) => toggle(c, true), remove: (c) => toggle(c, false), contains: (c) => all().includes(c) };
  }
  append(...nodes) { for (const n of nodes) { if (n instanceof El) n.parentNode = this; this.nodes.push(n); } }
  replaceChildren(...nodes) { this.nodes = []; this.text = ""; this.append(...nodes); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  fire(type, more = {}) {
    const e = { type, target: this, preventDefault() {}, stopPropagation() {}, ...more };
    for (let at = this; at; at = at.parentNode) for (const fn of at.listeners[type] ?? []) fn(e);
    this["on" + type]?.(e);
  }
  matches(s) {
    const tab = s.includes('[tabindex="0"]');
    return this.classList.contains(s.replace('[tabindex="0"]', "").split(".").pop()) && (!tab || this.tabIndex === 0);
  }
  closest(s) { for (let at = this; at; at = at.parentNode) if (at.matches(s)) return at; return null; }
  querySelectorAll(s) { return this.children.flatMap((c) => [...(c.matches(s) ? [c] : []), ...c.querySelectorAll(s)]); }
  querySelector(s) { return this.querySelectorAll(s)[0] ?? null; }
  contains(el) { return !!el && (el === this || this.children.some((c) => c.contains(el))); }
}
const document = { createElement: (tag) => new El(tag), head: new El("head"), body: new El("body"), activeElement: null };
const saved = {};
const localStorage = { getItem: (k) => saved[k] ?? null, setItem: (k, v) => { saved[k] = String(v); } };
const toasts = [];
const frames = [];
const requestAnimationFrame = (f) => frames.push(f);
const frame = () => frames.splice(0).forEach((f) => f());
let extension, tab;
const app = {
  graph: { nodes: [], add(n) { this.nodes.push(n); }, setDirtyCanvas() {} },
  canvas: {},
  extensionManager: { toast: { add: (t) => toasts.push([t.severity, t.detail]) }, registerSidebarTab: (t) => { tab = t; } },
  registerExtension: (e) => { extension = e; },
};
globalThis.LiteGraph = { createNode: (type) => ({ type, size: [1, 1], widgets: [{ name: "image" }, { name: "directory" }] }) };
// What the server answers: a listing for each folder path, an error text for any other.
const folders = {};
let imported = (paths) => ({ files: paths.map((p) => p.split("/").pop()), errors: [] });
const asked = [];
const api = {
  apiURL: (u) => u,
  fetchApi: async (url, options) => {
    let data;
    if (url.includes("/import")) data = imported(JSON.parse(options.body).paths);
    else {
      const path = decodeURIComponent(url.split("path=")[1]);
      asked.push(path);
      data = typeof folders[path] === "function" ? await folders[path]() : folders[path];
    }
    const error = data ? null : "Folder not found";
    return { ok: !error, status: error ? 404 : 200, json: async () => data ?? { error } };
  },
};
const addImages = () => {}, setReferenceImages = (node, paths) => paths.length;
const BATCH_NODE = "batch", REFERENCE_NODE = "reference";
const folderWith = (path, names = [], dirs = [], parent = "D:/", more = {}) => ({
  path, parent, dirs: dirs.map((d) => ({ name: d, path: d })),
  images: names.map((n) => ({ name: n, path: `${path}/${n}`, mtime: 1, size: 1 })), ...more,
});
const numbered = (n) => Array.from({ length: n }, (_, i) => `${i + 1}.png`);
const pick = (type) => { targetSelect.value = type; targetSelect.onchange(); };
const choose = (n) => { noneButton.onclick({}); for (let i = 0; i < n; i++) list.children[i].fire("click"); };
const wait = () => new Promise((done) => setTimeout(done, 20));
"""


def _run(tmp_path, body):
    """Run the pane's script, then `body` inside it; returns what `body` printed as JSON."""
    pane = re.sub(r"^import .*$", "", SOURCE, flags=re.MULTILINE)
    script = tmp_path / "pane.mjs"
    script.write_text(PAGE + pane + "\nawait extension.setup();\n" + body, encoding="utf-8")
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@needs_node
def test_the_grid_and_the_folder_list_are_one_tab_stop_each(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a", numbered(3), ["x", "y", "z"]);
const stops = () => [list, dirList].map((c) => c.children.map((el) => el.tabIndex));
await open("D:/a");
const first = stops();
list.children[2].fire("focusin");
dirList.children[1].fire("focusin");
const moved = stops();
sortSelect.value = "newest"; sortSelect.onchange();
await open("D:/a");
const hidden = list.children[0].children.find((c) => c.className === "rulz-ib-check").ariaHidden;
console.log(JSON.stringify({ first, moved, again: stops(), hidden }));
""")
    assert out["first"] == out["again"] == [[0, -1, -1], [0, -1, -1]]
    assert out["moved"] == [[-1, -1, 0], [-1, 0, -1]]
    assert out["hidden"] == "true"


@needs_node
def test_a_drive_is_not_given_a_second_slash(tmp_path):
    out = _run(tmp_path, r"""
folders[""] = folderWith("", [], ["C:\\", "/", "Photos"], null);
await open("");
console.log(JSON.stringify(dirList.children.map((c) => c.textContent)));
""")
    assert out == ["C:\\", "/", "Photos/"]


@needs_node
def test_an_empty_folder_says_what_to_do_next(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a");
folders["/"] = folderWith("/", [], [], null);
folders["D:/b"] = folderWith("D:/b", [], ["x"]);
const seen = [];
for (const path of ["D:/a", "/", "D:/b"]) { await open(path); seen.push(list.textContent); }
console.log(JSON.stringify(seen));
""")
    assert out == ["No images in this folder. Press Up, or type another path.",
                   "No images in this folder. Type another path.",
                   "No images in this folder. Open a subfolder above, or type another path."]


BROWSER = "RulZ Image Browser"
TARGET_WORDS = [
    ("batch", "RulZ Load Image Batch (HEIC)", "Add to batch", "Adding...",
     "Add the selected image to {t}", "Add the 18 selected images to {t}",
     "Added 18 images to {t}", "Could not add 1 image: a; Could not add 2 images: a; b",
     "Could not add the images: boom"),
    ("reference", "RulZ Load Image (HEIC) - Reference", "Set slots", "Setting slots...",
     "Set the slots of {t} to the selected image (it takes 16 at most)",
     "Set the slots of {t} to the 18 selected images (it takes 16 at most)",
     "Set 16 slots of {t}", "Could not use 1 image: a; Could not use 2 images: a; b",
     "Could not set the slots: boom"),
    ("RulZPersonSelect", "RulZ Person Select (SAM3)", "Send", "Sending...", "Send the selected image to {t}",
     "Send the first of the 18 selected images to {t}", "Sent 1 image to {t}",
     "Could not send 1 image: a; Could not send 2 images: a; b", "Could not send the image: boom"),
    ("LoadImageWithFilenameHEIC", "RulZ Load Image (HEIC)", "Send", "Sending...", "Send the selected image to {t}",
     "Send the first of the 18 selected images to {t}", "Sent 1 image to {t}",
     "Could not send 1 image: a; Could not send 2 images: a; b", "Could not send the image: boom"),
]


@needs_node
@pytest.mark.parametrize("kind, title, verb, busy_word, tip1, tip18, done, some, everything", TARGET_WORDS,
                         ids=[row[0] for row in TARGET_WORDS])
def test_each_target_uses_its_own_words(tmp_path, kind, title, verb, busy_word, tip1, tip18, done, some, everything):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a", numbered(18));
await open("D:/a");
pick(%s);
const out = { verb: loadButton.textContent };
choose(1); out.tip1 = loadButton.title;
choose(18); out.tip18 = loadButton.title;
const sending = loadSelected(); out.busy = loadButton.textContent; await sending;
out.sent = toasts.splice(0);
const errors = [];
for (const bad of [["a"], ["a", "b"]]) {
  imported = () => ({ files: [], errors: bad });
  choose(2); await loadSelected(); errors.push(toasts.splice(0)[0][1]);
}
out.some = errors.join("; ");
imported = () => ({ files: ["a"], errors: [] });
app.graph.nodes = []; globalThis.LiteGraph.createNode = () => { throw new Error("boom"); };
choose(2); await loadSelected(); out.all = toasts.splice(0)[0][1];
choose(1); await loadSelected(); out.all1 = toasts.splice(0)[0][1];
console.log(JSON.stringify(out));
""" % json.dumps(kind))
    assert (out["verb"], out["busy"]) == (verb, busy_word)
    assert (out["tip1"], out["tip18"]) == (tip1.format(t=title), tip18.format(t=title))
    assert out["sent"][0][0] == "success"
    assert out["sent"][0][1].startswith(done.format(t=title) + " (added a new ")
    limit = {"batch": 0, "reference": 16}.get(kind, 1)
    if limit:
        what = "16 images: the other 2 you selected were" if limit == 16 else "1 image: the other 17 you selected were"
        assert out["sent"][1] == ["warn", f"{title} takes {what} left out."]
    else:
        assert len(out["sent"]) == 1
    assert out["some"] == some
    assert out["all"] == everything
    assert out["all1"] == everything.replace("images", "image").replace("slots", "slot")


@needs_node
def test_the_busy_button_keeps_its_word_when_the_target_changes_meanwhile(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a", numbered(2));
await open("D:/a");
pick("batch"); choose(2);
const sending = loadSelected(); pick("reference");
const out = [loadButton.textContent]; await sending; out.push(loadButton.textContent, toasts[0][1]);
console.log(JSON.stringify(out));
""")
    assert out[:2] == ["Adding...", "Set slots"]
    assert out[2].startswith("Added 2 images to RulZ Load Image Batch (HEIC)")


@needs_node
def test_one_slot_and_one_left_out_image_are_singular(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a", numbered(17));
await open("D:/a");
pick("reference"); choose(1); await loadSelected();
pick("RulZPersonSelect"); choose(2); await loadSelected();
console.log(JSON.stringify(toasts.map((t) => t[1])));
""")
    assert out[0].startswith("Set 1 slot of RulZ Load Image (HEIC) - Reference (added")
    assert out[2] == "RulZ Person Select (SAM3) takes 1 image: the other image you selected was left out."


@needs_node
def test_the_greyed_out_button_says_why_on_the_screen(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a"] = folderWith("D:/a", numbered(2));
folders[""] = folderWith("", [], ["C:\\"], null);
const seen = {};
const note = (name) => { seen[name] = [reason.textContent, loadButton.disabled, loadButton.title !== ""]; };
await open("D:/a"); note("none"); pick("RulZPersonSelect"); note("single"); pick("LoadImageBatchHEIC");
choose(1); note("one");
const sending = loadSelected(); note("sending"); await sending;
const loading = open("D:/a"); note("loading"); await loading;
pick("LoadImageBatchSimple"); note("folder");
await open(""); note("drives");
const rail = root.children[1].children[1].children.map((c) => c.className);
console.log(JSON.stringify({ seen, rail, link: [loadButton.getAttribute("aria-describedby"), reason.id, reason.getAttribute("role") ?? reason.role ?? null] }));
""")
    assert out["seen"] == {
        "none": ["Select images first.", True, False], "single": ["Select an image first.", True, False],
        "one": ["", False, True], "sending": ["", True, False],
        "loading": ["", True, False], "folder": ["", False, True], "drives": ["Open a folder first.", True, False]}
    assert out["rail"] == ["rulz-ib-count", "rulz-ib-why", "rulz-ib-load"]
    assert out["link"] == ["rulz-ib-why", "rulz-ib-why", None]


@needs_node
def test_a_typed_path_turns_use_this_folder_on_in_the_drive_list(tmp_path):
    out = _run(tmp_path, r"""
folders[""] = folderWith("", [], ["C:\\"], null);
folders["D:/a"] = folderWith("D:/a", numbered(1));
pick("LoadImageBatchSimple");
await open("");
const seen = [loadButton.disabled];
const type = (text) => { pathInput.value = text; pathInput.fire("input"); seen.push(loadButton.disabled); };
type("D:/a"); const tip = loadButton.title;
type("  "); type("D:/a");
pathInput.fire("keydown", { key: "Escape" }); seen.push(loadButton.disabled, pathInput.value);
type("D:/a"); await useFolder();
console.log(JSON.stringify({ seen, tip, done: toasts.map((t) => t[0]), dir }));
""")
    assert out["seen"] == [True, False, True, False, True, "", False]
    assert out["tip"] == "Set the folder of RulZ Simple Load Image Batch to D:/a"
    assert out["done"] == ["success"] and out["dir"] == "D:/a"


@needs_node
def test_the_path_box_shows_the_end_of_a_long_path(tmp_path):
    out = _run(tmp_path, r"""
folders["D:/a/b"] = folderWith("D:/a/b");
folders[""] = folderWith("", [], ["C:\\"], null);
const seen = [];
// A browser puts the box back to its start by itself, after the pane's own code and before the next frame.
const note = () => {
  pathInput.scrollLeft = 0; frame();
  seen.push([pathInput.scrollLeft, pathInput.title]); pathInput.title = "";
};
await open("D:/a/b"); note();
pathInput.fire("blur"); note();
pathInput.value = "typed"; pathInput.fire("keydown", { key: "Escape" }); note();
tab.render(new El("div")); note();
await open(""); note();
console.log(JSON.stringify(seen));
""")
    assert out == [[900, "D:/a/b"]] * 4 + [[900, ""]]


@needs_node
@pytest.mark.parametrize("folders, shown, said", [
    ({"~": "home"}, "home", "Showing your home folder instead."),
    ({"": {"limited": False}}, "", "Pick a drive."),
    ({"": {"limited": True}}, "", "Pick a folder."),
])
def test_a_remembered_folder_that_is_gone_is_named_and_kept(tmp_path, folders, shown, said):
    setup = "".join(
        f"folders[{json.dumps(path)}] = folderWith({json.dumps(shown)}, [], [], null, {json.dumps(more if path == '' else {})});\n"
        for path, more in folders.items())
    out = _run(tmp_path, setup + r"""
saved[STORE_DIR] = "E:/gone";
await firstOpen();
console.log(JSON.stringify([info.textContent, info.classList.contains("rulz-ib-error"), saved[STORE_DIR], dir]));
""")
    assert out == [f"Could not open your last folder, E:/gone. {said}", True, "E:/gone", shown]


@needs_node
def test_a_folder_opened_meanwhile_is_left_alone(tmp_path):
    out = _run(tmp_path, r"""
let answer;
folders["E:/slow"] = () => new Promise((done) => (answer = done));
folders["D:/a"] = folderWith("D:/a");
folders["~"] = folderWith("home");
saved[STORE_DIR] = "E:/slow";
const starting = firstOpen();
await wait();
await open("D:/a");
answer(null);
await starting;
console.log(JSON.stringify([dir, saved[STORE_DIR], asked, info.classList.contains("rulz-ib-error")]));
""")
    assert out == ["D:/a", "D:/a", ["E:/slow", "D:/a"], False]


@needs_node
def test_the_thumbnails_scroll_and_not_the_whole_pane(tmp_path):
    out = _run(tmp_path, r"""
folders["~"] = folderWith("home");
const el = new El("div");
el.style = {};
tab.render(el);
await wait();
console.log(JSON.stringify([el.style.height, el.children[0].className]));
""")
    assert out == ["100%", "rulz-ib"]
    rule = SOURCE[SOURCE.index(".rulz-ib-list {"):]
    assert "grid-auto-rows: max-content" in rule[:rule.index("}")]
    assert ".rulz-ib-body { flex: 1; min-height: 240px;" in SOURCE


def test_the_placeholder_text_has_its_own_readable_colour():
    assert re.search(r"\.rulz-ib input::placeholder \{ color: var\(--input-text, #ddd\); opacity: 0\.\d+; \}", SOURCE)


def _list(mod, path, request_from_elsewhere=False):
    """(status, error text) of the list route."""
    address = "192.168.1.5" if request_from_elsewhere else "127.0.0.1"
    peer = "192.168.1.9" if request_from_elsewhere else "127.0.0.1"
    ends = {"peername": (peer, 5000), "sockname": (address, 8188)}
    request = types.SimpleNamespace(headers={"Host": f"{address}:8188"},
                                    transport=types.SimpleNamespace(get_extra_info=ends.get),
                                    rel_url=types.SimpleNamespace(query={"path": path}))
    response = asyncio.run(mod.list_directory(request))
    return response.status, json.loads(response.text).get("error")


def test_a_file_typed_as_a_folder_and_a_missing_folder_say_what_to_do(dirs, tmp_path, monkeypatch):
    monkeypatch.delenv("RULZ_IMAGE_BROWSER_FOLDERS", raising=False)
    mod = load("image_browser")
    (tmp_path / "photo.png").write_bytes(b"x")
    file, missing = str(tmp_path / "photo.png"), str(tmp_path / "nope")
    assert _list(mod, file) == (404, f"That is a file, not a folder: {file}. Type the folder it is in.")
    assert _list(mod, missing) == (
        404, f"Folder not found: {missing}. Check the path.")
    # Another device must not learn which files exist outside its folders: the same answer either way, without a look.
    private = tmp_path / "private"
    private.mkdir()
    (private / "here.png").write_bytes(b"x")

    def touched(path):
        raise AssertionError(f"looked at {path}")

    with monkeypatch.context() as patch:
        for name in ("isfile", "isdir", "exists"):
            patch.setattr(mod.os.path, name, touched)
        here = _list(mod, str(private / "here.png"), request_from_elsewhere=True)
        gone = _list(mod, str(private / "gone.png"), request_from_elsewhere=True)
    assert here[0] == 403 and here == gone
