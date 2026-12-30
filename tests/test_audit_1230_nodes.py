"""Interface audit of 2026-12-30: Person Select's status and toolbar, alt texts, the read-only result boxes, the
prompt file picker, the KSampler Step "last run" line and two console tags.

The page parts run in Node.js with stand-ins for the browser. No SAM 3 is run.
"""
import asyncio
import json
import os
import shutil
import subprocess

import pytest
import torch

from conftest import ROOT
import test_audit_1226_deskin_person as deskin
from test_audit_1226_deskin_person import BROWSER, _Request, _body

ps = deskin.ps  # its fixture: the node with a stand-in for SAM 3


def run_node(folder, files, script):
    """Run `script` in Node with copies of web/`files`; ComfyUI's imports come from globalThis."""
    if shutil.which("node") is None:
        pytest.skip("needs Node.js to run the frontend part")
    for name in files:
        with open(os.path.join(ROOT, "web", name), encoding="utf-8") as f:
            source = f.read()
        for imported in ("app", "api", "ComfyWidgets"):
            module = "widgets" if imported == "ComfyWidgets" else imported
            source = source.replace(f'import {{ {imported} }} from "../../scripts/{module}.js";',
                                    f"const {imported} = globalThis.{imported};")
        (folder / name).write_text(source, encoding="utf-8")
    (folder / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    (folder / "run.mjs").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "run.mjs"], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- Person Select: the server

def test_the_preview_reply_says_how_many_pixels_each_match_covers(ps):
    reply = _body(asyncio.run(ps.detect(_Request(prompt="person"))))
    masks = ps._resolve("a.png", "sam3", None, "person", 20, 0.5, [])["masks"]
    assert reply["areas"] == [m.area for m in masks] and len(reply["areas"]) == reply["count"] == 2
    assert all(type(area) is int and area > 0 for area in reply["areas"])


def test_a_missing_picture_says_what_to_do_and_load_errors_arrive_unchanged(ps, monkeypatch):
    with pytest.raises(FileNotFoundError) as missing:
        ps._image_path("gone.png")
    advice = "'gone.png' was not found. Pick another image or upload it again."
    assert str(missing.value) == "RulZ Person Select: " + advice
    with pytest.raises(FileNotFoundError) as empty:
        ps._image_path("")
    assert str(empty.value) == "RulZ Person Select: no image is selected. Pick or upload one."
    reply = asyncio.run(ps.detect(_Request(image="gone.png")))
    assert reply.status == 404 and _body(reply) == {"error": advice}

    def damaged(self, image, first_frame_only=False):
        raise ValueError("a plain message from the loader")

    monkeypatch.setattr(ps.LoadImageWithFilenameHEIC, "load_image", damaged)
    assert _body(asyncio.run(ps.detect(_Request()))) == {"error": "a plain message from the loader"}


def test_model_and_memory_errors_name_the_node_in_a_run_and_not_on_the_node(ps, monkeypatch, tmp_path, capsys):
    checkpoint = tmp_path / "sdxl.safetensors"
    checkpoint.write_bytes(b"x")
    monkeypatch.setattr(ps.comfy.utils, "safetensors_header", lambda path: b'{"model.weight": {}}', raising=False)
    for _ in range(2):  # the second time from memory, without reading the file
        with pytest.raises(ValueError, match="^RulZ Person Select: Not a SAM 3 model: 'sdxl.safetensors'"):
            ps._check_sam3("sdxl.safetensors", str(checkpoint))

    def out_of_memory():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20 MiB.")

    ps.sam.on_pass = out_of_memory
    monkeypatch.setattr(ps, "_prepare", lambda handle: (torch.device("cpu"), torch.float32))
    with pytest.raises(RuntimeError, match="^RulZ Person Select: Not enough free VRAM on "):
        ps._resolve("a.png", "sam3", None, "person", 20, 0.5, [])
    capsys.readouterr()
    assert _body(asyncio.run(ps.detect(_Request())))["error"].startswith("Not enough free VRAM on ")
    assert "preview failed: Not enough free VRAM on " in capsys.readouterr().out


def test_a_damaged_picture_is_reported_under_this_node_and_not_another(ps, monkeypatch, tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    monkeypatch.setattr(ps.folder_paths, "get_annotated_filepath", lambda name: str(tmp_path / name), raising=False)
    advice = ("bad.png could not be read as an image. The file is damaged, incomplete or not really an image: "
              "replace it or pick another file.")
    with pytest.raises(ValueError) as run:
        ps._cached_image(str(tmp_path / "bad.png"), "bad.png")
    assert str(run.value) == "RulZ Person Select: " + advice
    # The status line is on the node, so it goes without the node's name.
    monkeypatch.setattr(ps, "_preview", lambda *a: ps._cached_image(str(tmp_path / "bad.png"), "bad.png"))
    assert _body(asyncio.run(ps.detect(_Request()))) == {"error": advice}


# ---------------------------------------------------------------- Person Select: the page

PERSON = r"""
const scenarios = {
  async late() {
    newNode(); await wait(200);
    let answer;
    detect = () => new Promise((r) => (answer = r));
    widget("threshold").callback(0.4); await wait(550); // asked, not answered yet
    const reply = { ok: true, status: 200, json: async () =>
      ({ width: 100, height: 100, count: 1, n_detected: 1, areas: [5000], labels: "map", point_labels: [0], selected: [0] }) };
    pick(""); answer(reply); await wait(200);
    const picture = [status.textContent, overlay.green ?? 0]; node.onRemoved();
    newNode(); await wait(200);
    detect = () => new Promise((r) => (answer = r));
    widget("threshold").callback(0.4); await wait(550);
    widget("sam3_model").value = ""; widget("sam3_model").callback(""); answer(reply); await wait(50); // before the next request
    const model = overlay.green ?? 0; node.onRemoved();
    return { picture, model };
  },
  // Looked up without the clicks, then back to "clicked" while the next answer is not there yet.
  async kept() {
    newNode(); await wait(200);
    const found = { width: 100, height: 100, count: 2, n_detected: 2, areas: [5000, 5000], labels: "map", point_labels: [], selected: [] };
    detect = async () => ({ ok: true, status: 200, json: async () => found });
    widget("selection").value = "[[0.2,0.5]]"; widget("mode").value = "each detected"; widget("threshold").callback(0.4); await wait(550);
    detect = () => new Promise(() => {});
    widget("mode").value = "clicked"; widget("mode").callback("clicked"); await wait(100);
    const green = overlay.green;
    overlay.fire("click", { clientX: 20, clientY: 50 });
    const after = widget("selection").value; node.onRemoved();
    return { green, after };
  },
  // 100 x 100 picture, 10 x 10 label map: match 1 is the left half, match 2 the right half, match 3 is hidden.
  async eachDetected() {
    newNode(); await wait(200);
    const reply = (areas) => async () => ({ ok: true, status: 200, json: async () =>
      ({ width: 100, height: 100, count: areas.length, n_detected: areas.length, areas, labels: "map", point_labels: [], selected: [] }) });
    const set = (name, value) => { widget(name).value = value; widget(name).callback(value); };
    const seen = () => [status.textContent, overlay.green];
    detect = reply([5000, 40, 30]); set("mode", "each detected"); widget("threshold").callback(0.4); await wait(550);
    const two = seen();
    set("min_area_percent", 0.35); const one = seen();
    set("min_area_percent", 0.3); const all = seen();
    set("min_area_percent", 90); const none = seen();
    set("min_area_percent", 12.345); const rounded = seen()[0];
    detect = reply([40]); set("min_area_percent", 90); widget("threshold").callback(0.3); await wait(550);
    const single = seen();
    detect = reply([0]); set("min_area_percent", 0); widget("threshold").callback(0.2); await wait(550);
    const empty = seen();
    detect = async () => ({ ok: true, status: 200, json: async () =>
      ({ width: 100, height: 100, count: 2, n_detected: 2, labels: "map", point_labels: [], selected: [] }) });
    set("min_area_percent", 90); widget("threshold").callback(0.6); await wait(550);
    const oldServer = seen();
    set("min_area_percent", 0.001); const tiny = seen()[0]; node.onRemoved();
    return { two, one, all, none, rounded, single, empty, oldServer, tiny };
  },
  // The click added match 3; "each detected" does not run with it, and it can hide a part of a detected one.
  async clicks() {
    newNode(); await wait(200);
    const sent = [];
    let spoken; overlay.setAttribute = (name, text) => { if (name === "aria-label") spoken = text; };
    detect = async (body) => {
      const n = body.points.length;
      sent.push(n);
      return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, count: 2 + n, n_detected: 2,
        areas: [5000, 5000, 9].slice(0, 2 + n), labels: "map", point_labels: n ? [2] : [], selected: n ? [2] : [] }) };
    };
    const mode = async (value) => { widget("mode").value = value; widget("mode").callback(value); await wait(100); return [status.textContent, spoken.split(". ")[1].replace(/\.$/, "")]; };
    widget("selection").value = "[[0.5,0.5]]"; widget("threshold").callback(0.4); await wait(550);
    const each = await mode("each detected"); const back = await mode("clicked");
    node.onRemoved();
    return { sent, each, back };
  },
  async words() {
    newNode(); let release; detect = () => new Promise((r) => { release = r; }); await wait(200);
    const looking = status.textContent; node.onRemoved();
    newNode(); await wait(200);
    detect = async () => ({ ok: true, status: 200, json: async () => ({ width: 10, height: 10, count: 2, n_detected: 2, labels: "map", point_labels: [-1], selected: [] }) });
    overlay.fire("click", { clientX: 20, clientY: 50 }); await wait(30); node.onRemoved();
    return { looking, miss: status.textContent };
  },
  async alt() {
    newNode(); const before = img.alt; await wait(30); const first = img.alt;
    files["b.png"] = '"1"'; pick("holiday/b.png"); await wait(30); const nested = img.alt;
    pick(""); await wait(30); node.onRemoved();
    return { before, first, nested, empty: img.alt };
  },
  async hints() {
    newNode(); await wait(200);
    const press = async (key, more) => { overlay.fire("keydown", { key, ...more }); await wait(30); return status.textContent; };
    await press("ArrowRight"); await press("Enter");
    await press("ArrowRight"); const other = await press("ArrowLeft"); // back on the one selected
    await press("ArrowRight"); await press("Enter", { shiftKey: true });
    const together = await press("ArrowLeft");
    await press("Enter"); await press("ArrowRight"); const unselected = await press("ArrowRight");
    const again = await press("ArrowRight"); node.onRemoved();
    return { only: other, together, add: [unselected, again].find((t) => !t.includes("selected.")) };
  },
  async bar() { newNode(); const css = widget("preview").element.children[0].style.cssText; node.onRemoved(); return css; },
};
const out = {};
for (const [name, run] of Object.entries(scenarios)) {
  try { out[name] = await run(); } catch (e) { out[name] = { failed: String(e?.stack ?? e) }; }
}
console.log(JSON.stringify(out));
process.exit(0);
"""


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    stand_ins = BROWSER.split("const scenarios = {")[0]
    widgets = 'mode: "clicked" })'
    assert widgets in stand_ins and 'await import("./person_select.mjs")' in stand_ins
    stand_ins = stand_ins.replace(widgets, 'mode: "clicked", min_area_percent: 0.5 })')
    stand_ins = stand_ins.replace('await import("./person_select.mjs")', 'await import("./person_select.js")')
    return run_node(tmp_path_factory.mktemp("web"), ["person_select.js"], stand_ins + PERSON)


def test_each_detected_marks_and_counts_only_what_the_run_takes(page):
    r = page["eachDetected"]
    assert r["two"] == ["3 found, 1 used; 2 are under 0.5% and left out. Clicks do not count.", 50]
    assert r["one"] == ["3 found, 2 used; 1 is under 0.35% and left out. Clicks do not count.", 100]
    assert r["all"] == ["3 found, all used. Clicks do not count.", 100]
    assert r["none"] == ["3 found, none used: all are under 90%. Lower min_area_percent.", 0]
    assert r["rounded"] == "3 found, 1 used; 2 are under 12.35% and left out. Clicks do not count."
    assert r["single"] == ["1 found, not used: it is under 90%. Lower min_area_percent.", 0]
    assert r["empty"] == ["1 found, not used: it is empty.", 0]
    # No "areas" (the pack was updated, ComfyUI not restarted): how many are used is not known.
    assert r["tiny"] == "2 found. Clicks do not count. Those under 0.001% are left out."
    assert r["oldServer"] == ["2 found. Clicks do not count. Those under 90% are left out.", 100]


def test_a_late_answer_does_not_bring_back_the_marks_of_a_cleared_picture(page):
    assert page["late"] == {"picture": ["Upload an image to begin.", 0], "model": 0}


def test_the_selection_shows_at_once_after_each_detected(page):
    # A click on the selected match takes it out, as always; it did not know yet that it was selected.
    assert page["kept"] == {"green": 50, "after": "[]"}


def test_the_texts_do_not_assume_a_person(page):
    assert page["words"] == {
        "looking": "Looking for matches (first run loads SAM 3)...",
        "miss": "Nothing found at the red cross. Click the middle of what you want."}


def test_the_picture_has_its_file_name_as_alt_text(page):
    assert page["alt"] == {"before": "", "first": "a.png", "nested": "b.png", "empty": ""}


def test_the_keyboard_hint_says_what_enter_does_to_a_selected_match(page):
    assert page["hints"] == {
        "only": "Match 1 of 2, selected. Enter deselects it.",
        "together": "Match 1 of 2, selected. Enter selects only this one, Shift+Enter deselects it.",
        "add": "Match 2 of 2. Enter selects only this one, Shift+Enter adds it."}


def test_each_detected_is_previewed_without_the_clicks(page):
    r = page["clicks"]
    assert r["sent"] == [1, 0, 1]  # asked again only because the click had added a match
    assert r["each"] == ["2 found, all used. Clicks do not count.", "In each detected mode there is nothing to select"]
    assert r["back"] == ["1 selected of 3. Shift-click for more.", "Arrow keys go through them"]


def test_the_toolbar_can_grow_and_leaves_room_for_the_focus_ring(page):
    css = dict(part.split(":", 1) for part in page["bar"].split(";") if part)
    assert "overflow" not in css and "height" not in css
    assert css["min-height"] == "62px" and css["padding"] == "4px 4px 0"


# ---------------------------------------------------------------- reference loader thumbnails

REFERENCE = r"""
const images = [];
class El {
  constructor(tag) { Object.assign(this, { tag, style: {}, children: [] }); if (tag === "img") images.push(this); }
  append(...c) { this.children.push(...c); }
  addEventListener() {}
  removeAttribute() {}
}
let ext;
globalThis.document = { createElement: (tag) => new El(tag) };
globalThis.requestAnimationFrame = () => {};
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} } };
globalThis.api = { apiURL: (r) => r };
await import("./heic_reference.js");
class Node {}
await ext.beforeRegisterNodeDef(Node, { name: "LoadImageReferenceHEIC" });
const n = Object.assign(new Node(), { size: [340, 400], outputs: [], widgets: [{ name: "count", value: 2 }] });
for (let i = 1; i <= 16; i++) n.widgets.push({ name: `image_${i}`, value: i === 1 ? "trip/beach.jpg" : "", options: {} });
n.addWidget = (type, name) => { const w = { type, name }; n.widgets.push(w); return w; };
n.addDOMWidget = () => ({});
n.addOutput = (name) => n.outputs.push({ name });
n.removeOutput = () => n.outputs.pop();
n.onNodeCreated();
const alts = () => images.slice(0, 2).map((i) => i.alt);
const out = { before: alts() };
const combo = n.widgets.find((w) => w.name === "image_1");
combo.value = ""; combo.callback("");
out.cleared = alts();
console.log(JSON.stringify(out));
"""


def test_the_reference_thumbnails_have_alt_text(tmp_path):
    assert run_node(tmp_path, ["heic_reference.js"], REFERENCE) == {
        "before": ["Image 1: beach.jpg", ""], "cleared": ["", ""]}


# ---------------------------------------------------------------- the read-only result boxes

BOXES = {
    "resize_image_advanced.js": ("ResizeImageV2Advanced", "output_resolution"),
    "claude_vision.js": ("RulZClaudeVision", "answer"),
    "grok_vision.js": ("RulZGrokVision", "answer"),
    "llm_suite_vision.js": ("RulZLLMSuiteVision", "answer"),
    "openrouter_vision.js": ("RulZOpenRouterVision", "answer"),
    "generate_text.js": ("RulZGenerateText", "written"),
}

ANSWER_BOX = r"""
await import("./answer_box.js"); // ComfyUI loads it on its own as well: no document yet, and nothing may happen
const styles = [];
globalThis.document = {
  getElementById: (id) => styles.find((s) => s.id === id) ?? null,
  createElement: () => ({}),
  head: { append: (s) => styles.push(s) },
};
let ext, textBox = true;
globalThis.app = { registerExtension: (e) => (ext = e) };
globalThis.ComfyWidgets = { STRING: (node, name) => {
  const widget = { name };
  if (textBox) widget.inputEl = { style: {}, classes: [], classList: { add(c) { widget.inputEl.classes.push(c); } } };
  node.widgets.push(widget);
  return { widget };
} };
const out = {};
for (const [file, nodeName] of BOXES) {
  await import(`./${file}`);
  class Node {}
  await ext.beforeRegisterNodeDef(Node, { name: nodeName });
  const made = [true, false].map((has) => {
    textBox = has;
    const n = Object.assign(new Node(), { widgets: [] });
    n.onNodeCreated();
    return n.widgets[0];
  });
  const box = made[0].inputEl;
  out[file] = { name: made[0].name, label: made[0].label, vueLabel: made[1].label, hint: box.placeholder,
    readOnly: box.readOnly, classes: box.classes, style: box.style };
}
out.styles = styles.map((s) => [s.id, s.textContent]);
console.log(JSON.stringify(out));
"""


def test_the_result_boxes_have_a_name_and_a_readable_hint(tmp_path):
    script = f"const BOXES = {json.dumps([(f, n) for f, (n, _) in BOXES.items()])};\n" + ANSWER_BOX
    out = run_node(tmp_path, ["answer_box.js", *BOXES], script)
    for file, (_, widget) in BOXES.items():
        resize = file == "resize_image_advanced.js"
        label = "Output size (after a run)" if resize else "Answers (after a run)"
        assert out[file] == {
            "name": widget, "label": label, "vueLabel": label,
            "hint": "The output size appears here after a run." if resize else "The answers appear here after a run.",
            "readOnly": True, "classes": ["rulz-answer-box"],
            "style": {"textAlign": "center", "fontWeight": "bold"} if resize else {},  # no opacity on any
        }, file
    (style_id, css), = out["styles"]
    assert style_id == "rulz-answer-box-style"
    assert ".rulz-answer-box::placeholder" in css and "var(--input-text" in css and "opacity: 1" in css


# ---------------------------------------------------------------- Random Prompt Selector

PICKER = r"""
let ext, input;
const uploads = [], toasts = [];
globalThis.document = { createElement: () => (input = { click() {} }) };
globalThis.FormData = class { append(key, value) { this[key] ??= value; } };
globalThis.api = { fetchApi: async (route, o) => { uploads.push(o.body.image.name); return { status: 200, json: async () => ({ name: o.body.image.name }) }; } };
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} },
  extensionManager: { toast: { add: (t) => toasts.push(t) } } };
await import("./random_prompt_selector.js");
class Node {}
await ext.beforeRegisterNodeDef(Node, { name: "RandomPromptSelector" });
let browse;
const n = Object.assign(new Node(), { widgets: [{ name: "prompt_file", value: "old.txt", options: { values: ["old.txt"] } }] });
n.addWidget = (type, name, value, callback) => (browse = { name, callback });
n.onNodeCreated();
const choose = async (name) => { browse.callback(); input.files = [{ name }]; await input.onchange(); return n.widgets[0].value; };
const out = { jpg: await choose("photo.jpg"), refused: [...uploads], toasts: [...toasts] };
out.txt = await choose("NEW.TXT");
out.uploads = uploads;
console.log(JSON.stringify(out));
"""


def test_the_prompt_picker_refuses_a_file_that_is_not_text(tmp_path):
    out = run_node(tmp_path, ["random_prompt_selector.js"], PICKER)
    assert out == {
        "jpg": "old.txt", "refused": [], "txt": "NEW.TXT", "uploads": ["NEW.TXT"],
        "toasts": [{"severity": "warn", "summary": "RulZ Random Prompt Selector", "life": 8000,
                    "detail": "photo.jpg is not a .txt file. Pick a text file with one prompt per line."}]}
    with open(os.path.join(ROOT, "web", "random_prompt_selector.js"), encoding="utf-8") as f:
        source = f.read()
    assert "[RulZ Random Prompt Selector] upload of" in source and "[RandomPromptSelector]" not in source


# ---------------------------------------------------------------- KSampler Step

LAST_RUN = r"""
let ext;
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} } };
await import("./ksampler_step.js");
class Node {}
await ext.beforeRegisterNodeDef(Node, { name: "RulZKSamplerStep" });
function widths(vue, texts, narrowAgain) {
  globalThis.LiteGraph = { vueNodesMode: vue };
  const n = Object.assign(new Node(), { size: [276, 500], widgets: [], computeSize: () => [200, 100] });
  n.setSize = (s) => (n.size = s);
  n.addWidget = (type, name) => { const w = { name }; n.widgets.push(w); return w; };
  return texts.map((text) => {
    if (narrowAgain) n.size = [276, 500];
    n.onExecuted({ text: [text] });
    return n.size[0];
  });
}
const short = "dpmpp_2m / karras", long = "dpmpp_2m_sde_gpu / kl_optimal";
console.log(JSON.stringify({
  classic: widths(false, [short, long]),
  classicNarrowed: widths(false, [long, short, long], true),
  vue: widths(true, [short, short, long, short], true),
  longest: widths(false, ["dpmpp_2m_sde_heun_gpu / linear_quadratic"]),
}));
"""


def test_a_long_sampler_name_widens_the_node_after_a_short_one(tmp_path):
    assert run_node(tmp_path, ["ksampler_step.js"], LAST_RUN) == {
        "classic": [276, 340],
        "classicNarrowed": [340, 276, 276],  # made narrower by hand: stays so
        "vue": [340, 276, 340, 276],  # Nodes 2.0: also when the line is made
        "longest": [390],
    }


# ---------------------------------------------------------------- HEIC upload

UPLOAD = r"""
let ext;
const listeners = {}, warned = [];
console.warn = (message) => warned.push(message);
globalThis.HTMLInputElement = class { click() {} };
globalThis.document = { addEventListener: (type, fn) => (listeners[type] ??= []).push(fn) };
globalThis.app = { registerExtension: (e) => (ext = e) };
await import("./heic_upload.js");
ext.init();
const file = Object.freeze({ name: "a.heic", type: "" }); // cannot be tagged
listeners.drop[0]({ dataTransfer: { files: [file] } });
console.log(JSON.stringify(warned));
"""


def test_the_heic_console_warning_names_the_node(tmp_path):
    assert run_node(tmp_path, ["heic_upload.js"], UPLOAD) == ["[RulZ Load Image (HEIC)] could not tag file type"]
