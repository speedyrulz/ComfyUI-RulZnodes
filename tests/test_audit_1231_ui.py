"""Interface audit of 2026-12-31: errors shown whole, words for keyboard users, and feedback after an upload."""
import contextlib
import pickle
import types

import pytest

from conftest import load
import test_audit_1226_deskin_person as deskin
from test_audit_1226_deskin_person import BROWSER
from test_audit_1230_nodes import run_node
from test_audit_1230_browser import SOURCE as PANE, _run as run_pane, needs_node

ps = deskin.ps  # its fixture: the node with a stand-in for SAM 3

PERSON = r"""
const scenarios = {
  async error() {
    newNode(); await wait(200);
    const calm = status.style.height;
    detect = async () => ({ ok: false, status: 500, json: async () => ({ error: "long text" }) });
    widget("threshold").callback(0.4); await wait(550);
    const shown = [status.textContent, status.style.height];
    detect = async () => ({ ok: true, status: 200, json: async () => ({ width: 10, height: 10, count: 2, n_detected: 2, labels: "map", point_labels: [], selected: [] }) });
    widget("threshold").callback(0.5); await wait(550);
    const after = status.style.height; node.onRemoved();
    return { calm, shown, after };
  },
  async words() {
    newNode(); await wait(200);
    const before = status.textContent;
    overlay.fire("keydown", { key: "ArrowRight" }); overlay.fire("keydown", { key: "Enter" }); await wait(30);
    const keys = status.textContent;
    overlay.fire("click", { clientX: 80, clientY: 50, shiftKey: true }); await wait(30);
    const mouse = status.textContent; node.onRemoved();
    return { before, keys, mouse };
  },
};
const out = {};
for (const [name, run] of Object.entries(scenarios)) {
  try { out[name] = await run(); } catch (e) { out[name] = { failed: String(e?.stack ?? e) }; }
}
console.log(JSON.stringify(out));
process.exit(0);
"""


@pytest.fixture(scope="module")
def person(tmp_path_factory):
    stand_ins = BROWSER.split("const scenarios = {")[0]
    stand_ins = stand_ins.replace('await import("./person_select.mjs")', 'await import("./person_select.js")')
    return run_node(tmp_path_factory.mktemp("web"), ["person_select.js"], stand_ins + PERSON)


def test_an_error_takes_the_lines_it_needs(person):
    """Two lines cut off the end, which says what to do."""
    assert person["error"] == {"calm": "32px", "shown": ["long text", "auto"], "after": "32px"}


def test_the_status_line_names_keys_to_the_keyboard_and_clicks_to_the_mouse(person):
    words = person["words"]
    assert words["before"].endswith("Click one to select it.")
    assert words["keys"].endswith("Shift+Enter adds more.")
    assert words["mouse"].endswith("Shift-click for more.")


DAMAGED = ("'m.safetensors' is damaged or was not downloaded completely. Download it again, or pick another checkpoint in "
           "sam3_model.")
UNREADABLE = ("'m.safetensors' cannot be opened: it is damaged, or in a format ComfyUI does not load. Pick a SAM 3 or SAM 3.1 "
              "checkpoint in sam3_model, a .safetensors file if you can.")


@pytest.mark.parametrize("error, message", [
    (ValueError("header too small\n\nFile path: /secret/m.safetensors\n\nThe safetensors file is corrupt/incomplete. Check"), DAMAGED),
    (RuntimeError("PytorchStreamReader failed finding central directory"), DAMAGED),
    (EOFError("Ran out of input"), DAMAGED),
    (RuntimeError("Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format"), UNREADABLE),
    (pickle.UnpicklingError("Weights only load failed."), UNREADABLE),
])
def test_a_damaged_checkpoint_says_what_to_do_without_the_path(monkeypatch, tmp_path, ps, error, message):
    real = {}
    with open(ps.__file__, encoding="utf-8") as f:
        source = f.read()
    start = source.index("def _get_model(")
    exec(compile(source[start:source.index("\n\n\n", start)], ps.__file__, "exec"), vars(ps), real)  # the fixture replaced it

    def fail(*args, **kwargs):
        raise error

    path = tmp_path / "m.safetensors"
    path.write_bytes(b"")
    monkeypatch.setattr(ps.folder_paths, "get_full_path_or_raise", lambda kind, name: str(path), raising=False)
    monkeypatch.setattr(ps.folder_paths, "get_folder_paths", lambda kind: [], raising=False)
    monkeypatch.setattr(ps, "_check_sam3", lambda name, path: None)
    monkeypatch.setattr(ps, "_empty_cache", lambda: None)
    monkeypatch.setattr(ps, "_main_device", lambda: "cpu")
    monkeypatch.setattr(ps, "_text_encoder_options", dict)
    monkeypatch.setattr(ps.comfy, "sd", types.SimpleNamespace(load_checkpoint_guess_config=fail), raising=False)
    monkeypatch.setattr(ps, "_start_on_cpu", contextlib.nullcontext)
    with pytest.raises(ValueError) as shown:
        real["_get_model"]("m.safetensors", None)
    assert ps._on_node(shown.value) == message


def test_other_load_errors_stay_as_they_are(ps):
    assert not ps._is_damaged(RuntimeError("Allocation on device"))
    assert not ps._is_damaged(ValueError("something else"))


@needs_node
def test_home_and_end_work_in_the_folder_list(tmp_path):
    out = run_pane(tmp_path, r"""
folders["D:/x"] = folderWith("D:/x", [], ["a", "b", "c"]);
await open("D:/x");
const rows = dirList.children, seen = [];
rows.forEach((row, i) => { row.focus = () => seen.push(i); });
rows[1].fire("keydown", { key: "End" });
rows[1].fire("keydown", { key: "Home" });
console.log(JSON.stringify([seen, dirList.role, dirList.getAttribute("aria-label")]));
""")
    assert out == [[2, 0], "group", "Folders"]


def test_the_pane_has_no_text_under_12_pixels_beside_the_small_tick():
    small = [line for line in PANE.splitlines() if "font-size: 11px" in line or "font-size: 10px" in line]
    assert len(small) == 1 and ".rulz-ib-check" in small[0]


def test_heic_without_its_package_says_how_to_add_it(tmp_path, monkeypatch):
    utils = load("image_utils")
    monkeypatch.setattr(utils, "HEIF_AVAILABLE", False)
    with pytest.raises(RuntimeError) as error:
        utils.decode_image_file(str(tmp_path / "p.heic"))
    assert str(error.value) == ("p.heic: HEIC/HEIF images need pillow-heif. Run: pip install pillow-heif (with ComfyUI's own "
                                "Python), then restart ComfyUI.")


PICKER = r"""
let ext, input;
const toasts = [];
globalThis.document = { createElement: () => (input = { click() {} }) };
globalThis.FormData = class { append(key, value) { if (key === "image") this.file = value; } };
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} },
  extensionManager: { toast: { add: (t) => toasts.push([t.severity, t.detail]) } } };
globalThis.api = { fetchApi: async (route, options) => ({ status: 200, json: async () => ({ name: options.body.file.name }) }) };
await import("./random_prompt_selector.js");
class Node { addWidget(type, name, value, callback) { const w = { name, callback }; this.widgets.push(w); return w; } }
await ext.beforeRegisterNodeDef(Node, { name: "RandomPromptSelector" });
const node = new Node();
node.widgets = [{ name: "prompt_file", value: "old.txt", options: { values: ["old.txt"] } }];
node.onNodeCreated();
for (const name of ["new.txt", "old.txt"]) {
  node.widgets[1].callback();
  input.files = [{ name }];
  await input.onchange();
}
console.log(JSON.stringify(toasts));
"""


def test_the_prompt_picker_says_what_it_added_or_replaced(tmp_path):
    """Picking an edited copy changes nothing on the node, so without a message it looks as if nothing happened."""
    assert run_node(tmp_path, ["random_prompt_selector.js"], PICKER) == [
        ["success", "Added new.txt to the input folder and selected it."],
        ["success", "Replaced old.txt in the input folder and selected it."],
    ]
