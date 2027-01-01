"""Interface audit of 2027-01-01: an empty dropdown or a connected name gives a message people can use, and ComfyUI's
shortcuts work from the Image Browser's text boxes."""
import math
import re

import pytest

from conftest import load
import test_audit_1226_deskin_person as deskin
import test_oftlora_loader  # noqa: F401  (stands in for the ComfyUI modules the adapter loader imports)
from test_audit_1230_browser import SOURCE as PANE, _run as run_pane, needs_node

ps = deskin.ps  # its fixture: the node with a stand-in for SAM 3

NO_IMAGE = "No image is selected. Pick or upload one."


@pytest.mark.parametrize("name", ["LoadImageWithFilenameHEIC", "LoadImageBatchHEIC"])
def test_an_empty_or_connected_image_on_the_loaders(monkeypatch, name):
    """The browser leaves an empty dropdown out of the request, and ComfyUI passes None for a connected name."""
    mod = load("load_image_heic")
    monkeypatch.setattr(mod.comfy.utils, "ProgressBar", lambda total: None, raising=False)
    node = mod.NODE_CLASS_MAPPINGS[name]
    assert node.VALIDATE_INPUTS() == NO_IMAGE
    assert node.VALIDATE_INPUTS(image="") == NO_IMAGE
    assert node.VALIDATE_INPUTS(image=None) is True
    assert math.isnan(node.IS_CHANGED(None))
    with pytest.raises(ValueError, match=f"^{re.escape(node.node_label)}: {re.escape(NO_IMAGE)}$"):
        node().load_image("")


def test_a_connected_image_is_hashed_as_unknown_in_every_list_mode():
    node = load("load_image_heic").LoadImageBatchHEIC
    for mode in (False, True, None):
        assert math.isnan(node.IS_CHANGED(None, mode, "")), mode


def test_a_connected_name_that_is_not_there_names_the_node(monkeypatch, tmp_path):
    mod = load("load_image_heic")
    monkeypatch.setattr(mod.folder_paths, "get_annotated_filepath", lambda name: str(tmp_path / name), raising=False)
    with pytest.raises(ValueError, match=r"^RulZ Load Image \(HEIC\): 'zz' was not found in ComfyUI's input folder\."):
        mod.LoadImageWithFilenameHEIC().load_image("zz")


def test_an_empty_or_connected_image_on_person_select(ps):
    node = ps.RulZPersonSelect
    assert node.VALIDATE_INPUTS(image="") == NO_IMAGE
    assert node.VALIDATE_INPUTS(device="default", mode="clicked") is True  # ComfyUI itself says that image is missing
    assert node.VALIDATE_INPUTS(image=None) is True
    assert math.isnan(node.IS_CHANGED(None, prompt="person"))


def test_no_prompt_file_in_the_request_says_what_to_do():
    message = load("random_prompt_selector").RandomPromptSelector.VALIDATE_INPUTS()
    assert message.endswith("no prompt file is selected. Press 'Browse for text file' to add one.")


@pytest.mark.parametrize("module, name", [("oftlora_loader", "RulZOFTLoRALoader"), ("strength_sweep", "RulZStrengthSweep")])
def test_an_adapter_that_is_not_there_says_what_to_do(monkeypatch, module, name):
    node = load(module).NODE_CLASS_MAPPINGS[name]
    monkeypatch.setattr(test_oftlora_loader.olm.folder_paths, "get_filename_list", lambda kind: ["a.safetensors"], raising=False)
    assert node.VALIDATE_INPUTS() == ("No adapter file is selected. Put a RulZ AI Trainer combined file in models/loras, "
                                      "press R, then pick it.")
    assert node.VALIDATE_INPUTS("gone.safetensors").startswith("'gone.safetensors' was not found in models/loras.")
    assert node.VALIDATE_INPUTS("a.safetensors") is True
    assert node.VALIDATE_INPUTS(None) is True  # connected


@needs_node
def test_comfyui_shortcuts_work_from_the_text_boxes(tmp_path):
    out = run_pane(tmp_path, r"""
folders["D:/x"] = folderWith("D:/x", [], []);
await open("D:/x");
const before = requestId;
const passes = (box, key, mods = {}) => {
  let stopped = false;
  box.fire("keydown", { key, ...mods, stopPropagation() { stopped = true; } });
  return !stopped;
};
const ctrl = { ctrlKey: true };
const out = [pathInput, searchInput].map((box) => [
  ["Enter", "s"].map((key) => passes(box, key, ctrl)),
  ["a", "c", "V", "z", "Backspace", "ArrowLeft"].map((key) => passes(box, key, ctrl)),
  [passes(box, "r"), passes(box, "Delete"), passes(box, "@", { ctrlKey: true, altKey: true })],
]);
console.log(JSON.stringify([out, requestId - before]));
""")
    boxes, opened = out
    for through, editing, typing in boxes:
        assert through == [True, True]
        assert not any(editing) and not any(typing)
    assert opened == 0, "Ctrl+Enter runs the workflow; it must not open the folder too"


def test_the_line_above_the_main_button_keeps_room_for_three_lines_and_its_padding():
    """Its padding counts in min-height (border-box), so 3.9em alone moved the button by 6 pixels."""
    rule = re.search(r"\.rulz-ib-why \{([^}]*)\}", PANE).group(1)
    assert "min-height: calc(3.9em + 6px)" in rule and "padding: 0 2px 6px" in rule
