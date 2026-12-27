"""Interface audit of 2026-12-27: what messages say, and labels that fit their box."""
import inspect

import pytest

from conftest import load


def test_only_the_checked_inputs_are_named_so_the_error_is_shown_once():
    params = inspect.signature(load("load_image_batch").LoadImageBatchSimple.VALIDATE_INPUTS).parameters
    assert list(params) == ["directory", "recursive"]


def test_a_folder_with_images_only_in_subfolders_names_the_setting(tmp_path):
    node = load("load_image_batch").LoadImageBatchSimple
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.png").write_bytes(b"")
    message = node.VALIDATE_INPUTS(str(tmp_path))
    assert message == f"No images found in: {tmp_path}. Turn on recursive to include subfolders."
    with pytest.raises(FileNotFoundError, match="Turn on recursive"):
        node().load(str(tmp_path), False, True)
    assert node.VALIDATE_INPUTS(str(tmp_path), True) is True
    (tmp_path / "sub" / "a.png").unlink()
    assert "recursive" not in node.VALIDATE_INPUTS(str(tmp_path), True)


@pytest.mark.parametrize("module, node, inputs", [
    ("load_image_batch", "LoadImageBatchSimple", ("reset", "loop", "recursive")),
    ("load_image_heic", "LoadImageBatchHEIC", ("output_mode",)),
    ("mask_stitch", "RulZMaskStitch", ("combine_list",)),
    ("dataset_check", "RulZDatasetCheck", ("duplicates",)),
])
def test_switch_labels_leave_room_for_the_name(module, node, inputs):
    """Nodes 2.0 gives both labels their full width first: longer ones pushed the setting's name off the node."""
    types = load(module).NODE_CLASS_MAPPINGS[node].INPUT_TYPES()
    settings = {**types["required"], **types.get("optional", {})}
    for name in inputs:
        options = settings[name][1]
        assert len(options["label_on"]) + len(options["label_off"]) <= 14, name


def test_an_empty_reference_slot_says_what_to_do():
    node = load("load_image_reference").LoadImageReferenceHEIC
    assert node.VALIDATE_INPUTS(count=1, image_1="") == (
        "Image 1: no image file selected. Pick or upload one, or lower count.")


def test_a_score_just_under_the_limit_does_not_read_as_the_limit():
    fmt = load("dataset_check")._fmt_score
    assert (fmt(39.97), fmt(40.0), fmt(40.19)) == ("39.9", "40.0", "40.1")


def test_an_empty_request_in_a_list_is_named():
    check = load("llm_common").check_not_empty
    check("Node", [("text", "", [], 0), ("", "", ["image"], 0)])
    with pytest.raises(ValueError, match="both are empty\\.$"):
        check("Node", [("", "", [], 0)])
    with pytest.raises(ValueError, match="for request 2 of 3"):
        check("Node", [("a", "", [], 0), ("", "", [], 0), ("b", "", [], 0)])


def test_the_browser_names_the_images_it_could_not_send(tmp_path, monkeypatch):
    mod = load("image_browser")
    monkeypatch.setattr(mod.folder_paths, "get_input_directory", lambda: str(tmp_path / "input"), raising=False)
    gone = str(tmp_path / "gone.png")
    result = mod._import_all([gone])
    assert result["files"] == [] and result["failed"] == [gone]
    assert result["errors"] == ["gone.png: the file is no longer there. Press Refresh."]


def test_mask_stitch_names_itself_when_the_mask_is_wrong():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="^RulZ Mask Stitch: unsupported mask shape"):
        load("mask_intelligent_crop")._normalize_mask(torch.zeros(1, 8, 8, 3), node="RulZ Mask Stitch")
