"""Interface audit of 2026-12-30: texts and messages of the text, model and grid nodes."""
import inspect
import logging
import os
import random

import pytest

from conftest import load

# These two put in the stand-ins that late_lora_start and strength_sweep need beyond conftest's.
import test_late_lora_start  # noqa: F401
import test_strength_sweep  # noqa: F401


def _put(path, text):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _tip(cls, name):
    types_ = cls.INPUT_TYPES()
    return {**types_["required"], **types_.get("optional", {})}[name][1]["tooltip"]


def _selector():
    return load("random_prompt_selector").RandomPromptSelector


# ---- M7
def test_sequential_counts_prompts_and_says_so(dirs):
    node = _selector()
    _put(os.path.join(dirs["input"], "p.txt"), "one\n\n\ntwo\n")
    assert node().select("p.txt", 1, "sequential")["result"] == ("two", 1, 2)
    assert "prompt number, counted from 0 without the blank lines" in _tip(node, "seed")
    assert "the seed is the prompt number, from 0, starting over after the last one" in _tip(node, "mode")
    assert "line number" not in _tip(node, "seed") + _tip(node, "mode")


# ---- T7
def test_wildcard_errors_name_the_node_and_what_to_do(dirs):
    rps = load("random_prompt_selector")
    _put(os.path.join(dirs["input"], "wildcards", "empty.txt"), "\n")
    _put(os.path.join(dirs["input"], "wildcards", "loop.txt"), "again __loop__\n")

    def message(text):
        with pytest.raises(ValueError) as error:
            rps.expand(text, random.Random(0))
        return str(error.value)

    assert message("__nope__") == (
        "RulZ Random Prompt Selector: wildcard __nope__ has no file nope.txt in input/wildcards or input. "
        "Add it, or take the wildcard out of the prompt.")
    assert message("__empty__") == (
        "RulZ Random Prompt Selector: empty.txt for wildcard __empty__ has no lines. "
        "Write one option per line in it.")
    left = message("__loop__")
    assert left.startswith("RulZ Random Prompt Selector: wildcards are still left after 10 levels. "
                           "A wildcard file probably names itself: again again")


# ---- L14
def test_a_missing_prompt_file_is_refused_with_the_nodes_own_text(dirs):
    node = _selector()
    # only prompt_file, and no **kwargs: ComfyUI goes on checking the other inputs
    assert list(inspect.signature(node.VALIDATE_INPUTS).parameters) == ["prompt_file"]
    assert node.VALIDATE_INPUTS(None) is True
    message = node.VALIDATE_INPUTS("gone.txt")
    assert message == ("RulZ Random Prompt Selector: gone.txt was not found in the input folder. "
                       "Pick another file, or press 'Browse for text file' to add it again.")
    with pytest.raises(ValueError) as error:
        node().select("gone.txt", 0)
    assert str(error.value) == message
    assert node.VALIDATE_INPUTS("") == (
        "RulZ Random Prompt Selector: no prompt file is selected. Press 'Browse for text file' to add one.")
    _put(os.path.join(dirs["input"], "gone.txt"), "x\n")  # added after the page was loaded
    assert node.VALIDATE_INPUTS("gone.txt") is True


def test_the_check_still_refuses_files_outside_the_input_folder(dirs, tmp_path):
    node = _selector()
    _put(tmp_path / "secret.txt", "secret\n")
    _put(os.path.join(dirs["input"], "sub", "a.txt"), "x\n")
    _put(os.path.join(dirs["input"], "a.csv"), "x\n")
    for name in ("../secret.txt", str(tmp_path / "secret.txt"), "sub/a.txt", "a.csv", "sub/../../secret.txt", ""):
        assert node.VALIDATE_INPUTS(name) is not True, name


# ---- M8
def test_sparse_sage_says_which_cards_get_the_speed_up():
    node = load("qwen_sparse_attention").QwenSparseSageAttention
    text = node.DESCRIPTION
    assert "It needs an RTX 40 or RTX 50 card, SageAttention 2.1 or newer" in text
    assert "Other models and other cards run without the speed-up; the console says what is missing." in text
    for fact in ("nvcc", "ninja", "C++ compiler", "first run builds the kernel", "a few minutes"):
        assert fact in text
    assert "their attention runs through it, so their pictures can change slightly" in _tip(node, "model")


# ---- L5
class _Model:
    def __init__(self):
        self.model_options = {}

    def clone(self):
        return _Model()


@pytest.mark.parametrize("text, warnings", [
    ("abc", 1), ("-1", 1), ("1-2-3", 1), ("0.5", 1), ("5 -", 1),
    ("", 0), ("0", 0), ("0, 30-31", 0), ("30 - 31; 2 4,", 0),
])
def test_dense_layers_that_cannot_be_read_are_warned_about(monkeypatch, caplog, text, warnings):
    qsa = load("qwen_sparse_attention")
    monkeypatch.setattr(qsa, "sageattn", None)
    monkeypatch.setattr(qsa, "unsupported_reason", lambda device: "a test")
    with caplog.at_level(logging.WARNING):
        qsa.QwenSparseSageAttention().patch(_Model(), dense_layers=text)
    said = [r.getMessage() for r in caplog.records if "could not read" in r.getMessage()]
    assert len(said) == warnings
    if warnings:
        assert said[0] == (f"RulZ Qwen Sparse Sage: dense_layers: could not read all of '{text}'. "
                           "Use block numbers from 0 and ranges, such as 0, 30-31.")
    assert "Use numbers from 0 and ranges." in _tip(qsa.QwenSparseSageAttention, "dense_layers")


# ---- L4
def test_late_lora_start_says_when_the_lora_stays_off():
    lls = load("late_lora_start")
    sigmas = [1.0, 0.5, 0.0]
    for start_by, level, steps in (("noise level", 0.0, 1), ("steps", 0.96, 2), ("steps", 0.96, 50)):
        assert lls.Stage({}, start_by, level, steps).first_step(sigmas, sigmas) == 2
    assert "0 leaves it off for the whole run." in _tip(lls.RulZLateLoRAStart, "noise_level")
    assert ("As many as the run has steps, or more, leaves it off for the whole run."
            in _tip(lls.RulZLateLoRAStart, "skip_steps"))


# ---- T6
@pytest.mark.parametrize("module, node, sentence", [
    ("claude_vision", "RulZClaudeVision", "Each request it sends is billed to your Anthropic account."),
    ("grok_vision", "RulZGrokVision", "Each request it sends is billed to your xAI account."),
    ("openrouter_vision", "RulZOpenRouterVision",
     "Each request it sends is billed to your OpenRouter account, except with free models."),
])
def test_vision_nodes_bill_each_request(module, node, sentence):
    text = load(module).NODE_CLASS_MAPPINGS[node].DESCRIPTION
    assert text.endswith(sentence) and "Every run" not in text


# ---- L6
def test_claude_max_tokens_says_that_it_can_be_raised():
    claude = load("claude_vision")
    assert ("Some older models need more for a high thinking level: the node then raises it and the status line "
            "says so.") in _tip(claude.RulZClaudeVision, "max_tokens")
    _, _, tokens, notes = claude._thinking_plan("claude-sonnet-4-5", "high", 16000)
    assert tokens > 16000 and "raised" in notes[0]


# ---- L7
def test_openrouter_does_not_speak_of_a_provider_setting():
    orv = load("openrouter_vision")
    error = orv._transport_error(orv.requests.ReadTimeout(), "a/b")
    assert str(error).endswith("Try again, or pick another model.")


def test_openrouter_stall_message_names_no_provider_setting(monkeypatch):
    orv = load("openrouter_vision")
    from test_audit_stability_text import KeepaliveResp
    monkeypatch.setattr(orv.requests.Session, "post", lambda *a, **k: KeepaliveResp())
    monkeypatch.setattr(orv, "STALL_LIMIT", 0.2)
    with pytest.raises(RuntimeError) as error:
        orv._request("a/b", "test-key", {}, "any provider")
    assert str(error.value).endswith("from a/b; try again, or pick another model")


# ---- L8
def test_llm_suite_too_large_names_the_setting():
    text = str(load("llm_suite_vision")._http_error(413, "", "m"))
    assert "64 MiB" in text and text.endswith("or set image_mode to 'one answer per image'.")


# ---- L9
def test_generate_text_says_what_an_answer_is_for():
    tip = load("generate_text").RulZGenerateText.OUTPUT_TOOLTIPS[0]
    assert "one for each image too when image_mode is 'one answer per image'" in tip
    assert "ordered by prompt, then image, then variation" in tip
    assert "run once per answer" in tip


# ---- L16
def test_labeled_grid_says_what_happens_to_labels_that_do_not_fit():
    ss = load("strength_sweep")
    assert ss._assign_labels(["a", "b", "c"], [0, 0], 1) == ["a", "b"]
    assert ss._assign_labels(["a"], [0, 0, 0], 2) == ["a", "", ""]
    assert ss._assign_labels(["a", "b"], [0, 0, 1, 1], 2) == ["a", "a", "b", "b"]
    tip = _tip(ss.NODE_CLASS_MAPPINGS["RulZLabeledGrid"], "labels")
    assert "one for each batch when a list of batches is connected" in tip
    assert "Extra ones are left out, and a picture without one stays blank." in tip
