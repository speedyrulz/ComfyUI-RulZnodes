"""RulZ Random Prompt Selector: sequential mode, wildcards and the index/total outputs."""
import os
import random

import pytest

from conftest import load


@pytest.fixture
def rps(dirs):
    return load("random_prompt_selector")


def _write(dirs, rel, lines):
    path = os.path.join(dirs["input"], rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _run(rps, file="p.txt", seed=0, **kw):
    return rps.RandomPromptSelector().select(file, seed, **kw)["result"]


LINES = [f"prompt number {i}" for i in range(13)]


def test_defaults_pick_the_same_line_as_before(rps, dirs):
    # Earlier versions returned random.Random(seed).choice(prompts); defaults must not change that.
    _write(dirs, "p.txt", LINES)
    for seed in list(range(50)) + [2**32 + 7, 0xFFFFFFFFFFFFFFFF]:
        prompt, index, total = _run(rps, seed=seed)
        assert prompt == random.Random(seed).choice(LINES)
        assert LINES[index] == prompt and total == len(LINES)


def test_old_workflows_without_the_new_inputs_still_run(rps, dirs):
    _write(dirs, "p.txt", LINES)
    out = rps.RandomPromptSelector().select("p.txt", 3)
    assert out["result"][0] == random.Random(3).choice(LINES)
    assert out["ui"]["text"] == [f"prompt {out['result'][1] + 1} of 13"]


def test_shape_new_inputs_and_outputs_are_last(rps):
    cls = rps.RandomPromptSelector
    assert list(cls.INPUT_TYPES()["required"]) == ["prompt_file", "seed"]
    assert list(cls.INPUT_TYPES()["optional"]) == ["mode", "wildcards"]
    assert cls.RETURN_NAMES == ("prompt", "index", "total")
    assert cls.RETURN_TYPES == ("STRING", "INT", "INT")


def test_sequential_walks_the_lines_and_wraps(rps, dirs):
    _write(dirs, "p.txt", ["a", "b", "c"])
    got = [_run(rps, seed=s, mode="sequential")[:2] for s in range(7)]
    assert got == [("a", 0), ("b", 1), ("c", 2), ("a", 0), ("b", 1), ("c", 2), ("a", 0)]


def test_choices_nested_and_braces_without_bar_untouched(rps):
    for seed in range(30):
        text = rps.expand("a {red|blue|{green|teal}} car {keep me} {|shiny}", random.Random(seed))
        assert text.startswith("a ") and "{keep me}" in text
        colour = text.split()[1]
        assert colour in ("red", "blue", "green", "teal")
        assert "|" not in text and text.count("{") == 1


def test_choices_reach_every_option(rps):
    seen = {rps.expand("{x|y|z}", random.Random(s)) for s in range(60)}
    assert seen == {"x", "y", "z"}


def test_wildcards_from_wildcards_folder_then_input(rps, dirs):
    _write(dirs, "wildcards/colour.txt", ["crimson"])
    _write(dirs, "colour.txt", ["should not be used"])
    _write(dirs, "animal.txt", ["fox"])
    _write(dirs, "wildcards/warm/tones.txt", ["amber"])
    text = rps.expand("__colour__ __animal__ in __warm/tones__ light", random.Random(0))
    assert text == "crimson fox in amber light"


def test_wildcard_contents_are_expanded_too(rps, dirs):
    _write(dirs, "wildcards/scene.txt", ["a {big|small} __animal__"])
    _write(dirs, "wildcards/animal.txt", ["cat"])
    text = rps.expand("__scene__", random.Random(1))
    assert text in ("a big cat", "a small cat")


def test_same_seed_same_expansion_and_it_differs_across_seeds(rps, dirs):
    _write(dirs, "wildcards/w.txt", [str(i) for i in range(50)])
    _write(dirs, "p.txt", ["__w__ {a|b|c|d}"])
    one = _run(rps, seed=5, wildcards=True)[0]
    assert one == _run(rps, seed=5, wildcards=True)[0]
    assert len({_run(rps, seed=s, wildcards=True)[0] for s in range(20)}) > 5


def test_wildcards_off_leaves_text_alone(rps, dirs):
    _write(dirs, "p.txt", ["__w__ {a|b}"])
    assert _run(rps)[0] == "__w__ {a|b}"


def test_missing_wildcard_names_it(rps, dirs):
    with pytest.raises(ValueError, match="__nope__"):
        rps.expand("__nope__", random.Random(0))


def test_empty_wildcard_file_is_an_error(rps, dirs):
    _write(dirs, "wildcards/empty.txt", ["", "  "])
    with pytest.raises(ValueError, match="no lines"):
        rps.expand("__empty__", random.Random(0))


def test_self_referencing_wildcard_stops(rps, dirs):
    _write(dirs, "wildcards/loop.txt", ["again __loop__"])
    with pytest.raises(ValueError, match="levels"):
        rps.expand("__loop__", random.Random(0))


def test_wildcard_cannot_leave_the_input_folder(rps, dirs, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rps.expand("__../secret__", random.Random(0))
    with pytest.raises(ValueError):
        rps.expand("__../../secret__", random.Random(0))


def test_spaces_next_to_underscores_are_not_a_wildcard(rps):
    assert rps.expand("photo __ of __ cat", random.Random(0)) == "photo __ of __ cat"


def test_is_changed_follows_wildcard_files_only_when_on(rps, dirs):
    cls = rps.RandomPromptSelector
    _write(dirs, "p.txt", ["__w__"])
    _write(dirs, "wildcards/w.txt", ["one"])
    off = cls.IS_CHANGED("p.txt", 0)
    on = cls.IS_CHANGED("p.txt", 0, "random", True)
    _write(dirs, "wildcards/w.txt", ["two"])
    assert cls.IS_CHANGED("p.txt", 0) == off
    assert cls.IS_CHANGED("p.txt", 0, "random", True) != on


def test_a_connected_file_name_cannot_leave_the_input_folder(rps, dirs, tmp_path):
    (tmp_path / "secret.txt").write_text("SECRET")
    (tmp_path / "input2").mkdir()
    (tmp_path / "input2" / "a.txt").write_text("SECRET")
    _write(dirs, "key.pem", ["SECRET"])
    for name in (str(tmp_path / "secret.txt"), "../secret.txt", "x/../../secret.txt", "../input2/a.txt", "key.pem", "", None):
        with pytest.raises(ValueError, match="not found in the input folder|no prompt file is selected"):
            _run(rps, file=name)
        assert rps.RandomPromptSelector.IS_CHANGED(name, 0) != rps.RandomPromptSelector.IS_CHANGED(name, 0)


def test_a_connected_file_name_inside_the_input_folder_works(rps, dirs):
    _write(dirs, "sub/s.txt", ["hello"])
    for name in ("sub/s.txt", os.path.join(dirs["input"], "sub", "s.txt")):
        assert _run(rps, file=name)[0] == "hello"
