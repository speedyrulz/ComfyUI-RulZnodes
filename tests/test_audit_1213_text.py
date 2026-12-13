"""Regression tests for the text-node audit of 2026-12-13 (G1 to G4)."""
import random
import types

import pytest
import torch

from conftest import load

gt = load("generate_text")
rps = load("random_prompt_selector")


@pytest.fixture(autouse=True)
def _llama(monkeypatch):
    # ComfyUI's llama module is not installed here; the tests use no penalty
    monkeypatch.setattr(gt, "_llama", types.SimpleNamespace(penalty_active=lambda r, p: False), raising=False)


def _rows(stops=(5,)):
    transformer = types.SimpleNamespace(processed_probs=lambda logits, *a: (torch.softmax(logits, -1), None))
    return gt._Rows(transformer, [1], list(stops), 4, torch.device("cpu"), [[]])


def _call(rows):
    return rows(torch.zeros(1, 8), 1.0, 0, 1.0, 0.0, 1.0, [], None, do_sample=False)


def test_g1_rows_checks_for_cancel_every_step(monkeypatch):
    import comfy.model_management as mm

    class Cancelled(Exception):
        pass

    state = {"interrupted": False, "checks": 0}

    def check():
        state["checks"] += 1
        if state["interrupted"]:
            raise Cancelled()

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", check)
    rows = _rows()
    _call(rows)
    assert state["checks"] == 1
    state["interrupted"] = True
    with pytest.raises(Cancelled):
        _call(rows)


def test_g2_zero_repetition_penalty_is_an_error():
    node = gt.RulZGenerateText()
    with pytest.raises(ValueError, match="repetition_penalty"):
        node.generate(clip=[object()], prompt=["hi"], max_length=[4], sampling=["on"], temperature=[0.7],
                      top_k=[64], top_p=[0.95], min_p=[0.05], repetition_penalty=[0.0], presence_penalty=[0.0],
                      seed=[0], variations=[1], batch_size=[1])


def test_g4_empty_stop_list_is_a_clear_error():
    with pytest.raises(ValueError, match="no token that ends an answer"):
        _rows(stops=())


def _prompts(tmp_path, data):
    path = tmp_path / "p.txt"
    path.write_bytes(data)
    return rps._read_prompts(str(path))


TEXT = "first line\r\n\r\n  second line  \nthird line\n"
WANT = ["first line", "second line", "third line"]


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-8-sig"])
def test_g3_bom_files_are_decoded(tmp_path, encoding):
    data = TEXT.encode(encoding)
    if encoding in ("utf-16-le", "utf-16-be"):
        data = (b"\xff\xfe" if encoding == "utf-16-le" else b"\xfe\xff") + data
    got = _prompts(tmp_path, data)
    assert got == WANT
    assert not any("\x00" in line or "﻿" in line for line in got)


def test_g3_plain_utf8_pick_is_unchanged(tmp_path):
    lines = [f"line {i} é" for i in range(7)]
    data = ("\n\n".join(lines) + "\n").encode("utf-8")
    got = _prompts(tmp_path, data)
    assert got == lines
    for seed in range(5):
        assert random.Random(seed).choice(got) == random.Random(seed).choice(lines)
