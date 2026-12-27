"""Stability audit (agent C): Claude / OpenRouter / LLM Suite error handling, Random Prompt, pack __init__."""
import importlib
import os
import sys
import time
import types

import anthropic
import httpx2 as httpx
import pytest
import requests

from conftest import ROOT, load

cv = load("claude_vision")
orv = load("openrouter_vision")
ls = load("llm_suite_vision")
cache = load("llm_cache")
rps = load("random_prompt_selector")


class FakeStream:
    def __init__(self, final):
        self.final = final

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter([])

    def get_final_message(self):
        return self.final


def final(stop, text="partial answer"):
    content = [types.SimpleNamespace(type="text", text=text)] if text else []
    return types.SimpleNamespace(stop_reason=stop, model="claude-haiku-5-5",
                                 usage=types.SimpleNamespace(input_tokens=1, output_tokens=2), content=content)


def client_for(f):
    return types.SimpleNamespace(messages=types.SimpleNamespace(stream=lambda **k: f()))


def ask(f):
    return cv.ask_claude(client_for(f), "claude-haiku-5-5", "off", "", "hi", [], 100)


REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


class Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        raise self.exc

    def __exit__(self, *a):
        return False


# ---- C1
@pytest.mark.parametrize("stop", ["model_context_window_exceeded", "pause_turn"])
def test_c1_early_stop_is_noted_and_not_cached(dirs, monkeypatch, stop):
    """C1: a cut-off answer for another stop_reason gets a note and is never cached."""
    calls = []
    monkeypatch.setattr(cv, "_make_client", lambda key="": client_for(lambda: (calls.append(1), FakeStream(final(stop)))[1]))
    node = cv.RulZClaudeVision()
    args = dict(model=["claude-haiku-5-5"], thinking=["off"], system_prompt=[""], prompt=["hi"], max_tokens=[100],
                seed=[0], cache=["read and write"])
    r1 = node.ask(**args)
    assert f"stopped early: {stop}" in r1["ui"]["text"][0]
    node.ask(**args)
    assert len(calls) == 2


def test_c1_normal_end_turn_has_no_note():
    """C1: valid answers are unchanged."""
    _t, _th, status = ask(lambda: FakeStream(final("end_turn")))
    assert "stopped early" not in status and "no text" not in status


def test_c1_empty_answer_noted_and_not_cached():
    """C1: an empty answer at end_turn is noted and complete() refuses it."""
    _t, _th, status = ask(lambda: FakeStream(final("end_turn", text="")))
    assert "the model returned no text" in status
    assert not cache.complete("", status)
    assert not cache.complete("x", "foo  |  stopped early: pause_turn")
    assert cache.complete("x", "foo")


# ---- C3 / C4
def test_c3_claude_timeout_message():
    """C3: APITimeoutError says timed out, not 'could not reach'."""
    with pytest.raises(RuntimeError, match="timed out"):
        ask(lambda: Raises(anthropic.APITimeoutError(request=REQ)))


def test_c3_claude_connection_error_unchanged():
    with pytest.raises(RuntimeError, match="Could not reach the Claude API"):
        ask(lambda: Raises(anthropic.APIConnectionError(request=REQ)))


def test_c4_other_api_errors_become_runtime_error():
    """C4: APIResponseValidationError no longer escapes raw."""
    exc = anthropic.APIResponseValidationError(response=httpx.Response(200, request=REQ), body=None, message="bad shape")
    with pytest.raises(RuntimeError, match=r"failed \(APIResponseValidationError\)"):
        ask(lambda: Raises(exc))


def test_c4_specific_branches_keep_messages():
    resp = httpx.Response(429, request=REQ)
    with pytest.raises(RuntimeError, match="rate limiting"):
        ask(lambda: Raises(anthropic.RateLimitError("x", response=resp, body=None)))


# ---- C3 requests
def test_c3_openrouter_timeout_message():
    """C3: a read timeout says timed out; a connect timeout or a connection error says could not reach."""
    assert "timed out after" in str(orv._transport_error(requests.ReadTimeout(), "a/b"))
    for exc in (requests.ConnectTimeout(), requests.ConnectionError()):
        assert "Could not reach" in str(orv._transport_error(exc, "a/b"))


def test_c3_llm_suite_timeout_message():
    """C3: same for LLM Suite."""
    assert "timed out after" in str(ls._transport_error(requests.ReadTimeout(), "http://x", "m"))
    for exc in (requests.ConnectTimeout(), requests.ConnectionError()):
        assert "Lost the connection" in str(ls._transport_error(exc, "http://x", "m"))


# ---- C2
class KeepaliveResp:
    status_code = 200
    headers = {"Content-Type": "text/event-stream"}

    def iter_content(self, size):
        while True:
            time.sleep(0.01)
            yield b": OPENROUTER PROCESSING\n"

    def close(self):
        pass


def test_c2_keepalives_alone_give_up(monkeypatch):
    """C2: only keep-alive comments for STALL_LIMIT seconds ends the request with a clear message."""
    monkeypatch.setattr(orv.requests.Session, "post", lambda *a, **k: KeepaliveResp())
    monkeypatch.setattr(orv, "STALL_LIMIT", 0.2)
    with pytest.raises(RuntimeError, match="sent no answer for 0.2 s from a/b"):
        orv._request("a/b", "k", {}, "any provider")


def test_c2_answer_data_resets_the_limit(monkeypatch):
    """C2: real chunks keep the request alive even past the limit in total."""
    class Resp(KeepaliveResp):
        def iter_content(self, size):
            for _ in range(6):
                time.sleep(0.05)
                yield b": ping\n"
                yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n'
            yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
            yield b"data: [DONE]\n"
    monkeypatch.setattr(orv.requests.Session, "post", lambda *a, **k: Resp())
    monkeypatch.setattr(orv, "STALL_LIMIT", 0.2)
    assert "".join(orv._request("a/b", "k", {}, "any provider").text) == "xxxxxx"


# ---- C6
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_c6_status_line_survives_nonfinite_usage(bad):
    """C6: NaN/Infinity token counts no longer raise after the answer was paid for."""
    answer = types.SimpleNamespace(model="a/b", provider="p", usage={"prompt_tokens": bad, "completion_tokens": 3, "cost": 0.1})
    line = orv._status_line("a/b", answer, "off", [])
    assert "tokens" not in line and "a/b" in line


# ---- C5
def test_c5_missing_prompt_file(dirs):
    """C5: a deleted prompt file gives a clear ValueError, and IS_CHANGED does not raise."""
    with open(os.path.join(dirs["input"], "a.txt"), "w") as f:
        f.write("x\n")
    rps.RandomPromptSelector.IS_CHANGED("a.txt", 0)
    os.remove(os.path.join(dirs["input"], "a.txt"))
    rps.RandomPromptSelector.IS_CHANGED("a.txt", 0)
    with pytest.raises(ValueError, match="RulZ Random Prompt Selector: a.txt was not found in the input folder"):
        rps.RandomPromptSelector().select("a.txt", 0)


# ---- C7
def test_c7_module_without_mappings_is_skipped_only(tmp_path, monkeypatch, capsys):
    """C7: a module with no mappings is reported and skipped; the others still load."""
    pkg = tmp_path / "packx"
    pkg.mkdir()
    src = open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read()
    names = "(\"good\", \"bad\")"
    start = src.index("_MODULES = (")
    end = src.index(")\n", src.index("\"oftlora_loader\""))  + 2
    src = src[:start] + f"_MODULES = {names}\n" + src[end:]
    src = src.replace("    from . import image_browser  # noqa: F401", "    pass")
    (pkg / "__init__.py").write_text(src, encoding="utf-8")
    (pkg / "good.py").write_text("NODE_CLASS_MAPPINGS={'G':1}\nNODE_DISPLAY_NAME_MAPPINGS={'G':'g'}\n")
    (pkg / "bad.py").write_text("NODE_CLASS_MAPPINGS={'B':1}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        mod = importlib.import_module("packx")
        assert mod.NODE_CLASS_MAPPINGS == {"G": 1}
        assert "bad disabled" in capsys.readouterr().out
    finally:
        for k in [k for k in sys.modules if k == "packx" or k.startswith("packx.")]:
            del sys.modules[k]
