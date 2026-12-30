"""Audit 2026-12-17 pass 2: the answer cache trims to a low-water mark, a cached LLM Suite run makes no request,
vision check or placement call (it still lists the models: the loaded model is part of the key), and one image is
encoded once per run."""
import os

import pytest
import torch

from conftest import load

cache = load("llm_cache")


@pytest.fixture
def store(dirs):
    return os.path.join(dirs["user"], "rulznodes", "llm_cache")


def _files(store):
    return [os.path.join(d, n) for d, _, ns in os.walk(store) for n in ns if n.endswith(".json")]


def _walk_counter(monkeypatch):
    walks, real = [], os.walk
    monkeypatch.setattr(cache.os, "walk", lambda *a, **k: (walks.append(1), real(*a, **k))[1])
    return walks


def _put(i, text="x" * 500):
    cache.put(f"{i:02x}{i:060x}", text, "", "s")


# ---------------------------------------------------------------- 1. cache trim
def test_full_cache_does_not_walk_on_every_put(store, monkeypatch):
    monkeypatch.setattr(cache, "_known", None)
    monkeypatch.setattr(cache, "MAX_BYTES", 20000)
    walks = _walk_counter(monkeypatch)
    for i in range(300):
        _put(i)
    assert len(walks) < 300 / 3  # was one walk per put once full (267 of 300)
    assert sum(os.path.getsize(p) for p in _files(store)) <= 20000


def test_trim_goes_below_the_limit_and_drops_the_oldest(store, monkeypatch):
    monkeypatch.setattr(cache, "_known", None)
    monkeypatch.setattr(cache, "MAX_BYTES", 5000)
    for i in range(20):
        _put(i)
        os.utime(cache._path(f"{i:02x}{i:060x}"), (1000 + i, 1000 + i))
    # the put that crossed the limit trimmed to 90%, oldest first: the newest survive, the first are gone
    kept = [i for i in range(20) if os.path.exists(cache._path(f"{i:02x}{i:060x}"))]
    assert kept and kept == sorted(kept) and kept[-1] == 19 and 0 not in kept
    assert sum(os.path.getsize(p) for p in _files(store)) <= 5000 * cache.TRIM_TO + 1000


def test_refresh_overwrite_does_not_inflate_the_count(store, monkeypatch):
    monkeypatch.setattr(cache, "_known", None)
    monkeypatch.setattr(cache, "MAX_BYTES", 10_000)
    walks = _walk_counter(monkeypatch)
    _put(1)
    size = os.path.getsize(cache._path(f"{1:02x}{1:060x}"))
    for _ in range(50):  # refresh mode: the same key again and again
        _put(1)
    assert 50 * size > 10_000  # the old arithmetic would have counted past the limit
    assert len(walks) == 1  # only the first put counted the folder
    assert abs(cache._known[1] - size) < 10  # the one file, not 51 of them


# ---------------------------------------------------------------- 2. LLM Suite: no HTTP on a fully cached run
def _suite(monkeypatch, calls):
    mod = load("llm_suite_vision")
    loaded = {"id": "qwen", "path": "a/qwen.gguf"}
    monkeypatch.setattr(mod, "_checked_key", lambda widget_key="": "")
    monkeypatch.setattr(mod, "list_models", lambda base, key: [loaded])
    monkeypatch.setattr(mod, "pick_model", lambda models, wanted: models[0])
    monkeypatch.setattr(mod, "_sent_id", lambda entry: entry["path"])
    monkeypatch.setattr(mod, "_check_vision", lambda *a: calls.append("vision"))
    monkeypatch.setattr(mod, "where_it_runs", lambda base, key, entry: calls.append("where") or ("GPU 1", None))
    monkeypatch.setattr(mod, "ask_llm_suite", lambda *a: calls.append("ask") or ("x", "", "qwen | 5 tok/s"))
    return mod


def _suite_kw(**over):
    kw = dict(model=["loaded model"], thinking=["model default"], system_prompt=[""], prompt=["a", "b", "c"],
              max_tokens=[100], temperature=[-1.0], seed=[0], cache=["read and write"])
    kw.update(over)
    return kw


def test_llm_suite_cached_run_makes_no_server_calls(store, monkeypatch):
    calls = []
    mod = _suite(monkeypatch, calls)
    image = torch.rand(1, 8, 8, 3)
    mod.RulZLLMSuiteVision().ask(**_suite_kw(image=[image]))
    assert calls.count("ask") == 3 and calls.count("where") == 1 and calls.count("vision") == 1  # once per run
    calls.clear()
    out = mod.RulZLLMSuiteVision().ask(**_suite_kw(image=[image]))
    assert calls == []  # all from the cache: not even _check_vision / where_it_runs
    assert out["ui"]["text"][0].count(cache.CACHED_NOTE) == 3


def test_llm_suite_partial_hit_checks_once_and_only_when_it_sends(store, monkeypatch):
    calls = []
    mod = _suite(monkeypatch, calls)
    mod.RulZLLMSuiteVision().ask(**_suite_kw(prompt=["a"]))
    assert calls == ["where", "ask"]  # no images: no vision check
    calls.clear()
    mod.RulZLLMSuiteVision().ask(**_suite_kw(prompt=["a", "b", "c"]))
    assert calls == ["where", "ask", "ask"]  # one setup for two misses


# ---------------------------------------------------------------- 3. one encode per image per run
def _encode_spy(mod, monkeypatch):
    seen = []
    monkeypatch.setattr(mod, "encode_image", lambda frame: seen.append(1) or {"img": float(frame.sum())})
    return seen


def _claude(monkeypatch):
    mod = load("claude_vision")
    sent = []
    monkeypatch.setattr(mod, "_make_client", lambda key="": object())
    monkeypatch.setattr(mod, "ask_claude", lambda c, m, l, s, p, blocks, t: sent.append(blocks) or ("x", "", "s"))
    kw = dict(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["a", "b", "c", "d"],
              max_tokens=[100], seed=[0])
    return mod, sent, lambda **o: mod.RulZClaudeVision().ask(**{**kw, **o})


def _openrouter(monkeypatch):
    mod = load("openrouter_vision")
    sent = []
    monkeypatch.setattr(mod, "_checked_key", lambda widget_key="": "k")
    monkeypatch.setattr(mod, "get_models", lambda **k: None)
    monkeypatch.setattr(mod, "_meta_for", lambda model: None)
    monkeypatch.setattr(mod, "ask_openrouter", lambda m, meta, k, l, s, p, blocks, *a: sent.append(blocks) or ("x", "", "s"))
    kw = dict(model=["openai/gpt-x"], thinking=["low"], system_prompt=[""], prompt=["a", "b", "c", "d"],
              max_tokens=[100], temperature=[-1.0], seed=[0])
    return mod, sent, lambda **o: mod.RulZOpenRouterVision().ask(**{**kw, **o})


def _suite_node(monkeypatch):
    mod = _suite(monkeypatch, [])
    sent = []
    monkeypatch.setattr(mod, "ask_llm_suite", lambda b, s, m, k, l, sy, p, blocks, *a: sent.append(blocks) or ("x", "", "s"))
    return mod, sent, lambda **o: mod.RulZLLMSuiteVision().ask(**_suite_kw(**{"prompt": ["a", "b", "c", "d"], **o}))


@pytest.mark.parametrize("make", [_claude, _openrouter, _suite_node])
def test_one_image_many_prompts_is_encoded_once(make, monkeypatch):
    mod, sent, ask = make(monkeypatch)
    seen = _encode_spy(mod, monkeypatch)
    ask(image=[torch.rand(1, 8, 8, 3)])
    assert len(seen) == 1 and len(sent) == 4
    assert all(blocks == sent[0] for blocks in sent)  # the identical blocks go out each time


@pytest.mark.parametrize("make", [_claude, _openrouter, _suite_node])
def test_different_images_are_encoded_separately(make, monkeypatch):
    mod, sent, ask = make(monkeypatch)
    seen = _encode_spy(mod, monkeypatch)
    ask(image=[torch.rand(2, 8, 8, 3)], image_mode=[mod.IMAGE_MODES[1]], prompt=["a"])
    assert len(seen) == 2 and sent[0] != sent[1]


def test_first_put_evicts_nothing_under_the_limit(store, monkeypatch):
    # The low-water trim is only for a cache that went over the limit, never for the first count of a process.
    monkeypatch.setattr(cache, "MAX_BYTES", 10_000)
    i = 0
    while sum(os.path.getsize(p) for p in _files(store)) < 9_300:  # over the 90% mark, under the limit
        _put(i)
        i += 1
    before = len(_files(store))
    assert sum(os.path.getsize(p) for p in _files(store)) < 10_000 - 100
    monkeypatch.setattr(cache, "_known", None)  # a restart
    _put(200, "y")
    assert len(_files(store)) == before + 1
