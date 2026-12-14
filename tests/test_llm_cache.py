"""The answer cache of the vision nodes (llm_cache.py) and its use in the three nodes."""
import os

import pytest
import torch

from conftest import load

cache = load("llm_cache")


@pytest.fixture
def store(dirs):
    return os.path.join(dirs["user"], "rulznodes", "llm_cache")


def _counter(answer="an answer", status="model | 10 tokens"):
    calls = []

    def call():
        calls.append(1)
        return answer, "some thinking", status
    return call, calls


FIELDS = dict(model="m", thinking="low", system="", prompt="hi", max_tokens=100, seed=1)


# ---------------------------------------------------------------- the cache itself
def test_off_always_calls_and_stores_nothing(store):
    call, calls = _counter()
    for _ in range(2):
        assert cache.cached_call("off", "n", [], FIELDS, call)[0] == "an answer"
    assert len(calls) == 2 and not os.path.exists(store)


def test_read_and_write_hits_on_the_second_call(store):
    call, calls = _counter()
    first = cache.cached_call("read and write", "n", [], FIELDS, call)
    second = cache.cached_call("read and write", "n", [], FIELDS, call)
    assert len(calls) == 1
    assert first == ("an answer", "some thinking", "model | 10 tokens")
    assert second[:2] == first[:2] and second[2] == "model | 10 tokens  |  " + cache.CACHED_NOTE


def test_refresh_calls_and_replaces(store):
    old, _ = _counter("old")
    new, calls = _counter("new")
    cache.cached_call("read and write", "n", [], FIELDS, old)
    assert cache.cached_call("refresh", "n", [], FIELDS, new)[0] == "new"
    assert cache.cached_call("read and write", "n", [], FIELDS, new)[0] == "new"
    assert len(calls) == 1


@pytest.mark.parametrize("change", [
    {"model": "other"}, {"thinking": "high"}, {"system": "be brief"}, {"prompt": "hello"},
    {"max_tokens": 101}, {"seed": 2}, {"temperature": 0.5},
])
def test_any_field_change_misses(store, change):
    call, calls = _counter()
    cache.cached_call("read and write", "n", [], FIELDS, call)
    cache.cached_call("read and write", "n", [], {**FIELDS, **change}, call)
    assert len(calls) == 2


def test_node_and_images_are_part_of_the_key(store):
    call, calls = _counter()
    a, b = torch.zeros(4, 4, 3), torch.zeros(4, 4, 3)
    b[0, 0, 0] = 1e-3
    cache.cached_call("read and write", "claude", [a], FIELDS, call)
    cache.cached_call("read and write", "claude", [a.clone()], FIELDS, call)  # same pixels: hit
    assert len(calls) == 1
    cache.cached_call("read and write", "claude", [b], FIELDS, call)  # one pixel differs
    cache.cached_call("read and write", "openrouter", [a], FIELDS, call)  # another node
    cache.cached_call("read and write", "claude", [a, a], FIELDS, call)  # two images
    cache.cached_call("read and write", "claude", [], FIELDS, call)  # none
    assert len(calls) == 5


@pytest.mark.parametrize("answer,status", [
    ("partial", "m | cut off at max_tokens"),
    ("", "m | the model returned no text"),
    ("   ", "m"),
])
def test_incomplete_answers_are_not_stored(store, answer, status):
    call, calls = _counter(answer, status)
    cache.cached_call("read and write", "n", [], FIELDS, call)
    cache.cached_call("read and write", "n", [], FIELDS, call)
    assert len(calls) == 2


def test_errors_are_not_stored(store):
    def boom():
        raise RuntimeError("refused")
    with pytest.raises(RuntimeError):
        cache.cached_call("read and write", "n", [], FIELDS, boom)
    call, calls = _counter()
    cache.cached_call("read and write", "n", [], FIELDS, call)
    assert len(calls) == 1


def test_damaged_entry_is_a_miss(store):
    call, calls = _counter()
    cache.cached_call("read and write", "n", [], FIELDS, call)
    key = cache.make_key("n", [], **FIELDS)
    with open(os.path.join(store, key[:2], key + ".json"), "w") as f:
        f.write("{not json")
    cache.cached_call("read and write", "n", [], FIELDS, call)
    assert len(calls) == 2


def test_trim_drops_the_oldest(store, monkeypatch):
    call, _ = _counter("x" * 1000)
    for seed in range(5):
        cache.cached_call("read and write", "n", [], {**FIELDS, "seed": seed}, call)
        path = cache._path(cache.make_key("n", [], **{**FIELDS, "seed": seed}))
        os.utime(path, (1000 + seed, 1000 + seed))
    cache._trim(limit=3500)
    kept = [s for s in range(5) if os.path.exists(cache._path(cache.make_key("n", [], **{**FIELDS, "seed": s})))]
    assert kept == [2, 3, 4]


def test_unwritable_cache_does_not_fail_the_run(store, monkeypatch):
    monkeypatch.setattr(cache.tempfile, "mkstemp", lambda **k: (_ for _ in ()).throw(PermissionError("read-only")))
    call, calls = _counter()
    assert cache.cached_call("read and write", "n", [], FIELDS, call)[0] == "an answer"


# ---------------------------------------------------------------- the nodes
def test_claude_node_uses_the_cache_and_needs_no_key_on_a_hit(store, monkeypatch):
    mod = load("claude_vision")
    sent, clients = [], []
    monkeypatch.setattr(mod, "_make_client", lambda key="": clients.append(1) or object())
    monkeypatch.setattr(mod, "ask_claude", lambda client, model, level, system, prompt, blocks, tokens:
                        sent.append(prompt) or (f"answer to {prompt}", "", f"{model} | effort {level}"))
    node = mod.RulZClaudeVision()
    kw = dict(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["a", "b"],
              max_tokens=[100], seed=[0], cache=["read and write"])
    first = node.ask(**kw)
    assert first["result"][0] == ["answer to a", "answer to b"] and sent == ["a", "b"]
    clients.clear()
    second = node.ask(**{**kw, "prompt": ["a", "b", "c"]})
    assert second["result"][0] == ["answer to a", "answer to b", "answer to c"]
    assert sent == ["a", "b", "c"]  # only the new prompt was sent
    assert second["ui"]["text"][0].count(cache.CACHED_NOTE) == 2
    assert len(clients) == 1
    clients.clear()
    node.ask(**kw)
    assert clients == []  # everything from the cache: no client, no key needed


def test_claude_default_is_off(store, monkeypatch):
    mod = load("claude_vision")
    sent = []
    monkeypatch.setattr(mod, "_make_client", lambda key="": object())
    monkeypatch.setattr(mod, "ask_claude", lambda *a: sent.append(1) or ("x", "", "s"))
    kw = dict(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["a"], max_tokens=[100], seed=[0])
    mod.RulZClaudeVision().ask(**kw)
    mod.RulZClaudeVision().ask(**kw)
    assert len(sent) == 2 and not os.path.exists(store)


def test_claude_per_image_answers_are_cached_per_image(store, monkeypatch):
    mod = load("claude_vision")
    sent = []
    monkeypatch.setattr(mod, "_make_client", lambda key="": object())
    monkeypatch.setattr(mod, "encode_image", lambda frame: float(frame.sum()))
    monkeypatch.setattr(mod, "ask_claude", lambda c, m, l, s, p, blocks, t: sent.append(blocks) or (str(blocks), "", "s"))
    images = torch.stack([torch.full((4, 4, 3), v) for v in (0.1, 0.2)])
    kw = dict(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["what?"], max_tokens=[100],
              seed=[0], image=[images], image_mode=[mod.IMAGE_MODES[1]], cache=["read and write"])
    mod.RulZClaudeVision().ask(**kw)
    more = torch.cat([images, torch.full((1, 4, 4, 3), 0.3)])
    mod.RulZClaudeVision().ask(**{**kw, "image": [more]})
    assert len(sent) == 3


def test_openrouter_node_cache_key_includes_temperature_and_policy(store, monkeypatch):
    mod = load("openrouter_vision")
    sent = []
    monkeypatch.setattr(mod, "_checked_key", lambda widget_key="": "k")
    monkeypatch.setattr(mod, "get_models", lambda **k: None)
    monkeypatch.setattr(mod, "_meta_for", lambda model: None)
    monkeypatch.setattr(mod, "ask_openrouter", lambda *a: sent.append(a) or ("x", "", "m | $0.01"))
    base = dict(model=["openai/gpt-x"], thinking=["low"], system_prompt=[""], prompt=["a"], max_tokens=[100],
                temperature=[-1.0], seed=[0], cache=["read and write"])
    node = mod.RulZOpenRouterVision()
    node.ask(**base)
    out = node.ask(**base)
    assert len(sent) == 1 and cache.CACHED_NOTE in out["ui"]["text"][0]
    node.ask(**{**base, "temperature": [0.7]})
    node.ask(**{**base, "data_policy": [mod.DATA_POLICIES[0]]})
    assert len(sent) == 3


def test_llm_suite_node_keys_on_the_loaded_model(store, monkeypatch):
    mod = load("llm_suite_vision")
    sent, loaded = [], {"id": "qwen", "path": "a/qwen.gguf"}
    monkeypatch.setattr(mod, "_checked_key", lambda widget_key="": "")
    monkeypatch.setattr(mod, "list_models", lambda base, key: [loaded])
    monkeypatch.setattr(mod, "pick_model", lambda models, wanted: models[0])
    monkeypatch.setattr(mod, "_sent_id", lambda entry: entry["path"])
    monkeypatch.setattr(mod, "where_it_runs", lambda base, key, entry: ("GPU 1", None))
    monkeypatch.setattr(mod, "ask_llm_suite", lambda *a: sent.append(a[1]) or ("x", "", "qwen | 5 tok/s"))
    kw = dict(model=["loaded model"], thinking=["model default"], system_prompt=[""], prompt=["a"], max_tokens=[100],
              temperature=[-1.0], seed=[0], cache=["read and write"])
    node = mod.RulZLLMSuiteVision()
    node.ask(**kw)
    node.ask(**kw)
    assert sent == ["a/qwen.gguf"]
    loaded["path"] = "b/other.gguf"  # another model loaded under the same dropdown choice
    node.ask(**kw)
    assert sent == ["a/qwen.gguf", "b/other.gguf"]
