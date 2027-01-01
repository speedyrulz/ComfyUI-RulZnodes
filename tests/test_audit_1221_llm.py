"""2026-12-21 audit: the LLM nodes (timeouts, stored keys, Claude images, the answer cache)."""
import base64
import io
import socket
import threading
import time

import numpy as np
import pytest
import requests
import torch
from PIL import Image

from conftest import load

cache = load("llm_cache")


# ---------------------------------------------------------------- a read timeout while the answer streams
@pytest.fixture
def stalled_stream():
    """A local server that sends the headers and one line of a streamed answer, then goes quiet."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = server.accept()
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n")
            line = b'data: {"choices": []}\n\n'
            conn.sendall(b"%x\r\n%s\r\n" % (len(line), line))
            stop.wait(10)  # the model "thinks" longer than the read timeout

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}/"
    stop.set()
    server.close()


def _stream_error(url):
    with requests.get(url, stream=True, timeout=(5, 0.3)) as resp:
        try:
            for _ in resp.iter_lines():
                pass
        except requests.RequestException as e:
            return e
    raise AssertionError("the stalled stream did not time out")


def test_a_stream_that_stalls_is_reported_as_a_timeout_not_as_unreachable(stalled_stream):
    exc = _stream_error(stalled_stream)
    # What requests really raises here: not ReadTimeout, a ConnectionError around urllib3's ReadTimeoutError.
    assert not isinstance(exc, requests.ReadTimeout) and isinstance(exc, requests.ConnectionError)
    openrouter = load("openrouter_vision")
    suite = load("llm_suite_vision")
    assert openrouter.is_read_timeout(exc)
    assert "did not answer" in str(openrouter._transport_error(exc, "m"))
    assert "did not answer" in str(suite._transport_error(exc, "http://127.0.0.1:1234", "m"))


def test_a_refused_connection_is_still_unreachable():
    openrouter = load("openrouter_vision")
    exc = requests.ConnectionError("refused")
    assert not openrouter.is_read_timeout(exc)
    assert "Could not reach" in str(openrouter._transport_error(exc, "m"))
    assert openrouter.is_read_timeout(requests.ReadTimeout())


# ---------------------------------------------------------------- Claude: the key and the images
def test_claude_key_with_a_space_or_line_break_is_refused_clearly(monkeypatch):
    claude = load("claude_vision")
    made = []
    fake = type("anthropic", (), {"Anthropic": lambda **kw: made.append(kw) or "client"})
    monkeypatch.setattr(claude, "_import_anthropic", lambda: fake)
    for bad in ("sk-ant-abc def", "sk-ant-abc\n", "sk-ant-ab\u00e9c"):
        monkeypatch.setattr(claude, "_resolve_key", lambda widget_key="", k=bad: k)
        with pytest.raises(RuntimeError, match="cannot be sent") as info:
            claude._make_client()
        assert bad.strip() not in str(info.value)  # the message never shows the key
    monkeypatch.setattr(claude, "_resolve_key", lambda widget_key="": "sk-ant-good")
    assert claude._make_client() == "client" and made == [{"api_key": "sk-ant-good"}]


def _decoded(block):
    return Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))


def test_png_under_the_cap_is_the_same_file_as_before():
    claude = load("claude_vision")
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 80, 3), dtype=np.uint8))
    plain = io.BytesIO()
    image.save(plain, format="PNG")
    assert claude._png(image, 10_000_000) == base64.b64encode(plain.getvalue()).decode()
    assert claude._png(image) == claude._png(image, 10_000_000)


def test_png_over_the_cap_stops_early_and_falls_back_to_jpeg(monkeypatch):
    claude = load("claude_vision")
    noise = Image.fromarray(np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    assert claude._png(noise, 20_000) is None  # noise does not compress: far over 20 kB
    monkeypatch.setattr(claude, "MAX_IMAGE_B64", 20_000)
    block = claude.encode_image(torch.rand(1, 300, 300, 3)[0])
    assert block["source"]["media_type"] == "image/jpeg"
    assert len(block["source"]["data"]) <= 20_000


def test_more_than_20_images_are_sent_at_most_3000_px(monkeypatch):
    claude = load("claude_vision")
    sent = []
    monkeypatch.setattr(claude, "_make_client", lambda key="": object())
    monkeypatch.setattr(claude, "ask_claude", lambda c, m, l, s, p, blocks, t: sent.append(blocks) or ("x", "", "s"))

    def ask(frames):
        sent.clear()
        claude.RulZClaudeVision().ask(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""], prompt=["a"],
                                      max_tokens=[100], seed=[0], image=[frames])
        return [max(_decoded(b).size) for b in sent[0]]

    monkeypatch.setattr(claude, "MANY_IMAGES_EDGE", 30)  # the same rule, at a size a test can afford
    big = torch.rand(1, 40, 50, 3)
    assert ask(big.expand(20, -1, -1, -1)) == [50] * 20  # 20 images: the normal edge limit
    assert ask(big.expand(21, -1, -1, -1)) == [30] * 21  # 21 images: the smaller one


# ---------------------------------------------------------------- the answer cache hashes each frame once per run
def test_frame_digest_is_the_same_for_every_layout():
    frame = torch.rand(5, 7, 3)
    assert cache.frame_digest(frame) == cache.frame_digest(frame.clone())
    assert cache.frame_digest(frame.transpose(0, 1).contiguous().transpose(0, 1)) == cache.frame_digest(frame)
    half = frame.to(torch.bfloat16)
    assert cache.frame_digest(half) == cache.frame_digest(half.clone())
    assert cache.frame_digest(torch.zeros(0, 4, 3)) == cache.frame_digest(torch.zeros(0, 4, 3))
    assert cache.frame_digest(frame) != cache.frame_digest(frame + 1e-3)


def test_run_digests_hash_a_frame_once_and_match_frame_digest(monkeypatch):
    calls = []
    real = cache.frame_digest
    monkeypatch.setattr(cache, "frame_digest", lambda f: calls.append(1) or real(f))
    digest = cache.run_digests()
    image = torch.rand(2, 6, 6, 3)
    keys = [cache.make_key("n", [image[0]], digest=digest, prompt=p) for p in "abcd"]
    assert len(calls) == 1
    assert keys[0] == cache.make_key("n", [image[0]], prompt="a")  # the same key as without the memo
    cache.make_key("n", [image[1]], digest=digest, prompt="a")
    assert len(calls) == 3  # the other frame is hashed on its own (and the plain make_key above once)


def test_one_image_many_prompts_is_hashed_once_per_run(monkeypatch, dirs):
    claude = load("claude_vision")
    calls = []
    real = cache.frame_digest
    monkeypatch.setattr(cache, "frame_digest", lambda f: calls.append(1) or real(f))
    monkeypatch.setattr(claude, "_make_client", lambda key="": object())
    monkeypatch.setattr(claude, "ask_claude", lambda *a: ("x", "", "s"))
    claude.RulZClaudeVision().ask(model=["claude-opus-5-5"], thinking=["low"], system_prompt=[""],
                                  prompt=["a", "b", "c", "d", "e"], max_tokens=[100], seed=[0],
                                  image=[torch.rand(1, 8, 8, 3)], cache=["read and write"])
    assert len(calls) == 1


def test_a_4k_frame_is_hashed_without_a_full_copy():
    frame = torch.rand(2160, 3840, 3)
    started = time.perf_counter()
    for _ in range(3):
        cache.frame_digest(frame)
    assert (time.perf_counter() - started) / 3 < 1.0  # about 0.08 s here; tobytes() added a 95 MB copy
