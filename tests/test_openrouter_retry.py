"""When RulZ OpenRouter Vision and RulZ Grok Vision send a request again: rate limits that say when they end, and
errors that arrive inside a reply that already began. Servers and clocks are fakes."""
import json
import threading
import time
import types
from email.utils import formatdate

import pytest

from conftest import load

orv = load("openrouter_vision")
gv = load("grok_vision")
NOW = 1_800_000_000.0  # the server's clock
DATE = formatdate(NOW, usegmt=True)
LIMIT_TEXT = b'{"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-min."}}'


class Reply:
    def __init__(self, status=200, headers=None, body=b"", events=()):
        self.status_code, self.closed = status, False
        self.headers = {"Content-Type": "text/event-stream" if status == 200 else "application/json", **(headers or {})}
        self.data = body + b"".join(b"data: %s\n\n" % json.dumps(event).encode() for event in events)

    def iter_content(self, size):
        yield self.data

    def close(self):
        self.closed = True


def limited(seconds, **headers):
    return Reply(429, {"Date": DATE, "X-RateLimit-Limit": "20", "X-RateLimit-Remaining": "0",
                       "X-RateLimit-Reset": str(int((NOW + seconds) * 1000)), **headers}, LIMIT_TEXT)


def chunk(content="", finish=None, **extra):
    return {"choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": finish}], **extra}


def failed(code=502):
    return chunk(finish="error", error={"code": code, "message": "Provider returned error"})


def answered(text="a cat"):
    return Reply(events=[chunk(text), chunk(finish="stop")])


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """A request that slips past the fakes ends at a closed port of this PC."""
    for module in (orv, gv):
        monkeypatch.setattr(module, "BASE_URL", "http://127.0.0.1:9")


@pytest.fixture
def server(monkeypatch):
    """Answers POSTs from `replies`. `waits` are the pauses before a retry, which take no time here."""
    state = types.SimpleNamespace(replies=[], sent=0, waits=[])
    real_wait = threading.Event.wait

    def request(_session, method, url, **kwargs):
        state.sent += 1
        return state.replies.pop(0)

    def wait(self, timeout=None):
        if timeout is not None and timeout >= 1:
            state.waits.append(timeout)
            return self.is_set()
        return real_wait(self, timeout)

    monkeypatch.setattr(orv.requests.Session, "request", request)
    monkeypatch.setattr(threading.Event, "wait", wait)
    return state


def ask():
    return "".join(orv._request("p/model:free", "test-key", {}, "any provider").text)


def test_waits_until_the_rate_limit_ends(server):
    server.replies = [limited(52), answered()]
    assert ask() == "a cat" and server.sent == 2
    assert server.waits == [pytest.approx(52.5)]


def test_the_wait_does_not_depend_on_this_pcs_clock(server, monkeypatch):
    monkeypatch.setattr(orv.time, "time", lambda: NOW - 9999)
    server.replies = [limited(40), answered()]
    assert ask() == "a cat" and server.waits == [pytest.approx(40.5)]


def test_without_a_date_the_clock_of_this_pc_counts(server):
    reply = limited(0)
    del reply.headers["Date"]
    reply.headers["X-RateLimit-Reset"] = str(int((time.time() + 30) * 1000))
    server.replies = [reply, answered()]
    assert ask() == "a cat" and server.waits == [pytest.approx(30.5, abs=2)]


def test_retry_after_comes_first(server):
    server.replies = [limited(52, **{"Retry-After": "60"}), answered()]
    assert ask() == "a cat" and server.waits == [60.0]


@pytest.mark.parametrize("seconds,when", [(600, "10 minutes"), (5 * 3600, "5 hours")])
def test_a_long_limit_is_an_error_at_once_that_says_when_it_ends(server, seconds, when):
    server.replies = [limited(seconds)]
    with pytest.raises(RuntimeError, match=f"free-models-per-min.*ends in about {when}"):
        ask()
    assert server.sent == 1 and server.waits == []


@pytest.mark.parametrize("headers", [{"X-RateLimit-Remaining": "7"}, {"X-RateLimit-Reset": "soon"},
                                     {"X-RateLimit-Reset": "0"}, {"X-RateLimit-Reset": "nan"}])
def test_a_reset_time_that_says_nothing_leaves_the_usual_waits(server, headers):
    server.replies = [limited(52, **headers), limited(52, **headers), answered()]
    assert ask() == "a cat" and server.waits == list(orv.RETRY_WAITS)


def test_cancel_works_during_the_wait(monkeypatch):
    class Cancelled(BaseException):
        pass

    monkeypatch.setattr(orv.requests.Session, "request", lambda *args, **kwargs: limited(52))
    end = time.monotonic() + 0.3

    def check():
        if time.monotonic() > end:
            raise Cancelled()
    monkeypatch.setattr(orv.comfy.model_management, "throw_exception_if_processing_interrupted", check)
    started, before = time.monotonic(), set(threading.enumerate())
    with pytest.raises(Cancelled):
        ask()
    for thread in set(threading.enumerate()) - before:
        thread.join(2)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("code", [408, 429, 502, 503])
def test_an_error_inside_the_stream_is_retried_before_any_text(server, code):
    first = Reply(events=[chunk(), failed(code)])  # the chunk before it holds only the role
    server.replies = [first, answered()]
    assert ask() == "a cat" and server.sent == 2 and first.closed
    assert server.waits == [orv.RETRY_WAITS[0]]


def test_errors_inside_the_stream_are_retried_twice_at_most(server):
    server.replies = [Reply(502), Reply(events=[failed()]), Reply(events=[failed()]), answered()]
    with pytest.raises(RuntimeError, match="Provider returned error"):
        ask()
    assert server.sent == 3


@pytest.mark.parametrize("before", [
    chunk("a c"), {"choices": [{"delta": {"reasoning": "Hmm"}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"cost": 0.01}}], ids=["text", "thinking", "end", "cost"])
def test_no_retry_once_some_of_the_answer_came(server, before):
    server.replies = [Reply(events=[before, failed()]), answered()]
    with pytest.raises(RuntimeError, match="Provider returned error"):
        ask()
    assert server.sent == 1


@pytest.mark.parametrize("code", [400, 403, "server_error", None])
def test_other_errors_inside_the_stream_are_not_retried(server, code):
    server.replies = [Reply(events=[failed(code)]), answered()]
    with pytest.raises(RuntimeError, match="Provider returned error"):
        ask()
    assert server.sent == 1


def test_grok_says_when_a_long_limit_ends_and_does_not_retry_events(server):
    server.replies = [Reply(429, {"Retry-After": "3600"}, b'{"error": "too many requests"}')]
    with pytest.raises(RuntimeError, match="too many requests.*ends in about 60 minutes"):
        gv._request("grok-4.7", "test-key", {})
    assert server.sent == 1
    server.replies = [Reply(events=[{"type": "error", "error": {"code": 502, "message": "bad gateway"}}])]
    with pytest.raises(RuntimeError):
        gv._request("grok-4.7", "test-key", {})
    assert server.sent == 2
