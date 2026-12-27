"""Small pieces shared by the RulZ vision nodes (Claude, Grok, OpenRouter, LLM Suite)."""
import codecs
import contextlib
import io
import socket
import threading
import time

import requests
from requests.adapters import HTTPAdapter

EMPTY_BATCH_NOTE = "the connected image batch is empty: no image was sent"


def read_key_file(path):
    """The first non-empty line of a key file, or '' when there is none or it cannot be read.

    PowerShell 5.1 writes UTF-16 with `>`: that is told apart by its byte order mark. Bytes that are not valid
    text come back as U+FFFD, so the key is refused later as not sendable instead of raising a codec error here.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(65536)
    except OSError:
        return ""
    utf16 = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    text = raw.decode("utf-16" if utf16 else "utf-8-sig", errors="replace")
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def check_not_empty(node, jobs):
    """Refuse a run with a job (text, system, images, ...) that has neither text nor images, and say which one it is."""
    for i, job in enumerate(jobs, start=1):
        if not job[0] and not job[2]:
            where = f" for request {i} of {len(jobs)}. Fill in or remove that item of the list." if len(jobs) > 1 else "."
            raise ValueError(f"{node} needs a prompt or an image: both are empty{where}")


def add_note(status, note):
    """`status` with one more part at its end."""
    return f"{status}  |  {note}" if status else note


@contextlib.contextmanager
def request_number(index, total, cache_mode):
    """Around request `index` (from 0) of a run of `total`: a RuntimeError in it says which request failed and what
    happens to the answers before it. Cancel (not a RuntimeError) and a run of one request pass unchanged."""
    try:
        yield
    except RuntimeError as e:
        if total < 2:
            raise
        text, kept = str(e), ""
        if index and cache_mode in ("read and write", "refresh"):
            again = "set cache to 'read and write' and run" if cache_mode == "refresh" else "run"
            kept = (f" The finished answers before it are in the cache: {again} again with the same seed to send only "
                    f"the rest.")
        elif index:
            kept = (" The answers before it are lost, and running again asks for them again. With cache on 'read and "
                    "write' and a fixed seed, the finished answers of a run that fails are kept.")
        if kept and not text.endswith((".", "!", "?")):
            text += "."
        raise RuntimeError(f"Request {index + 1} of {total} failed: {text}{kept}") from e


class ModelList:
    """The ids of a model dropdown, fetched in a background thread.

    ComfyUI asks for the dropdown on its event loop, so a slow or dead network must not hold it: the first `get`
    waits until the fetch has run for `wait` seconds (not at all when it was started that long ago) and later ones
    do not wait. A list that arrives late is kept for the next caller.
    A failed fetch is tried again after `retry` seconds; a good list is kept for the whole run.
    `fetch` returns the list of ids (an empty one counts as a failure) and handles its own errors or raises.
    """

    def __init__(self, fetch, wait=3.0, retry=300.0):
        self.fetch, self.wait, self.retry = fetch, wait, retry
        self._lock = threading.Lock()
        self._ids = self._inflight = None
        self._again = False  # the first node list came while an older fetch ran: if that fails, no pause after it
        self._waited, self._started, self._next_try = False, 0.0, 0.0

    def _run(self, done):
        ids = None
        try:
            ids = list(self.fetch() or []) or None
        except Exception:  # the caller's fetch logs what it wants to say
            pass
        finally:
            with self._lock:
                self._ids, self._inflight = ids, None
                if ids is None:
                    self._next_try = time.monotonic() + (0 if self._again else self.retry)
                self._again = False
            done.set()

    def get(self, wait=None):
        """The fetched ids, or None while there are none."""
        with self._lock:
            # The fetch at import may have failed because the network was not up yet: the first node list tries again.
            first = wait is None and not self._waited
            self._again = self._again or (first and self._inflight is not None)
            if self._ids is None and self._inflight is None and (first or time.monotonic() >= self._next_try):
                self._inflight, self._started = threading.Event(), time.monotonic()
                threading.Thread(target=self._run, args=(self._inflight,), daemon=True).start()
            event = self._inflight
            if self._waited and wait is None:
                event = None
            self._waited = self._waited or wait is None
        if event is not None:
            event.wait(max(0.0, self._started + self.wait - time.monotonic()) if wait is None else wait)
        with self._lock:
            return list(self._ids) if self._ids is not None else None


class _WatchedAdapter(HTTPAdapter):
    """requests' own adapter, which also tells a StopSignal about every connection it opens."""

    def __init__(self, stop):
        self._stop = stop
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self._watch(self.poolmanager)

    def proxy_manager_for(self, proxy, **kwargs):
        manager = super().proxy_manager_for(proxy, **kwargs)
        self._watch(manager)
        return manager

    def _watch(self, manager):
        stop = self._stop

        def watched(pool):
            class Connection(pool.ConnectionCls):
                def connect(self):
                    super().connect()
                    stop.connected(self.sock)
            return type(pool.__name__, (pool,), {"ConnectionCls": Connection})

        manager.pool_classes_by_scheme = {scheme: watched(pool)
                                          for scheme, pool in manager.pool_classes_by_scheme.items()}


class StopSignal(threading.Event):
    """The stop signal of one streamed request, shared by the node and its worker thread.

    Setting it also ends the connection, whatever the worker waits for: the upload, the first byte or the next line.
    The server sees that at once and can stop working, and the worker lets go of the images in the request. A flag
    alone is only noticed when the next byte arrives or the read timeout ends the wait, many minutes later.
    """

    def __init__(self):
        super().__init__()
        self._sock = None

    def post(self, session, url, headers, data, timeout):
        """POST the bytes `data` with `session` and return the response, to be read as a stream."""
        for prefix in ("http://", "https://"):
            session.mount(prefix, _WatchedAdapter(self))
        with session:
            # The body goes as a file, a new one for every attempt: it is then sent in small pieces, each with the
            # connect timeout for itself. Bytes are sent in one go, which that timeout cuts off on a slow upload.
            return session.post(url, data=io.BytesIO(data), headers=headers, stream=True, timeout=timeout,
                                allow_redirects=False)

    def connected(self, sock):
        """Called by the worker thread for each new connection."""
        self._sock = sock
        if self.is_set():
            self._disconnect()

    def set(self):
        super().set()
        self._disconnect()

    def _disconnect(self):
        sock = getattr(self._sock, "socket", self._sock)  # TLS made by urllib3 itself keeps the socket inside
        try:
            # Not sock.shutdown(): on a TLS socket that switches the encryption off first, and an upload running in
            # the worker could then send a piece of the request as plain text.
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        except (OSError, TypeError):  # already closed, or never connected
            pass


def read_lines(response):
    """The lines of a streamed response as bytes without their line ends, each as soon as it has arrived.

    requests' iter_lines copies the whole unfinished line again for every piece that comes in, which takes seconds
    for a line of a few megabytes. The pieces stay small: a reply that is not chunked is only handed over once a
    piece is full, so big ones would hold back short events.
    """
    pieces = []
    for chunk in response.iter_content(256):
        *ended, rest = chunk.split(b"\n")
        for piece in ended:
            yield b"".join([*pieces, piece]).rstrip(b"\r")
            pieces = []
        if rest:
            pieces.append(rest)
    if pieces:
        yield b"".join(pieces).rstrip(b"\r")
