"""Answer cache for the RulZ vision nodes (Claude, Grok, OpenRouter, LLM Suite).

With `cache` = "read and write", an answer is stored on disk under a key made of every
setting that is sent (model, thinking, prompts, max tokens, temperature, seed, ...) and
the pixels of every image, and the same request later gets the stored answer without
being sent: nothing is billed. "refresh" sends the request anyway and replaces what was
stored. Only complete answers are stored: an error, a refusal or a cancelled request
raises before it gets here, and a reply cut off at max_tokens or without text is not
stored.

Files: ComfyUI/user/rulznodes/llm_cache/<2 hex>/<key>.json, oldest dropped past MAX_BYTES.
"""
import hashlib
import json
import os
import tempfile
import threading
import time

import numpy as np

import folder_paths

CACHE_MODES = ["off", "read and write", "refresh"]
CACHE_TOOLTIP = (
    "off: always ask. read and write: an identical request (same model, settings, prompts, seed and "
    "images) gets the stored answer without being sent, so it costs nothing; new answers are stored. "
    "Set the seed's 'control after generate' to fixed for this: a new seed makes a new request. "
    "refresh: always ask and replace the stored answer. Stored in ComfyUI/user/rulznodes/llm_cache."
)
CACHED_NOTE = "from cache: nothing sent"
MAX_BYTES = 200 * 1024 * 1024
TRIM_TO = 0.9  # past MAX_BYTES, put() trims to this share of it, so the next walk is about a tenth of the limit away
KEY_VERSION = 1
_lock = threading.Lock()
# (cache folder, bytes in it): counted by the last _trim, plus what put() wrote since. put() walks
# the folder again only when this says the limit is reached, not after every answer it stores.
_known = None


def cache_dir():
    return os.path.join(folder_paths.get_user_directory(), "rulznodes", "llm_cache")


def frame_digest(frame):
    """SHA-256 of one image's pixels (shape and values), as sent."""
    array = frame.detach().float().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(repr(tuple(array.shape)).encode())
    h.update(array.reshape(-1).view(np.uint8))  # the pixels as they are: tobytes() would copy the whole frame first
    return h.hexdigest()


def run_digests():
    """A frame_digest for one run that hashes each frame once. A list of prompts over one image looks the
    image up once per prompt; a 4K frame takes a tenth of a second to hash. Frames are told apart as
    claude_vision.run_encoder does: the jobs hold every frame for the whole run, so a key cannot be reused by
    another tensor. Use a new one for every run."""
    seen = {}

    def digest(frame):
        key = (frame.data_ptr(), tuple(frame.shape), tuple(frame.stride()), frame.dtype, str(frame.device))
        if key not in seen:
            seen[key] = frame_digest(frame)
        return seen[key]
    return digest


def make_key(node, frames=(), digest=None, **fields):
    """The key of one request: the node, every field that is sent, and each image's digest (made by `digest`,
    frame_digest by default)."""
    digest = digest or frame_digest
    payload = {"v": KEY_VERSION, "node": node, "fields": fields, "images": [digest(f) for f in frames]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _path(key):
    return os.path.join(cache_dir(), key[:2], key + ".json")


def get(key):
    """The stored (text, thinking, status), or None."""
    path = _path(key)
    try:
        with open(path, "r", encoding="utf-8") as f:
            entry = json.load(f)
        text, thinking, status = entry["text"], entry["thinking"], entry["status"]
        if not all(isinstance(x, str) for x in (text, thinking, status)):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        os.utime(path)  # recently used: dropped last when the cache is trimmed
    except OSError:
        pass
    return text, thinking, status


def complete(text, status):
    """Whether an answer may be stored: it has text and was not cut off or stopped early."""
    status = str(status or "")
    return bool(str(text or "").strip()) and "cut off at max_tokens" not in status and "stopped early:" not in status


def _trim(limit=None):
    """Drop the least recently used answers until the folder holds at most `limit` bytes; returns its size."""
    limit = MAX_BYTES if limit is None else limit
    files = []
    for folder, _dirs, names in os.walk(cache_dir()):
        for name in names:
            if name.endswith(".json"):
                path = os.path.join(folder, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, path))
    total = sum(size for _, size, _ in files)
    for _mtime, size, path in sorted(files):
        if total <= limit:
            break
        try:
            os.remove(path)
            total -= size
        except OSError:
            pass
    return total


def put(key, text, thinking, status):
    """Store an answer. A failure to write only costs the cache, never the run."""
    global _known
    path = _path(key)
    tmp = None
    try:
        with _lock:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                replaced = os.path.getsize(path)  # a refresh overwrites: its old bytes are not extra
            except OSError:
                replaced = 0
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"text": text, "thinking": thinking, "status": status, "saved": time.time()}, f)
            os.replace(tmp, path)
            tmp = None
            folder, written = cache_dir(), os.path.getsize(path) - replaced
            if _known is None or _known[0] != folder:
                _known = (folder, _trim())  # first count: evict only what is over the limit
            elif _known[1] + written > MAX_BYTES:
                _known = (folder, _trim(int(MAX_BYTES * TRIM_TO)))
            else:
                _known = (folder, _known[1] + written)
    except OSError as e:
        print(f"[RulZnodes] could not store an answer in the cache: {e}")
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass


def cached_call(mode, node, frames, fields, call, digest=None):
    """Run `call()` -> (text, thinking, status) through the cache according to `mode`. `digest`: a
    run_digests() function shared by the requests of one run, so a repeated frame is hashed once."""
    if mode not in ("read and write", "refresh"):
        return call()
    key = make_key(node, frames, digest=digest, **fields)
    if mode == "read and write":
        hit = get(key)
        if hit is not None:
            text, thinking, status = hit
            return text, thinking, f"{status}  |  {CACHED_NOTE}"
    text, thinking, status = call()
    if complete(text, status):
        put(key, text, thinking, status)
    return text, thinking, status
