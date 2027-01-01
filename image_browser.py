"""Backend for the RulZ Image Browser sidebar tab (web/image_browser.js).

Four routes: list a directory, search it and its subfolders for images, serve a JPEG
thumbnail of one image, and copy the picked images into ComfyUI's input folder so
RulZ Load Image Batch (HEIC) can load them the same way it loads dropped files. Only
image files are ever read or copied.

A browser on this PC can open any folder. ComfyUI has no login, so anyone else who can reach it (--listen, a tunnel)
gets only ComfyUI's input, output and temp folders and those named in RULZ_IMAGE_BROWSER_FOLDERS.
"""
import asyncio
import functools
import hashlib
import io
import ipaddress
import os
import shutil
import string
import tempfile
import threading
import time
from collections import OrderedDict, deque
from urllib.parse import urlsplit

from aiohttp import web
from PIL import Image

import folder_paths
from server import PromptServer

from . import load_image_batch as _load_image_batch
from . import image_utils as _image_utils
from .image_utils import exif_turn, hash_file, image_extensions, to_float_rgb
from .load_image_batch import _natural_key

THUMB_SIZE = 384
# Behind transparent images: a grey on which black and white art show up equally well.
THUMB_BACKGROUND = (118, 118, 118)
_THUMB_CACHE_MAX = 512
_thumb_cache = OrderedDict()  # (path, mtime) -> jpeg bytes
_thumb_lock = threading.Lock()
# Picking a free name in the input folder and copying to it is one step, so two
# imports of different files with the same name can't both pick "photo (1).jpg".
_import_lock = threading.Lock()

# A subfolder search stops at this many images or after this long, so a search of a
# whole drive or a slow network share answers in time and the pane stays usable.
SEARCH_MAX_RESULTS = 2000
SEARCH_SECONDS = 10.0
_SEARCH_LIMITS = ("since", "before", "min_size", "max_size")
# One running search per pane: a new one (the next word typed) stops the one before.
_SEARCH_CLIENTS = 32
_searches = OrderedDict()  # pane id -> threading.Event that stops its running search
_search_lock = threading.Lock()
# Windows reparse tag of a junction (stat.IO_REPARSE_TAG_MOUNT_POINT).
_JUNCTION_TAG = 0xA0000003

# Folders that other devices may open too, separated like PATH (";" on Windows, ":" elsewhere). "*" is every folder.
FOLDERS_ENV = "RULZ_IMAGE_BROWSER_FOLDERS"
# Added by proxies and tunnels, whose requests otherwise look as if they came from this PC.
_PROXY_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "Via", "CF-Connecting-IP",
                  "Tailscale-User-Login")

routes = PromptServer.instance.routes


def _ip(text):
    """An IP address, with an IPv4 one written as IPv6 made plain, or None."""
    try:
        ip = ipaddress.ip_address(str(text).split("%", 1)[0])
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def _host(netloc):
    """The IP address in a Host such as localhost:8188, or None for any other name: that could be a website whose DNS
    points here."""
    try:
        name = urlsplit(f"//{netloc}").hostname or ""
    except ValueError:
        return None
    return _ip("127.0.0.1" if name == "localhost" else name)


def _from_this_pc(request):
    """Whether the request comes from a page of ComfyUI opened on the PC that runs it. When in doubt: no."""
    headers = request.headers
    if any(name in headers for name in _PROXY_HEADERS):
        return False
    if headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
        return False
    netloc = headers.get("Host", "").lower()
    host = _host(netloc)
    if host is None:
        return False
    # The page that asks must be ComfyUI's own, not one that another address or port serves.
    pages = [headers[name] for name in ("Origin", "Referer") if name in headers]
    try:
        if any(urlsplit(page).netloc.lower() != netloc for page in pages):
            return False
    except ValueError:
        return False
    transport = request.transport
    peer = transport.get_extra_info("peername") if transport is not None else None
    own = transport.get_extra_info("sockname") if transport is not None else None
    if not isinstance(peer, tuple) or not isinstance(own, tuple):
        return False
    peer, own = _ip(peer[0]), _ip(own[0])
    if peer is None:
        return False
    if host.is_loopback:
        return peer.is_loopback
    # This PC, opened by its network address, or by 0.0.0.0, the link ComfyUI prints with --listen. Browsers do not
    # send Sec-Fetch-Site to those, so only the page's own address tells that no other website asks.
    return bool(pages) and (peer == own == host or (peer.is_loopback and host.is_unspecified))


def _allowed_folders(request):
    """The folders this request may use, or None for all of them."""
    if _from_this_pc(request):
        return None
    extra = [part.strip() for part in os.environ.get(FOLDERS_ENV, "").split(os.pathsep)]
    if "*" in extra:
        return None
    own = [folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory()]
    return list(dict.fromkeys(path for path in map(_clean_path, own + extra) if path))


def _allowed(path, folders):
    """Whether `path` is in one of `folders`. By name only, so nothing on the disk or network is touched for a path
    that is refused. Links inside those folders were put there by the owner and are followed."""
    if folders is None:
        return True
    path = os.path.normcase(path)
    for folder in folders:
        folder = os.path.normcase(folder)
        try:
            if os.path.commonpath([folder, path]) == folder:
                return True
        except ValueError:  # another drive
            pass
    return False


def _check_allowed(path, folders):
    if not _allowed(path, folders):
        raise PermissionError("Only the PC that runs ComfyUI can open this folder. To allow it for other devices, add "
                              f"it to {FOLDERS_ENV} there and restart ComfyUI.")


def _is_image(name, extensions=None):
    return os.path.splitext(name)[1].lower() in (extensions or image_extensions())


def _clean_path(raw):
    """Path as typed -> absolute. Accepts ~ and the quotes Windows "Copy as path" adds."""
    raw = (raw or "").strip().strip("\"'").strip()
    if not raw:
        return ""
    return os.path.abspath(os.path.expanduser(raw))


def _roots():
    if os.name == "nt":
        drives = [f"{letter}:\\" for letter in string.ascii_uppercase]
        return [d for d in drives if os.path.exists(d)]
    return ["/"]


def _scan(path):
    """Listing for the pane. An empty path lists the drives (Windows) or "/"."""
    if not path:
        if os.name != "nt":
            path = "/"
        else:
            return {
                "path": "",
                "parent": None,
                "dirs": [{"name": d, "path": d} for d in _roots()],
                "images": [],
            }

    dirs, images = [], []
    unreadable = 0
    extensions = image_extensions()  # once per listing, not once per file
    with os.scandir(path) as entries:
        for entry in entries:
            name = entry.name
            # Dot folders and Windows system folders ($RECYCLE.BIN, ...).
            if name.startswith((".", "$")):
                continue
            try:
                is_dir = entry.is_dir()
                if not is_dir and not (_is_image(name, extensions) and entry.is_file()):
                    continue
                name.encode("utf-8")
                if is_dir:
                    dirs.append({"name": name, "path": entry.path})
                else:
                    stat = entry.stat()
                    images.append(
                        {
                            "name": name,
                            "path": entry.path,
                            "mtime": int(stat.st_mtime),
                            "size": stat.st_size,
                        }
                    )
            except UnicodeEncodeError:
                # A name with bytes that are not UTF-8 (on Linux, mostly from an old zip file). The
                # browser cannot send such a name back, so the pane says how many it leaves out.
                unreadable += 1
            except OSError:
                continue  # unreadable entry (broken link, no permission)

    dirs.sort(key=lambda d: _natural_key(d["name"]))
    images.sort(key=lambda i: _natural_key(i["name"]))

    parent = os.path.dirname(path)
    if parent == path:  # a drive root or "/"
        parent = "" if os.name == "nt" else None
    return {"path": path, "parent": parent, "dirs": dirs, "images": images, "unreadable": unreadable}


def _to_rgb(img):
    """RGB for the JPEG. Transparent areas get a grey background: the colour stored under them is
    usually black, which would make black art on transparency a solid black tile."""
    if img.mode not in ("RGBA", "LA", "PA") and "transparency" not in img.info:
        return img.convert("RGB")
    img = img.convert("RGBA")
    flat = Image.new("RGB", img.size, THUMB_BACKGROUND)
    flat.paste(img, mask=img.getchannel("A"))
    return flat


def search_terms(query):
    """The words of a search, lower case. A name matches when it contains every word."""
    return [word for word in (query or "").lower().split() if word]


def _is_link(entry):
    """True for a folder entry that leads to another folder: a symlink, or on Windows
    a junction. The search does not go into them, so a link back up the tree can't
    loop it (Windows user folders have junctions such as "Application Data" that
    point at their own parent)."""
    if entry.is_symlink():
        return True
    is_junction = getattr(entry, "is_junction", None)  # Python 3.12+
    if is_junction is not None:
        return is_junction()
    return getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0) == _JUNCTION_TAG


def _search(path, terms=(), since=None, before=None, min_size=None, max_size=None, stop=None,
            max_results=SEARCH_MAX_RESULTS, seconds=SEARCH_SECONDS):
    """Images in `path` and its subfolders whose path below `path` ("2024/trip/a.jpg")
    contains every word in `terms`, modified at `since` or later and before `before`
    (whole seconds), and of at least `min_size` and less than `max_size` bytes. A
    limit of None is no limit. Folders nearest the top are read first, so a search
    that stops early (at `max_results` images or after `seconds`) has the closest
    ones; "stopped" says why it stopped. Returns None when `stop` is set: a newer
    search of the same pane took over."""
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    deadline = time.monotonic() + seconds
    extensions = image_extensions()  # once per search, not once per file
    found, folders, skipped, unreadable, stopped = [], 0, 0, 0, None
    queue = deque([(path, "")])
    while queue and stopped is None:
        if stop is not None and stop.is_set():
            return None
        if time.monotonic() >= deadline:
            stopped = "time"
            break
        folder, prefix = queue.popleft()
        try:
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            if not prefix:  # the folder searched, not one of its subfolders
                raise
            skipped += 1  # no permission, or gone since its parent was read
            continue
        folders += 1
        subfolders = []
        for n, entry in enumerate(entries):
            if n % 1024 == 1023:  # a folder with many thousands of files
                if stop is not None and stop.is_set():
                    return None
                if time.monotonic() >= deadline:
                    stopped = "time"
                    break
            name = entry.name
            # Dot files and folders, and Windows system folders ($RECYCLE.BIN, ...).
            if name.startswith((".", "$")):
                continue
            try:
                # Without following links: one can lead to a network folder that is slow, gone, or none of this
                # request's business.
                if entry.is_dir(follow_symlinks=False):
                    if not _is_link(entry):
                        name.encode("utf-8")
                        subfolders.append(entry)
                    continue
                if not _is_image(name, extensions):
                    continue
                rel = prefix + name
                if terms and not all(term in rel.lower() for term in terms):
                    continue
                if not entry.is_file():
                    continue
                name.encode("utf-8")
                info = entry.stat()
            except UnicodeEncodeError:
                unreadable += 1  # as in _scan: the pane cannot send such a name back
                continue
            except OSError:
                continue  # unreadable entry (broken link, no permission)
            mtime, size = int(info.st_mtime), info.st_size
            if ((since is not None and mtime < since) or (before is not None and mtime >= before)
                    or (min_size is not None and size < min_size)
                    or (max_size is not None and size >= max_size)):
                continue
            if len(found) == max_results:
                stopped = "results"
                break
            found.append({"name": name, "path": entry.path, "rel": rel, "mtime": mtime, "size": size})
        subfolders.sort(key=lambda e: _natural_key(e.name))
        queue.extend((e.path, prefix + e.name + "/") for e in subfolders)
    return {"path": path, "images": found, "stopped": stopped, "folders": folders, "skipped": skipped,
            "unreadable": unreadable, "max_results": max_results, "seconds": seconds}


def _start_search(client):
    """A stop flag for a new search of the pane `client`. A search of the same pane
    that is still running is stopped: its answer would be thrown away anyway."""
    stop = threading.Event()
    if client:
        with _search_lock:
            previous = _searches.pop(client, None)
            if previous is not None:
                previous.set()
            _searches[client] = stop
            while len(_searches) > _SEARCH_CLIENTS:
                _searches.popitem(last=False)
    return stop


def _end_search(client, stop):
    stop.set()  # also stops the walk when the request was cancelled (the pane went away)
    if client:
        with _search_lock:
            if _searches.get(client) is stop:
                del _searches[client]


def _make_thumb(path):
    key = (path, os.path.getmtime(path))
    with _thumb_lock:
        data = _thumb_cache.get(key)
        if data is not None:
            _thumb_cache.move_to_end(key)
            return data

    with Image.open(path) as img:
        # JPEGs can decode straight to a smaller size, which is much faster.
        img.draft("RGB", (THUMB_SIZE, THUMB_SIZE))
        # Turn the small thumbnail, not the picture: exif_transpose() decodes and
        # copies the whole image first, twice the memory of a 48 MP photo.
        turn = exif_turn(img)
        if img.mode.startswith("I;16"):  # 16-bit greyscale: thumbnail() can't resize these modes
            img = img.convert("I")
        img.thumbnail((THUMB_SIZE, THUMB_SIZE))
        if turn is not None:
            img = img.transpose(turn)
        if img.mode.startswith("I") or img.mode == "F":  # 16-bit or float greyscale; convert("RGB") would clip it
            img = Image.fromarray((to_float_rgb(img) * 255.0).astype("uint8"))
        else:
            img = _to_rgb(img)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
    data = buf.getvalue()

    with _thumb_lock:
        _thumb_cache[key] = data
        while len(_thumb_cache) > _THUMB_CACHE_MAX:
            _thumb_cache.popitem(last=False)
    return data


def _sha256(path):
    return hash_file(hashlib.sha256(), path).digest()


def _import_one(src, input_dir, folders=None):
    """Make `src` loadable by the Load Image nodes; returns its name relative to the
    input folder. Mirrors ComfyUI's upload: a file that is already there with the
    same content is reused, a different file with the same name gets " (n)"."""
    src = _clean_path(src)
    _check_allowed(src, folders)
    if (src and os.path.splitext(src)[1].lower() in _image_utils.HEIF_EXTENSIONS
            and not _image_utils.HEIF_AVAILABLE and os.path.isfile(src)):
        raise RuntimeError(_image_utils.HEIF_HELP)
    if src and _is_image(src) and not os.path.isfile(src):
        raise FileNotFoundError("the file is no longer there. Press Refresh.")
    if not src or not _is_image(src):
        raise FileNotFoundError(f"not an image file: {src}")
    # copy2 follows links, so a link named x.png must lead to an image file too.
    if not _is_image(os.path.realpath(src)):
        raise FileNotFoundError(f"not an image file: {src}")

    try:
        inside = os.path.commonpath([input_dir, src]) == input_dir
    except ValueError:  # different drives
        inside = False
    if inside:
        return os.path.relpath(src, input_dir).replace(os.sep, "/")

    stem, ext = os.path.splitext(os.path.basename(src))
    dest = os.path.join(input_dir, stem + ext)
    n = 1
    source_hash = None
    with _import_lock:
        while os.path.exists(dest):
            if os.path.isfile(dest) and os.path.getsize(src) == os.path.getsize(dest):
                if source_hash is None:
                    source_hash = _sha256(src)
                if source_hash == _sha256(dest):
                    return os.path.basename(dest)
            dest = os.path.join(input_dir, f"{stem} ({n}){ext}")
            n += 1
        fd, tmp = tempfile.mkstemp(prefix=".rulz-import-", suffix=".tmp", dir=input_dir)
        try:
            os.close(fd)
            shutil.copy2(src, tmp)
            os.replace(tmp, dest)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    return os.path.basename(dest)


def _import_all(paths, folders=None):
    try:
        input_dir = os.path.abspath(folder_paths.get_input_directory())
        os.makedirs(input_dir, exist_ok=True)
    except OSError as e:
        return {"files": [], "errors": [str(e)], "failed": list(paths)}
    files, errors, failed = [], [], []
    for src in paths:
        try:
            files.append(_import_one(src, input_dir, folders))
        except Exception as e:
            errors.append(f"{os.path.basename(str(src))}: {e}")
            failed.append(src)
    result = {"files": files, "errors": errors}
    if failed:
        result["failed"] = failed  # the source paths, so the pane can keep them selected
    return result


def _error(status, message):
    return web.json_response({"error": message}, status=status)


def _cross_site(request):
    """True for a request that a page on another site made. ComfyUI refuses those
    itself unless it runs with --enable-cors-header; these routes can read any
    folder on the PC, so they refuse them always. Browsers send this header to localhost
    and https addresses only; at a network address _from_this_pc limits such a page to
    the folders other devices may open. The pane's own requests are same-origin."""
    return request.headers.get("Sec-Fetch-Site", "").lower() == "cross-site"


def _query_path(request):
    """The ?path= of a request, cleaned, or None when it can't be a path (a null
    byte: ~ expansion raises ValueError on one, except on Windows)."""
    typed = request.rel_url.query.get("path", "")
    try:
        return None if "\0" in typed else _clean_path(typed)
    except ValueError:
        return None


# Every filesystem call, existence checks included, runs in the executor: on an
# unreachable network path or a sleeping NAS one can block for the SMB timeout,
# and on the event loop that would stall the whole ComfyUI server.
def _list(path, typed="", folders=None):
    """The listing of `path`. `typed` is the text it was cleaned from, for a folder whose own name
    ends in a space or a quote."""
    if folders is not None and not path:  # where the others start, in place of the drives
        dirs = [{"name": folder, "path": folder} for folder in folders if os.path.isdir(folder)]
        return {"path": "", "parent": None, "dirs": dirs, "images": [], "limited": True}
    _check_allowed(path, folders)
    path = _load_image_batch._typed_folder(typed) or path
    _check_allowed(path, folders)
    if path and os.path.isfile(path):  # only after the check: others must not learn what files are elsewhere
        raise NotADirectoryError(path)
    if path and not os.path.isdir(path):
        raise FileNotFoundError(path)
    listing = _scan(path)
    if folders is not None and not _allowed(listing["parent"] or "", folders):
        listing["parent"] = ""
    return listing


def _thumb(path):
    if not os.path.isfile(path):
        return None
    return _make_thumb(path)


def _folder_error(e, path):
    """The answer for a folder that could not be listed or searched."""
    if isinstance(e, FileNotFoundError):
        return _error(404, f"Folder not found: {path}. Check the path.")
    if isinstance(e, NotADirectoryError):
        return _error(404, f"That is a file, not a folder: {path}. Type the folder it is in.")
    if isinstance(e, PermissionError):
        # One from the system has a number; the other is _check_allowed's.
        return _error(403, f"No permission to read: {path}" if e.errno else str(e))
    return _error(500, f"Could not read {path}: {e}")


@routes.get("/rulz/image_browser/list")
async def list_directory(request):
    if _cross_site(request):
        return _error(403, "Cross-site requests are not allowed")
    path = _query_path(request)
    if path is None:
        return _error(400, "Invalid folder path")
    try:
        loop = asyncio.get_running_loop()
        return web.json_response(await loop.run_in_executor(None, _list, path, request.rel_url.query.get("path", ""),
                                                          _allowed_folders(request)))
    except OSError as e:
        return _folder_error(e, path)


def _whole_number(query, name):
    """A whole number >= 0 from the query string, None when it is not there; anything
    else raises ValueError."""
    raw = query.get(name, "")
    if raw == "":
        return None
    value = int(raw)
    if value < 0:
        raise ValueError(name)
    return value


def _search_typed(typed, path, terms, folders=None, **limits):
    """_search, for a folder whose own name may end in a space or a quote, and that this request may open (see _list).
    What it finds is below that folder, because it does not follow links."""
    _check_allowed(path, folders)
    path = _load_image_batch._typed_folder(typed) or path
    _check_allowed(path, folders)
    return _search(path, terms, **limits)


@routes.get("/rulz/image_browser/search")
async def search_images(request):
    if _cross_site(request):
        return _error(403, "Cross-site requests are not allowed")
    path = _query_path(request)
    if path is None:
        return _error(400, "Invalid folder path")
    if not path:
        return _error(400, "Open a folder to search it")
    query = request.rel_url.query
    try:
        limits = {name: _whole_number(query, name) for name in _SEARCH_LIMITS}
    except ValueError:
        return _error(400, "Invalid search filter")
    terms = search_terms(query.get("q", "")[:200])
    client = query.get("client", "")[:64]
    stop = _start_search(client)
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, functools.partial(
            _search_typed, query.get("path", ""), path, terms, folders=_allowed_folders(request), stop=stop, **limits))
    except OSError as e:
        return _folder_error(e, path)
    finally:
        _end_search(client, stop)
    if result is None:
        return web.json_response({"cancelled": True})
    return web.json_response(result)


@routes.get("/rulz/image_browser/thumb")
async def thumbnail(request):
    if _cross_site(request):
        return web.Response(status=403)
    path = _query_path(request)
    if not path or not _is_image(path):
        return web.Response(status=404)
    if not _allowed(path, _allowed_folders(request)):
        return web.Response(status=403)
    try:
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, _thumb, path)
    except Exception as e:
        _image_utils.say(f"[RulZ Image Browser] thumbnail failed for {path}: {e}")
        return web.Response(status=500)
    if data is None:
        return web.Response(status=404)
    # The pane puts the file's mtime in the URL, so a changed file is a new URL.
    return web.Response(
        body=data,
        content_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@routes.post("/rulz/image_browser/import")
async def import_images(request):
    if _cross_site(request):
        return _error(403, "Cross-site requests are not allowed")
    try:
        paths = (await request.json()).get("paths")
    except Exception:
        return _error(400, "Invalid request body")
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        return _error(400, "'paths' must be a list of file paths")
    loop = asyncio.get_running_loop()
    return web.json_response(await loop.run_in_executor(None, _import_all, paths, _allowed_folders(request)))
