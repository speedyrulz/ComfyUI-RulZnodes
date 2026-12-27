"""Offline test setup: stand-ins for the parts of ComfyUI the nodes import, so the
pack's modules can be tested with plain Python and PyTorch, without a ComfyUI
install or a GPU.

Run from the repository root:  python -m pytest tests

Modules are imported as `rulznodes.<module>` through `load(name)`. The pack's own
__init__.py is never run (it would import every node at once).
"""
import atexit
import importlib
import os
import shutil
import socket
import sys
import tempfile
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

# The tests never reach the internet. Loading a vision node starts the fetch of its model list, with the key when
# this PC has one, so names other than this PC's own are refused and a proxy is not used.
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_name, None)
    os.environ.pop(_name.lower(), None)
os.environ["NO_PROXY"] = "*"  # also not the one in the system settings of Windows or macOS
_getaddrinfo = socket.getaddrinfo


def _only_this_pc(host, *args, **kwargs):
    name = host.decode() if isinstance(host, bytes) else host
    if name in (None, "", "localhost", "::1") or name.startswith("127."):
        return _getaddrinfo(host, *args, **kwargs)
    raise socket.gaierror(socket.EAI_NONAME, f"the tests have no internet access ({name})")


socket.getaddrinfo = _only_this_pc

# Folders the folder_paths stand-in answers with; the `dirs` fixture points them at
# tmp_path. The defaults (used while a module is first imported) are a throwaway
# folder, so nothing is ever written into the repository.
_DEFAULT_BASE = tempfile.mkdtemp(prefix="rulznodes-tests-")
atexit.register(shutil.rmtree, _DEFAULT_BASE, ignore_errors=True)
DIRS = {kind: os.path.join(_DEFAULT_BASE, kind) for kind in ("input", "output", "temp", "user")}


def _module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _annotated(name):
    for suffix, kind in ((" [input]", "input"), (" [output]", "output"), (" [temp]", "temp")):
        if name.endswith(suffix):
            return name[: -len(suffix)], DIRS[kind]
    return name, None


def _get_annotated_filepath(name, default_dir=None):
    name, base = _annotated(name)
    return os.path.join(base or default_dir or DIRS["input"], name)


_module(
    "folder_paths",
    get_input_directory=lambda: DIRS["input"],
    get_output_directory=lambda: DIRS["output"],
    get_temp_directory=lambda: DIRS["temp"],
    get_user_directory=lambda: DIRS["user"],
    get_directory_by_type=lambda kind: DIRS.get(kind) if kind in ("input", "output", "temp") else None,
    get_annotated_filepath=_get_annotated_filepath,
    exists_annotated_filepath=lambda name: os.path.exists(_get_annotated_filepath(name)),
    get_filename_list=lambda kind: [],
    get_full_path=lambda kind, name: None,
    get_full_path_or_raise=lambda kind, name: (_ for _ in ()).throw(FileNotFoundError(name)),
)


def _pillow(fn, arg):
    return fn(arg)


_module("node_helpers", pillow=_pillow)
_module("nodes", MAX_RESOLUTION=16384)


class _Routes:
    def __getattr__(self, name):
        def decorator(*args, **kwargs):
            return lambda fn: fn
        return decorator


class _PromptServer:
    instance: "_PromptServer | None" = None

    def __init__(self):
        self.routes = _Routes()
        self.app = types.SimpleNamespace(middlewares=[])
        self.prompt_queue = None
        self.client_id = None
        self.last_node_id = None
        self.sent = []

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))


_PromptServer.instance = _PromptServer()
_module("server", PromptServer=_PromptServer)


class InterruptProcessingException(Exception):
    pass


def _lanczos(samples, width, height):
    """ComfyUI's lanczos: 8-bit through Pillow. One-channel input comes back as [B, H, W], without its channel axis."""
    samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    images = [Image.fromarray(np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8)) for image in samples]
    images = [np.array(image.resize((width, height), Image.Resampling.LANCZOS)) for image in images]
    result = torch.from_numpy(np.stack(images).astype(np.float32) / 255.0)
    return (result if result.dim() == 3 else result.movedim(-1, 1)).to(samples.device, samples.dtype)


def _common_upscale(samples, width, height, upscale_method, crop):
    """ComfyUI's common_upscale for 4-D input (bislerp is replaced by bicubic)."""
    if crop == "center":
        old_w, old_h = samples.shape[-1], samples.shape[-2]
        old_aspect, new_aspect = old_w / old_h, width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_h - y * 2).narrow(-1, x, old_w - x * 2)
    if upscale_method == "lanczos":
        return _lanczos(samples, width, height)
    if upscale_method == "bislerp":
        upscale_method = "bicubic"
    return F.interpolate(samples, size=(height, width), mode=upscale_method)


comfy = _module("comfy")
comfy.__path__ = []
_module(
    "comfy.model_management",
    get_torch_device=lambda: torch.device("cpu"),
    intermediate_device=lambda: torch.device("cpu"),
    unet_offload_device=lambda: torch.device("cpu"),
    throw_exception_if_processing_interrupted=lambda: None,
    processing_interrupted=lambda: False,
    InterruptProcessingException=InterruptProcessingException,
    soft_empty_cache=lambda *a, **k: None,
)
_module("comfy.utils", common_upscale=_common_upscale)
# `import comfy.x` binds the submodule as an attribute of the package, as Python's import system would.
for _sub in ("model_management", "utils"):
    setattr(comfy, _sub, sys.modules[f"comfy.{_sub}"])

# The pack as a package whose __init__ is not run.
_pkg = types.ModuleType("rulznodes")
_pkg.__path__ = [ROOT]
_pkg.__file__ = os.path.join(ROOT, "__init__.py")
sys.modules["rulznodes"] = _pkg


def load(name):
    """Import (once) and return the pack module `name`, e.g. load("load_image_batch")."""
    return importlib.import_module(f"rulznodes.{name}")


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """Point ComfyUI's input/output/temp/user folders at fresh folders under tmp_path."""
    paths = {}
    for kind in DIRS:
        path = tmp_path / kind
        path.mkdir()
        paths[kind] = str(path)
        monkeypatch.setitem(DIRS, kind, str(path))
    return paths
