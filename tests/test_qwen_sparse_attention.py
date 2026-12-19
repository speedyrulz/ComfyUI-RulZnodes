"""qwen_sparse_attention: block lists are built outside ComfyUI's malloc graph, and dense Sage is only used
for head dims sageattn supports."""
import contextlib
import sys
import types

import pytest
import torch

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)

# stand-ins for the parts of ComfyUI this module imports beyond conftest's
sys.modules.setdefault("comfy.patcher_extension", types.ModuleType("comfy.patcher_extension"))

from conftest import load  # noqa: E402

qsa = load("qwen_sparse_attention")


class Pause:
    """Stand-in for comfy.model_prefetch.pause_malloc_graph that records whether it is active."""

    def __init__(self):
        self.active = False
        self.entered = 0

    @contextlib.contextmanager
    def __call__(self):
        self.active = True
        self.entered += 1
        try:
            yield
        finally:
            self.active = False


def make_patch(layout=None, previous=None):
    patch = qsa.SparsePatch(0.99, set(), previous)
    patch.layout = layout
    return patch


def qkv(heads=2, d=64, nq=128, nk=256, dtype=torch.float16):
    c = heads * d
    return (torch.zeros(1, nq, c, dtype=dtype), torch.zeros(1, nk, c, dtype=dtype),
            torch.zeros(1, nk, c, dtype=dtype), heads)


@pytest.fixture
def kernel(monkeypatch):
    """Sparse path on CPU with the kernel pieces replaced; `seen` records the pause flag in each."""
    seen = {}
    pause = Pause()

    def predict(q, k, tau, text_blocks):
        seen["predict"] = pause.active
        m = torch.zeros(1, 1, 1, 8, dtype=torch.bool)  # density 1/8, under MAX_DENSITY
        m[..., 0] = True
        return m

    def mask_to_lut(m):
        seen["lut"] = pause.active
        return "lut", "count"

    def sparse_sageattn(q, k, v, lut, count):
        seen["kernel"] = pause.active
        return torch.zeros_like(q)

    monkeypatch.setattr(qsa, "unsupported_reason", lambda device: None)
    monkeypatch.setattr(qsa, "predict", predict)
    monkeypatch.setattr(qsa, "mask_to_lut", mask_to_lut)
    monkeypatch.setattr(qsa, "sparse_sageattn", sparse_sageattn)
    return seen, pause


def run_sparse(patch):
    q, k, v, heads = qkv()
    return patch.sparse(q, k, v, heads, {"block_index": 3})


def test_block_lists_built_inside_pause_malloc_graph(kernel, monkeypatch):
    seen, pause = kernel
    model_prefetch = types.ModuleType("comfy.model_prefetch")
    model_prefetch.pause_malloc_graph = pause
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", model_prefetch)

    patch = make_patch(layout=(128, 256, [0]))
    out = run_sparse(patch)

    assert out is not None
    assert seen["predict"] is True
    assert seen["lut"] is True
    assert seen["kernel"] is False  # only the block-list build is paused
    assert pause.entered == 1
    assert len(patch.masks) == 1


def test_works_without_model_prefetch(kernel, monkeypatch):
    seen, _ = kernel
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", None)  # makes the import fail
    out = run_sparse(make_patch(layout=(128, 256, [0])))
    assert out is not None
    assert set(seen) == {"predict", "lut", "kernel"}


def test_works_when_pause_malloc_graph_missing(kernel, monkeypatch):
    seen, _ = kernel
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", types.ModuleType("comfy.model_prefetch"))
    assert run_sparse(make_patch(layout=(128, 256, [0]))) is not None
    assert set(seen) == {"predict", "lut", "kernel"}


# --- dense Sage fallback and head dim -------------------------------------------------------------

@pytest.fixture
def sage(monkeypatch):
    calls = []
    monkeypatch.setattr(qsa, "sageattn", object())
    monkeypatch.setattr(qsa, "sage_dense", lambda *a, **k: calls.append("sage") or "sage-out")
    # dense Sage is only used for CUDA tensors; the tests run on the CPU
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    return calls


def func_factory(calls):
    def func(q, k, v, heads, mask=None, **kwargs):
        calls.append("func")
        return "func-out"
    return func


@pytest.mark.parametrize("d, expected", [(64, "sage"), (128, "sage"), (80, "sage"), (40, "sage"),
                                         (192, "func"), (256, "func")])
def test_dense_sage_only_for_supported_head_dims(sage, d, expected):
    q, k, v, heads = qkv(d=d)
    out = make_patch().attention(func_factory(sage), q, k, v, heads, None, {})
    assert sage == [expected]
    assert out == f"{expected}-out"


@pytest.mark.parametrize("d, expected", [(128, "sage"), (256, "func")])
def test_dense_sage_head_dim_with_skip_reshape(sage, d, expected):
    q = torch.zeros(1, 2, 16, d, dtype=torch.bfloat16)
    out = make_patch().attention(func_factory(sage), q, q, q, 2, None, {"skip_reshape": True})
    assert sage == [expected]
    assert out == f"{expected}-out"
