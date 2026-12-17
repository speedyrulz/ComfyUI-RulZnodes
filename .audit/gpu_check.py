"""GPU checks for the stability audit (branch audit/stability). See .audit/local-tests.md.

Loads single modules of the node pack from --repo inside a real ComfyUI install (--comfy), without
starting ComfyUI and without running the pack's __init__.py. Run it with ComfyUI's own Python.

  python .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin --out <file.pt> [--image <file>]
  python .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin_grey
  python .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin_lowmem --out <file.pt> [--fraction 0.1]
  python .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> sage
  python .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> vsr --out <file.pt>
  python .audit/gpu_check.py compare <a.pt> <b.pt>
"""
import argparse
import importlib
import logging
import os
import sys
import time
import types

import torch


def _setup(comfy_root, repo):
    sys.argv = [sys.argv[0]]  # comfy.cli_args must not see this script's arguments
    sys.path.insert(0, os.path.abspath(comfy_root))
    os.chdir(comfy_root)
    import comfy.model_management  # noqa: F401  (real ComfyUI device selection)
    pkg = types.ModuleType("rulznodes")
    pkg.__path__ = [os.path.abspath(repo)]
    sys.modules["rulznodes"] = pkg


def _load(name):
    return importlib.import_module(f"rulznodes.{name}")


def _test_image(path, batch, size):
    if path:
        import numpy as np
        from PIL import Image
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(img)[None].repeat(batch, 1, 1, 1)
    # skin-coloured gradient with a fake 8 px honeycomb-like texture, fixed seed
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    tex = 0.03 * (torch.sin(x * 6.283 / 8) * torch.sin(y * 6.283 / 8))
    base = torch.stack([0.85 + 0 * x, 0.65 + 0 * x, 0.55 + 0 * x], -1).float()
    img = (base + tex[..., None] + 0.01 * torch.randn(size, size, 3, generator=g)).clamp(0, 1)
    return img[None].repeat(batch, 1, 1, 1)


def _timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2**20


def _deskin_run(image, mask_mode="whole_image"):
    dt = _load("deskin_texture")
    return dt.DeSkinTexture().run(image, "auto", 8.0, 1.0, 1.0, 0.5, mask_mode, 0)


def cmd_deskin(a):
    image = _test_image(a.image, a.batch, a.size)
    _deskin_run(image[:1])  # warm-up (cuFFT plans, kernels)
    (out, removed, mask, info), secs, peak = _timed(lambda: _deskin_run(image))
    print(f"deskin: {secs:.2f} s, peak {peak:.0f} MiB, info: {info}")
    torch.save({"out": out.cpu(), "mask": mask.cpu(), "info": info, "secs": secs, "peak_mib": peak}, a.out)


def cmd_deskin_grey(a):
    image = _test_image(a.image, 2, a.size)[..., :1]
    out, removed, mask, info = _deskin_run(image, "auto_skin")  # the mode that used to crash on grey images
    ok = out.shape == image.shape
    print(f"deskin_grey: in {tuple(image.shape)} out {tuple(out.shape)} info: {info} -> {'PASS' if ok else 'FAIL'}")


def cmd_deskin_lowmem(a):
    torch.cuda.set_per_process_memory_fraction(a.fraction)
    image = _test_image(a.image, a.batch, a.size)
    try:
        (out, removed, mask, info), secs, peak = _timed(lambda: _deskin_run(image))
    except Exception as e:
        print(f"deskin_lowmem: FAIL, raised {type(e).__name__}: {e}")
        raise
    print(f"deskin_lowmem: finished in {secs:.2f} s, peak {peak:.0f} MiB, info: {info}")
    torch.save({"out": out.cpu(), "mask": mask.cpu(), "info": info, "secs": secs, "peak_mib": peak}, a.out)


def cmd_sage(a):
    qsa = _load("qwen_sparse_attention")
    if qsa.sageattn is None:
        print("sage: SKIPPED, sageattention is not installed")
        return
    from comfy.ldm.modules.attention import optimized_attention
    heads, n, d = 24, 4096, 128
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, n, heads * d, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
    results = {}

    patch = qsa.SparsePatch(0.99, set(), None)
    ref = optimized_attention(q, k, v, heads)
    out = patch.attention(optimized_attention, q, k, v, heads, None, {})
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    results["1 real sage matches normal attention (cos > 0.99)"] = cos > 0.99 and not patch.sage_failed

    calls = []
    real = qsa.sage_dense

    def broken(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("forced failure for the audit test")

    qsa.sage_dense = broken
    logging.basicConfig(level=logging.WARNING)
    patch = qsa.SparsePatch(0.99, set(), None)
    out1 = patch.attention(optimized_attention, q, k, v, heads, None, {})
    out2 = patch.attention(optimized_attention, q, k, v, heads, None, {})
    results["2 forced failure falls back to normal attention, sage tried once"] = (
        torch.equal(out1, ref) and torch.equal(out2, ref) and len(calls) == 1 and patch.sage_failed)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("forced OOM for the audit test")

    qsa.sage_dense = oom
    patch = qsa.SparsePatch(0.99, set(), None)
    try:
        patch.attention(optimized_attention, q, k, v, heads, None, {})
        results["3 OOM is raised, not swallowed"] = False
    except torch.OutOfMemoryError:
        results["3 OOM is raised, not swallowed"] = not patch.sage_failed
    qsa.sage_dense = real
    print(f"sage: cosine similarity to normal attention {cos:.5f}")
    for name, ok in results.items():
        print(f"sage: {name}: {'PASS' if ok else 'FAIL'}")


def _vsr_call(ria, image):
    return ria.ResizeImageV2Advanced().resize(
        image, "off", image.shape[2] * 2, image.shape[1] * 2, "disabled", 1.0, 1.0, "stretch", "nvidia_rtx_vsr", 8,
        "0, 0, 0", "center", None, device="gpu")


def cmd_vsr(a):
    ria = _load("resize_image_advanced")
    try:
        import nvvfx
    except ImportError:
        print("vsr: SKIPPED, nvidia-vfx is not installed")
        return
    image = _test_image(a.image, 2, 512)
    (out, *_), secs, peak = _timed(lambda: _vsr_call(ria, image))
    print(f"vsr: normal run {tuple(out.shape)} in {secs:.2f} s, peak {peak:.0f} MiB")
    torch.save({"out": out.cpu(), "secs": secs, "peak_mib": peak}, a.out)

    real_cls, exits = nvvfx.VideoSuperRes, []

    class Failing:
        def __init__(self, *args, **kwargs):
            self.ctx = real_cls(*args, **kwargs)

        def __enter__(self):
            sr = self.ctx.__enter__()

            class SR:
                def __setattr__(self, name, value):
                    setattr(sr, name, value)

                def load(self):
                    raise RuntimeError("forced load failure for the audit test")
            return SR()

        def __exit__(self, *exc):
            exits.append(1)
            return self.ctx.__exit__(*exc)

    nvvfx.VideoSuperRes = Failing
    try:
        _vsr_call(ria, image)
        failed_ok = False
    except RuntimeError as e:
        failed_ok = "forced load failure" in str(e)
    nvvfx.VideoSuperRes = real_cls
    print(f"vsr: forced load failure raised and the effect was exited: {'PASS' if failed_ok and exits else 'FAIL'}"
          f" (exits={len(exits)})")
    out2, *_ = _vsr_call(ria, image)
    print(f"vsr: normal run after the failure works: {'PASS' if out2.shape == out.shape else 'FAIL'}")


def cmd_compare(a):
    x, y = torch.load(a.a), torch.load(a.b)
    for key in ("out", "mask"):
        if key in x and key in y:
            same = x[key].shape == y[key].shape
            diff = (x[key].float() - y[key].float()).abs().max().item() if same else float("inf")
            print(f"compare {key}: shapes {tuple(x[key].shape)} / {tuple(y[key].shape)}, max abs diff {diff:.2e}")
    for key in ("secs", "peak_mib", "info"):
        if key in x:
            print(f"compare {key}: {x[key]}  |  {y.get(key)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", help="ComfyUI folder (the one with main.py)")
    p.add_argument("--repo", help="checkout of ComfyUI-RulZnodes to load the nodes from")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("deskin", "deskin_grey", "deskin_lowmem", "sage", "vsr"):
        s = sub.add_parser(name)
        s.add_argument("--image")
        s.add_argument("--out")
        s.add_argument("--batch", type=int, default=8)
        s.add_argument("--size", type=int, default=1024)
        s.add_argument("--fraction", type=float, default=0.1)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = p.parse_args()
    if a.cmd == "compare":
        return cmd_compare(a)
    _setup(a.comfy, a.repo)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
