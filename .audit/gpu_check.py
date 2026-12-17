"""GPU checks for the 2026-12-17 memory audit (branch audit/vram-memory).

Run once per checkout (the base commit and the branch) with the same arguments, then compare:

  python gpu_check.py run   --repo <checkout> --out <file.pt> [--comfyui <ComfyUI root>] --test deskin|resize_gpu|vsr
  python gpu_check.py compare <base.pt> <branch.pt>

Round 2 (DeskinTexture timing only) loads both checkouts in one process and alternates them,
so clock and load changes on the GPU hit both the same way:

  python gpu_check.py bench --base <base checkout> --branch <branch checkout> [--rounds 15]

Each run saves its outputs (on the CPU), its peak VRAM (torch.cuda.max_memory_allocated, after a
warm-up run so cuFFT plans and kernels are not counted) and its median time over 3 runs.
"""
import argparse
import importlib.util
import statistics
import sys
import time

import torch


def load(repo, name):
    spec = importlib.util.spec_from_file_location(f"rulz_{name}", f"{repo}/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def skin(B, S, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    honey = 0.03 * torch.sin(xx * 2 * torch.pi / 6) * torch.sin(yy * 2 * torch.pi / 6)
    img = torch.tensor([0.8, 0.55, 0.42]).view(1, 3, 1, 1) + honey + 0.01 * torch.randn(B, 3, S, S, generator=g)
    img[:, :, S // 3:S // 2, S // 4:S // 2] = 0.1
    return img.clamp(0, 1)


def measure(fn):
    fn()                                                   # warm-up
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    times, out = [], None
    for _ in range(3):
        out = None
        torch.cuda.synchronize(); t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    return out, torch.cuda.max_memory_allocated(), statistics.median(times)


def cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(cpu(v) for v in x)
    return x


def run(args):
    results = {}
    if args.test == "deskin":
        dk = load(args.repo, "deskin_texture")
        rgb = skin(args.batch, args.size)                # stays on the CPU, as the node keeps it
        cases = {
            "auto_one_chunk": dict(auto_threshold=1.0),
            "manual_one_chunk": dict(period_px=6.0),
            "manual_chunk2": dict(period_px=6.0, chunk=2),
            "manual_noedge": dict(period_px=6.0, edge_protect=0.0),
        }
        for name, kw in cases.items():
            out, peak, sec = measure(lambda: dk.deskin(rgb, device="cuda", **kw))
            results[name] = dict(out=cpu(out), peak=peak, sec=sec)
    else:
        sys.path.insert(0, args.comfyui)
        rz = load(args.repo, "resize_image_advanced")
        image = torch.rand(args.batch, args.size, args.size, 3, generator=torch.Generator().manual_seed(0))
        if args.test == "resize_gpu":
            cases = {"pad_chunked": dict(keep_proportion="pad", per_batch=4),
                     "stretch_one_pass": dict(keep_proportion="stretch", per_batch=0)}
            method, device = "bilinear", "gpu"
        else:
            cases = {"vsr_stretch": dict(keep_proportion="stretch", per_batch=0),
                     "vsr_chunked": dict(keep_proportion="stretch", per_batch=4)}
            method, device = "nvidia_rtx_vsr", "cpu"
        for name, kw in cases.items():
            call = dict(image_1=image, use_input_size="off", width=args.size * 2, height=args.size * 2,
                        upscale_mode="disabled", upscale_by=1.0, total_megapixels=1.0, upscale_method=method,
                        divisible_by=8, pad_color="0, 0, 0", crop_position="center", unique_id=None,
                        device=device, image_2=None, mask=None, **kw)
            out, peak, sec = measure(lambda: rz.ResizeImageV2Advanced().resize(**call)["result"])
            results[name] = dict(out=cpu(out), peak=peak, sec=sec)
    results["_env"] = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=str(torch.version.cuda))
    torch.save(results, args.out)
    for name, r in results.items():
        if name != "_env":
            print(f"{name:20s} peak {r['peak'] / 2**20:9.1f} MiB   {r['sec'] * 1000:8.1f} ms")


def compare(base_path, branch_path):
    base, branch = torch.load(base_path), torch.load(branch_path)
    ok = True
    for name in base:
        if name == "_env":
            continue
        a, b = base[name], branch[name]
        same = all((torch.equal(x, y) if torch.is_tensor(x) else x == y) for x, y in zip(a["out"], b["out"]))
        ok &= same
        print(f"{name:20s} identical={same}  peak {a['peak'] / 2**20:8.1f} -> {b['peak'] / 2**20:8.1f} MiB "
              f"({(b['peak'] / a['peak'] - 1) * 100:+.0f}%)  time {a['sec'] * 1000:7.1f} -> {b['sec'] * 1000:7.1f} ms "
              f"({(b['sec'] / a['sec'] - 1) * 100:+.0f}%)")
    print("ALL IDENTICAL" if ok else "OUTPUTS DIFFER")


def bench(args):
    """Interleaved DeskinTexture timing: each round times base and branch back to back (the order
    swaps every round) and the result is the median of the per-round changes."""
    mods = {"base": load(args.base, "deskin_texture"), "branch": load(args.branch, "deskin_texture")}
    rgb = skin(args.batch, args.size)
    cases = {
        "auto_one_chunk": dict(auto_threshold=1.0),
        "manual_one_chunk": dict(period_px=6.0),
        "manual_chunk2": dict(period_px=6.0, chunk=2),
        "manual_noedge": dict(period_px=6.0, edge_protect=0.0),
    }
    ok = True
    print(f"GPU {torch.cuda.get_device_name()} | torch {torch.__version__} | {args.rounds} rounds, "
          f"batch {args.batch} x {args.size} px")
    for name, kw in cases.items():
        outs, peaks = {}, {}
        for k, mod in mods.items():                       # warm-up, output and peak VRAM
            mod.deskin(rgb, device="cuda", **kw)
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            outs[k] = cpu(mod.deskin(rgb, device="cuda", **kw))
            peaks[k] = torch.cuda.max_memory_allocated()
        same = all((torch.equal(x, y) if torch.is_tensor(x) else x == y)
                   for x, y in zip(outs["base"], outs["branch"]))
        ok &= same
        del outs
        times = {"base": [], "branch": []}
        for r in range(args.rounds):
            for k in (("base", "branch") if r % 2 == 0 else ("branch", "base")):
                torch.cuda.synchronize(); t = time.perf_counter()
                mods[k].deskin(rgb, device="cuda", **kw)
                torch.cuda.synchronize(); times[k].append(time.perf_counter() - t)
        change = statistics.median(b / a - 1 for a, b in zip(times["base"], times["branch"]))
        tb, tr = statistics.median(times["base"]), statistics.median(times["branch"])
        print(f"{name:18s} identical={same}  peak {peaks['base'] / 2**20:7.1f} -> {peaks['branch'] / 2**20:7.1f} MiB "
              f"({(peaks['branch'] / peaks['base'] - 1) * 100:+.0f}%)  time {tb * 1000:6.1f} -> {tr * 1000:6.1f} ms  "
              f"median per-round change {change * 100:+.1f}%")
    print("ALL IDENTICAL" if ok else "OUTPUTS DIFFER")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--test", required=True, choices=["deskin", "resize_gpu", "vsr"])
    r.add_argument("--comfyui", default="")
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--size", type=int, default=1024)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("branch")
    bn = sub.add_parser("bench")
    bn.add_argument("--base", required=True)
    bn.add_argument("--branch", required=True)
    bn.add_argument("--rounds", type=int, default=15)
    bn.add_argument("--batch", type=int, default=8)
    bn.add_argument("--size", type=int, default=1024)
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "bench":
        bench(a)
    else:
        compare(a.base, a.branch)
