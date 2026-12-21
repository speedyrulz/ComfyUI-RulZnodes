"""Before/after benchmark for the 2026-12-21 audit (branch audit/repo-1221 against base 4b80698).

Each case runs in a fresh Python process per checkout, so peak memory is measured cleanly. The node modules are
imported through the checkout's own tests/conftest.py stubs, so ComfyUI itself is not needed; torch, numpy,
Pillow and pytest are (pillow-heif for the HEIC case, psutil for peak memory on Windows). GPU cases need CUDA.

Compare two checkouts (prints a table and writes bench-results.json next to this file):

    python .audit/bench.py --base <base checkout> --branch <branch checkout> [--gpu] [--cases a,b] [--image F]

One case in one checkout (what the comparison runs):

    python .audit/bench.py --run <checkout> <case> [--image F]
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time

CPU_CASES = ["thumb_png", "thumb_photo", "heic_preview", "mask_rgba", "stitch_cpu", "wrap_label", "encode_4k",
             "digest_4k"]
GPU_CASES = ["stitch_cuda", "pillarbox_cuda", "oom_release"]
# RULZ_BENCH_DEVICE=cpu runs the GPU cases' logic on the CPU (a dry run of the script, no VRAM numbers).
GPU_DEVICE = os.environ.get("RULZ_BENCH_DEVICE", "cuda")


# ---------------------------------------------------------------- measuring
def _peak_bytes():
    """Peak resident memory of this process so far, in bytes (None when it cannot be read)."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    except ImportError:  # Windows
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset
        except Exception:
            return None


def _rss_bytes():
    """Resident memory of this process now, in bytes (None when it cannot be read)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        try:
            import psutil
            return psutil.Process().memory_info().rss
        except Exception:
            return None


def _sha(tensor_or_bytes):
    if isinstance(tensor_or_bytes, (bytes, bytearray)):
        return hashlib.sha256(tensor_or_bytes).hexdigest()[:16]
    # Hash the buffer in place: tobytes() would add a full copy to the peak being measured.
    array = tensor_or_bytes.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.reshape(-1).view("uint8")).hexdigest()[:16]


def _scratch():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench-files")
    os.makedirs(path, exist_ok=True)
    return path


def _photo_like(h, w, seed=0):
    import numpy as np
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.03, (h, w, 1)).astype(np.float32)
    rgb = np.stack([(np.sin(x * 40) * .5 + .5) * y, (np.cos(y * 30) * .5 + .5) * (1 - x), x * y], -1) + noise
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _file(name, make):
    path = os.path.join(_scratch(), name)
    if not os.path.exists(path):
        make(path)
    return path


# ---------------------------------------------------------------- the cases (each returns (fn, describe))
def case_thumb_png(load, image):
    """Image Browser thumbnail of a 48 MP PNG with EXIF orientation 6 (F3)."""
    from PIL import Image

    def make(path):
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.fromarray(_photo_like(6000, 8000)).save(path, exif=exif.tobytes(), compress_level=1)
    path = _file("big_o6.png", make)
    ib = load("image_browser")
    return lambda: _sha(ib._make_thumb(path))


def case_thumb_photo(load, image):
    """Image Browser thumbnail of your own photo (--image; a HEIC or big PNG/TIFF shows the gain best) (F3)."""
    if not image:
        return None
    ib = load("image_browser")
    return lambda: _sha(ib._make_thumb(os.path.abspath(image)))


def case_heic_preview(load, image):
    """HEIC preview conversion for /view (F4): your --image if it is .heic, else a generated 12 MP HEIC."""
    if image and image.lower().endswith((".heic", ".heif")):
        path = os.path.abspath(image)
    else:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            return None
        from PIL import Image

        def make(p):
            exif = Image.Exif()
            exif[0x0112] = 6
            Image.fromarray(_photo_like(3024, 4032)).save(p, exif=exif.tobytes(), quality=80)
        path = _file("photo_o6.heic", make)
    preview = load("heic_preview")
    from PIL import Image
    with Image.open(path) as im:
        im.load()  # warm the decoder before measuring
    return lambda: _sha(preview._convert(path))


def case_mask_rgba(load, image):
    """Loader mask of a 48 MP RGBA picture (image_utils._mask_of)."""
    import numpy as np
    from PIL import Image

    def make(path):
        a = np.random.default_rng(1).integers(0, 256, (6000, 8000, 4), dtype=np.uint8)
        Image.fromarray(a, "RGBA").save(path, compress_level=1)
    path = _file("rgba48.png", make)
    utils = load("image_utils")
    frame = Image.open(path)
    frame.load()
    return lambda: _sha(utils._mask_of(frame, 8000, 6000))


def _stitch_inputs(device):
    import torch
    g = torch.Generator().manual_seed(0)
    original = torch.rand(1, 2400, 4000, 3, generator=g).to(device)
    edited = torch.rand(1, 2000, 3600, 3, generator=g).to(device)
    mask = torch.rand(1, 2000, 3600, generator=g).to(device)
    box = {"x0": 200, "y0": 200, "x1": 3800, "y1": 2200, "height": 2400, "width": 4000}
    return original, edited, mask, box


def case_stitch_cpu(load, image):
    """Mask Stitch of a 3600x2000 edit into a 4000x2400 picture, on the CPU (C2 and the strip blur)."""
    stitch = load("mask_stitch")
    original, edited, mask, box = _stitch_inputs("cpu")

    def run():
        out, blend = stitch._stitch_one(original, edited, box, mask=mask, feather_px=16, resize_method="bilinear")
        return _sha(out) + "/" + _sha(blend)
    return run


def case_wrap_label(load, image):
    """Labeled Grid label of 2000 characters without a space."""
    if "comfy.lora" not in sys.modules:  # the stand-ins tests/test_strength_sweep.py installs
        import types
        lora, convert = types.ModuleType("comfy.lora"), types.ModuleType("comfy.lora_convert")
        lora.model_lora_keys_unet = lambda model, key_map: dict(key_map)
        lora.load_lora = lambda sd, key_map: dict(sd)
        convert.convert_lora = lambda sd: sd
        sys.modules.update({"comfy.lora": lora, "comfy.lora_convert": convert})
        sys.modules["comfy"].lora, sys.modules["comfy"].lora_convert = lora, convert
    ss = load("strength_sweep")
    font = ss._load_font(18)
    return lambda: "|".join(ss.wrap_label("lora_" * 400, font, 300))


def case_encode_4k(load, image):
    """Claude image encoding of a 4K photo-like frame (PNG too big: JPEG)."""
    import torch
    claude = load("claude_vision")
    frame = torch.from_numpy(_photo_like(2160, 3840)).float() / 255
    return lambda: _sha(json.dumps(claude.encode_image(frame)).encode())


def case_digest_4k(load, image):
    """Answer-cache key: 20 prompts over one 4K frame."""
    import torch
    cache = load("llm_cache")
    frame = torch.rand(2160, 3840, 3, generator=torch.Generator().manual_seed(0))
    digest = cache.run_digests() if hasattr(cache, "run_digests") else None

    def run():
        keys = [cache.make_key("n", [frame], **({"digest": digest} if digest else {}), prompt=str(i)) for i in range(20)]
        return keys[0][:16]
    return run


def case_stitch_cuda(load, image):
    """Mask Stitch on CUDA tensors: peak VRAM and the same output as base."""
    stitch = load("mask_stitch")
    original, edited, mask, box = _stitch_inputs(GPU_DEVICE)

    def run():
        out, blend = stitch._stitch_one(original, edited, box, mask=mask, feather_px=16, resize_method="bilinear")
        return _sha(out) + "/" + _sha(blend)
    return run


def case_pillarbox_cuda(load, image):
    """Resize Image Advanced pillarbox_blur on the GPU: RGB output as base, RGBA fill opaque (C5)."""
    import torch
    import comfy.model_management as mm
    mm.get_torch_device = lambda: torch.device(GPU_DEVICE)
    resize = load("resize_image_advanced")
    g = torch.Generator().manual_seed(0)
    rgb = torch.rand(2, 1080, 1440, 3, generator=g)
    rgba = torch.rand(2, 1080, 1440, 4, generator=g)
    rgba[..., 3] = 1.0
    args = dict(use_input_size="off", width=1920, height=1080, upscale_mode="disabled", upscale_by=1.0,
                total_megapixels=1.0, keep_proportion="pillarbox_blur", upscale_method="bilinear", divisible_by=1,
                pad_color="0, 0, 0", crop_position="center", unique_id="1", device="gpu", image_2=None, mask=None)

    def first(out):
        return (out["result"] if isinstance(out, dict) else out)[0]

    def run():
        node = resize.ResizeImageV2Advanced()
        out_rgb = first(node.resize(image_1=rgb, **args))
        out_rgba = first(node.resize(image_1=rgba, **args))
        return f"rgb {_sha(out_rgb)} rgba-fill-alpha-min {out_rgba[..., 3].min().item():.3f}"
    return run


def case_oom_release(load, image):
    """Generate Text after an out-of-VRAM batch: is the failed attempt's memory given back (A2)?

    A stand-in decoder holds 1 GiB on itself and 1 GiB in the failing call, then runs out of memory for more than
    two rows. The result is the memory still reserved right after ComfyUI's cache emptying."""
    import torch
    import weakref
    tests = os.path.join(sys.modules["conftest"].ROOT, "tests")
    sys.path.insert(0, tests)
    import test_generate_text as tg
    import comfy.model_management as mm
    gt = tg.gt
    gt._llama = type("L", (), {"BaseGenerate": tg.FakeBase, "penalty_active": staticmethod(lambda r, p: False),
                               "apply_penalty": staticmethod(lambda logits, r, p: logits - 5.0)})
    gt._flash_decode = lambda model, device: False
    mm.OOM_EXCEPTION = tg.OOM
    reserved, alive = [], []
    cuda = GPU_DEVICE == "cuda"

    def soft_empty_cache(*a, **k):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            reserved.append(torch.cuda.memory_reserved() / 2**20)
        alive.append(sum(r() is not None for r in attempt))
    mm.soft_empty_cache = soft_empty_cache
    real_group = gt._Group
    gib = 2**28 if cuda else 2**20  # float32 elements: 1 GiB on the GPU, 4 MiB in a dry run
    attempt = []

    class Group:
        def __init__(self, clip, tokens, *args):
            self.inner = real_group(clip, tokens, *args)
            self.size = len(tokens)
            self.held = torch.empty(gib, device=GPU_DEVICE)
            attempt[:] = [weakref.ref(self.held)]

        def run(self):
            work = torch.empty(gib, device=GPU_DEVICE)  # what only the failing frame holds
            attempt.append(weakref.ref(work))
            if self.size > 2:
                raise tg.OOM("out of memory")
            return self.inner.run()

        def __getattr__(self, name):
            return getattr(self.inner, name)
    gt._Group = Group

    def run():
        reserved.clear()
        alive.clear()
        tg._run(tg.FakeClip(), [1, 2, 3, 4, 5])
        text = "failed-attempt tensors still alive at each emptying: " + ", ".join(f"{a} of 2" for a in alive)
        if reserved:
            text += "; reserved after each emptying: " + ", ".join(f"{r:.0f} MiB" for r in reserved)
        return text
    return run


# ---------------------------------------------------------------- one case in this process
def run_one(root, case, image, prepare=False):
    sys.path.insert(0, os.path.join(root, "tests"))
    import conftest  # the checkout's stubs for comfy, folder_paths, server, ...
    load = conftest.load
    make = globals()[f"case_{case}"]
    gpu = case in GPU_CASES and GPU_DEVICE == "cuda"
    import torch
    if gpu and not torch.cuda.is_available():
        return {"skipped": "no CUDA"}
    fn = make(load, image)
    if fn is None:
        return {"skipped": "needs --image or pillow-heif"}
    if prepare:  # only build the input files, so making them does not count in a measured run
        return {"prepared": True}
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        vram_start = torch.cuda.memory_allocated()
    gc.collect()
    rss_start = _rss_bytes()
    peak_before = _peak_bytes()
    started = time.perf_counter()
    result = fn()
    if gpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    rss_end = _peak_bytes()
    out = {"ms": round(seconds * 1000, 1), "result": result}
    if rss_start is not None and rss_end is not None:
        out["peak_ram_mib"] = round(max(0, rss_end - rss_start) / 2**20, 1)
        if peak_before is not None and rss_end <= peak_before:
            out["peak_ram_note"] = "the setup's own peak was higher: the case's peak may be hidden"
    if gpu:
        out["peak_vram_mib"] = round((torch.cuda.max_memory_allocated() - vram_start) / 2**20, 1)
        out["gpu"] = torch.cuda.get_device_name()
    return out


def compare(base, branch, cases, image, repeat):
    rows = []
    for case in cases:
        row = {"case": case, "doc": (globals()[f"case_{case}"].__doc__ or "").strip().splitlines()[0]}
        prep = [sys.executable, os.path.abspath(__file__), "--prepare", "--run", branch, case]
        subprocess.run(prep + (["--image", image] if image else []), capture_output=True, text=True)
        for label, root in (("base", base), ("branch", branch)):
            runs = []
            for _ in range(repeat):
                cmd = [sys.executable, os.path.abspath(__file__), "--run", root, case]
                if image:
                    cmd += ["--image", image]
                done = subprocess.run(cmd, capture_output=True, text=True)
                if done.returncode != 0:
                    runs.append({"error": (done.stderr or done.stdout).strip().splitlines()[-1:]})
                    break
                runs.append(json.loads(done.stdout.strip().splitlines()[-1]))
            best = min((r for r in runs if "ms" in r), key=lambda r: r["ms"], default=runs[-1])
            row[label] = best
        rows.append(row)
        b, n = row["base"], row["branch"]
        print(f"\n{case}: {row['doc']}")
        for key in ("ms", "peak_ram_mib", "peak_vram_mib"):
            if key in b or key in n:
                print(f"  {key:14} base {b.get(key, '-'):>10}   branch {n.get(key, '-'):>10}")
        for label in ("base", "branch"):
            r = row[label]
            print(f"  {label:6} result: {r.get('result', r.get('skipped', r.get('error')))}")
        if "result" in b and "result" in n:
            print(f"  same result: {b['result'] == n['result']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=2, metavar=("CHECKOUT", "CASE"))
    parser.add_argument("--base")
    parser.add_argument("--branch")
    parser.add_argument("--gpu", action="store_true", help="also run the CUDA cases")
    parser.add_argument("--cases", help="comma-separated case names (default: all CPU cases, plus GPU with --gpu)")
    parser.add_argument("--image", help="one of your own photos for thumb_photo / heic_preview")
    parser.add_argument("--repeat", type=int, default=2, help="runs per case and checkout; the fastest is kept")
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        print(json.dumps(run_one(os.path.abspath(args.run[0]), args.run[1], args.image, args.prepare)))
        return
    if not (args.base and args.branch):
        parser.error("give --base and --branch (or --run)")
    cases = args.cases.split(",") if args.cases else CPU_CASES + (GPU_CASES if args.gpu else [])
    rows = compare(os.path.abspath(args.base), os.path.abspath(args.branch), cases, args.image, args.repeat)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench-results.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
