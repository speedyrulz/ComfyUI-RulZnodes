"""Sol-Attn2: 4-bit block-sparse attention for NVIDIA sm120 GPUs (RTX 50 series, RTX PRO Blackwell).

csrc/ is NVIDIA's kernel (Apache-2.0, see NOTICE.md), unchanged. Every block of 128 queries scores each block of
64 keys once, against the block's mean key. Blocks that score above a threshold are attended token by token, the
others through their mean key and value. Queries, keys, values and attention weights are all FP4.

The kernel is built on first use with nvcc, from the CUDA toolkit or the nvidia-cuda-nvcc pip package.
"""
import ctypes
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

BQ, BK, HEAD_DIM = 128, 64, 128
CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
# library -> the functions it exports
LIBRARIES = {"prep": ("prepare",), "core": ("configure", "run_core"), "dense_core": ("configure_dense", "run_dense_core")}
SAMPLES = 1 << 20     # block scores looked at to place the threshold
MAX_BETA = 16.0
MIN_NVCC = (12, 8)    # the first that knows sm120
_OOM_ERROR = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)

_libs = None
_error = None
_configured = {}       # device index -> why its setup failed, or None
_lock = threading.RLock()


def unsupported_reason(device):
    """Why the kernel can't run on device, or None. Builds the kernel on first use."""
    if device.type != "cuda":
        return f"device {device} is not CUDA"
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        return f"{torch.cuda.get_device_name(device)} is sm{cap[0]}{cap[1]}, and the kernel needs sm120 (RTX 50 series)"
    return _error if load() is None else configure(device)


def nvcc_candidates():
    """Every nvcc from the PATH, the CUDA toolkit's usual places and the nvidia-cuda-nvcc pip package."""
    exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    folders = [os.path.join(os.environ[k], "bin") for k in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(k)]
    folders.append("/usr/local/cuda/bin")
    try:
        import nvidia  # a namespace package shared by NVIDIA's wheels
        for root in nvidia.__path__:
            versions = [d for d in os.listdir(root) if d.startswith("cu") and d[2:].isdigit()] if os.path.isdir(root) else []
            folders += [os.path.join(root, d, "bin") for d in sorted(versions, reverse=True)]
    except ImportError:
        pass
    found = shutil.which("nvcc")
    paths = ([found] if found else []) + [os.path.join(folder, exe) for folder in folders]
    return [path for path in dict.fromkeys(paths) if os.path.isfile(path)]


def find_nvcc():
    """(path, version text) of the first nvcc that is new enough."""
    old = []
    for path in nvcc_candidates():
        try:
            text = subprocess.run([path, "--version"], capture_output=True, text=True, errors="replace").stdout
        except OSError:
            continue
        release = re.search(r"release (\d+)\.(\d+)", text)
        if release and tuple(map(int, release.groups())) >= MIN_NVCC:
            return path, text
        old.append(f"{path} is {release.group(1)}.{release.group(2)}" if release else f"{path} does not say its version")
    raise RuntimeError(("nvcc was not found" if not old else "nvcc is too old: " + ", ".join(old))
                       + ". Install the CUDA toolkit 12.8 or newer, or in ComfyUI's Python: pip install nvidia-cuda-nvcc "
                         "nvidia-cuda-runtime nvidia-cuda-cccl (CUDA 13, which needs NVIDIA driver 580 or newer)")


def build_command(nvcc, name, suffix):
    """Run in a folder that holds the sources. The names are relative: nvcc trips over some characters in a path."""
    command = [nvcc, "-std=c++17", "-O3", "-gencode=arch=compute_120a,code=sm_120a", "--shared", "-I", "."]
    if os.name == "nt":
        for function in LIBRARIES[name]:
            command += ["-Xlinker", f"/EXPORT:{function}"]
    else:
        command.append("-Xcompiler=-fPIC")
    return command + [name + ".cu", "-o", name + suffix]


def short_reason(text):
    """The line of a compiler's output that says most."""
    if re.search(r"host compiler properties|cannot find compiler|\b(gcc|g\+\+|cl\.exe)\b.*(not found|no such file)", text, re.I):
        return ("no C++ compiler was found. On Linux install g++; on Windows install the Visual Studio Build Tools and start "
                "ComfyUI from their x64 Native Tools Command Prompt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line = next((line for line in lines if re.search(r"\b(error|fatal)\b", line, re.I)), lines[0] if lines else "no reason given")
    return line if len(line) <= 200 else line[:200] + "..."


def build():
    """Paths of the three libraries, compiled unless this nvcc has built these sources before."""
    nvcc, version = find_nvcc()
    suffix = ".dll" if os.name == "nt" else ".so"
    digest = hashlib.sha256(version.encode())
    sources = sorted(name for name in os.listdir(CSRC) if name.endswith((".cu", ".cuh")))
    for name in sources:
        with open(os.path.join(CSRC, name), "rb") as f:
            digest.update(name.encode() + f.read())
    for name in LIBRARIES:
        digest.update(" ".join(build_command("nvcc", name, suffix)).encode())
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions")
    folder = os.path.join(root, "rulz_sol_attn2_" + digest.hexdigest()[:20])
    paths = {name: os.path.join(folder, name + suffix) for name in LIBRARIES}
    missing = [name for name in LIBRARIES if not os.path.isfile(paths[name])]
    if not missing:
        return paths
    logging.info("RulZ Sol-Attn2: building the kernel, which is needed once and takes up to a minute")
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"{e}. Set TORCH_EXTENSIONS_DIR to a folder that can be written to") from e
    # Built in a folder of its own and then moved into place, so two ComfyUIs starting together do not disturb each other.
    with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
        for name in sources:
            shutil.copyfile(os.path.join(CSRC, name), os.path.join(tmp, name))

        def compile_one(name):
            result = subprocess.run(build_command(os.path.abspath(nvcc), name, suffix), cwd=tmp, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace")
            if result.returncode:
                logging.warning(f"RulZ Sol-Attn2: the build log of {name}:\n{result.stdout}")
                raise RuntimeError(short_reason(result.stdout))
            try:
                os.replace(os.path.join(tmp, name + suffix), paths[name])
            except OSError:
                if not os.path.isfile(paths[name]):   # Windows: another ComfyUI built it first and has it open
                    raise
        with ThreadPoolExecutor(len(missing)) as pool:
            list(pool.map(compile_one, missing))
    return paths


def open_libraries(paths):
    libs = {name: ctypes.CDLL(path) for name, path in paths.items()}
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    for function, args in ((libs["prep"].prepare, [ptr] * 12 + [integer] * 3 + [ptr]),
                           (libs["core"].configure, []),
                           (libs["core"].run_core, [ptr] * 11 + [integer] * 4 + [ctypes.c_float, ptr]),
                           (libs["dense_core"].configure_dense, []),
                           (libs["dense_core"].run_dense_core, [ptr] * 5 + [integer] * 3 + [ptr])):
        function.argtypes, function.restype = args, integer
    return libs


def load():
    """The kernel's libraries, or None with the reason in _error. A failed build is not tried again."""
    global _libs, _error
    with _lock:
        if _libs is None and _error is None:
            try:
                _libs = open_libraries(build())
            except Exception as e:
                _error = f"the kernel could not be built ({e})"
        return _libs


def check(code, what):
    if code == 2:
        raise _OOM_ERROR(f"{what} ran out of GPU memory")
    if code == 35:
        raise RuntimeError("the NVIDIA driver is older than the CUDA version the kernel was built with. Update the driver "
                           "(CUDA 13 needs 580 or newer)")
    if code:
        raise RuntimeError(f"{what} failed with CUDA error {code}")


def configure(device):
    """Gives both cores their shared memory on `device`, once. Returns why it failed, or None."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _configured:
        with _lock, torch.cuda.device(index):
            try:
                torch.cuda.current_stream()   # starts CUDA in torch before the kernel's own runtime uses it
                check(_libs["core"].configure(), "the shared memory setup")
                check(_libs["dense_core"].configure_dense(), "the shared memory setup")
                _configured[index] = None
            except _OOM_ERROR:
                raise
            except RuntimeError as e:
                _configured[index] = str(e)
    return _configured[index]


def threshold(qc, km, mean, std, density, sink, skip):
    """The number of standard deviations above the mean where a block's score has to be for a share `density` of the
    blocks to be attended token by token. qc: (H, NQ, D) query block means, km: (H, NK, D) key block means, mean and
    std: (H, NQ) of each query block's scores. One value for the whole layer, so heads and query blocks that look at
    more of the picture keep more of it. The first `sink` key blocks and `skip` query blocks are left out.

    Stays on the GPU, and its sizes depend only on the shapes: reading a value back would hold up every layer."""
    heads, nq, _ = qc.shape
    nk = km.shape[1]
    count = nq - skip
    step = max(1, -(-heads * count * (nk - sink) // SAMPLES))
    # Every head looks at other query blocks, so that the sample is not the same few places of every video frame.
    head = torch.arange(heads, device=qc.device)[:, None]
    query = skip + (torch.arange(0, count, step, device=qc.device)[None] + head) % count
    z = torch.bmm(qc[head, query], km[:, sink:].mT)
    z = (z - mean[head, query][..., None]) / std[head, query][..., None].clamp_min(1e-6)
    # the kernel always keeps the key blocks at and next to the query block's own position
    query = query[..., None] * (BQ // BK)
    key = torch.arange(sink, nk, device=qc.device)
    z.masked_fill_((key >= query - 1) & (key <= query + 2), torch.inf)
    z = z.flatten().nan_to_num_(nan=0.0, posinf=MAX_BETA, neginf=-MAX_BETA)
    rank = z.numel() - round(density * z.numel())
    # sorted whole: on a GPU, kthvalue goes through a single long row on a single core
    return z.sort().values[min(max(rank, 1), z.numel()) - 1].clamp(-MAX_BETA, MAX_BETA)


def attention(qkv, sparsity, prefix=0):
    """Attention over qkv = [q, k, v], each a contiguous bf16 (1, N, H, 128) tensor on one sm120 GPU.

    `sparsity` is the share of key blocks to approximate, 0 for none. The first `prefix` keys are never approximated.
    The list is emptied once the tensors are packed, so that their memory can be used again. Rows must be in the same
    order in q and k. unsupported_reason(device) must have been None."""
    q, k, v = qkv
    n, heads = q.shape[1], q.shape[2]
    for x in (q, k, v):
        if x.shape != (1, n, heads, HEAD_DIM) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
            raise ValueError(f"unexpected attention input {tuple(x.shape)} {x.dtype}")
    device = q.device
    nq, nk = (n + BQ - 1) // BQ, (n + BK - 1) // BK
    groups = (nk + 127) // 128 * 2
    sink, skip = (prefix + BK - 1) // BK, (prefix + BQ - 1) // BQ
    dense = sparsity <= 0 or sink >= nk or skip >= nq
    with torch.cuda.device(device), torch.no_grad(), torch.autocast("cuda", enabled=False):
        stream = torch.cuda.current_stream(device).cuda_stream

        def buffer(*dims, dtype=torch.uint8):
            return torch.empty((heads, *dims), device=device, dtype=dtype)

        q4, anchor = buffer(nq * 8, 1152), buffer(nq, 1152)
        k4, v4, kc4, vc4 = buffer(nk, 4608), buffer(nk, 4608), buffer(groups, 4608), buffer(groups, 4608)
        qm, km = buffer(nq, 2, HEAD_DIM, dtype=torch.float32), buffer(nk, HEAD_DIM, dtype=torch.float32)
        vm = buffer(nk, HEAD_DIM, dtype=torch.bfloat16)
        packed = (q, k, v, q4, k4, v4, anchor, kc4, vc4, qm, km, vm)
        check(_libs["prep"].prepare(*(x.data_ptr() for x in packed), n, n, heads, stream), "packing the attention inputs")
        # Memory freed here is reused only by later work on this same stream, so the launch above can still read it.
        del q, k, v, x, packed, vm
        qkv.clear()

        if dense:
            del qm, km
            out = torch.empty((1, n, heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
            check(_libs["dense_core"].run_dense_core(*(x.data_ptr() for x in (q4, k4, v4, kc4, out)), n, n, heads, stream), "4-bit attention")
            return out

        # The mean and spread of each query block's scores, from the first two moments of the key blocks.
        qc = qm.sum(2)
        mu = km.mean(1, keepdim=True)
        centered = km - mu
        cov = torch.bmm(centered.mT, centered).div_(nk)
        mean = (qc * mu).sum(-1)
        std = torch.bmm(qc, cov).mul_(qc).sum(-1).clamp_min_(0).sqrt_()
        beta = threshold(qc, km, mean, std, 1.0 - sparsity, sink, skip)
        # The kernel's own threshold is mean + beta * std with beta a number; scaling std keeps beta on the GPU.
        stats = torch.stack((mean, std * beta), -1)
        del qm, km, qc, mu, centered, cov, mean, std, beta
        out = torch.empty((1, n, heads, HEAD_DIM), device=device, dtype=torch.bfloat16)
        check(_libs["core"].run_core(*(x.data_ptr() for x in (q4, k4, v4, anchor, kc4, vc4, stats, out)), None, None, None,
                                     n, n, heads, prefix, 1.0, stream), "4-bit sparse attention")
        return out
