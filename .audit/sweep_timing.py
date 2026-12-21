"""Strength Sweep timing with a real model and adapter file (audit 2026-12-21, test L5).

Times only the sweep node itself (reading the file, converting the parts, cloning and patching one model per
value), not sampling. Run it once with the base checkout and once with the branch, with the same arguments:

    <PY> .audit/sweep_timing.py --comfyui <COMFYUI> --repo <BASE or REPO> --model <DIFFUSION MODEL> --lora <RZ FILE>

<PY> is ComfyUI's own Python. --model is a diffusion model file (UNet / DiT only, as Load Diffusion Model takes it),
or a full checkpoint with --checkpoint. Nothing is moved to the GPU: the models are only patched, not run.
"""
import argparse
import importlib
import os
import statistics
import sys
import time
import types


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comfyui", required=True, help="the ComfyUI folder (where main.py is)")
    parser.add_argument("--repo", required=True, help="the RulZnodes checkout to time (base or branch)")
    parser.add_argument("--model", required=True, help="diffusion model file")
    parser.add_argument("--checkpoint", action="store_true", help="--model is a full checkpoint")
    parser.add_argument("--lora", required=True, help="a combined OFT/LoRA(/LoKr) file from RulZ AI Trainer")
    parser.add_argument("--values", default="0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2")
    parser.add_argument("--vary", default="all together")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.comfyui))
    sys.argv = sys.argv[:1]  # ComfyUI's argument parser must not see ours
    import comfy.sd
    import folder_paths

    # Import the sweep from the given checkout without running the pack's __init__ (which needs the server).
    pkg = types.ModuleType("rulznodes")
    pkg.__path__ = [os.path.abspath(args.repo)]
    sys.modules["rulznodes"] = pkg
    sweep_mod = importlib.import_module("rulznodes.strength_sweep")
    folder_paths.get_full_path_or_raise = lambda kind, name: name  # take the file path as given

    started = time.perf_counter()
    if args.checkpoint:
        model = comfy.sd.load_checkpoint_guess_config(args.model, output_vae=False, output_clip=False)[0]
    else:
        model = comfy.sd.load_diffusion_model(args.model)
    print(f"model loaded in {time.perf_counter() - started:.1f} s")

    times = []
    for i in range(args.repeat):
        node = sweep_mod.RulZStrengthSweep()  # a fresh node: the file is read again each time
        started = time.perf_counter()
        models = node.sweep(model, os.path.abspath(args.lora), 1.0, 1.0, 1.0, args.vary, args.values)[0]
        times.append(time.perf_counter() - started)
        print(f"run {i + 1}: {len(models)} models in {times[-1]:.2f} s")
        del models
    print(f"checkout {args.repo}: median {statistics.median(times):.2f} s for {len(args.values.split(','))} values")


if __name__ == "__main__":
    main()
