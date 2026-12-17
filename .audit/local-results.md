# Memory audit: local GPU results

Run on 2026-12-17.

PC: GPU NVIDIA GeForce RTX 4060 Ti, 16 GB (the only GPU visible to the tests) | driver 617.42 (Windows host; WSL2 libraries 615.78.05) | CUDA 13.2 (torch build), driver supports 13.4 | Python 3.12.3 | torch 2.15.0+cu132, cuDNN 9.26.0 | nvvfx: nvidia-vfx 0.2.0.0 (installed in a throwaway folder for T3 only)

Other versions: WSL2 Ubuntu 24.04 on Windows 11, ComfyUI 0.48.0 (`c39f2c16`, fork), numpy 2.5.5, Pillow 13.0.0, kornia 0.9.2, pytest 9.2.0.

Base `<scratch>/base` at b0ee187, branch `<worktree>` at d659afd.

## Summary

- Output: identical between base and branch in every GPU case and every round.
- Peak VRAM: lower in every case where it was expected to be, and the same in every round.
- **One miss:** T1 `manual_one_chunk` is about 6.5 % slower (about 30 ms on 460 ms), over the +5 % limit. Everything else is within its limit on the combined timings, but `manual_noedge` is borderline on time.
- T3 only ran after a WSL library path was set (see below). The failure without it is the same on the base, so the branch did not cause it.

| Test | Result | Peak VRAM base -> branch | Time base -> branch | Notes |
| --- | --- | --- | --- | --- |
| T1 auto_one_chunk | pass | 998.2 -> 739.7 MiB (-26 %) | 498.4 -> 514.0 ms (+3.1 %) | identical; median of 11 rounds |
| T1 manual_one_chunk | **output and VRAM pass, time fail** | 998.3 -> 739.8 MiB (-26 %) | 459.9 -> 489.8 ms (**+6.5 %**) | identical; median of 11 rounds |
| T1 manual_chunk2 | pass | 231.8 -> 179.0 MiB (-23 %) | 1001.7 -> 971.9 ms (-3.0 %) | identical; median of 11 rounds |
| T1 manual_noedge | pass, time borderline | 869.4 -> 726.8 MiB (-16 %) | 363.1 -> 375.1 ms (+3.3 %) | identical; median of 11 rounds; VRAM drop is below the expected 20-35 %, but the pass rule only asks for "lower" |
| T2 pad_chunked | pass | 108.0 -> 60.0 MiB (-44 %) | 203.7 -> 163.9 ms (-20 %) | identical; 1 round |
| T2 stretch_one_pass | pass | 240.0 -> 240.0 MiB (0 %) | 151.9 -> 143.4 ms (-6 %) | identical; 1 round |
| T3 vsr_stretch | pass | 432.0 -> 96.0 MiB (-78 %) | 591.8 -> 583.9 ms (-1.3 %) | identical; median of 4 rounds |
| T3 vsr_chunked | pass | 108.0 -> 24.0 MiB (-78 %) | 625.5 -> 619.2 ms (-1.0 %) | identical; median of 4 rounds |
| T4 pytest | pass | - | - | 418 passed, 3 skipped, 0 failed in 13.4 s, CPU only |

"Round" means one full base run, one full branch run and a compare, with the arguments from the test document. Times are medians over the rounds of the script's own median of 3. Peak VRAM is torch's own counter, so memory that the nvvfx library allocates itself is not in the T3 numbers.

## T1 timings per round (change from base to branch)

The first round, which is the test exactly as written, was too noisy to judge: +43 %, +50 %, 0 % and -70 %. So T1 was repeated 10 times: rounds 2-5 ran the base first, rounds 6-11 ran the branch first.

| Round | auto_one_chunk | manual_one_chunk | manual_chunk2 | manual_noedge |
| --- | --- | --- | --- | --- |
| 1 (as written) | +43 % | +50 % | 0 % | -70 % |
| 2 | -3 % | +4 % | -1 % | +3 % |
| 3 | +1 % | +26 % | +9 % | +10 % |
| 4 | +2 % | +1 % | -3 % | +24 % |
| 5 | -15 % | +3 % | -14 % | -10 % |
| 6 | +21 % | +12 % | -5 % | +7 % |
| 7 | -2 % | 0 % | -5 % | +4 % |
| 8 | +8 % | +8 % | -3 % | -7 % |
| 9 | -4 % | -1 % | -15 % | -1 % |
| 10 | +28 % | +10 % | -2 % | +17 % |
| 11 | +10 % | +12 % | -5 % | +21 % |

Other ways to read the same 11 rounds:

| Case | Fastest base run -> fastest branch run | Median of the per-round changes |
| --- | --- | --- |
| auto_one_chunk | 463.8 -> 467.0 ms (+0.7 %) | +2 % |
| manual_one_chunk | 428.8 -> 454.6 ms (+6.0 %) | +8 % |
| manual_chunk2 | 943.7 -> 945.7 ms (+0.2 %) | -3 % |
| manual_noedge | 317.9 -> 337.7 ms (+6.2 %) | +4 % |

`manual_noedge` runs with edge protection off, so F2's two extra blurs should not explain any slowdown there.

The 4060 Ti also drives the Windows desktop, and its clock and load moved during the runs. A separate ComfyUI job was running on the PC's other GPU during at least part of the testing. The one-chunk cases lean slightly slower on the branch, but a difference of a few percent is close to the noise on this PC. The cause was not investigated.

## Steps that were wrong or unclear, and what was done instead

1. **T3 fails under WSL2 unless `/usr/lib/wsl/lib` is in `LD_LIBRARY_PATH` before Python starts.** Without it, `nvvfx_sr.load()` fails on both base and branch, and the process then aborts. With it, the effect loads and T3 passes. Adding only the package's own `nvvfx/libs` folder does not help. T3 was run with `LD_LIBRARY_PATH=<nvvfx>/libs:/usr/lib/wsl/lib`.
2. **nvidia-vfx was not installed.** The document allows skipping T3 in that case. With the owner's OK it was put in a throwaway folder instead (`pip install --no-deps --target`, from pypi.nvidia.com) and added through `PYTHONPATH`. The ComfyUI install was not changed.
3. **pytest is not in the ComfyUI venv.** T4 used the ComfyUI Python with a copy of pytest 9.2.0 from another environment, added through `PYTHONPATH`. It also ran with `-rs -p no:cacheprovider`.
4. **T4's 3 skips:** `test_image_browser.py:62` needs Node.js, which is not installed in WSL; `test_imports.py:60` skips twice because `comfy.cli_args` and `comfy_execution` are only in a real ComfyUI.
5. `gpu_check.py run` uses whichever GPU CUDA lists first. This PC has two, so the tests were limited to the 4060 Ti with `CUDA_VISIBLE_DEVICES`.
6. `main` has moved on since the branch was cut: it is at 1.28.6 (`aa7b7d8`) and the branch is at 1.28.5, so the version needs another bump before the merge.

No code was changed.

## Log excerpts for failures

T1 `manual_one_chunk` has no error, only the timings above.

T3 without the WSL library path (base shown; the branch fails the same way):

```
  File "<scratch>/base/resize_image_advanced.py", line 420, in resize
    nvvfx_sr.load()
  File "<scratch>/vfx/nvvfx/effects/base.py", line 120, in load
    self._effect.load()
nvvfx.NvVFXError: NvVFX_Load failed: An otherwise unspecified error has occurred (code -1)
free(): double free detected in tcache 2
Aborted (core dumped)
```
