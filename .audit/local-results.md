# Stability audit: local results

Run on 2026-12-19. Every test that could run passed. T4, T5.2, T5.3 and the T1 face image were
SKIPPED because this PC lacks what they need, so the shipping rule ("every test below passes") is not
met yet: Jeff decides whether to merge without them.

- Branch / commit tested: audit/stability @ eaf6b94 (1.31.1, `main` merged in)
- Base commit: c303bf3 (`main`, 1.31.0)
- PC: NVIDIA GeForce RTX 5060 Ti 16 GB (no display attached, idle), driver 621.47, CUDA 13.2 (torch build), Windows 11 Pro 10.0.26200.9974
- Python 3.12.10, torch 2.16.0+cu132, sageattention 2.2.0, nvidia-vfx missing, ComfyUI 0.49.0 (fork commit a66c88673)
- numpy 2.5.5, triton-windows 3.9.0.post30, comfy-kitchen 0.2.44, comfy-aimdo 0.6.2; `pillow-heif` and `anthropic` are not installed in this ComfyUI
- sageattention was built locally from thu-ml/SageAttention eed55af with MSVC 14.44 and CUDA toolkit 13.3 (Windows compiler flags, C++20)

| Test | Result (PASS/FAIL/SKIPPED) | Numbers | Notes |
| --- | --- | --- | --- |
| T1 deskin synthetic | PASS | max diff out/mask 0 / 0; peak 752 MiB both; median of 20 runs, two rounds: base 0.262 and 0.270 s, branch 0.262 and 0.259 s | Same `info` text. Single runs were too noisy, see below |
| T1 deskin face image | SKIPPED | | No portrait with the texture available |
| T2 deskin grey | PASS | in and out (2, 1024, 1024, 1) | Base raises the conv error as expected. `auto_skin` finds no skin in a grey image, so nothing is filtered; an extra `whole_image` grey run also worked |
| T2 deskin low VRAM | PASS | max diff out/mask 0 / 0; 5.91 s, peak 1600 MiB, against 1.80 s, 5977 MiB with full VRAM | Fraction 0.1; retried at 8, 4, then 2 frames. cuFFT retry not triggered: all three were `OutOfMemoryError` |
| T3 sage fallback | PASS | cosine 0.99925 | All three lines PASS, one fallback warning |
| T4 RTX VSR | SKIPPED | | nvidia-vfx is not installed |
| T5.1 start-up | PASS | 22 nodes on base and branch, same names | No `disabled` line, no traceback |
| T5.2 Qwen base vs branch | SKIPPED | | No Qwen Image 2.1 model or workflow on this PC |
| T5.3 non-Qwen model | SKIPPED | | No SDXL or Flux model on this PC |
| T5.4 drop non-image | PASS | | Both nodes show the warning toast and keep their values; dropping two PNGs fills both nodes |
| T5.5 person select error | PASS | | Missing checkpoint, HTML error page and stopped server all give a clear message; a normal SAM 3.1 preview found 1 person |

## Not verified on real hardware

- B15 (RTX VSR effect released after a failed load): T4.
- B2 and B11 in real sampling (Qwen speed, VRAM and image; a non-Qwen model running dense): T5.2, T5.3.
  B2's fallback itself passed in T3.
- A `CUFFT_ALLOC_FAILED` error being retried (B3): only plain out-of-memory errors occurred.
- HEIC files and the Claude node: their packages are not installed in this ComfyUI.

## Failures

None.

T5.5 status line texts on the branch:

```
missing checkpoint: Model in folder 'checkpoints' with filename 'does_not_exist.safetensors' not found.
HTML error page:    502 Bad Gateway
server stopped:     Failed to fetch
```

## Steps that were wrong or unclear

- T1 speed: one run takes about 0.3 to 0.8 s and varies more than the 10% limit (branch 0.77 s, then
  0.40 s; base 0.53 s twice). The speed verdict uses the median of 20 runs in one process after 3
  warm-up runs, repeated twice per version, with the functions from `gpu_check.py`.
- T2: the node's message does not say which error caused the retry, so an extra run logged the
  exception types.
- T2 grey: the planned check never reaches the filter, because the skin mask is empty. Suggested:
  also run `whole_image`.
- Step 0: `<BASE>` was a `git archive` export of c303bf3, not a git worktree.
- T5: a separate ComfyUI ran on port 8288 with an export of the branch, plus a CPU one on 8289 with the
  base for the node list. The user's own ComfyUI was not touched, so there is no branch to switch back.
- T5.4: the drops were synthetic browser events sent to the ComfyUI canvas at each node's position, not
  a drag from Explorer.
- T5.5: the HTML error page was simulated in the browser by replacing the preview reply.
