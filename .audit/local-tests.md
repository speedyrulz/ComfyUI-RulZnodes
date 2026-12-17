# Memory audit: GPU tests to run on the PC

- Repository: speedyrulz/ComfyUI-RulZnodes
- Base: `main` at commit `b0ee187` (1.28.4)
- Branch: `audit/vram-memory` (1.28.5)
- Written by a cloud session with no GPU and no Windows. Everything below needs a CUDA GPU; the
  RTX VSR test also needs an RTX card and the `nvidia-vfx` package.

## What changed, and what the cloud already proved

| Fix | File | Proved on the CPU | Needs the GPU for |
| --- | --- | --- | --- |
| F1. FFT filters multiply the spectrum in place and drop the padded copy before the inverse FFT | `deskin_texture.py` (`_fft_filter`, grain noise) | bit-identical to the old expression; peak live tensor memory per frame 32.7 -> 21.7 float planes with F2-F3 (-34 %) | same output with cuFFT; real `max_memory_allocated` drop; no slowdown |
| F2. Edge-protect amplitude maps are recomputed in the last pass instead of parked (2 planes per frame fewer, kept on the GPU when the batch is one chunk) | `deskin_texture.py` (`deskin`) | bit-identical on 21 settings x chunkings | same as F1; time cost of 2 small blurs per chunk |
| F3. Last-stage blends in place; components dropped as soon as they are summed | `deskin_texture.py` (`finish`, `_grain`) | bit-identical | same as F1 |
| F4. RTX VSR frames go to a CPU batch one at a time (the GPU held the upscaled batch twice) | `resize_image_advanced.py` | fake effect with a reused buffer: output exact | real `nvvfx` run: identical output, lower peak VRAM |
| F5. Chunked resize fills one output tensor instead of a list + `torch.cat` (RAM held the output twice) | `resize_image_advanced.py` | identical in 6 modes x 3 mask cases; peak 2.0x -> <1.5x the output | GPU device path: identical output |

Tests in `tests/test_audit_1217_memory.py` cover all of this on the CPU (CI runs them).

## Setup

- A CUDA PC with this repo checked out twice: the base commit and the branch, e.g.
  `git worktree add <BASE_DIR> b0ee187` next to the branch checkout `<BRANCH_DIR>`.
- The Python of the ComfyUI install (`<COMFY_PY>`, e.g. the WSL venv's python) and its folder
  `<COMFYUI_DIR>`. Only the resize tests import ComfyUI; nothing is loaded into a running ComfyUI,
  no models are needed, and ComfyUI does not need to be stopped.
- `<OUT>`: a scratch folder for the result files.
- The script is `.audit/gpu_check.py` on the branch. Use the branch's copy for both runs.

## Tests

Run each command once with `--repo <BASE_DIR>` and once with `--repo <BRANCH_DIR>`, then compare.
Each run warms up, then reports peak VRAM (`torch.cuda.max_memory_allocated`) and the median of 3
timed runs. Expected time: under 2 minutes per test on a 4060 Ti class card.

### T1. DeskinTexture (F1, F2, F3)

```
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test deskin --repo <BASE_DIR>   --out <OUT>/deskin_base.pt   --batch 8 --size 1024
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test deskin --repo <BRANCH_DIR> --out <OUT>/deskin_branch.pt --batch 8 --size 1024
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py compare <OUT>/deskin_base.pt <OUT>/deskin_branch.pt
```

If 8 x 1024 px runs out of memory on the base, use `--batch 4` for both.

Pass: `ALL IDENTICAL`; peak VRAM lower on `auto_one_chunk`, `manual_one_chunk` and
`manual_noedge` (expected about 20-35 % lower; `manual_chunk2` expected 10-30 % lower); time
within +5 % of the base (or faster).

### T2. Resize Image Advanced on the GPU device (F5)

```
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test resize_gpu --repo <BASE_DIR>   --comfyui <COMFYUI_DIR> --out <OUT>/resize_base.pt   --batch 16 --size 512
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test resize_gpu --repo <BRANCH_DIR> --comfyui <COMFYUI_DIR> --out <OUT>/resize_branch.pt --batch 16 --size 512
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py compare <OUT>/resize_base.pt <OUT>/resize_branch.pt
```

Pass: `ALL IDENTICAL`; peak VRAM and time not worse than +5 % (F5 saves RAM, not VRAM; this test
checks the GPU path still works).

### T3. RTX Video Super Resolution (F4) - only if `import nvvfx` works

```
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test vsr --repo <BASE_DIR>   --comfyui <COMFYUI_DIR> --out <OUT>/vsr_base.pt   --batch 16 --size 512
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py run --test vsr --repo <BRANCH_DIR> --comfyui <COMFYUI_DIR> --out <OUT>/vsr_branch.pt --batch 16 --size 512
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py compare <OUT>/vsr_base.pt <OUT>/vsr_branch.pt
```

Pass: `ALL IDENTICAL`; peak VRAM lower on `vsr_stretch` (expected: about one upscaled batch
less, 16 x 1024 x 1024 x 3 x 4 bytes = 192 MiB); time within +10 %. If `nvvfx` is not installed,
mark T3 "skipped" and say so.

### T4. Unit tests on the PC

```
cd <BRANCH_DIR>
<COMFY_PY> -B -m pytest tests -q
```

Pass: no failures.

## Round 2 (after the round 1 results in `.audit/local-results.md`)

Round 1 passed everything except time on T1 `manual_one_chunk` (+6.5 %, limit +5 %);
`manual_noedge` was borderline (+3.3 %). The cause for `manual_one_chunk` was F2: with one chunk
the two amplitude maps were computed twice (once to measure, once to core). That is now fixed
(commit after `01d3359`, `deskin_texture.py`): with one chunk the coring is applied as soon as the
first pass ends, so the maps are computed once and dropped before the grain stage. Several chunks
still compute them again (that path was 3 % faster in round 1). On the CPU the output is still
bit-identical to the base in 24 setting x chunking cases, peak live memory went down a little
further (23.7 -> 22.8 float planes per frame with edge protection), and the branch is 6-13 %
faster than the base. A new test checks that one chunk computes each map once.

Round 1's timings swung by up to +-25 % between rounds because base and branch ran in separate
processes minutes apart. Round 2 uses a new `bench` command that loads both checkouts in one
process and times them back to back, swapping the order every round.

Only DeskinTexture changed, so T2 and T3 are not repeated. CI runs the unit tests (T4) on the PR.

### Setup for round 2

- Base is now `main` at `aa7b7d8` (1.28.6), e.g. `git worktree add <BASE_DIR> aa7b7d8`
  (the round 1 base at `b0ee187` also works: DeskinTexture differs from it only in a tooltip).
- Branch: pull `audit/vram-memory` into `<BRANCH_DIR>`.
- As in round 1: limit the run to the 4060 Ti with `CUDA_VISIBLE_DEVICES`, and if you can, keep
  other jobs off that GPU while it runs.

### T5. DeskinTexture timing, interleaved

```
<COMFY_PY> <BRANCH_DIR>/.audit/gpu_check.py bench --base <BASE_DIR> --branch <BRANCH_DIR> --rounds 15 --batch 8 --size 1024
```

Expected time: about 2 minutes. It prints one line per case and then `ALL IDENTICAL`.

Pass: `ALL IDENTICAL`; peak VRAM lower in all four cases (round 1: -16 to -26 %; one-chunk cases
should now be at or below round 1's branch numbers); "median per-round change" at or below +5 %
in every case. If one case is over +5 %, run the command once more and report both runs.

Add the round 2 results to the end of `.audit/local-results.md` under `## Round 2`:

```
## Round 2

PC: (as round 1, or what changed) | base <BASE_DIR> at <commit>, branch at <commit>

| Case | Result | Peak VRAM base -> branch | Time base -> branch | Median per-round change |
| --- | --- | --- | --- | --- |
| auto_one_chunk | | | | |
| manual_one_chunk | | | | |
| manual_chunk2 | | | | |
| manual_noedge | | | | |

Steps that were wrong or unclear, and what was done instead:
```

## How this audit finishes (shipping rule)

When the fixes are done and checked, a PR is opened from `audit/vram-memory` into `main`. Because
this handoff exists, the PR stays open until `.audit/local-results.md` is back and every test
passes. Then: keep the fixes that passed, fix or revert any that failed (a new fix that needs the
GPU gets a new round in this file and a new handoff), delete the `.audit` folder from the branch,
wait for green CI and merge the PR (the repo's `.claude/ship.json` says squash; the version bump
in the PR is the Comfy Registry release, so fetch `main` first and bump past whatever it has).
Then post a summary of the merged changes in the project chat.

## Results template (copy to `.audit/local-results.md`)

```
# Memory audit: local GPU results

PC: GPU <name, VRAM> | driver <ver> | CUDA <ver> | Python <ver> | torch <ver> | nvvfx <ver or none>
Base <BASE_DIR> at b0ee187, branch <BRANCH_DIR> at <commit>

| Test | Result | Peak VRAM base -> branch | Time base -> branch | Notes |
| --- | --- | --- | --- | --- |
| T1 auto_one_chunk | pass/fail | | | |
| T1 manual_one_chunk | | | | |
| T1 manual_chunk2 | | | | |
| T1 manual_noedge | | | | |
| T2 pad_chunked | | | | |
| T2 stretch_one_pass | | | | |
| T3 vsr_stretch | pass/fail/skipped | | | |
| T3 vsr_chunked | | | | |
| T4 pytest | | - | - | |

Steps that were wrong or unclear, and what was done instead:

Log excerpts for failures:
```

## Local session prompt

```
Local GPU test run for speedyrulz/ComfyUI-RulZnodes, branch audit/vram-memory.
Find the local checkout of speedyrulz/ComfyUI-RulZnodes on this PC (Windows or WSL). If there is none, ask me before cloning it. Fetch and check out audit/vram-memory; if that checkout has uncommitted work, stop and ask me first.
Read .audit/local-tests.md. A cloud session with no GPU or Windows wrote it. Run only the newest round that has no results yet in .audit/local-results.md.
Before running anything, tell me which GPU each test will use and roughly how long it takes, and wait for my OK.
Run the tests as written. Do not change the code; if a step is wrong or unclear, note it and do the closest sensible thing.
Write .audit/local-results.md from the template at the end of .audit/local-tests.md (for a later round, add that round's section to the end of the file instead, from the round's own template): for each test, pass or fail, the numbers, short log excerpts for failures, and this PC's setup (GPU, driver, CUDA, Python, torch and other key versions).
Commit only .audit/local-results.md and push it to audit/vram-memory.
Then show me the hand-back prompt from the end of the test document, filled in, ready to paste into the cloud session.
```

## Hand-back prompt

```
Local GPU test results are back for speedyrulz/ComfyUI-RulZnodes, branch audit/vram-memory.
If this is a new cloud session, clone speedyrulz/ComfyUI-RulZnodes and check out audit/vram-memory; otherwise pull audit/vram-memory. Read .audit/local-tests.md for what was tested and why, and .audit/local-results.md for the results.
Keep the fixes that passed. Fix or revert the ones that failed. If a new fix needs another GPU test, add a new round to the test document and hand it off again the same way.
When everything is settled, delete the .audit folder from the branch and finish as the shipping rule in the test document says.
```
