# Stability audit: local GPU and ComfyUI tests

- Repository: speedyrulz/ComfyUI-RulZnodes
- Base: `main` at commit `c303bf3` (version 1.31.0), merged into the branch on 2026-12-19
- Branch: `audit/stability` (version 1.31.1)
- Written by a cloud session with no GPU, no Windows and no ComfyUI install, then updated on the local PC
  after merging `main`. No GPU test has run yet.
- The CPU tests (`python -B -m pytest tests -q`) must pass in CI. On Windows three tests in
  `tests/test_person_select_browser.py` (`test_list_directory_errors_and_path_cleaning`,
  `test_list_directory_root`, `test_clean_path_and_is_image`) fail on plain `main` too: not from this branch.

The fixes and the CPU tests that cover them are in `tests/test_audit_stability_image.py` (A*),
`tests/test_audit_stability_edit.py` (B*) and `tests/test_audit_stability_text.py` (C*). This
document covers only what the cloud could not run: real CUDA, SageAttention, NVIDIA RTX VSR, a real
ComfyUI start and the ComfyUI frontend.

## How this audit finishes (shipping rule)

1. The PR from `audit/stability` into `main` stays open until `.audit/local-results.md` is pushed and
   every test below passes.
2. Fixes that passed stay. A fix that failed is fixed or reverted; a new fix that needs another GPU
   test gets a new round added to this document and is handed off the same way.
3. When everything is settled: delete the `.audit` folder from the branch, check that the PR's CI is
   green, and merge the PR into `main`. Per the repo's `.claude/ship.json`: squash merge, the version
   bump (1.31.1) is already in the PR and merging publishes it to the Comfy Registry; fetch `main`
   first and re-bump if another PR took 1.31.1. Never merge with red CI.
4. After the merge, post Jeff a summary of the changes in the project chat (his standing request).

## Placeholders

| Placeholder | Meaning |
| --- | --- |
| `<COMFY_ROOT>` | The ComfyUI folder that has `main.py`: `C:\ai\ComfyUI` (Windows; the WSL install is retired) |
| `<PY>` | That ComfyUI's Python: `C:\ai\ComfyUI\venv\Scripts\python.exe` |
| `<REPO>` | This checkout of ComfyUI-RulZnodes, on `audit/stability` |
| `<BASE>` | A second checkout of the base commit, made in step 0 |
| `<OUT>` | A scratch folder for result files, outside both checkouts |
| `<FACE_IMAGE>` | Optional: a portrait (1024 px or more) with the honeycomb skin texture; without it a synthetic image is used |

## Step 0: setup

```bash
cd <REPO>
git fetch origin audit/stability && git checkout audit/stability
git worktree add <BASE> c303bf3          # the base commit, for before/after comparisons
mkdir -p <OUT>
nvidia-smi                               # note the GPU, driver and free VRAM
<PY> -c "import torch,sys;print(sys.version);print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
<PY> -c "import sageattention" && echo sage ok      # T3 needs it
<PY> -c "import nvvfx" && echo nvvfx ok             # T4 needs it
```

On this PC (2026-12-19): run the commands from Git Bash with forward slashes in paths, and pick the
card before Python starts, because `gpu_check.py` uses the first card it sees. The RTX 5060 Ti is
idle and drives no display. Pick it by its UUID from `nvidia-smi -L`, since the index order changes:
`export CUDA_VISIBLE_DEVICES=GPU-<uuid>`. Check the name that the torch line above prints.
Make `<BASE>` from the clone in `C:\ai\ComfyUI\custom_nodes\ComfyUI-RulZnodes`.
`nvidia-vfx` and the Qwen, SDXL and Flux models are not installed there, so T4, T5.2 and T5.3 are
SKIPPED until they are. For T5 start a separate ComfyUI (`--base-directory`, port 8288) with an
export of the branch; do not restart or change the user's own ComfyUI.

No model downloads are needed for T1 to T4. T5 needs a Qwen Image 2.1 workflow the user already has.
Use one GPU for everything; run nothing else on it meanwhile, or the speed numbers mean little.

## T1. DeSkin Texture, base vs branch: same output, speed and VRAM (covers B1, B3, B4, B5, B6)

Proves that the changes to band detection (B6), the OOM retry (B3) and the channel handling (B4) leave
normal GPU runs unchanged.

```bash
cd <REPO>
for REV in base branch; do
  SRC=$([ $REV = base ] && echo <BASE> || echo <REPO>)
  <PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo $SRC deskin --out <OUT>/deskin_$REV.pt --batch 8 --size 1024
  <PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo $SRC deskin --out <OUT>/deskin_face_$REV.pt --batch 4 --image <FACE_IMAGE>
done
<PY> .audit/gpu_check.py compare <OUT>/deskin_base.pt <OUT>/deskin_branch.pt
<PY> .audit/gpu_check.py compare <OUT>/deskin_face_base.pt <OUT>/deskin_face_branch.pt
```

Skip the `<FACE_IMAGE>` lines if there is no such image. Run each pair twice and keep the second
numbers (the first run warms caches).

Pass: `max abs diff` of `out` and `mask` at most `1e-5`; the `info` text the same; branch time within
10% of base; branch peak VRAM within 5% of base.

## T2. DeSkin Texture on grey images and with little VRAM (covers B4, B3)

```bash
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin_grey --size 1024
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin_lowmem --out <OUT>/deskin_lowmem.pt --batch 16 --size 2048 --fraction 0.1
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> deskin --out <OUT>/deskin_full.pt --batch 16 --size 2048
<PY> .audit/gpu_check.py compare <OUT>/deskin_full.pt <OUT>/deskin_lowmem.pt
```

Pass:
- `deskin_grey` prints `PASS` (the base raised a conv error here).
- `deskin_lowmem` finishes without an exception; the console shows the node's "out of memory, using N
  frame(s)" message at least once; `compare` shows `max abs diff` at most `1e-4`.
- Note in the results whether the log showed a cuFFT error (`CUFFT_ALLOC_FAILED`) being retried. It
  may not happen on every GPU; "not triggered" is fine, a crash is a fail. If 0.1 is too small for the
  GPU to even start, try 0.2.

## T3. Qwen Sparse Sage: dense Sage fallback (covers B2)

Branch only. Needs `sageattention`.

```bash
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> sage
```

Pass: all three lines print `PASS` (real Sage matches normal attention, a forced Sage failure falls
back with one warning, an out-of-memory error is passed on). `SKIPPED` if sageattention is missing:
then record that and still do T5.

## T4. Resize Image Advanced with NVIDIA RTX VSR (covers B15)

Needs `nvidia-vfx` and an RTX card.

```bash
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <BASE> vsr --out <OUT>/vsr_base.pt
<PY> .audit/gpu_check.py --comfy <COMFY_ROOT> --repo <REPO> vsr --out <OUT>/vsr_branch.pt
<PY> .audit/gpu_check.py compare <OUT>/vsr_base.pt <OUT>/vsr_branch.pt
```

Pass: on the branch, all three `vsr:` lines are fine (the normal run works, the forced load failure
prints `PASS` with `exits=1`, the run after it prints `PASS`); `compare` shows `max abs diff` 0 and
similar time. On the base the forced-failure line is expected to print `FAIL (exits=0)`: that is the
bug being fixed, so record it but do not count it as a failure. `SKIPPED` if nvidia-vfx is missing.

## T5. ComfyUI: start, Qwen sampling and the frontend (covers C7, A6, A10, B2, B11, A14, B14)

Restart the ComfyUI instance that loads this checkout (ask the user first; it must be on
`audit/stability`). Then:

1. **Start-up (C7, A6, A10).** The log has no `[RulZnodes] ... disabled` line and no traceback from
   the pack. In the browser, the node search finds every RulZ node (compare the count with the base,
   or check `http://<host>:<port>/object_info` for 20+ classes with `RulZ` in their display names).
2. **Qwen Sparse Sage, base vs branch (B2, B11).** Open the user's Qwen Image 2.1 workflow with the
   "RulZ Qwen Sparse Sage Attention" node, fixed seed, 20 steps. Run it once on the base (`git
   checkout c303bf3` in the ComfyUI checkout, restart) and once on the branch. Record seconds per
   step and peak VRAM (ComfyUI log or `nvidia-smi --query-gpu=memory.used --format=csv -l 1`), and
   save both images. Pass: no error; the log still shows the "attention layers sparse at ..." line;
   the two images look the same (pixel diff, if measured, below 1/255 on average); speed and VRAM
   within 5% of base.
3. **Same node in front of a non-Qwen model** (any SDXL or Flux workflow, branch only). Pass: it
   samples normally; the log says "not a Qwen Image 2.1 model, attention runs dense".
4. **Frontend (A14).** Drop a `.txt` file on a "RulZ Load Image Batch (HEIC)" node and on a "RulZ
   Load Image (HEIC) - Reference" node. Pass: a warning toast "No image files in the drop" each time; dropping real
   images still fills them.
5. **Frontend (B14), optional.** If it is easy, make the Person Select preview route fail (for example
   select a checkpoint that does not exist, or stop the server mid-request) and check that the status
   line shows an HTTP status or error message, not "Unexpected token <".

Return ComfyUI to `main` afterwards only if the user asks; otherwise leave it on the branch and say so.

Not tested locally on purpose: the Claude and OpenRouter fixes (C1 to C6) call paid APIs; they are
covered by mocked CPU tests. Run them for real only if the user asks.

## Results template (copy to `.audit/local-results.md`)

```markdown
# Stability audit: local results

- Branch / commit tested: audit/stability @ <sha>
- Base commit: c303bf3
- PC: <GPU>, driver <ver>, CUDA <ver>, OS <Windows/WSL version>
- Python <ver>, torch <ver>, sageattention <ver or missing>, nvidia-vfx <ver or missing>, ComfyUI <commit or version>

| Test | Result (PASS/FAIL/SKIPPED) | Numbers | Notes |
| --- | --- | --- | --- |
| T1 deskin synthetic | | max diff out/mask, base vs branch s, MiB | |
| T1 deskin face image | | | |
| T2 deskin grey | | | |
| T2 deskin low VRAM | | max diff, cuFFT retry seen? | |
| T3 sage fallback | | cosine | |
| T4 RTX VSR | | max diff, base vs branch s | |
| T5.1 start-up | | node count | |
| T5.2 Qwen base vs branch | | s/step, peak VRAM, pixel diff | |
| T5.3 non-Qwen model | | | |
| T5.4 drop non-image | | | |
| T5.5 person select error | | | |

## Failures
<for each failure: the command, a short log excerpt, what was expected>

## Steps that were wrong or unclear
<what was done instead>
```

## Local session prompt

```
Local GPU test run for speedyrulz/ComfyUI-RulZnodes, branch audit/stability.
Find the local checkout of speedyrulz/ComfyUI-RulZnodes on this PC (Windows or WSL). If there is none, ask me before cloning it. Fetch and check out audit/stability; if that checkout has uncommitted work, stop and ask me first.
Read .audit/local-tests.md. A cloud session with no GPU or Windows wrote it.
Before running anything, tell me which GPU each test will use and roughly how long it takes, and wait for my OK.
Run the tests as written. Do not change the code; if a step is wrong or unclear, note it and do the closest sensible thing.
Write .audit/local-results.md from the template at the end of .audit/local-tests.md: for each test, pass or fail, the numbers, short log excerpts for failures, and this PC's setup (GPU, driver, CUDA, Python, torch and other key versions).
Commit only .audit/local-results.md and push it to audit/stability.
Then show me the hand-back prompt from the end of the test document, filled in, ready to paste into the cloud session.
```

## Hand-back prompt

```
Local GPU test results are back for speedyrulz/ComfyUI-RulZnodes, branch audit/stability.
If this is a new cloud session, clone speedyrulz/ComfyUI-RulZnodes and check out audit/stability; otherwise pull audit/stability. Read .audit/local-tests.md for what was tested and why, and .audit/local-results.md for the results.
Keep the fixes that passed. Fix or revert the ones that failed. If a new fix needs another GPU test, add a new round to the test document and hand it off again the same way.
When everything is settled, delete the .audit folder from the branch and finish as the shipping rule in the test document says.
```
