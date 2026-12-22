# Local GPU / Windows tests for audit branch `audit/repo-1221`

A cloud session with no GPU and no Windows wrote this. It fixed and tested everything it could on Linux CPU (1161
tests pass there). The tests below need what only your PC has: a CUDA GPU, Windows, a real ComfyUI with your models,
LLM Suite, your API keys or your photos.

- Repository: `speedyrulz/ComfyUI-RulZnodes`
- Base: `main` at `4b80698b06d2cf2dbb13000d0fa48b0daa371b05` (1.31.1)
- Branch: `audit/repo-1221` (1.33.1), commits `d8b717e` (fixes and tests) and `db6f601` (docs, wiki, version), then `main` merged in for 1.33.0 (RulZ KSampler Step)
- Round: 1

## How this audit finishes (the shipping rule)

1. The cloud session opened a **draft** pull request from `audit/repo-1221` to `main`. It stays open until the
   local results are back and every test below passes.
2. A failing test: fix the code (or revert that fix) on the branch. If the new fix needs another GPU run, add a
   "Round 2" section below with only the tests to repeat, and hand it off again the same way (the two prompts at
   the end).
3. When every test passes: delete the `.audit` folder from the branch in its own commit, mark the pull request ready
   for review, and merge it as the repository's `.claude/ship.json` says: **squash** merge into `main`, after the
   `tests.yml` checks pass (CI "wait"). The title follows the repo style, e.g. *Fix audit findings in the LLM, image
   and model nodes and bump to 1.33.1*. The version bump to 1.33.1 is already on the branch; merging it publishes
   to the Comfy Registry through `publish.yml`.
4. After the merge, tell the user to pull `main` in their ComfyUI copies and restart ComfyUI (a running ComfyUI
   keeps the old Python code; browsers load the new `web/*.js` on refresh).

## Fix IDs

| ID | Fix |
|---|---|
| A1 | OpenRouter / LLM Suite: a stalled answer stream is reported as a timeout, not "could not reach" |
| A2 | Generate Text: after out-of-VRAM, the failed batch's memory is freed before the cache is emptied |
| A3 | Answer cache: a frame is hashed once per run, without a full copy |
| A4 | LLM Suite: a stored key (env or file) is sent only to this PC, the LAN or `RULZ_LLM_SUITE_URL` |
| A5 | Claude: a key with spaces, line breaks or non-ASCII characters is refused with a clear message |
| A6 | Claude: PNG encoding stops as soon as it is too big (then JPEG) |
| A7 | Claude: more than 20 images are sent at most 3000 px per edge |
| M1 | Strength Sweep converts each part of the file once, not once per value |
| M2 | OFT/LoRA Loader re-runs when the file is retrained under the same name |
| M3 | Labeled Grid label wrapping: binary search instead of a quadratic scan |
| F1 | Simple Load Image Batch: linked `directory` / `recursive` pass validation |
| F1b | Reference loader: linked `count` (and linked slots) pass validation and change detection |
| F2 | Simple Load Image Batch skips dot files (macOS `._*`) |
| F3 | Image Browser thumbnails turn the small copy, not the full image |
| F4 | HEIC preview (/view) copies the picture only when needed |
| F5 | Image Browser: one Tab stop per list (thumbnails, folders); the check mark is hidden from screen readers |
| F6 | Image Browser routes refuse cross-site requests, also with `--enable-cors-header` |
| F7 | Image Browser: a path with a null byte is a 400, not a server error |
| F8 | Load Image Batch / Reference: dropped files are filtered by extension; skipped ones are named |
| F10 | Image loaders: the alpha mask is built in one buffer |
| C1 | Resize Image Advanced: a thin strip never resizes to 0 px |
| C2 | Mask Stitch: blend in place; feather blur in strips on the CPU |
| C3 | Mask Stitch: a greyscale edit stays grey |
| C4 | Person Select: the cached 16-bit image is never handed out itself |
| C5 | Resize Image Advanced: `pillarbox_blur` keeps an RGBA image's fill opaque |
| C8 | Person Select: the status line is a live region |
| C9 | Mask Intelligent Crop: `mask_threshold` 1.0 means fully masked |
| C10 | DeskinTexture: says when an image is too small to measure |

## Setup

Placeholders: replace them with your paths.

| Placeholder | What |
|---|---|
| `<REPO>` | Your checkout of ComfyUI-RulZnodes, on branch `audit/repo-1221` |
| `<BASE>` | A second checkout of the base commit, made with the command below (next to `<REPO>`) |
| `<PY>` | The Python of the ComfyUI you test with (e.g. `<COMFYUI>\python_embeded\python.exe`, or the venv's) |
| `<COMFYUI>` | That ComfyUI's folder (where `main.py` is) |
| `<PORT>` | Its port (default `8188`) |
| `<PHOTO>` | A big photo of yours: an iPhone HEIC taken in portrait, or a 40+ MP PNG/TIFF |
| `<MODEL>` | A diffusion model file (UNet/DiT, as Load Diffusion Model loads it) that you have an adapter for |
| `<RZ>` | A combined OFT/LoRA(/LoKr) file from RulZ AI Trainer for that model |

```bash
git -C <REPO> fetch origin audit/repo-1221
git -C <REPO> checkout audit/repo-1221
git -C <REPO> worktree add <BASE> 4b80698b06d2cf2dbb13000d0fa48b0daa371b05
<PY> -m pip install pytest psutil
```

`psutil` is only needed for peak memory on Windows. Remove the base checkout at the end with
`git -C <REPO> worktree remove <BASE>`.

## Tests

Rough times are for a warm PC. Before running anything, say which GPU each test will use and wait for an OK.

### L1. Full test suite on this PC (Windows and, if you have it, WSL) — no GPU, ~1 min each

**Proves:** every fix's unit tests pass on Windows paths and Windows Python too (null bytes in Windows paths raise for
any path (F7), `os.scandir` dot files (F2), the stalled-stream socket test (A1), the stored-key address rules
(A4)). **Covers:** all fixes.

```bash
cd <REPO>
<PY> -B -m pytest tests -q
```

**Pass:** `1161 passed, 2 skipped` (the 2 skips need a real ComfyUI). Any failure is a fail; copy its last 30 lines.

### L2. Benchmark, base against branch, CPU and GPU — 1 GPU, ~5 min

**Proves:** the memory and speed gains, and that results are unchanged, on your hardware. **Covers:** A2, A3, A6,
M3, F3, F4, F10, C2, C5.

```bash
cd <REPO>
<PY> .audit/bench.py --base <BASE> --branch <REPO> --gpu --image <PHOTO>
```

To pick the GPU, set `CUDA_VISIBLE_DEVICES` first (PowerShell: `$env:CUDA_VISIBLE_DEVICES="1"`). The script prints a
table and writes `.audit/bench-results.json` (do not commit it). Copy the printed table into the results.

**Pass, case by case** (the cloud run's numbers on a 4-core CPU are in brackets):

| Case | Pass when |
|---|---|
| `oom_release` (A2) | branch: `0 of 2` alive at each emptying and reserved under 100 MiB; base shows `2 of 2` and about 2048 MiB. This is the fix. |
| `stitch_cuda` (C2) | `same result: True`; branch `peak_vram_mib` not higher than base (the blend's two full-size temporaries are gone: up to about 170 MiB less here, unless another step sets the peak) |
| `pillarbox_cuda` (C5) | the `rgb` hash is the same for both; branch `rgba-fill-alpha-min 1.000`, base about `0.1` |
| `stitch_cpu` (C2) | `same result: True`; branch peak RAM lower [559 -> 368 MiB] and not slower [414 -> 278 ms] |
| `mask_rgba` (F10) | `same result: True`; branch peak RAM lower [379 -> 291 MiB] |
| `thumb_png` (F3) | branch peak RAM lower [369 -> 185 MiB]. `same result` is **False by design**: turning after the resize changes rounding (a few levels in a JPEG); the thumbnail is upright in both |
| `thumb_photo` (F3) | as `thumb_png`, with your photo (a HEIC is turned by its decoder, so expect a smaller gain there) |
| `heic_preview` (F4) | `same result: True`; branch peak RAM lower or equal [130 -> 97 MiB] |
| `encode_4k` (A6) | `same result: True`; branch faster [2155 -> 598 ms] |
| `digest_4k` (A3) | `same result: True`; branch faster [2756 -> 82 ms] and peak RAM about 0 [97 -> 2 MiB] |
| `wrap_label` (M3) | `same result: True`; branch faster [4404 -> 3 ms] |

A case that prints `skipped` (no CUDA, no pillow-heif) is "not run", not a fail. Times vary by a few percent between
runs; only a clear slowdown (over 20 %) counts as a fail.

### L3. Image loading in a real ComfyUI — no GPU work, ~15 min

**Proves:** the loader and Image Browser fixes work in the real server and frontend. **Covers:** F1, F1b, F3, F5,
F6, F7, F8, C8.

Start ComfyUI from `<COMFYUI>` with this branch installed (the pack's folder in `custom_nodes` must be `<REPO>`, or a
link to it). Then:

1. **Cross-site and bad paths (F6, F7).** In a terminal (PowerShell: use `curl.exe` and `-o NUL`):

   ```bash
   curl -s -o /dev/null -w "%{http_code}\n" "http://127.0.0.1:<PORT>/rulz/image_browser/list?path=~"
   curl -s -o /dev/null -w "%{http_code}\n" -H "Sec-Fetch-Site: cross-site" "http://127.0.0.1:<PORT>/rulz/image_browser/list?path=~"
   curl -s -o /dev/null -w "%{http_code}\n" "http://127.0.0.1:<PORT>/rulz/image_browser/list?path=~%00x"
   ```

   **Pass:** `200`, `403`, `400`. Then restart ComfyUI with `--enable-cors-header` added and run the second command
   again: **pass** is still `403` (base gives `200` there). Restart without the flag afterwards.
2. **Thumbnails (F3).** Open the **RulZ Image Browser** sidebar on a folder holding `<PHOTO>` and a portrait JPEG from
   a phone. **Pass:** both thumbnails are upright and look sharp.
3. **Keyboard (F5).** Click in the path box, then press Tab repeatedly. **Pass:** Tab lands on the folder list once,
   on the thumbnail grid once, and then leaves the pane (base visits every folder and thumbnail). In the grid, the
   arrow keys move between thumbnails; Tab out and Shift+Tab back returns to the thumbnail you left.
4. **Drops (F8).** Drag a `.png` plus an `.avif` or `.svg` (any non-loadable file) onto **RulZ Load Image Batch
   (HEIC)**, then onto **RulZ Load Image (HEIC) - Reference**. **Pass:** each time the `.png` is added, and a
   message names the skipped file. Nothing else is uploaded (check ComfyUI's `input` folder).
5. **Linked inputs (F1, F1b).** On **RulZ Simple Load Image Batch**, turn `directory` into an input and connect a
   String (primitive) node with a folder of images; queue once. On the Reference loader, connect an INT primitive
   (value 2) to `count`, pick images in slots 1 and 2, queue. **Pass:** both run without a "Prompt outputs failed
   validation" error, and the console shows no `IS_CHANGED` warning for the Reference node. (Base fails both: the
   linked folder raises `'NoneType' object has no attribute 'strip'` and the linked count gives *Invalid count:
   None*.)
6. **Person Select status (C8).** Add **RulZ Person Select (SAM3)**, open the browser's developer tools (F12), and
   inspect the status text next to **Clear selection**. **Pass:** the element has `role="status"` and
   `aria-live="polite"`. (A screen reader announces status changes; optional to check.)

### L4. Generate Text out-of-VRAM with a real model — 1 GPU, ~10 min, optional

**Proves:** after an out-of-VRAM batch, the next smaller batch starts with the memory given back (A2), with a real
language model. L2's `oom_release` already proves the mechanism; this is the end-to-end check.

Workflow: a text-generation model loaded for **RulZ Generate Text** (any you use), 32 prompts as a list into
`prompt`, `batch_size` 32 and `max_length` high enough that 32 rows do not fit (raise it until the console shows
`out of VRAM at 32 rows, batches of 16 from there`). Run it on the base and on the branch, watching
`nvidia-smi -l 1` in a second terminal.

**Pass:** the branch finishes all 32 answers; after the "out of VRAM" note, memory used drops before the next batch
starts. With base, note whether it ran out again at a smaller batch where the branch did not.

### L5. Strength Sweep timing with a real model — CPU only, ~5 min

**Proves:** the sweep converts the file once instead of once per value (M1). **Covers:** M1 (and M2 indirectly: the
file is re-read for each fresh node).

```bash
cd <REPO>
<PY> .audit/sweep_timing.py --comfyui <COMFYUI> --repo <BASE> --model <MODEL> --lora <RZ>
<PY> .audit/sweep_timing.py --comfyui <COMFYUI> --repo <REPO> --model <MODEL> --lora <RZ>
```

Add `--checkpoint` when `<MODEL>` is a full checkpoint. **Pass:** both make 8 models; the branch's median is lower
(expected: close to base's time for one value plus a little per extra value, instead of 8 times one value).

### L6. LLM nodes with LLM Suite and Claude — no ComfyUI GPU, ~10 min; part c costs money

**Covers:** A4, A5, A7.

a. **Stored key (A4).** Give LLM Suite's API server a key, set `RULZ_LLM_SUITE_API_KEY` to it (or put it in
   `llm_suite_api_key.txt`), leave the node's `api_key` empty, and start ComfyUI. Run **RulZ LLM Suite Vision** with
   `server_url` `http://127.0.0.1:<LLM Suite port>`: **pass** if it answers. Then set `server_url` to
   `http://example.invalid:1234` and run: **pass** if the console shows *not sending the stored API key to
   http://example.invalid:1234* (the run then fails to connect, which is expected).
b. **Claude key check (A5).** In **RulZ Claude Vision**, type a key with a space in the middle into `api_key`
   (e.g. `sk-ant-abc def`). **Pass:** the run stops at once with *The Anthropic API key has characters that cannot be
   sent*; nothing is billed.
c. **More than 20 images (A7), costs about 0.15 USD with claude-opus-5-5, ask first.** Feed 21 images of 4000 px or
   more (a batch, `image_mode` = all images in one request) with a short prompt and `max_tokens` 100. **Pass:** the
   branch answers. With base, record what happens (the API is expected to refuse images over its limit for requests
   of more than 20 images).

### L7. Person Select with a 16-bit image and SAM 3 — 1 GPU, ~5 min, optional

**Covers:** C4 (the SAM 3 path itself is unchanged).

Put a 16-bit greyscale PNG with a person in it into ComfyUI's `input` folder, pick it in **RulZ Person Select
(SAM3)**, and connect its `image` output to **RulZ Save Image**. Queue twice (the second run comes from the cache).
**Pass:** both runs finish, and the two saved files are identical (compare with `certutil -hashfile <file> SHA256`
on Windows or `sha256sum` in WSL).

### L8. Your own workflows, base against branch — 1 GPU, ~15 min, optional

**Covers:** C1, C2, C3, C5, C9, C10 in real use (no output change expected except the fixed cases).

Run one or two saved workflows that use Mask Intelligent Crop → edit → Mask Stitch, Resize Image Advanced and
DeskinTexture, with fixed seeds, once on base and once on the branch, saving the results. **Pass:** the images are
the same (hashes equal) or differ only in a case this audit fixed (an RGBA pillarbox fill, a greyscale edit). Mask
Stitch on the CPU can differ by at most one level in rare pixels (its blur now runs in strips; float rounding).

## Results template

Copy this into `.audit/local-results.md` and fill it in.

```markdown
# Local results for audit/repo-1221, round 1

## This PC
- OS / WSL:
- GPU(s) used, driver, CUDA:
- Python, torch, numpy, Pillow, pillow-heif versions:
- ComfyUI version (commit):

## Results
| Test | GPU | Result (pass / fail / not run) | Numbers / notes |
|---|---|---|---|
| L1 Windows suite | - | | |
| L1 WSL suite | - | | |
| L2 benchmark | | | (paste the table) |
| L3.1 cross-site / bad paths | - | | |
| L3.2 thumbnails | - | | |
| L3.3 keyboard | - | | |
| L3.4 drops | - | | |
| L3.5 linked inputs | - | | |
| L3.6 status live region | - | | |
| L4 Generate Text OOM | | | |
| L5 sweep timing | - | | base median: , branch median: |
| L6a stored key | - | | |
| L6b Claude key check | - | | |
| L6c Claude 21 images | - | | |
| L7 Person Select 16-bit | | | |
| L8 own workflows | | | |

## Failures
(for each failed test: the step, what happened, a short log excerpt)

## Notes
(steps that were wrong or unclear, and what was done instead)
```

## Local session prompt

```text
Local GPU test run for speedyrulz/ComfyUI-RulZnodes, branch audit/repo-1221.
Find the local checkout of speedyrulz/ComfyUI-RulZnodes on this PC (Windows or WSL). If there is none, ask me before cloning it. Fetch and check out audit/repo-1221; if that checkout has uncommitted work, stop and ask me first.
Read .audit/local-tests.md. A cloud session with no GPU or Windows wrote it.
Before running anything, tell me which GPU each test will use and roughly how long it takes, and wait for my OK.
Run the tests as written. Do not change the code; if a step is wrong or unclear, note it and do the closest sensible thing.
Write .audit/local-results.md from the template at the end of .audit/local-tests.md: for each test, pass or fail, the numbers, short log excerpts for failures, and this PC's setup (GPU, driver, CUDA, Python, torch and other key versions).
Commit only .audit/local-results.md and push it to audit/repo-1221.
Then show me the hand-back prompt from the end of the test document, filled in, ready to paste into the cloud session.
```

## Hand-back prompt

```text
Local GPU test results are back for speedyrulz/ComfyUI-RulZnodes, branch audit/repo-1221.
If this is a new cloud session, clone speedyrulz/ComfyUI-RulZnodes and check out audit/repo-1221; otherwise pull audit/repo-1221. Read .audit/local-tests.md for what was tested and why, and .audit/local-results.md for the results.
Keep the fixes that passed. Fix or revert the ones that failed. If a new fix needs another GPU test, add a new round to the test document and hand it off again the same way.
When everything is settled, delete the .audit folder from the branch and finish as the shipping rule in the test document says.
```
