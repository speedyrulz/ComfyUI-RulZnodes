# Local test handoff: UI/UX audit

- Repository: speedyrulz/ComfyUI-RulZnodes
- Branch: `audit/ui-ux`
- Base: `main` at `b0ee187` (1.28.4). The branch bumps the version to 1.28.5.
- Written by a cloud session with no GPU, no Windows and no ComfyUI. It checked the Python side with the CPU
  test suite (421 passed, 2 skipped) and every changed `web/*.js` with `node --check`. Nothing in the
  ComfyUI frontend was run, so the tests below need a real ComfyUI in a browser.

## Speed and VRAM

No compute path changed. The Python changes are tooltips, descriptions, one output name and one progress
label; the JavaScript changes are UI only. No speed or VRAM comparison is needed. Test 6 is a quick check that
Resize Image Advanced still gives the same output as on the base commit.

## Setup

- ComfyUI on this PC (WSL or Windows), with a recent frontend (one that has the sidebar tab API and the Vue
  nodes mode setting). Note its frontend version in the results.
- This pack checked out at `audit/ui-ux` in `<ComfyUI>/custom_nodes/ComfyUI-RulZnodes`. Restart ComfyUI after the
  checkout and hard-refresh the browser (Ctrl+Shift+R) so the new `web/*.js` load.
- A folder of at least 8 images: `<IMAGE_FOLDER>` (any JPG/PNG; a HEIC one too if you have one).
- For test 5: a SAM 3 checkpoint in `models/checkpoints` (`<SAM3_CHECKPOINT>`) and a photo with two or more people.
- Keep the browser's DevTools console open for every test and note any red errors that mention RulZ.

## Tests

### 1. Image Browser: keyboard in the thumbnail grid
Covers: arrow/Home/End navigation, Shift ranges, Ctrl+A, Esc, ArrowUp on the first row (web/image_browser.js).

1. Open the **RulZ Image Browser** sidebar tab, type `<IMAGE_FOLDER>` in the path box, press Enter.
2. Set the size menu to **Small** (three per row). Check that the menu reads Small / Medium / Large.
3. Click the first thumbnail twice (selects then deselects it) so it has focus, or Tab to it.
4. Press ArrowRight twice, ArrowDown once, ArrowLeft once. Focus should land on the 5th thumbnail (row 2, col 2).
5. Press ArrowUp twice: the first press goes to thumbnail 2, the second stays on thumbnail 2 (first row).
6. Press End, then Home: focus goes to the last, then the first thumbnail, scrolling it into view.
7. Press Space: thumbnail 1 is selected. Press Shift+ArrowRight twice: thumbnails 1 to 3 are selected; the
   counter says 3.
8. Press Ctrl+A: every thumbnail is selected. Press Esc: the selection is cleared and the counter says 0.
9. Type a filter that matches nothing ("zzz"), then click the empty list and press the arrow keys: no error.

Pass: every step behaves as written and the console shows no error.

### 2. Image Browser: keys stay out of the canvas
Covers: stopPropagation of handled keys and Delete/Backspace (web/image_browser.js).

1. Add any two nodes to the canvas and select one of them.
2. Focus a thumbnail in the browser (Tab or click). Press Delete, then Backspace. The selected node must still
   be in the workflow.
3. With a thumbnail focused, press Ctrl+A. Only the thumbnails get selected; the canvas nodes do not.
4. With a thumbnail focused, press Ctrl+Enter. The workflow is queued as usual (ComfyUI's shortcut still works).
5. With nothing selected in the browser and a thumbnail focused, press Esc: whatever ComfyUI normally does on
   Esc still happens (the key is not swallowed).
6. In the folder list (open a folder that has subfolders), Tab to a folder row, use ArrowDown/ArrowUp to move
   between rows and Enter to open one. Press Delete on a row: no node is deleted.

Pass: no canvas node is deleted or selected by keys pressed in the pane, and Ctrl+Enter still queues.

### 3. Image Browser: focus rings and labels
Covers: :focus-visible rings and aria-labels (web/image_browser.js).

1. Click in the path box, then press Tab repeatedly through the pane: path box, Up, Refresh, sort menu, All,
   None, filter box, size menu, To: menu, thumbnails, send button.
2. Each control shows a visible 2px ring when reached with Tab (not when clicked with the mouse). Text boxes
   also get a coloured border while focused.
3. Hover **None**: the tooltip says "Clear the selection".
4. Optional: in DevTools, Elements, check the path box, filter box and three menus have `aria-label`.

Pass: every control shows a ring when tabbed to.

### 4. Resize Image Advanced in Vue nodes mode
Covers: the `inputEl` guard and `read_only` (web/resize_image_advanced.js), the output rename (resize_image_advanced.py).

1. In Settings, turn on Vue nodes mode (the "Modern node design" / Vue nodes setting of your frontend).
2. Add **RulZ Resize Image Advanced**. Pass: it appears with its widgets and the console has no
   `Cannot read properties of undefined (reading 'readOnly')` error.
3. Connect a Load Image to `image_1` and a Preview Image to the first output, run it. The output is labelled
   `image` (was `IMAGE`) and the resolution text shows on the node.
4. Turn Vue nodes mode off and repeat steps 2 and 3 in the classic canvas: the read-only resolution box shows
   "Output resolution (run to compute)" before the run.
5. Load a workflow saved with 1.28.4 or earlier that uses this node with its first output connected. The link is
   still connected after the load.

Pass: no console error in either mode, the output is named `image`, old links survive.

### 5. Person Select toolbar (uses the GPU)
Covers: "Clear selection" button, titles and focus ring (web/person_select.js).

Ask before running: this one loads SAM 3 on a GPU (about a minute, a few GB of VRAM).

1. Add **RulZ Person Select (SAM3)**, choose `<SAM3_CHECKPOINT>`, upload the photo with people.
2. The toolbar shows **Upload image** and **Clear selection**; hovering them shows "Upload an image to this node"
   and "Deselect every mask".
3. Click a person to select them, then click **Clear selection**: the selection is gone.
4. Tab to the two buttons: each shows a focus ring.

Pass: as written, no console error.

### 6. Tooltips and same output (quick)
Covers: the Python tooltip and description changes.

1. Hover a few inputs: Resize Image Advanced `keep_proportion` (lists all eight modes), `width`, `device`;
   RulZ Load Image (HEIC) `image`; RulZ Random Prompt Selector `seed`; RulZ Simple Load Image Batch `reset`.
   Each shows a tooltip. Hover the node title of RulZ Disable Comfy Compiler and RulZ Qwen Sparse Sage
   Attention: each has a description.
2. Run Resize Image Advanced on one image with width 1000, height 0, keep_proportion `pad`, divisible_by 32 on
   this branch, then on the base commit (`git checkout b0ee187`, restart ComfyUI, run the same, check out
   `audit/ui-ux` again and restart). The resolution text matches.

Pass: tooltips show, and the two runs give the same resolution.

### 7. Random Prompt Selector upload error (optional)
Covers: toast instead of alert() (web/random_prompt_selector.js).

Hard to trigger on purpose. If you can (for example by stopping ComfyUI after the page has loaded, then using
**browse for text file**), the error shows as a red toast and the page is not blocked by a dialog. Otherwise
mark it "not run".

## Round 2 (after the round 1 results)

Round 1 (`.audit/local-results.md`) passed tests 1 and 3 to 7. Test 2 failed: Delete/Backspace on the pane's
buttons and menus deleted the selected canvas node, and Ctrl+A on them selected every node. Fix: one keydown
handler on the whole pane (`web/image_browser.js`, after `loadButton.onclick`) stops Delete, Backspace and
Ctrl/Cmd+A from reaching ComfyUI wherever the focus is in the pane. The branch also merged `main` (#52, tests) and
is now 1.28.6; the merged tests pass on CPU (860 passed, 2 skipped).

Run only this, on the branch head, with the same setup as round 1 (restart ComfyUI and hard-refresh the browser):

### 2b. Keys stay out of the canvas from every control
1. Add two nodes to the canvas and select one.
2. In the browser pane, Tab to each of: path box, Up, Refresh, a folder row, sort menu, All, None, filter box,
   size menu, To: menu, a thumbnail, the send button (select an image first so None and the send button are
   enabled). On each, press Delete, then Backspace, then Ctrl+A.
3. After each key, the selected canvas node is still there and no other canvas node got selected. (Delete and
   Backspace in the two text boxes edit the text, as before.)
4. With a thumbnail focused, Ctrl+Enter still queues the workflow, and Esc with nothing selected still reaches
   ComfyUI.
5. Repeat test 1 steps 3 to 8 quickly to confirm the grid keys still work.

Pass: no canvas node is deleted or selected from any control, and steps 4 and 5 behave as in round 1.

Add the round 2 results to `.audit/local-results.md` under a "## Round 2" heading (same table format, one row).

## How this audit finishes (shipping rule)

When the fixes are done and checked, open a PR from `audit/ui-ux` into `main`. Because this audit has a local
test handoff, leave the PR open until the results are back and every test passes, then merge it. The repo's
`.claude/ship.json` says how: wait for CI (never merge red), squash merge, PR title in the "Fix X and bump to
N.N.N" form, and the version bump in `pyproject.toml` is the Comfy Registry release (fetch `main` before merging;
if another PR took 1.28.6, bump again). Before merging, delete the `.audit` folder from the branch. After the
merge, the user wants a summary of the changes posted in the project chat.

## Results template (copy to .audit/local-results.md)

```
# Local results: UI/UX audit, branch audit/ui-ux

Commit tested: <sha>
PC: GPU <name>, driver <ver>, CUDA <ver>, Python <ver>, torch <ver>, ComfyUI <commit/version>,
frontend <version>, OS <Windows / WSL distro>, browser <name and version>

| Test | Result (pass / fail / not run) | Notes |
|---|---|---|
| 1. Grid keyboard | | |
| 2. Keys stay out of the canvas | | |
| 3. Focus rings and labels | | |
| 4. Resize in Vue nodes mode | | |
| 5. Person Select toolbar | | |
| 6. Tooltips and same output | | resolution base: ... branch: ... |
| 7. Random Prompt upload error | | |

## Failures
<for each failure: the step, what happened, a short console or log excerpt>

## Steps that were wrong or unclear
<what you did instead>
```

## Local session prompt

```
Local GPU test run for speedyrulz/ComfyUI-RulZnodes, branch audit/ui-ux.
Find the local checkout of speedyrulz/ComfyUI-RulZnodes on this PC (Windows or WSL). If there is none, ask me before cloning it. Fetch and check out audit/ui-ux; if that checkout has uncommitted work, stop and ask me first.
Read .audit/local-tests.md. A cloud session with no GPU or Windows wrote it.
Before running anything, tell me which GPU each test will use and roughly how long it takes, and wait for my OK.
Run the tests as written. Do not change the code; if a step is wrong or unclear, note it and do the closest sensible thing.
Write .audit/local-results.md from the template at the end of .audit/local-tests.md: for each test, pass or fail, the numbers, short log excerpts for failures, and this PC's setup (GPU, driver, CUDA, Python, torch and other key versions).
Commit only .audit/local-results.md and push it to audit/ui-ux.
Then show me the hand-back prompt from the end of the test document, filled in, ready to paste into the cloud session.
```

## Hand-back prompt

```
Local GPU test results are back for speedyrulz/ComfyUI-RulZnodes, branch audit/ui-ux.
If this is a new cloud session, clone speedyrulz/ComfyUI-RulZnodes and check out audit/ui-ux; otherwise pull audit/ui-ux. Read .audit/local-tests.md for what was tested and why, and .audit/local-results.md for the results.
Keep the fixes that passed. Fix or revert the ones that failed. If a new fix needs another GPU test, add a new round to the test document and hand it off again the same way.
When everything is settled, delete the .audit folder from the branch and finish as the shipping rule in the test document says.
```
