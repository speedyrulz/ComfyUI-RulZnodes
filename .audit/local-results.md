# Local results: UI/UX audit, branch audit/ui-ux

Commit tested: a8311f626b79711df0be4d1433c308301425eed1 (base for comparison: 6474724)

**Newer commits were not tested.** While the tests ran, the branch moved to 6201b3c (1.28.5, merge of main with #51).
That merge does not change the files behind tests 1 to 4, 6 (resize and tooltips) and 7: `web/image_browser.js`,
`web/person_select.js`, `web/resize_image_advanced.js`, `web/random_prompt_selector.js`, `resize_image_advanced.py` and
`person_select.py` are the same. It does change the shared image loading (`image_utils.py`, `heic_preview.py`), so
loading a photo in test 5 ran on the older code.

PC: GPU NVIDIA GeForce RTX 4060 Ti 16 GB (the only card the test server could see), driver 617.42,
CUDA 13.2 (torch build; driver supports 13.4), Python 3.12.3, torch 2.15.0+cu132, ComfyUI 0.48.0 (fork commit
c39f2c16), frontend 1.61.17, comfy-aimdo 0.6.2, comfy-kitchen 0.2.43, sageattention 2.2.0, pillow 13.0.0,
pillow-heif 1.9.0, numpy 2.5.5, OS Windows 11 Pro (10.0.26200) with WSL Ubuntu 24.04.5
(kernel 6.18.33.2-microsoft-standard-WSL2), browser: Claude desktop app's built-in browser, Chrome 156.0.8078.129.

| Test | Result (pass / fail / not run) | Notes |
|---|---|---|
| 1. Grid keyboard | pass | 12 images. All steps as written. End/Home also checked in Large, where the list really scrolls: the target was in view both times. |
| 2. Keys stay out of the canvas | **fail** (steps 1 to 6 pass, the pass line does not hold) | From thumbnails and folder rows nothing leaks. From the pane's **buttons and menus**, Delete/Backspace delete the selected canvas node, and Ctrl+A (tried on Up) selects the canvas nodes. See Failures. |
| 3. Focus rings and labels | pass | Every stop shows `solid 2px rgb(74, 144, 226)` with Tab, none after a mouse click on All or a thumbnail. Text boxes also get the coloured border. None's title is "Clear the selection". All five aria-labels present. |
| 4. Resize in Vue nodes mode | pass, with a caveat | In classic mode the resolution text did not appear after several real clicks on Run, though it did after others. ComfyUI's own text node failed the same way, so the cause looks to be outside this pack (see the frontend note below). No console error in either mode. Output is `image`. The text box is read-only in both modes. A workflow saved on 6474724 kept its link. |
| 5. Person Select toolbar | pass | sam3.1_multiplex_fp16, 4 people found, about 17 s from upload to result, including the model load. Click: 1 of 4 selected. Clear selection: selection back to `[]`. Titles and both focus rings correct. VRAM in use on the whole card: 1929 MiB before, 2261 MiB after the first detection, at most 2431 MiB seen while selecting and clearing. The first model load was not sampled, so the real peak may be higher. |
| 6. Tooltips and same output | pass | resolution base: `992 x 640 (0.61 MP), image_1 1234 x 777`; branch: the same. The output pixels are identical too (max difference 0). All 6 input tooltips and both title descriptions show on hover. |
| 7. Random Prompt upload error | pass | Red toast "Could not upload prompts_test.txt: Failed to fetch". No alert() call, page not blocked. |

## Failures

### Test 2: keys pressed on the pane's buttons and menus still reach the canvas

Setup: an Empty Image node selected on the canvas, focus on a control in the pane, one real key press.

| Focused control | Key | Canvas nodes before -> after |
|---|---|---|
| thumbnail, folder row | Delete, then Backspace | 2 -> 2 (correct) |
| Up button | Delete | 2 -> 1 |
| Refresh button | Delete | 1 -> 0 |
| Thumbnail order menu | Delete | 1 -> 0 |
| Thumbnail size menu | Delete | 1 -> 0 |
| "To:" menu | Backspace | 1 -> 0 |
| Up button | Ctrl+A | the remaining canvas node became selected |

Nothing is written to the console. All, None and the send button were not tried.

Cause, from reading web/image_browser.js: the keydown handlers are on the thumbnail list, the folder rows and the two
text boxes only, so keys pressed on the buttons and menus bubble up to ComfyUI. The base commit has the same four
handlers and none on the buttons or menus, so this looks like a gap that was already there, not a regression. It was
not run on the base commit.

It matters more now that the pane is made for the keyboard: after Tab to a menu, Delete silently removes the node that
is selected on the canvas.

## Observations that are not failures of this branch

- **ComfyUI frontend 1.61.17 sometimes does not call a node's `onExecuted`.** In classic mode the resolution text stayed
  empty or old after some successful runs, although the server sent the `executed` event with the right text. It is
  not specific to this pack: ComfyUI's own "Preview as Text" node in the same workflow missed the same runs.
  With both nodes wired up: 12 of 12 runs started by a scripted click on the Run button (`element.click()`) reached
  both nodes; 4 of 4 runs started by a real mouse click on Run right after that reached neither. Other real clicks on Run did work. The trigger was not found, and this was not
  run on the base commit. It may also be an effect of this test setup: the app's browser pane was not on screen, so
  the page ran in the background (down to about 1 FPS at times), and parts of the graphs were built by script. It was
  not checked in a normal browser window. Example:

  ```
  1376: event=1 resize=1 PreviewAny=1 shown=true
  1408: event=1 resize=0 PreviewAny=0 text=1376 x 512
  1416: event=1 resize=0 PreviewAny=0 text=1376 x 512
  ```

- When ComfyUI reuses a cached result, it sends no `executed` event for this node, so a newly added node with the same
  settings keeps its placeholder.
- Test 4: in this frontend `widget.inputEl` still exists in Vue nodes mode, so the new guard for a missing `inputEl` was
  not exercised. The base commit was not tried in Vue mode, so the original error was not reproduced here.
- Vue nodes mode shows the label `output_resolution` and an empty box before the run, not the placeholder text.
- The only console errors during tests 1 to 6 were 404s for `comfy.templates.json` and the `subgraphs` folder (a new,
  empty ComfyUI user folder), plus WebSocket errors while the server restarted. None mention RulZ.

## Steps that were wrong or unclear

- Setup: the pack was not switched inside the everyday ComfyUI, because that server was busy with a job. A separate
  ComfyUI process ran from the same install on port 8288, with its own custom_nodes folder holding only this pack
  (a `git archive` export of each commit). For test 6 the exports were swapped instead of using `git checkout`.
- Test 1 step 9: the click on the empty list puts the focus on the page body, so the arrow keys never reach the list's
  handler. There was no error, but the step does not exercise the empty-list case.
- Test 3 step 1: the folder rows are also Tab stops, between Refresh and the sort menu. None and the send button are
  skipped while nothing is selected, and All is skipped when everything is selected.
- Test 3 step 2: text boxes also show the ring when clicked with the mouse. That is how browsers apply
  `:focus-visible` to text fields.
- Tests 3 and 5, button titles: the browser's own tooltips do not appear in the screenshots used here, so they were
  checked through the `title` text of the hovered button.
- Test 4: the mode was switched through the frontend's settings API (`Comfy.VueNodes.Enabled`), not by clicking in
  Settings. Load Image and Preview Image were added and wired by script; the resize node was added through node search.
- Test 5: the photo was set on the node's file input directly, because the system file picker cannot be driven here.
- Test 7: the server was stopped first. The system file picker was replaced by a script that hands over a small .txt
  file; the click on **browse for text file** and the failed upload were real.

## Round 2

Commit tested: 47ddf42 (1.28.6; the code is the same as 6b6976e). Same PC, versions and setup as round 1, with a newly
started server and the browser file reloaded past its cache.

| Test | Result (pass / fail / not run) | Notes |
|---|---|---|
| 2b. Keys stay out of the canvas from every control | pass | 13 controls x Delete, Backspace, Ctrl+A = 39 real key presses, reached with Tab. After every one, both canvas nodes were still there and only the same node was selected. |

- Controls: path box, Up, Refresh, both folder rows, sort menu, All, None, filter box, size menu, To: menu, thumbnail 1,
  send button. One image was selected first, so None and the send button were enabled.
- Step 4: with a thumbnail focused, Ctrl+Enter queued the workflow and it ran successfully. Esc with a selection cleared
  it and did not reach ComfyUI; Esc with nothing selected did reach ComfyUI.
- Step 5: test 1 steps 3 to 8 gave the same results as in round 1.
- Control check: with the canvas itself focused, Delete still deletes the selected node.
- Backspace in the path box still edits the text.

Small cosmetic point, not a failure: Ctrl+A on the pane's buttons or menus now does the browser's own "select all", so
the text of the whole ComfyUI page is highlighted in blue. It was still highlighted after clicking None and a thumbnail.
The new handler stops the key from reaching ComfyUI but does not cancel the browser's default action. Calling
`preventDefault()` for Ctrl/Cmd+A when the focus is not in a text box should avoid it (not tried). Whether 1.28.3 also
highlighted the text was not checked.
