# Image loading

Detailed reference. For install and an overview, see the [README](../README.md).

**On this page**

- [RulZ Load Image (HEIC)](#rulz-load-image-heic)
- [RulZ Load Image Batch (HEIC)](#rulz-load-image-batch-heic)
- [RulZ Load Image (HEIC) - Reference](#rulz-load-image-heic---reference)
- [RulZ Image Browser](#rulz-image-browser)
- [RulZ Simple Load Image Batch](#rulz-simple-load-image-batch)
- [RulZ Dataset Check](#rulz-dataset-check)
- [RulZ Save Image](#rulz-save-image)

## RulZ Load Image (HEIC)

<img alt="RulZ Load Image (HEIC) showing a .heic photo, with its filename output in a Preview as Text node" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/load_image_heic.webp" width="520">

`LoadImageWithFilenameHEIC`: a `LoadImage` replacement that also loads `.heic` / `.heif` files and outputs the filename.

| Output | Description |
|---|---|
| `image` | The image. Files with several frames (animated GIF or WebP, multi-page TIFF) load as a batch; frames whose size differs from the first are skipped. |
| `mask` | 1 − alpha, so transparent areas are white. Palette transparency and a PNG's transparent colour (tRNS) count too. All black when the image has no transparency. |
| `filename` | The file's name without folder or extension, e.g. `IMG_0042`. |

It lists the image files at the top level of ComfyUI's `input` folder. HEIC / HEIF needs `pillow-heif`.

<details>
<summary>File types, rotation and previews</summary>

- Lists PNG, JPEG (`.jpg`, `.jpeg`, `.jfif`), WebP, BMP, GIF and TIFF files from the top level of ComfyUI's
  `input` folder, plus HEIC / HEIF when `pillow-heif` is installed. Files in subfolders are not listed.
- The upload button's file picker is widened to allow HEIC/HEIF, and HEIC files are accepted even when
  Windows reports no MIME type for them (`web/heic_upload.js`).
- Previews: browsers can't render HEIC, so `heic_preview.py` adds a middleware that serves `.heic` / `.heif`
  files as JPEG from ComfyUI's `/view` endpoint. The conversion happens in memory; no extra files are created.
- EXIF rotation is applied, so phone photos come out upright.
- 16-bit greyscale PNG / TIFF files load at their full range (the stock conversion turns them almost white).
- Multi-picture JPEGs (MPO, from many phones and cameras) load as the main photo only, not as a batch with
  the hidden second view or depth map.

</details>

<details>
<summary>Damaged files</summary>

- A HEIC file that was not copied completely stops the run with an error that names the file, because the missing
  part would come out black or green. A file with several pictures is not checked this way. A cut-off PNG or JPEG loads the part that is there, as in ComfyUI's own **Load Image**.
- A file that cannot be read, because it is damaged or not really an image, stops the run with an error that names the file: replace it or pick
  another one.

</details>

## RulZ Load Image Batch (HEIC)

<img alt="RulZ Load Image Batch (HEIC) with four images in its list" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/load_image_batch_heic.webp" width="300">

`LoadImageBatchHEIC`: the same loader and outputs as **RulZ Load Image (HEIC)**, but it holds a list of images.

1. Drag several images onto the node, or pick them with **Choose images to upload**.
2. Queue one run per image. Each run loads the first image in the list and then moves on to the next.

To load the whole list in one run instead, turn on **output_mode** (**list**).

<details>
<summary>Adding images</summary>

- Drag several images onto the node, or pick several with **Choose images to upload**, to add them to the list.
- They are uploaded to ComfyUI's input folder and added in natural filename order (`img2` before `img10`).
- Dropping more adds them to the end.
- If an upload fails, an error message names the file and the reason.
- Files the loader cannot read (an `.avif`, `.svg` or `.txt`, say) are not uploaded; a message names them.
- Picking a file from the `image` dropdown or pasting an image adds it to the list too.
- **Clear list** empties the list but keeps the picture in `image`, so a run still loads that one.
- An image you have just saved in ComfyUI's Mask Editor takes the place of the current one instead.
- The list is saved with the workflow (in the node's properties), so it survives a reload.

</details>

<details>
<summary>The queue line and what each run loads</summary>

The `queue` line shows how many images are available, and the preview shows the first one. It can also read:

| `queue` line | Meaning |
|---|---|
| *empty, runs image above* | The list is empty: a run loads the picture in the `image` dropdown. |
| *uploading 3 / 12* | Files are uploading. |
| *done, last image stays* | The last image has been loaded. Another run loads it again, and images added now replace it. |
| *3 images, sent as one list* | `output_mode` is on. |
| *already sent* | The list was sent in **list** mode. Another run sends it again, and images added next replace it. |
| *output_mode is connected* | The toggle comes from a connected node. |

- Each queued run uses the first image and then moves on: the count drops by 1 and the preview shows the next image.
- A run that does not include this node (it is muted or bypassed, or you ran only another branch) leaves the list as
  it is.

</details>

<details>
<summary>One image or a list (output_mode)</summary>

- Off (**one image**, the default): one image per run, as described above.
- On (**list**): one run loads every image in the list.

In list mode:

- `image`, `mask` and `filename` are lists with one entry per image, in list order, and the nodes after it run once
  per image.
- Each image keeps its own size (nothing is resized) and has its own mask and its own name (without folder or
  extension).
- The node shows its progress, and **Cancel** stops it between two images.
- The list stays after the run.
- A workflow run through the API without a list loads just the `image` file.

The toggle can also come from a connected node. When that is a plain on/off node, the list behaves as described here.
When the value is worked out during the run, the run still loads what it says, but the list on the node moves on by one
image either way.

The three outputs are lists in both modes; in **one image** mode each holds one item, which downstream nodes treat like
a plain output.

</details>

## RulZ Load Image (HEIC) - Reference

`LoadImageReferenceHEIC`: loads several reference images with one node instead of a pile of Load Image nodes.
Every slot loads the same way as **RulZ Load Image (HEIC)**.

| Input | Description |
|---|---|
| `count` | How many slots to use, 1 to 16, default `1`. Only slots 1 to `count` are shown, checked and loaded. |
| `image_1` to `image_16` | The file for each slot, picked from the same list as **RulZ Load Image (HEIC)** (PNG, JPEG, WebP, BMP, GIF, TIFF, and HEIC / HEIF when `pillow-heif` is installed). |

**Outputs:** `image_1` to `image_16`, one `IMAGE` per slot. There are no mask or filename outputs. The node only
has as many outputs as `count`.

Each slot has a dropdown, its own **Upload image N** button and a numbered thumbnail. Every visible slot needs an image:
pick or upload one, or lower `count`.

<details>
<summary>Uploading and dropping images</summary>

- **Upload image N** takes several files at once. They are uploaded to ComfyUI's `input` folder and fill the
  slots in natural filename order (`img2` before `img10`), starting at slot N. `count` grows to fit.
- Drag images onto a thumbnail to fill from that slot on. Dropping on the node anywhere else fills from slot 1.
- While files upload, the first slot being filled counts them, for example *Uploading 3 / 12*.
- Files beyond slot 16 are ignored and a message says how many.
- If an upload fails, an error message names the file and the reason. Files the loader cannot read (an `.avif`, `.svg`
  or `.txt`, say) are not uploaded; a message names them.
- Uploaded files can be picked in the other slots' dropdowns too.

</details>

<details>
<summary>Empty, hidden and missing slots</summary>

- Only slot 1 of a new node starts with a file. The slots that `count` adds start empty, so nothing is sent that you
  did not choose.
- Lowering `count` hides the slots above it and removes their outputs, which drops any links on them. Raising it brings
  the slots and outputs back, but not the links.
- The file chosen in a hidden slot is kept, and a hidden slot with a missing file does not stop the run.
- A visible slot that is empty or whose file is missing stops the run with an error that names the slot, for example
  *Image 3: 'x.png' was not found in ComfyUI's input folder*. ComfyUI may list the same message once for every setting
  of the node; it is one problem.
- The node runs again when the file in any visible slot changes, and not when a hidden slot's does.

</details>

<details>
<summary>Connecting count or a slot to another node</summary>

- `count` can come from a connected node. Set `count` on the node as high as you need first, because the node shows only
  that many slots and outputs.
- Slots 2 and up are then checked when the node runs, before any image is loaded, and not earlier. So is a slot whose
  image comes from a connected node.

</details>

## RulZ Image Browser

<img alt="RulZ Image Browser sidebar with three of six thumbnails selected, next to a RulZ Load Image Batch (HEIC) node holding three images" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/image_browser.webp" width="520">

A tab in ComfyUI's left sidebar (the **RulZ Image Browser** button) rather than a node in the node menu. It sends images
from a folder to a RulZ loader node without dragging files in from a file manager. It needs a ComfyUI frontend with
sidebar tabs; on an older one the console says the browser is unavailable.

1. Type or paste a folder path and press Enter, or pick a folder from the list.
2. Click the images you want. Shift-click selects a range.
3. Pick the node in the **To:** menu and press the button beside the thumbnails.

| To | Button | What the node gets |
|---|---|---|
| Load Image Batch (HEIC) (the default) | **Add to batch** | The selected images are added to its list, the same as dropping them on the node. |
| Reference (16 slots) | **Set slots** | The selected images replace its slots, from slot 1, and `count` becomes the number sent. Only the first 16 are sent. |
| Person Select (SAM3) | **Send** | The first selected image becomes its `image`, which clears its mask selection. |
| Load Image (HEIC) | **Send** | The first selected image becomes its `image`. |
| Simple Load Image Batch | **Use this folder** | Its `directory` becomes the folder you are viewing. Nothing has to be selected and no images are copied. |

> **Warning:** ComfyUI has no login, so only let people you trust reach your ComfyUI. Other devices can open only its
> `input`, `output` and `temp` folders in the browser, unless you allow more; see *Access from other devices* below.

<details>
<summary>Opening folders</summary>

- Type or paste a folder path and press Enter, or move around with the folder list and **Up**. `~` (your home folder)
  and paths in quotes (Windows **Copy as path**) work.
- On Windows, **Up** from a drive root lists the drives.
- **Refresh** opens the path in the box, or reloads the folder and keeps the selection.
- Escape in the box puts back the folder being shown. The box shows the end of a long path; hover over it to read all
  of it.
- The first time it opens it shows the last folder used, or else your home folder.
- When the last folder cannot be opened, for example because its drive is not connected, a message names it, and your
  home folder opens instead, or else the top of the folder list (the drives on Windows). The browser tries the last
  folder again the next time you load ComfyUI, unless you open another one.
- Folders and images whose names start with `.` or `$` are not listed. On Linux, names that are not valid UTF-8 (from
  an old disk or zip file, for example) cannot be opened from the browser; the line above the thumbnails says how
  many were left out.

</details>

<details>
<summary>Sorting, thumbnail size and search</summary>

- **Order:** **By name**, **Newest first**, **Oldest first**, **Largest first** or **Smallest first** (by file size).
  The pane remembers the order.
- **Thumbnail size:** the **Small** / **Medium** / **Large** menu shows three, two or one per row. It starts on
  **Large**, and the pane remembers your choice.
- Hover over a thumbnail for its file size and date. Transparent areas are shown in grey.
- HEIC / HEIF files are included when `pillow-heif` is installed.
- **Search names** shows only the images whose names contain every word you type, in any order and upper and lower case
  alike: `beach 2024` finds `Beach trip 2024.jpg`. Enter searches at once; Esc clears the box.
- **Date menu** (by the file's date): **Today**, **Last 7 days**, **Last 30 days**, **This year**,
  **Older than a year**.
- **File-size menu:** **Under 1 MB**, **1 to 5 MB**, **5 to 20 MB**, **Over 20 MB**.
- The line above the thumbnails says how many of the folder's images are shown. When nothing matches, **Clear search**
  empties the box and sets both menus back to any.

</details>

<details>
<summary>Searching subfolders</summary>

**Subfolders** searches the folder and every folder below it, with the same box and menus.

- It shows the folder's own images first, then each level of subfolders. By name sorts folder by folder.
- Each thumbnail shows the folder it is in, and the words you type also match folder names (`trip beach` finds the
  beach photos in a `Trip 2024` folder).
- A search stops at 2000 images or after 10 seconds, so a whole drive or a slow network share can't hold the pane up.
  The line above then says so, and a narrower search or a subfolder finds the rest.
- Links to other folders (symlinks, and Windows junctions such as `Application Data`) are not followed, so a link can't
  send the search round in circles.
- Folders it can't read are left out; hover over the line above to see how many.
- The pane does not remember **Subfolders**, so opening a big folder later never starts a slow search by itself.
- The search runs in ComfyUI's server and reads only folder listings and each file's date and size, never the images.
- Other devices can search only the folders they may open (see *Access from other devices*).

</details>

<details>
<summary>Selecting images</summary>

- Click a thumbnail to select or deselect it; Shift-click selects the range from the last clicked one.
- **Select all** selects every image the search shows and **Clear selection** deselects them all.
- Images stay selected when the search hides them, also when you search for something else, and are still sent. So you
  can pick images from several searches and send them together.
- Opening another folder clears the selection.
- The counter to the right of the thumbnails shows how many are selected, and the line under it how many of those the
  search does not show.
- Only the thumbnails scroll: the path, the menus, the counter and the main button stay in view. (In a very short window
  the whole pane scrolls.)

</details>

<details>
<summary>Keyboard</summary>

| Keys | In the thumbnails |
|---|---|
| Tab | Goes to the thumbnails in one step |
| Arrow keys | Move between them (up and down by a row) |
| Home, End | Go to the first and last |
| Enter, Space | Select or deselect |
| Shift with an arrow key, Home, End, Enter or Space | Selects the range |
| Ctrl+A (Cmd+A on a Mac) | Selects every image the search shows |
| Esc | Clears the selection |

- The folder list is one Tab step too: the up and down arrows move between folders, Home and End go to the first and
  last, and Enter or Space opens one.
- While the focus is anywhere in the pane, these keys, Delete and Backspace do not reach ComfyUI's canvas, so they never
  select or delete nodes.
- ComfyUI's other shortcuts, such as Ctrl+Enter to run and Ctrl+S to save, work from every part of the pane, the path and
  search boxes included.

</details>

<details>
<summary>How images are sent</summary>

- The pane remembers the node picked in the **To:** menu, and the main button is named after what it does for that node.
  When it is greyed out because nothing is selected or no folder is open, a line above it says what to do first.
- "First" in the table above means first in the order shown, counting selected images the search hides where they would
  be. When the node takes fewer images than are selected, a message says how many were left out.
- The images (or the folder) go to the selected node of the chosen kind. With none selected they go to the first one in
  the workflow (subgraphs included), and the message names its node number if there are several. If the workflow has
  none, one is added.
- For the nodes that take images, the button hands over the selected ones in the order shown and then clears the
  selection. An image that could not be used stays selected and a message says why.
- Images from outside ComfyUI's input folder are copied into it. An image that is already in the input folder (or a
  subfolder of it) is used where it is, and one with the same name and content as a file there is not copied again. A
  different file with the same name is copied as `name (1).jpg`.
- **Use this folder** also takes a path you have typed but not opened yet. It leaves the other settings of
  **RulZ Simple Load Image Batch** alone, so a folder you used before resumes where it stopped. To read subfolders too,
  turn on `recursive` on the node. If its `directory` comes from a connected node, a message says so and nothing changes.

</details>

<details>
<summary>Access from other devices</summary>

The folder is read on the machine that runs ComfyUI, so with a remote ComfyUI it browses that machine.

| Browser | Folders it can open |
|---|---|
| On the machine that runs ComfyUI | Any folder |
| On another device (with `--listen` or through a tunnel) | ComfyUI's `input`, `output` and `temp` folders, and those you allow |

**To allow more folders**, set the `RULZ_IMAGE_BROWSER_FOLDERS` environment variable before you start ComfyUI: folders
separated by `;` on Windows and `:` on Linux and macOS, for example `D:\Photos;E:\Datasets`, or `*` for every folder.
With `*`, anyone who can reach your ComfyUI can view and copy any image on the machine.

**To count as that machine**, open ComfyUI as `localhost`, `127.0.0.1` or its IP address, not by a computer name.

- If a privacy setting hides the `Referer` header, its IP address does not work.
- If ComfyUI runs in WSL, `localhost` normally works from Windows too.

**Proxies and tunnels:**

- A proxy on the same machine that hides where visitors come from (no `X-Forwarded-For` header) makes them count as that
  machine, so let it add that header.
- A tunnel that passes on raw connections (`ssh -R`, a TCP tunnel) cannot add it, so only give trusted people its
  address.

**What this does not cover:**

- This limits the sidebar tab only. Anyone who can reach your ComfyUI can also run workflows, and
  **RulZ Simple Load Image Batch** reads images from any folder it is given.
- Requests that a page on another website makes are refused when you open ComfyUI as `localhost` or `127.0.0.1`, also with
  `--enable-cors-header` (which turns ComfyUI's own check for them off). With `--listen`, such a page gets at most the
  folders other devices may open.

</details>

## RulZ Simple Load Image Batch

<img alt="RulZ Simple Load Image Batch after its first run, showing 1 / 5, feeding a Preview Image" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/simple_load_image_batch.webp" width="640">

`LoadImageBatchSimple`: walks through every image in a directory, one image per queued run.

| Input | Description |
|---|---|
| `directory` | Folder to read, as a full path such as `D:\Photos`. Empty (the default) reads ComfyUI's `input` folder. **RulZ Image Browser** can fill it in: pick this node in its **To:** menu. |
| `reset` | Default off (**resume**): continue from where the last run stopped. On (**restart**): start from the first image. While it is on, every run loads the first image, so turn it off again after one run. |
| `loop` | Default on (**wrap**): go back to the first image after the last one. Off (**stay**): keep returning the last image. |
| `recursive` | Default **off**. On (**subfolders**): also reads the images in every subfolder, in natural path order (`a/img2` before `a/img10`, and folder `a` before folder `b`). Folders whose names start with `.` or `$` are skipped. |

| Output | Description |
|---|---|
| `image` | The image. Animated files give their first frame. |
| `filename` | The file name with extension. With `recursive` on, the path below `directory`, e.g. `trip/IMG_0042.heic`. |
| `total_images` | How many images the folder has (including subfolders with `recursive` on). |
| `current_index` | The position of this image, from 0. |
| `mask` | 1 − alpha, so transparent areas are white. All black when the image has no transparency. |
| `name` | The file name without folder or extension, e.g. `IMG_0042`, as the other loaders' `filename` output. |

After each run the node shows `current / total — filename`.

<details>
<summary>Folder path</summary>

- `~` and paths in quotes (Windows **Copy as path**) work in `directory`.
- A path that is not full is looked up from the folder ComfyUI was started in, not from `input`.
- The image count is detected automatically.
- `directory` and `recursive` can come from a connected node; the folder is then checked when the run starts.

</details>

<details>
<summary>File types and order</summary>

- Reads the same files as **RulZ Load Image (HEIC)**: PNG, JPEG (`.jpg`, `.jpeg`, `.jfif`), WebP, BMP, GIF and
  TIFF, plus HEIC / HEIF when `pillow-heif` is installed. They are decoded the same way too: EXIF rotation is
  applied, 16-bit greyscale files keep their full range, and a multi-picture JPEG gives its main photo.
- Images are taken in natural filename order (`img2` before `img10`). Files whose names start with `.` are skipped,
  such as the `._IMG_0042.jpg` files macOS leaves on USB drives and network shares.

</details>

<details>
<summary>How progress is saved</summary>

- Progress is saved per directory in `ComfyUI/user/rulznodes/batch_state.json`, so queueing 5 runs and then 5 more covers
  all 10 images, even across a ComfyUI restart or an update of this pack.
- With `recursive` on, the folder keeps a separate place, so switching it does not lose either one.
- Files added to or removed from the folder are picked up on the next run.
- The name of the last image is saved too, so you can move or delete finished files between runs and it still goes on
  with the next one.
- If the progress file cannot be written, the place is kept until ComfyUI restarts and the node says so.
- A damaged progress file is moved aside as `batch_state.json.corrupt-<date-time>` (with a message in the console)
  instead of being overwritten, and progress starts again from the first image.

</details>

<details>
<summary>Errors and older workflows</summary>

- A folder that doesn't exist or has no images stops the run with an error naming it.
- An image that cannot be read stops that run with an error that names it, and the next run goes on with the next
  image. With `reset` on, or when it is the last image and `loop` is off, remove or replace the file first.
- `mask`, `name` and `recursive` were added in 1.21.0 after the existing outputs and inputs, so older workflows
  load with their links and settings unchanged.

</details>

## RulZ Dataset Check

`RulZDatasetCheck`: checks images for a training dataset before you caption or train on them. It finds images that are
too small, blurry, or near-copies of another image, and gives the good ones and the rejected ones separately, with a
report. It deletes and changes nothing.

Put it between a loader and a captioning node. To compare images with each other, they have to arrive together, so use
**RulZ Load Image Batch (HEIC)** with **output_mode** on (**list**):

`RulZ Load Image Batch (HEIC) -> RulZ Dataset Check -> a Vision node -> RulZ Save Image`

| Input | Description |
|---|---|
| `images` | The images to check. They can differ in size. |
| `min_side` | Reject an image whose shorter side has fewer pixels than this. Default `512`. `0` turns the check off. |
| `min_sharpness` | Reject an image whose sharpness score is below this. Default `40`. Higher is stricter, `0` turns the check off. |
| `duplicates` | Default on (**reject**): of several images that look the same, keep the best one. |
| `duplicate_distance` | How much two images may differ and still count as the same. Default `10`, from 0 to 32. Lower is stricter: `0` finds only near-identical copies. |
| `filename` | Optional. The loader's `filename` output. The names are used in the report and passed on. |

| Output | Description |
|---|---|
| `images`, `filename` | The images that passed every check and their names, in the original order. |
| `rejected`, `rejected_filename` | The images that failed a check and their names. |
| `report` | Text: a summary, then one line per image with its size, sharpness score and the reason it was rejected. |

**Finding your threshold:** run it once, read the scores in `report` (connect it to a **Preview as Text** node) and set
`min_sharpness` just below the softest image you want to keep. The default rejects only clearly blurred images, so
slightly soft ones pass.

<details>
<summary>What the sharpness score can and cannot tell</summary>

- The score is measured on a copy scaled down to 512 pixels, so a large photo that is only a little soft at full size
  still counts as sharp.
- It looks at the sharpest parts of the image, so a sharp subject on a blurred background passes.
- Very smooth, dark or low-contrast images, such as fog, a plain sky or a night photo, can score low even when they are
  in focus, so read the report before you throw rejected images away.
- The score cannot tell detail of the picture from other sharp edges. Black bars or a border, a watermark, a date stamp
  and other text, and film grain or noise all count as sharp, so a blurry image that has them can pass. Crop borders
  and check such sets by eye. For a noisy set, raise `min_sharpness`.

</details>

<details>
<summary>What counts as a duplicate</summary>

- **Found:** resized, re-saved and slightly brighter or darker copies, and burst shots with a little camera shake (up to
  about 2% of the width).
- **Kept:** images with the same background but a different subject, images where the subject clearly moved (by 10% of
  the width or more), and cropped, rotated or mirrored copies.
- **Can be missed:** a very small change, or one only at the very edge (the outer 3%), can be missed, for example in
  screenshots that are almost the same.
- **Too many duplicates?** If images you want are called duplicates, lower `duplicate_distance`.
- **Which one is kept:** the copy with the most pixels; at the same size the first one, unless another is clearly sharper
  (at least twice the score). An image that fails another check never counts as the copy to keep.
- Duplicates are only found among the images of one run. With **RulZ Simple Load Image Batch**, which loads one image
  per run, only the size and sharpness checks do anything.

</details>

<details>
<summary>Batches, names and empty outputs</summary>

- When nothing is rejected, the nodes after the `rejected` outputs are skipped, and the same goes for the kept outputs
  when everything is rejected.
- A batch is checked image by image. With one name for the batch, the names become `name_01`, `name_02` and so on.
  With as many names as there are images in all the batches together, each image keeps its own.

</details>

## RulZ Save Image

`RulZSaveImage`: saves images under a name you choose instead of ComfyUI's running counter, as PNG, JPEG or
WebP, and can write a caption file next to each image.

- **To keep the original names**, connect a loader's `filename` output.
- **With RulZ Simple Load Image Batch**, connect its `name` output instead. Its `filename` includes the extension (and,
  with `recursive` on, the subfolder), so the files would be called `IMG_0042.jpg.png`.
- **To build a training dataset in one queue**, also connect a vision node's text to `caption`.

| Input | Description |
|---|---|
| `images` | The images to save. |
| `filename` | The name without extension: a loader's `filename` output, or `name` on **RulZ Simple Load Image Batch**. Default `ComfyUI`. Characters Windows does not allow in names become `_`. |
| `suffix` | Added after the name, e.g. `_edit` gives `IMG_0042_edit.png`. |
| `subfolder` | A folder inside ComfyUI's `output` folder, e.g. `dataset/v1`. Created when missing. A path that leads outside `output` (`..`, a drive or an absolute path) stops the run with an error. |
| `format` | `png` (default), `jpeg` (the files end in `.jpg`) or `webp`. |
| `quality` | JPEG and WebP quality, 1 to 100, default `95`. WebP at `100` is lossless, including the colours under transparent areas. PNG ignores it. |
| `embed_workflow` | Default on: the workflow is stored in the file, as ComfyUI's **Save Image** does, so dropping a PNG on ComfyUI loads it again. It includes any API key typed into a node, so turn it off for files you share. ComfyUI's `--disable-metadata` flag turns it off too. |
| `on_exists` | `add number` (default): an existing file is kept and the new one is saved as `name (1).png`, `name (2).png`, and so on. `overwrite`: the file is replaced. |
| `caption` (optional) | Text written to a file with the image's name, e.g. `IMG_0042.txt`, in UTF-8. |
| `caption_prefix` (optional) | Put before the caption, e.g. a trigger word. `ohwx` and `a red fox` give `ohwx, a red fox`. |
| `caption_extension` (optional) | `.txt` (default) or `.caption`. |

**Output:** `paths`, the saved files relative to the output folder, one per line. The node shows the saved
images like **Save Image** does.

<details>
<summary>Existing files and equal names</summary>

- With `add number`, a name counts as taken when the image or, with a caption, its caption file exists.
- With `overwrite`, a file is replaced, except when it was saved earlier in the same run.
- With `overwrite`, the caption file is replaced too when there is a caption or prefix to write, and an old caption of
  the same name with the other extension is then deleted. With neither, a caption file that is already there stays as it
  is.
- With `overwrite`, images of one run that have the same name (`cats/1.png` and `dogs/1.png`, or one typed name for a
  list) are numbered too: `1.png`, `1 (1).png`. The next run replaces these same files, and a `1 (1).png` that was
  already in the folder is replaced as well.
- This works within one run of the node. **RulZ Simple Load Image Batch** loads one image per run, so use `add number`
  when its folder has the same name twice, for example with `recursive` on.

</details>

<details>
<summary>Batches, lists and captions</summary>

- A batch is saved as `name_01`, `name_02`, ... One caption goes to every image of the batch.
- When a batch comes with a list of as many captions as it has images, for example from a Vision node set to
  **one answer per image**, each image gets its own caption. The same goes for a list of file names, and for a list of
  images with an animated file in it: all the frames together are counted.
- With any other number of captions or names, or with the same batch twice in a row in a list, the whole batch is saved
  once for each of them.
- With lists (for example **RulZ Load Image Batch (HEIC)** in **list** mode), each image is saved on
  its own, so it keeps its own name and gets its own caption.
- No comma is added after a `caption_prefix` that ends in a space, comma, semicolon, colon or full stop. With no caption,
  the prefix alone is the caption.

</details>

<details>
<summary>Transparency and the stored workflow</summary>

- RGBA images keep their alpha in PNG and WebP; JPEG has no alpha and drops it.
- JPEG and WebP store the workflow in EXIF, the way ComfyUI's own WebP saver does. A JPEG's EXIF block holds at most
  64 KB, so a very large workflow is left out of a JPEG and the console says so.
- Loading the workflow by dropping the file on ComfyUI is certain for PNG; how well it works for WebP and JPEG depends on
  your ComfyUI frontend.

</details>

<details>
<summary>When a save fails</summary>

- If a save fails (a full disk, or an image that is too large for the format), the file and the caption that were there
  before stay as they were.
- WebP holds at most 16383 pixels per side and JPEG 65500; the error says so. It also says when the file name is too long
  or the subfolder cannot be made.
- When no image arrives, for example from a **RulZ Mask Intelligent Crop** that has only a mask, the run stops with an error
  that says so.

</details>
