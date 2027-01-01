# Image editing

Detailed reference. For install and an overview, see the [README](../README.md).

**On this page**

- [RulZ Mask Intelligent Crop](#rulz-mask-intelligent-crop)
- [RulZ Mask Stitch](#rulz-mask-stitch)
- [RulZ Resize Image Advanced](#rulz-resize-image-advanced)
- [RulZ DeskinTexture](#rulz-deskintexture)
- [RulZ Person Select (SAM3)](#rulz-person-select-sam3)
- [RulZ Labeled Grid](#rulz-labeled-grid)

## RulZ Mask Intelligent Crop

<img alt="RulZ Person Select feeding RulZ Mask Intelligent Crop, whose cropped image of the selected person shows in a Preview Image" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/mask_intelligent_crop.webp" width="760">

`MaskIntelligentCrop`: crops an image and/or mask to the bounding box of the mask, then extends **every side** of that
box by a percentage (default 10%), the same on all sides or set per edge.

By default the percentage is measured against the **final crop**, so the subject ends up inside a 10% border. The padded
box is clamped to the image bounds.

In the screenshot the mask is the man in the middle. A standing person is taller than 2:3, so the default
`aspect_limit` widens the crop and his friends show at the sides.

| Input | Description |
|---|---|
| `image` (optional) | Image batch to crop. |
| `mask` (optional) | Mask that defines the crop. It can have a different resolution from the image. |
| `padding_mode` | `uniform` (default): `padding_percent` is used on every side. `per_edge`: `padding_top`, `padding_bottom`, `padding_left` and `padding_right` set each side separately. The node only shows the fields for the selected mode. |
| `padding_percent` | `uniform` mode. How far each side extends beyond the masked area. Left/right use this percentage of the reference **width**, top/bottom of the reference **height**. 0 to 100, default `10`. |
| `padding_top` / `padding_bottom` / `padding_left` / `padding_right` | `per_edge` mode. How far that one side extends beyond the masked area, as a percentage of the reference **height** (top/bottom) or **width** (left/right). 0 to 100, default `10` each. |
| `padding_reference` | What the percentages are measured against. `crop` (default): the final cropped image, so each border is that share of the output. `mask`: the mask bounding box. `image`: the full input image. |
| `aspect_limit` | Limits how elongated the crop gets: `off`, `1:1`, `4:5 / 5:4`, `3:4 / 4:3`, `2:3 / 3:2` (default) or `9:16 / 16:9`. The crop is only ever grown, never shrunk. |
| `divisible_by` | Grow the crop so width and height are multiples of this value (1 to 1024). `1` (default) disables it. |
| `mask_threshold` | Mask pixels above this value count as masked. Default `0` (any non-zero pixel). At `1`, the top of the range, only fully masked pixels count. |

| Output | Description |
|---|---|
| `image` | Cropped image. Empty (`None`) when no image is connected; most nodes connected to it then stop with an error. |
| `mask` | Cropped mask, in image coordinates. |
| `crop_box` | Where the crop came from. Connect it to [**RulZ Mask Stitch**](#rulz-mask-stitch) to paste an edited crop back into the full image. With no mask or an empty mask it covers the whole image. |

<details>
<summary>How the crop size is worked out</summary>

- **Different resolutions:** the box is found on the mask as it is and scaled to the image. The mask output is resized to
  the image (bilinear) before cropping.
- **`padding_reference` on `crop`:** two opposite borders together are capped at 90% and scaled down evenly beyond that,
  so a `uniform` value above 45 acts as 45.
- **`aspect_limit`:** a crop that would be taller than the limit is widened, one that would be wider is heightened,
  centred on the subject and clamped to the image.
- **`divisible_by` after the limit:** it is applied last, so rounding to it can stretch the crop past the limit by up to
  one step (192x288 with `2:3` and `divisible_by` 64 gives 192x320).
- **`divisible_by` in a small image:** the crop is only ever shrunk when the image is too small to grow, and never into
  the masked area. If neither works, that side uses the full image width or height, which may not be a multiple.
- **Border shares** hold for the padded box. Clamping to the image, `aspect_limit` and `divisible_by` can change them
  afterwards.

</details>

<details>
<summary>What happens with only an image, only a mask, or an empty mask</summary>

- **image + mask**: both are cropped to the same box.
- **mask only**: the mask is cropped, the image output stays empty (`None`).
- **image only**: nothing to crop by, so the image passes through unchanged with a blank (all zero) mask of the same size.
- **neither**: the run stops with an error.
- **empty mask**: inputs are returned at full size.

</details>

<details>
<summary>Batches and older workflows</summary>

- The crop box is the union over the whole mask batch, so every frame is cropped to the same size.
- The mask output keeps the mask's own number of frames. Only when the image and the mask both have several frames, and
  not the same number, does it get one frame per image: a shorter mask batch starts over, a longer one is cut.
- Workflows saved before the per-edge fields existed load with their `padding_percent` in uniform mode.

</details>

## RulZ Mask Stitch

`RulZMaskStitch`: pastes an edited crop back into the image it was cut from by **RulZ Mask Intelligent Crop**. Together
they let you edit a person (or anything masked) at full resolution and put the result back:

**Person Select → Mask Intelligent Crop → your edit → Mask Stitch**

| Input | Description |
|---|---|
| `original` | The image that went into the crop node. |
| `edited` | The crop after editing. It can be any size (an upscale, a resize to a multiple of 64): it is resized back to the crop box. It must show the whole crop, not cut or padded. |
| `crop_box` | The `crop_box` output of the crop node. A box from a different-sized image stops the run with an error. |
| `blend` | `mask` (default): paste only where `mask` is, so the background of the crop stays as it was. Without a mask connected, the whole crop is pasted. `whole crop`: paste the whole crop. |
| `feather_px` | Width of the soft edge, in pixels of the original. 0 to 256, default `16`. `0` is a hard edge. Lower it for small masks (an eye, a distant face). |
| `grow_px` | Grows the mask by this many pixels before feathering, or shrinks it when negative. -128 to 128, default `0`. Only used with `blend` on `mask` and a mask connected. |
| `resize_method` | How `edited` is resized back to the box when its size changed: `lanczos` (default), `bicubic`, `bilinear`, `area` or `nearest-exact`. |
| `mask` (optional) | The cropped mask: the `mask` output of the crop node, or an edited version of it, not the full mask that went into the crop node. Any size; it is resized to the box. An empty mask pastes nothing. |
| `combine_list` (optional) | For crops that come as a list, such as one per person from Person Select's `each_mask`. **off** (default): one image per crop, each with only that crop's edit. On (**combine**): every crop is pasted into the same image, one after the other. |

| Output | Description |
|---|---|
| `image` | The original with the edit pasted in. Outside the crop box nothing changes. |
| `blend_mask` | Where and how strongly the edit was pasted (1 = fully), in the original's coordinates. Useful to check the feathering. |

If you resize the crop with **RulZ Resize Image Advanced**, set its `keep_proportion` to `resize` or `stretch`. Its
default, `crop`, cuts the sides off, and the paste comes back distorted.

<details>
<summary>How the edges are blended</summary>

- The sides of the crop box that are inside the image also fade out over `feather_px`, so no seam shows where the crop
  ends. Sides on the image border don't fade.
- An area narrower than about twice `feather_px` is never pasted at full strength.
- With `feather_px` at `0`, stitching an unedited crop gives back the original exactly.

</details>

<details>
<summary>Warnings in the console</summary>

The console shows a warning when the result is probably not what you want. The output is made all the same.

- The edit has another shape than the crop.
- The mask is empty.
- The mask is the full-size one instead of the cropped one.
- `feather_px` is too wide for the edit to reach full strength.

</details>

<details>
<summary>Batches, and editing everyone in a photo</summary>

- **Batches:** an edit with one frame is pasted into every frame of the original, and a single original takes
  every frame of an edit. Other mismatched frame counts stop the run with an error.
- **Lists:** with a list of masks (one person each, for example), the crop and edit run once per item.
  - `combine_list` off: the stitch does too, and gives one image per item, each with only that item's edit.
  - `combine_list` on: every edit is pasted into one image and `blend_mask` covers all of them. This needs a single
    original image.

To edit everyone in a photo one at a time and put them all back:

**Person Select (each detected) → `each_mask` → Mask Intelligent Crop → your edit → Mask Stitch (combine_list on)**

</details>

<details>
<summary>Alpha and greyscale</summary>

- RGBA originals keep their alpha; an RGB edit is pasted into the colour channels only.
- A greyscale (1-channel) edit is pasted as grey into all three colour channels.
- A colour edit on a greyscale (1-channel) original gives an RGB image, so the edit keeps its colours.

</details>

## RulZ Resize Image Advanced

<img alt="RulZ Resize Image Advanced cropping a 1344x896 photo to 1024x1024, with the output resolution shown on the node" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/resize_image_advanced.webp" width="760">

`ResizeImageV2Advanced`: a standalone clone of the KJNodes **Resize Image v2** node with extra sizing controls.
No dependency on ComfyUI-KJNodes.

| Input | Description |
|---|---|
| `image_1` | The image that gets resized. |
| `image_2` (optional) | A second image used **only for its width/height**. The output is always a resized `image_1`. |
| `mask` (optional) | Resized and cropped or padded along with the image. |
| `use_input_size` | `off` (default) / `image_1` / `image_2`. Uses that image's width/height as the `width`/`height` settings. With `divisible_by` set, the output is the closest resolution to that image that is divisible. `image_2` with no `image_2` connected stops the run with an error. |
| `width` / `height` | Target size. Default `512` x `512`. `0` takes that edge from `image_1`. At most 16384. |
| `upscale_mode` | `disabled` (default) / `upscale_by` / `total_megapixels`. Scales the target size (`width` x `height`, or the input size from `use_input_size`). |
| `upscale_by` | 0.01 to 100, default `1.0`. Multiplies both edges of the target size. |
| `total_megapixels` | 0.01 to 1000, default `1.0`. Rescales the target size (keeping its aspect ratio) to that total pixel count. 1 MP = 1024×1024 px. |
| `upscale_method` | `nearest-exact`, `bilinear`, `area`, `bicubic`, `lanczos` (default) or `nvidia_rtx_vsr`. `lanczos` is CPU only: with `device` = `gpu` it stops with an error. |
| `keep_proportion` | `stretch`, `resize`, `pad`, `pad_edge`, `pad_edge_pixel`, `crop` (default), `pillarbox_blur` or `total_pixels`; see below. |
| `pad_color` | Colour of the padding, `pad` mode only, for example `255, 128, 0`, `#ff8800` or `navy`. Default `0, 0, 0`. |
| `crop_position` | `center` (default), `top`, `bottom`, `left` or `right`. In `crop` mode it picks the part that is kept; in the pad modes it picks the side the image sits against. |
| `divisible_by` | 0 to 512, default `32`. All computed sizes are rounded to the **nearest** multiple. `0` or `1` turns rounding off. |
| `device` (optional) | `cpu` (default) or `gpu`. `nvidia_rtx_vsr` always runs on the NVIDIA GPU, whatever `device` says. |
| `scale_direction` (optional) | `both` (default) / `downscale_only` / `upscale_only`. Keeps `upscale_by` and `total_megapixels` from making `image_1` larger or smaller. No effect when `upscale_mode` is `disabled`. |
| `flip_horizontal` (optional) | Off by default. Mirrors `image_1` and its `mask` left to right, before the crop or padding. |

**`keep_proportion` modes.** The target size is `width` x `height`, or what `use_input_size` and `upscale_mode` make of
it. Sizes are rounded to `divisible_by`.

| Mode | What it does |
|---|---|
| `stretch` | Scales to exactly the target size, which changes the proportions. |
| `resize` | Fits inside the target size and keeps the proportions, so one side can come out smaller. |
| `pad` | Fits inside, and fills the rest with `pad_color`. |
| `pad_edge` | Like `pad`, filled with the average colour of each edge. |
| `pad_edge_pixel` | Like `pad`, with the outermost pixels repeated outwards. |
| `crop` (default) | Cuts `image_1` to the shape of the target, then scales it to the target size. |
| `pillarbox_blur` | Like `pad`, filled with a blurred, darkened copy of the image. |
| `total_pixels` | Keeps `image_1`'s proportions and uses about as many pixels as the target size has. |

**Outputs:**

| Output | Description |
|---|---|
| `image` | The resized image. |
| `width` / `height` | The output size. |
| `mask` | The resized mask. In the pad modes it is white over the padding when no mask is connected. |

The `nvidia_rtx_vsr` method needs the `nvidia-vfx` library and an NVIDIA RTX GPU.

<details>
<summary>Width or height 0, and rounding</summary>

With `0` in `width` or `height`:

- In `resize`, `total_pixels` and the pad modes, and whenever `upscale_mode` is on, that edge follows `image_1`'s aspect
  ratio.
- In `stretch` and `crop` it is `image_1`'s own width or height (as in KJ's original).

With `divisible_by`:

- Sizes are rounded to the nearest multiple, where KJ's original rounds down, but never below one multiple.
- In the pad modes (`pad`, `pad_edge`, `pad_edge_pixel`, `pillarbox_blur`) the rounded size is the canvas: the image is
  fitted inside it and the rest is padding, so the output is exactly that size.

</details>

<details>
<summary>Scaling by a factor or to a megapixel count</summary>

- `upscale_mode` is applied to the target size before the `keep_proportion` logic runs. It does not scale `image_1`
  itself unless the target size comes from it.
- `total_megapixels` counts 1 MP as ComfyUI's *ImageScaleToTotalPixels* does. After rounding to `divisible_by` the total
  is approximate.
- `keep_proportion` = `resize` fits the image inside that target, so the output has fewer pixels when the two have
  different shapes. Set `use_input_size` to `image_1` to reach the total.

</details>

<details>
<summary>Only scaling down, or only up (scale_direction)</summary>

It limits `upscale_by` and `total_megapixels` against `image_1`'s own pixel count. For a 3 MP image:

| `scale_direction` | `total_megapixels` 2 | `total_megapixels` 4 |
|---|---|---|
| `both` | About 2 MP | About 4 MP |
| `downscale_only` | About 2 MP | Stays at about 3 MP |
| `upscale_only` | Stays at about 3 MP | About 4 MP |

- The limit is on the target size, before the `keep_proportion` logic: with `resize`, an image of another shape than
  `width` x `height` is fitted inside the target and comes out smaller, also with `upscale_only`. Set `use_input_size` to
  `image_1` to avoid that.
- The size is still rounded to `divisible_by`, so it can be a few pixels off `image_1`'s.
- The input sits at the bottom of the node so saved workflows keep their settings.

</details>

<details>
<summary>Colours for pad_color</summary>

| Form | Example |
|---|---|
| `R, G, B` or `R, G, B, A`, from 0 to 255 | `255, 128, 0` |
| The same with fractions from 0 to 1 | `1.0, 0.5, 0.0` |
| `#RRGGBB`, `#RRGGBBAA` or the short `#fff` | `#ff8800` |
| A colour name | `navy` |
| One grey value from 0 to 255 | `128` |

- The `#` of a six- or eight-digit hex colour can be left out (`ff8800`, `808080`), except when it reads as a number up
  to 255: `000080` is grey 80, `#000080` is navy.
- An alpha value is dropped for RGB images.
- Anything it can't read falls back to black with a warning in the console.
- The other pad modes do not use it: they fill with the image's edge or a blur.

</details>

<details>
<summary>Flip, masks and batches</summary>

- **Flip:** it comes before the crop or padding, so `crop_position` applies to the mirrored image: `left` keeps the left
  side of what you see in the output. `image_2` is not affected.
- **No mask connected:** outside the pad modes the `mask` output is an empty 64×64 mask. A connected all-black 64×64 mask
  is treated as no mask (ComfyUI's placeholder).
- **Batches** are processed in groups of up to 64 images. With `lanczos`, padding, a flip or the GPU, which need extra
  memory, the groups are smaller for large images (two at a time at 3840x2160). The result is the same.

</details>

<details>
<summary>The size shown on the node</summary>

After a run the node shows `W x H  (MP)  |  image_1 W x H`, plus `|  image_2 W x H` when `image_2` is
connected. Before the first run the box says *The output size appears here after a run*; in Nodes 2.0 it is empty and labelled
*Output size (after a run)*.

</details>

<details>
<summary>Differences from Resize Image v2</summary>

Everything not listed above (the resize, pad, crop and pillarbox modes, mask handling, the GPU option and the NVIDIA RTX
VSR method) matches the original, with two fixes:

- A resize never makes a side 0 pixels (a 10 × 4000 strip resized to height 100 is 1 pixel wide, not an error).
- `pillarbox_blur` darkens only the colour of an RGBA image's fill, so an opaque image gets an opaque fill.

</details>

## RulZ DeskinTexture

<img alt="RulZ DeskinTexture node with its default settings" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/deskin_texture.png" width="306">

`DeSkinTexture`: removes the honeycomb / "orange-peel" texture that image restoration models (Qwen-Image and
others) sometimes paint onto skin, and puts believable grain back so the result doesn't look like wax.

| Input | Description |
|---|---|
| `image` | Image batch. RGBA is fine; the alpha channel is kept. For a batch, detection uses the median over the frames, so every frame gets the same fix. |
| `mask` (optional) | White = apply the fix. Overrides `mask_mode`. A face-parsing or SAM skin mask gives the cleanest result. |
| `detect` | `auto` (default) finds the pattern size from the spectrum: cells of about 2 to 33 px. `manual` uses `period_px`. |
| `period_px` | Pattern cell size in pixels, `manual` mode only. 2 to 256, default `8`. |
| `band_width` | How wide a band of detail sizes to remove, relative to the detected size. Lower keeps more real pores but may leave some pattern. 0.2 to 3, default `1`. |
| `strength` | How completely the band is removed. 0 to 1, default `1`. It does not affect `screen_door`. |
| `grain` | Random texture put back, as a fraction of what was removed at each spot. `0` = none (waxy), `0.7`-`0.9` = more skin-like. 0 to 2, default `0.5`. |
| `mask_mode` | Used only with no mask connected. `auto_skin` (default): a rough skin-colour mask. `whole_image`: everything. |
| `seed` | Grain pattern seed. |
| `auto_threshold` | `auto` only applies the fix if the pattern is at least this many times the natural level inside the mask. Otherwise the image passes through unchanged. 1 to 10, default `1.3`. |
| `screen_door` | Removes the fine pixel-aligned 2 / 4 / 8 px grid, inside the mask only. `0` = off. 0 to 1, default `1`. |
| `edge_protect` | Holds the fix back where the removed texture is stronger than this many times its typical level (lips, eyes, hems), and leaves a no-filter zone next to strong edges so silhouettes don't pick up a halo. **Lower values protect more**, but `0` turns it off rather than being the strongest setting. 0 to 20, default `4`. |

| Output | Description |
|---|---|
| `image` | The fixed image. |
| `texture_removed` | What was taken out, amplified ×8 around mid-grey. A clean lattice on grey means the settings are right. |
| `mask_used` | The mask that was applied. Use it to check the auto skin mask. |
| `info` | Detected cell size and strength, mask coverage and amount removed. Connect it to a **Preview as Text** node to read it; it is also printed in the console. |

**First things to try:**

- **Pattern still visible:** raise `band_width` to `1.3`-`1.5`.
- **Too smooth or too noisy:** raise or lower `grain`.
- **Clean images get changed:** raise `auto_threshold` to `4`-`5`.
- Use a real skin mask when you can, for example from a face parser or SAM.

<details>
<summary>Tuning in detail</summary>

- **Use a real skin mask when you can.** `auto_skin` is only a colour test: it can take wooden doors and warm
  fabrics and miss very pale or warm-lit skin. Detection is measured inside the mask, so a good mask also makes
  `auto` far more reliable.
- **Pattern still visible:** if a higher `band_width` does not help, switch to `manual` with the cell size measured at
  100% zoom. A zoomed screenshot will fool you.
- **Pattern survives next to an edge:** raise `edge_protect` to `6`-`8`. Real edges that soften, or a band or halo
  along a silhouette, mean the opposite: lower it to `2`-`3`.
- **Fine striping at 100%:** that's the screen door, which is only fixed inside the mask. For a background that has
  it too, run a second node with `detect` = `manual`, `mask_mode` = `whole_image`, `strength` `0` and
  `screen_door` `1` (`manual`, so `auto` doesn't pass the image through when it finds no honeycomb).
- **Clean images in the set:** at the default `auto_threshold` nearly every image is changed, also one without any
  pattern. Clean photos measure about 2 to 6 times the natural level themselves (most of them 2 to 4), and a faint
  pattern is no higher. To let clean images through, compare the value in `info` for a few images with and without the
  pattern and set `auto_threshold` between them. `4` to `5` is a good first try; it also skips faint patterns.
- **Wrong size detected:** `auto` picks the strongest pattern, which can be fabric or hair if the honeycomb is
  faint. `info` shows what it chose; use `manual` in that case.

</details>

<details>
<summary>How it works</summary>

1. It measures the image's frequency spectrum and finds the band of detail sizes where the fake pores stick up above the
   natural curve of a real photo.
2. It cuts only that band and refills it with random, non-lattice texture. Larger shapes, shading and finer edges are
   untouched.
3. A separate step (`screen_door`) notches out the exact 2 / 4 / 8 px grid that a VAE leaves behind.

It needs no extra packages.

</details>

<details>
<summary>When the image passes through unchanged</summary>

- The mask covers less than 0.5% of the image. This includes an `auto_skin` mask that finds almost no skin, and the mask
  without frames that **SAM3 Detect** gives with `individual_masks` on when it finds nothing.
- With `detect` on `auto`, no pattern reaches `auto_threshold`. `info` names the size it found, and `screen_door` is
  skipped too.
- The image is only a few pixels in size and cannot be measured; `info` says so.

</details>

<details>
<summary>Batches and GPU memory</summary>

- A batch runs in groups of frames sized to the free GPU memory, with the same result as in one go: the detected size,
  the edge-protect medians and the grain levels are still measured over the whole batch.
- If a group runs out of memory the groups get smaller, and only if a single frame does not fit does the batch run on
  the CPU.

</details>

## RulZ Person Select (SAM3)

<img alt="RulZ Person Select with the middle of three people clicked and highlighted green" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/person_select.webp" width="420">

`RulZPersonSelect`: an image loader with a clickable preview. SAM 3 finds every person in the image, and the one you
click becomes the mask. In `each detected` mode it needs no click and gives one mask per person.

**Needs** a ComfyUI version with built-in SAM 3 support (the **SAM3 Detect** node) and a SAM 3 or SAM 3.1 checkpoint in
`models/checkpoints`. Nothing else is installed or downloaded. Without SAM 3 support the node still appears, and the
preview and runs stop with an error that asks you to update ComfyUI.

| Input | Description |
|---|---|
| `image` | The image to load, from ComfyUI's `input` folder. **Upload image** or dropping a file on the node adds one. HEIC/HEIF works when `pillow-heif` is installed. |
| `sam3_model` | The SAM 3 checkpoint. Lists every checkpoint, with names containing "sam" first; any other file gives an error. The node loads it itself; no loader node is needed. |
| `prompt` | What SAM 3 looks for. Default `person`; empty also means `person`. Separate several things with commas, e.g. `person, dog`. A part can set its own maximum, e.g. `person:5, dog:2`. |
| `max_detections` | Most matches to find per prompt part. 1 to 64, default `20`. |
| `threshold` | Detection confidence. Lower it if someone is not found. 0 to 1, default `0.5`. |
| `device` | Where SAM 3 runs. `default` is ComfyUI's main GPU. Pick another GPU (listed by name) to click and queue images while a workflow is using the main GPU. |
| `mode` (optional) | `clicked` (default): the people you clicked. `each detected`: everyone SAM 3 finds for `prompt`, with no clicking. Clicks are ignored in this mode. An empty value (an old workflow) counts as `clicked`. |
| `min_area_percent` (optional) | `each detected` only: leave out matches that cover less than this share of the image, such as people far in the background. 0 to 100, default `0.5`. |

| Output | Description |
|---|---|
| `image` | The image (the first frame, for files with several). |
| `mask` | What you clicked; in `each detected`, everyone kept. |
| `others_mask` | Everything else that was detected, minus `mask`. |
| `filename` | The image's file name without folder or extension, e.g. `beach_photo`. |
| `each_mask` | One mask per person, as a list. |

**Selecting people:**

| Action | Result |
|---|---|
| Click a person | Selects only them. Clicking the only selected person again deselects them. |
| Shift-click (or Ctrl/Cmd-click) | Adds or removes a person, so several can be selected. |
| Click something that was not detected | Asks SAM 3 for whatever is at that point and selects that. |
| **Clear selection** | Removes the selection. |

The selected person is tinted green, the others found blue, and the one under the pointer yellow. Queuing with nothing
selected stops the workflow with an error, so an empty mask is never passed on.

<details>
<summary>More about clicks and the status line</summary>

- Where two people overlap, the click picks the smaller one.
- A click that finds nothing shows as a red cross, and the status line says so. Queuing then stops with an error too:
  click the middle of what you want, or lower `threshold`.
- The status line under the buttons says how many were found and selected, or why the preview is waiting. An error there
  is shown in full, with what to do about it.
- The selection is saved with the workflow as click positions, so it is cleared when you change the image. Ctrl+Z takes
  back a click.

</details>

<details>
<summary>Keyboard</summary>

| Keys | On the picture |
|---|---|
| Tab | Goes to the picture |
| Arrow keys | Go through the matches. The current one is yellow, or a stronger green when it is selected already |
| Enter, Space | Selects only that one, or deselects it when it is the only one selected |
| Shift+Enter | Adds or removes it |

The status line says what Enter will do.

</details>

<details>
<summary>each detected mode and the each_mask output</summary>

- In `each detected` mode the matches a run uses are green and clicks do nothing. Matches smaller than
  `min_area_percent` are left out and stay blue, and the status line says how many.
- An image where nothing big enough is found stops the run with an error that suggests lowering `threshold` or
  `min_area_percent`.
- `each_mask` is a list, so the nodes after it run once per person. In `clicked` mode it has one mask per clicked person,
  in the order they were clicked. In `each detected` mode it has one per match, left to right.
- Pair it with Mask Stitch's `combine_list` to put the edits back into one image.

</details>

<details>
<summary>Images and the preview</summary>

- If you drop several files, the first image is used; a file that is no image is refused.
- TIFF is converted for the preview, since most browsers cannot show it.
- Picking an image sets the node's height to suit it. A saved workflow opens with the size you gave the node.
- If you replace the image file under the same name, the preview shows the new picture with its next update (a
  click, a changed setting or loading the workflow).

</details>

<details>
<summary>Speed and what is kept</summary>

- The preview runs SAM 3 when the image or a setting changes: a few seconds the first time while the model loads, then
  about 3 seconds per new image on `default` and about a second on a second GPU.
- On `default` it waits while a workflow is running and tries again every few seconds.
- What SAM 3 found is kept for each image, so changing `threshold` or `max_detections` takes a fraction of a second: only
  people that were not shown before are worked out. Going back to an earlier image or prompt is quick too.
- The kept results take about 0.2 GB of RAM for a 12 MP photo and 0.35 GB for a 94 MP one (about 35 MB more for each
  extra prompt), and at most 1 GB together; the newest image is always kept, even past that.
- Clicks and setting changes made while the preview is still busy don't pile up: only the newest one is worked
  out. One SAM 3 pass runs at a time.

</details>

<details>
<summary>Memory</summary>

- SAM 3 runs on the node's own copy of the model, outside ComfyUI's model management. On `default` that copy waits in RAM
  (about 1.7 GB) and is moved to the main GPU only while it runs, so it never holds VRAM your workflows need.
- Before a queued run on `default` the node asks ComfyUI to free about 3 GB of VRAM, which can unload other models.
- Picking another `sam3_model` drops the old copy.
- The SAM 3 text encoder runs on the CPU, once per prompt, whatever the `device`.
- If the GPU has too little free VRAM for SAM 3, the error says so and suggests another GPU or waiting until
  the workflow using it has finished.

</details>

<details>
<summary>Using a second GPU (device)</summary>

- The preview runs right away even while a workflow is running, so you can pick the person in the next image
  and queue it without waiting. The queued run itself still waits its turn, because ComfyUI runs one workflow
  at a time.
- The node's copy of SAM 3 stays on that GPU (about 1.3 GB of VRAM, plus about 1 GB while it runs).
  ComfyUI does not count that memory, so if your workflows also use that GPU (multi-GPU nodes, for example)
  they share its VRAM. Switching `device` back to `default` frees it with the next preview, which the switch
  starts.
- GPUs are listed by name, not number, because the numbering changes with launch flags such as
  `--default-device`. A saved workflow keeps pointing at the same card. Two identical cards are told apart by
  their PCI bus.
- Picking the main GPU by name is the same as `default`. If the saved GPU is not available (for example
  hidden by `--cuda-device`), the node uses the main GPU instead of failing.
- Cancelling the running workflow still works while a preview runs on the other GPU.

</details>

## RulZ Labeled Grid

`RulZLabeledGrid`: puts several images in one grid picture with a label under each. Made for
[RulZ OFT + LoRA + LoKr Sweep](model-tools.md#rulz-oft--lora--lokr-sweep), but it works with any list of images and texts.

| Input | Description |
|---|---|
| `images` | The images. Lists and batches both work, and the images can differ in size. |
| `columns` | How many images go side by side. `0` (the default) is automatic: one row for up to 4 images, otherwise about as many columns as rows. |
| `cell_size` | The longest side of each image in the grid, in pixels. Default `1024`. Bigger images are made smaller, smaller ones are never enlarged. `0` keeps the full size. |
| `gap` | Space in pixels between the images and around the grid. Default `16`. |
| `theme` | **dark** (default): near-black background, light text. **light**: white background, dark text. |
| `labels` | Optional. A text for each image, for example the sweep's `label` output or a loader's `filename`. Give one for each picture, or one for each batch when a list of batches is connected; extra ones are left out, and a picture without one stays blank. |

**Output:** `image`, one picture.

<details>
<summary>Sizes, label text and limits</summary>

- Images keep their proportions and are centred in equal-size cells. At full size their pixels are not changed.
  Transparent areas show the background colour.
- The label goes under the image, never on it. Its size follows the width of the cell. Long labels wrap, and are cut with
  `...` after 3 lines.
- A grid of more than 200 megapixels is refused with a message; use a smaller `cell_size`.

</details>

<details>
<summary>How labels are matched to images</summary>

| Number of labels | What happens |
|---|---|
| One per image or batch in the list | Every picture of a batch gets that label. |
| One per picture | Each picture gets its own. |
| Any other number | They are used in order and the remaining pictures have none. |

</details>
