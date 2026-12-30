"""
RulZ Mask Stitch

Pastes an edited crop back into the image it was cut from by RulZ Mask Intelligent
Crop. The crop node's `crop_box` output says where; the edit may have changed the
crop's size (an upscale, a resize to a multiple of 64), so it is resized back to the
box first.

  * blend         - mask: only where the (cropped) mask is, feathered.
                    whole crop: the whole box, its inner edges feathered.
  * grow_px       - grows (or, negative, shrinks) the mask before feathering.
  * feather_px    - width of the soft edge. The sides of the box that are inside the
                    image also fade out over this width, so no seam shows where the
                    crop ends. Sides on the image border do not fade.
  * batches       - an edit with one frame is pasted into every frame of the
                    original, and one original takes every frame of an edit.
  * combine_list  - for a list of crops (one per person, from Person Select's
                    each_mask): paste them all into one image instead of making
                    one image per crop.

Inputs arrive as lists (INPUT_IS_LIST) so that combine_list can see a whole list at
once. With it off, the node pairs the lists up the way ComfyUI does for any node (the
shorter lists repeat their last item) and gives one result per item, as before.
"""

import logging

import torch
import torch.nn.functional as F

import comfy.utils

from .mask_intelligent_crop import CROP_BOX, _normalize_mask, _resize_mask

BLEND_MODES = ["mask", "whole crop"]
RESIZE_METHODS = ["lanczos", "bicubic", "bilinear", "area", "nearest-exact"]

# How far the edit's shape may be off the crop's before the node warns. Rounding both sides
# to a multiple of 64 stays below this for edits of about 450 px and more.
_SHAPE_TOLERANCE = 1.15


def _check_box(box, height, width):
    try:
        x0, y0, x1, y1 = (int(box[k]) for k in ("x0", "y0", "x1", "y1"))
        frame = (int(box["height"]), int(box["width"]))
    except (TypeError, KeyError, ValueError):
        raise ValueError("RulZ Mask Stitch: crop_box must come from RulZ Mask Intelligent Crop.")
    if frame != (height, width):
        raise ValueError(
            f"RulZ Mask Stitch: crop_box is from a {frame[1]}x{frame[0]} image, but the original is "
            f"{width}x{height}. Connect the image that went into the crop node."
        )
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"RulZ Mask Stitch: crop_box ({x0}, {y0})-({x1}, {y1}) is outside the {width}x{height} image.")
    return x0, y0, x1, y1


def _match_batch(a, b, what_a, what_b):
    """Repeat a single frame so both batches have the same length."""
    if a.shape[0] == b.shape[0]:
        return a, b
    if a.shape[0] == 1:
        return a.expand(b.shape[0], *a.shape[1:]), b
    if b.shape[0] == 1:
        return a, b.expand(a.shape[0], *b.shape[1:])
    raise ValueError(
        f"RulZ Mask Stitch: {what_a} has {a.shape[0]} frames and {what_b} has {b.shape[0]}. "
        "They must match, or one of them must be a single frame."
    )


def _resize_image(image, height, width, method):
    if image.shape[1] == height and image.shape[2] == width:
        return image
    channels = image.shape[-1]
    if method == "lanczos" and channels == 1:
        # One channel: ComfyUI's lanczos fails before 0.9.2, swaps width and height from 0.9.2 to 0.22.3
        # and drops the channel axis since.
        image = image.expand(-1, -1, -1, 3)
    out = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, method, "disabled")
    return out[:, :channels].movedim(1, -1).clamp(0.0, 1.0)


def _grow(mask, px):
    """Dilate (px > 0) or erode (px < 0) a [B, H, W] mask by px pixels."""
    if px == 0:
        return mask
    # The window is a square, so a pass over the columns and one over the rows give the same
    # maximum as one k x k pass, whose cost grows with the square of px (minutes on the CPU).
    k = 2 * abs(px) + 1
    m = mask.unsqueeze(1)
    if px > 0:
        m = F.max_pool2d(m, (k, 1), stride=1, padding=(px, 0))
        m = F.max_pool2d(m, (1, k), stride=1, padding=(0, px))
    else:
        # Outside the crop counts as unmasked only where the crop is inside the image;
        # replicate padding keeps a mask that touches the crop edge from shrinking there.
        m = -F.pad(m, (abs(px),) * 4, mode="replicate")
        m = -F.max_pool2d(F.max_pool2d(m, (k, 1), stride=1), (1, k), stride=1)
    return m[:, 0]


def _blur(mask, px):
    """Gaussian blur whose soft edge is about `px` pixels wide."""
    if px <= 0:
        return mask
    sigma = max(px / 3.0, 0.5)
    radius = max(1, int(round(sigma * 3)))
    x = torch.arange(-radius, radius + 1, dtype=mask.dtype, device=mask.device)
    kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    m = mask.unsqueeze(1)
    m = F.pad(m, (radius, radius, 0, 0), mode="replicate")
    m = _conv_in_strips(m, kernel.view(1, 1, 1, -1), dim=2)
    m = F.pad(m, (0, 0, radius, radius), mode="replicate")
    m = _conv_in_strips(m, kernel.view(1, 1, -1, 1), dim=3)
    return m[:, 0]


# On the CPU conv2d unfolds its input to (pixels x kernel taps) first: about 500 MB for
# a 2000 x 3600 mask with a 33-tap kernel. Each row (horizontal pass) or column
# (vertical pass) is independent, so strips of them give the same values with a
# bounded buffer, and run faster too. GPU convolutions keep one call.
_STRIP_ELEMENTS = 1 << 24


def _conv_in_strips(m, weight, dim):
    if m.device.type != "cpu":
        return F.conv2d(m, weight)
    across = m.shape[3] if dim == 2 else m.shape[2]
    step = max(1, _STRIP_ELEMENTS // max(1, across * weight.numel() * m.shape[0]))
    if m.shape[dim] <= step:
        return F.conv2d(m, weight)
    return torch.cat([F.conv2d(part, weight) for part in m.split(step, dim=dim)], dim=dim)


def _edge_fade(height, width, px, fade_sides, device, dtype):
    """[H, W] ramp from 0 at the box sides that are inside the image to 1 `px` pixels in."""
    if px <= 0:
        return torch.ones((height, width), device=device, dtype=dtype)
    left, top, right, bottom = fade_sides
    inf = float("inf")
    xs = torch.arange(width, device=device, dtype=dtype) + 0.5
    ys = torch.arange(height, device=device, dtype=dtype) + 0.5
    dx = torch.minimum(xs if left else torch.full_like(xs, inf), (width - xs) if right else torch.full_like(xs, inf))
    dy = torch.minimum(ys if top else torch.full_like(ys, inf), (height - ys) if bottom else torch.full_like(ys, inf))
    ramp_x = (dx / px).clamp(0.0, 1.0)
    ramp_y = (dy / px).clamp(0.0, 1.0)
    return ramp_y[:, None] * ramp_x[None, :]


class RulZMaskStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original": ("IMAGE", {"tooltip": "The image that went into RulZ Mask Intelligent Crop."}),
                "edited": ("IMAGE", {"tooltip": "The crop after editing. Any size: it is resized back to the crop box. "
                                                "A crop that was cut or padded before the edit comes back distorted."}),
                "crop_box": (CROP_BOX, {"tooltip": "The crop_box output of RulZ Mask Intelligent Crop."}),
                "blend": (BLEND_MODES, {
                    "default": "mask",
                    "tooltip": "mask: paste only where the mask is (the whole crop when no mask is connected). "
                               "whole crop: paste the whole crop.",
                }),
                "feather_px": ("INT", {
                    "default": 16, "min": 0, "max": 256,
                    "tooltip": "Width of the soft edge, in pixels of the original. Box sides inside the image "
                               "also fade over this width so no seam shows. 0 = hard edge. An area narrower "
                               "than about twice this width is never pasted at full strength.",
                }),
                "grow_px": ("INT", {
                    "default": 0, "min": -128, "max": 128,
                    "tooltip": "Grow the mask by this many pixels before feathering (negative shrinks it). Only used with blend on mask and a mask connected.",
                }),
                "resize_method": (RESIZE_METHODS, {
                    "default": "lanczos",
                    "tooltip": "How the edit is resized back to the crop box when its size changed.",
                }),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "The cropped mask (the mask output of the crop node, not the mask that "
                                             "went into it). Used with blend = mask. An empty mask pastes nothing."}),
                "combine_list": ("BOOLEAN", {
                    "default": False,
                    "label_on": "combine",
                    "label_off": "off",
                    "tooltip": "When the crops come as a list (e.g. one per person from Person Select's each_mask): "
                               "on pastes every crop into one image; off gives one image per crop.",
                }),
            },
        }

    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, True)
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "blend_mask")
    OUTPUT_TOOLTIPS = (
        "The original with the edit pasted in.",
        "Where and how strongly the edit was pasted, in the original's coordinates.",
    )
    FUNCTION = "stitch"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Paste an edited crop from RulZ Mask Intelligent Crop back into the original image, "
        "resized to the crop box and blended through a feathered mask."
    )

    def stitch(self, original, edited, crop_box, blend=("mask",), feather_px=(16,), grow_px=(0,),
               resize_method=("lanczos",), mask=None, combine_list=(False,)):
        lists = {
            "edited": edited, "crop_box": crop_box, "blend": blend, "feather_px": feather_px,
            "grow_px": grow_px, "resize_method": resize_method,
        }
        if mask is not None:
            lists["mask"] = mask
        for name, v in (("original", original), *lists.items()):
            if len(v) == 0:
                raise ValueError(f"RulZ Mask Stitch: no {name} received")
        for name, v in (("original", original), ("edited", edited)):
            if any(item is None for item in v):
                raise ValueError(f"RulZ Mask Stitch: no image arrived on '{name}'. The node connected to it gave none: "
                                 "RulZ Mask Intelligent Crop, for example, gives an image only when one is connected to "
                                 "it.")
        if combine_list[0]:
            if len(original) != 1:
                raise ValueError(
                    f"RulZ Mask Stitch: combine_list pastes every crop into one image, but {len(original)} "
                    "originals came in. Connect one original image."
                )
            n = max(len(v) for v in lists.values())
            image, total = original[0], None
            for i in range(n):
                # After the first paste the image is this node's own copy: paste the rest into it
                # instead of copying the whole image again for every crop.
                image, m, box = _stitch_one(image, **{k: v[min(i, len(v) - 1)] for k, v in lists.items()},
                                            inplace=i > 0, box_mask=True)
                total = _max_into(total, m, box, image.shape[1], image.shape[2])
            return ([image], [total])
        lists["original"] = original
        n = max(len(v) for v in lists.values())
        images, masks = [], []
        for i in range(n):
            image, m = _stitch_one(**{k: v[min(i, len(v) - 1)] for k, v in lists.items()})
            images.append(image)
            masks.append(m)
        return (images, masks)


def _max_into(total, m, box, height, width):
    """Running max of blend masks. Only the crop box can be non-zero, so allocate the full-frame
    total once and take the max on that slice, instead of a full-frame mask and max per crop."""
    x0, y0, x1, y1 = box
    if total is None:
        total = torch.zeros((m.shape[0], height, width), device=m.device, dtype=m.dtype)
    elif m.shape[0] > total.shape[0] == 1:
        total = total.expand(m.shape[0], height, width).clone()  # batch 1 meets batch n: broadcast
    total[:, y0:y1, x0:x1] = torch.maximum(total[:, y0:y1, x0:x1], m)
    return total


def _stitch_one(original, edited, crop_box, blend="mask", feather_px=16, grow_px=0,
                resize_method="lanczos", mask=None, inplace=False, box_mask=False):
    """inplace: paste into `original` itself (it must be the caller's own tensor) where its
    batch already matches the edit's, instead of into a copy.
    box_mask: return (out, m, box) with only the crop-box mask, not a full-frame blend mask."""
    if original.shape[-1] == 1 and edited.shape[-1] >= 3:
        # One channel cannot hold the edit's colours: the result is RGB, with the original grey in all three.
        original = original.expand(-1, -1, -1, 3)
        inplace = False  # an expanded view: it needs its own copy
    _, height, width, channels = original.shape
    x0, y0, x1, y1 = _check_box(crop_box, height, width)
    bh, bw = y1 - y0, x1 - x0
    eh, ew = edited.shape[1:3]
    if max(ew * bh, eh * bw) > _SHAPE_TOLERANCE * min(ew * bh, eh * bw):
        logging.warning(
            f"RulZ Mask Stitch: the edit is {ew}x{eh}, but the crop is {bw}x{bh}, a different shape. The edit is "
            "stretched back to the crop's shape. That is only right if the crop was stretched to the edit's size; "
            "if it was cut or padded, the paste is distorted. To resize the crop with RulZ Resize Image Advanced, "
            "set keep_proportion to resize or stretch."
        )

    edited = _resize_image(edited.to(original.device, original.dtype), bh, bw, resize_method)
    # Channels: keep the original's alpha when the edit has none; drop the edit's extra ones.
    # A greyscale edit is grey in all three colour channels, not just red.
    if edited.shape[-1] == 1 and channels >= 3:
        edited = edited.expand(-1, -1, -1, 3)
    if edited.shape[-1] < channels:
        region = original[:, y0:y1, x0:x1, edited.shape[-1]:]
        region, edited = _match_batch(region, edited, "original", "edited")
        edited = torch.cat([edited, region], dim=-1)
    edited = edited[..., :channels]
    source = original
    original, edited = _match_batch(original, edited, "original", "edited")

    if blend == "mask" and mask is not None:
        m = _normalize_mask(mask, node="RulZ Mask Stitch")
        if m.shape[0] == 0:  # SAM3 Detect with individual_masks on: nothing found
            m = m.new_zeros((1, bh, bw))
        # An edit that is as large as the image too may have been upscaled together with its mask.
        if m.shape[1:] == (height, width) != (bh, bw) and (eh, ew) != (height, width):
            logging.warning(
                f"RulZ Mask Stitch: the mask is {width}x{height}, the size of the whole image, but the crop is "
                f"{bw}x{bh}. The mask is squeezed into the crop, so the edit lands in the wrong place. Connect the "
                "mask output of RulZ Mask Intelligent Crop."
            )
        m = _resize_mask(m.to(original.device, original.dtype), bh, bw)
        m = _grow(m.clamp(0.0, 1.0), grow_px)
    else:
        m = torch.ones((1, bh, bw), device=original.device, dtype=original.dtype)
    strongest = float(m.max())
    if strongest <= 0.0:
        logging.warning(
            "RulZ Mask Stitch: the mask is empty" + (f" with grow_px at {grow_px}" if grow_px < 0 else "")
            + ", so nothing of the edit is pasted. Connect a mask to RulZ Mask Intelligent Crop, or set blend to "
            "whole crop."
        )
    m = _blur(m, feather_px)
    fade_sides = (x0 > 0, y0 > 0, x1 < width, y1 < height)
    m = (m * _edge_fade(bh, bw, feather_px, fade_sides, m.device, m.dtype)).clamp(0.0, 1.0)
    faded = float(m.max())
    if faded < 0.9 * strongest:
        logging.warning(
            f"RulZ Mask Stitch: feather_px {feather_px} is too wide for the small area that is pasted (the crop is "
            f"{bw}x{bh}). The edit is pasted at most {faded:.0%} strong. Lower feather_px."
        )
    # A mask batch longer than a single-frame original (and edit) gives one result per mask frame.
    m, original = _match_batch(m, original, "mask", "original")
    edited, original = _match_batch(edited, original, "edited", "original")

    # A batch _match_batch expanded is a view of one frame: it always needs its own copy.
    out = original if inplace and original is source else original.clone()
    # Blend in place: the same sum as edited * m + region * (1 - m), with one full-size
    # temporary instead of three (about 200 MB less for a 4K crop).
    m4 = m[..., None]
    out[:, y0:y1, x0:x1, :].mul_(1.0 - m4).add_(edited * m4)

    if box_mask:
        return (out, m, (x0, y0, x1, y1))
    blend_mask = torch.zeros((out.shape[0], height, width), device=out.device, dtype=out.dtype)
    blend_mask[:, y0:y1, x0:x1] = m
    return (out, blend_mask)


NODE_CLASS_MAPPINGS = {"RulZMaskStitch": RulZMaskStitch}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZMaskStitch": "RulZ Mask Stitch"}
