"""
RulZ Resize Image Advanced (originally "Resize Image v2 Advanced")

A standalone clone of the KJNodes "Resize Image v2" node (ImageResizeKJv2) with
a few additions:

  * use_input_size    - "image_1" / "image_2" / "off": use that image's
                        width/height as the width/height settings, so the output
                        is the closest resolution to it that satisfies
                        divisible_by. image_2 is optional and only ever used for
                        its size; the output is always a resized image_1.
  * upscale_mode      - "upscale_by" multiplies both edges of the target size,
                        "total_megapixels" scales the target to the nearest total
                        pixel count. Both respect divisible_by.
  * scale_direction   - "both" / "downscale_only" / "upscale_only": limits
                        upscale_by and total_megapixels so the target size is
                        never larger (downscale_only) or never smaller
                        (upscale_only) than image_1's pixel count.
  * flip_horizontal   - mirrors image_1 (and its mask) left to right before it
                        is cropped, resized or padded.
  * output resolution - reported back to the node UI after execution.
  * defaults          - upscale_method = lanczos, keep_proportion = crop.

The pad helper and colour parser from KJNodes are vendored below so this
package has no dependency on ComfyUI-KJNodes.
"""

import logging
import math
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageColor

from nodes import MAX_RESOLUTION
from comfy.utils import common_upscale
from comfy import model_management

try:
    from server import PromptServer
except ImportError:
    PromptServer = None


# ---------------------------------------------------------------------------
# Helpers (vendored from ComfyUI-KJNodes)
# ---------------------------------------------------------------------------

def string_to_color(color_string: str) -> List[int]:
    color_list = [0, 0, 0]  # Default fallback (black)
    color_string = color_string.strip()
    # A grey value goes up to 255, so a longer number is a hex colour without its # (808080, 333333).
    digits_only_hex = color_string.isdecimal() and len(color_string) in (6, 8) and int(color_string) > 255

    if ',' in color_string:
        # CSV format (e.g. "255, 0, 0", "255, 0, 0, 128" or "1.0, 0.5, 0.0")
        try:
            values = [float(channel.strip()) for channel in color_string.split(',')]
            if len(values) not in (3, 4):
                raise ValueError("expected 3 (RGB) or 4 (RGBA) values")
            if all(0 <= v <= 1 for v in values):
                color_list = [int(v * 255) for v in values]
            else:
                color_list = [int(v) for v in values]
        except (ValueError, OverflowError):
            logging.warning(f"RulZ Resize Image Advanced: pad_color: invalid color format: {color_string}. Using default black.")
    elif digits_only_hex or color_string.startswith('#') or (color_string.lstrip('#').isalnum() and not color_string.lstrip('#').replace('.', '', 1).isdigit()):
        color_string_stripped = color_string.lstrip('#')
        if len(color_string_stripped) in [6, 8] and all(c in '0123456789ABCDEFabcdef' for c in color_string_stripped):
            if len(color_string_stripped) == 6:
                color_list = [int(color_string_stripped[i:i + 2], 16) for i in (0, 2, 4)]
            else:
                color_list = [int(color_string_stripped[i:i + 2], 16) for i in (0, 2, 4, 6)]
        else:
            try:
                color_list = list(ImageColor.getrgb(color_string))
            except ValueError:
                logging.warning(f"RulZ Resize Image Advanced: pad_color: invalid color name or hex format: {color_string}. Using default black.")
    else:
        try:
            value = float(color_string.strip())
            value = int(value * 255) if 0 <= value <= 1 else int(value)
            color_list = [value, value, value]
        except (ValueError, OverflowError):
            logging.warning(f"RulZ Resize Image Advanced: pad_color: invalid color format: {color_string}. Using default black.")

    return np.clip(color_list, 0, 255).tolist()


def pad_image(image, left, right, top, bottom, color, pad_mode, mask=None):
    """Pad an image (and optional mask). Port of ImagePadKJ.pad without target sizing."""
    B, H, W, C = image.shape
    if mask is not None:
        BM, HM, WM = mask.shape
        if HM != H or WM != W:
            mask = F.interpolate(mask.unsqueeze(1), size=(H, W), mode='nearest-exact').squeeze(1)

    # Match the colour to the image's channels: an RGBA colour on an RGB image drops
    # its alpha, an RGB colour on an RGBA image gets an opaque alpha.
    bg_color = [x / 255.0 for x in string_to_color(color)][:C]
    bg_color += [1.0] * (C - len(bg_color))
    bg_color = torch.tensor(bg_color, dtype=image.dtype, device=image.device)

    pad_left, pad_right, pad_top, pad_bottom = left, right, top, bottom
    padded_width = W + pad_left + pad_right
    padded_height = H + pad_top + pad_bottom

    if pad_mode == "pillarbox_blur":
        def _gaussian_blur_nchw(img_nchw, sigma_px, edge="zeros"):
            if sigma_px <= 0:
                return img_nchw
            radius = max(1, int(3.0 * float(sigma_px)))
            k = 2 * radius + 1
            x = torch.arange(-radius, radius + 1, device=img_nchw.device, dtype=img_nchw.dtype)
            k1 = torch.exp(-(x * x) / (2.0 * float(sigma_px) * float(sigma_px)))
            k1 = k1 / k1.sum()
            kx = k1.view(1, 1, 1, k)
            ky = k1.view(1, 1, k, 1)
            c = img_nchw.shape[1]
            kx = kx.repeat(c, 1, 1, 1)
            ky = ky.repeat(c, 1, 1, 1)
            if edge == "replicate":
                img_nchw = F.pad(img_nchw, (radius, radius, radius, radius), mode="replicate")
                img_nchw = F.conv2d(img_nchw, kx, groups=c)
                return F.conv2d(img_nchw, ky, groups=c)
            img_nchw = F.conv2d(img_nchw, kx, padding=(0, radius), groups=c)
            img_nchw = F.conv2d(img_nchw, ky, padding=(radius, 0), groups=c)
            return img_nchw

        out_image = torch.zeros((B, padded_height, padded_width, C), dtype=image.dtype, device=image.device)
        scale_fill = max(padded_width / float(W), padded_height / float(H)) if (W > 0 and H > 0) else 1.0
        bg_w = max(1, int(round(W * scale_fill)))
        bg_h = max(1, int(round(H * scale_fill)))
        # Several frames per pass is much faster than one at a time (same output). The largest tensor
        # is the scaled background before its crop, so a pass holds up to 8 frames and about 8
        # megapixels of it; large frames still go one by one.
        chunk = max(1, min(8, 8_000_000 // (bg_w * bg_h)))
        for b in range(0, B, chunk):
            src_b = image[b:b + chunk].movedim(-1, 1)
            bg = common_upscale(src_b, bg_w, bg_h, "bilinear", crop="disabled")
            y0 = max(0, (bg_h - padded_height) // 2)
            x0 = max(0, (bg_w - padded_width) // 2)
            y1 = min(bg_h, y0 + padded_height)
            x1 = min(bg_w, x0 + padded_width)
            bg = bg[:, :, y0:y1, x0:x1]
            if bg.shape[2] != padded_height or bg.shape[3] != padded_width:
                pad_h = padded_height - bg.shape[2]
                pad_w = padded_width - bg.shape[3]
                pad_top_fix = max(0, pad_h // 2)
                pad_bottom_fix = max(0, pad_h - pad_top_fix)
                pad_left_fix = max(0, pad_w // 2)
                pad_right_fix = max(0, pad_w - pad_left_fix)
                bg = F.pad(bg, (pad_left_fix, pad_right_fix, pad_top_fix, pad_bottom_fix), mode="replicate")
            sigma = max(1.0, 0.006 * float(min(padded_height, padded_width)))
            # The zero padding darkens the colour towards the edges (part of the look);
            # alpha repeats its edges instead, or the fill would fade to see-through there.
            alpha = _gaussian_blur_nchw(bg[:, 3:4], sigma, edge="replicate") if C >= 4 else None
            bg = _gaussian_blur_nchw(bg, sigma_px=sigma)
            if C >= 3:
                r, g, bch = bg[:, 0:1], bg[:, 1:2], bg[:, 2:3]
                luma = 0.2126 * r + 0.7152 * g + 0.0722 * bch
                gray = torch.cat([luma, luma, luma], dim=1)
                desat = 0.20
                rgb = torch.cat([r, g, bch], dim=1)
                rgb = rgb * (1.0 - desat) + gray * desat
                bg[:, 0:3, :, :] = rgb
            # Darken the colour only: scaling alpha too made the fill of an RGBA
            # image see-through (alpha about 0.35). RGB images take the old path.
            if alpha is None:
                bg = torch.clamp(bg * 0.35, 0.0, 1.0)
            else:
                bg[:, :3] *= 0.35
                bg[:, 3:4] = alpha
                bg = torch.clamp(bg, 0.0, 1.0)
            out_image[b:b + chunk] = bg.movedim(1, -1)
        out_image[:, pad_top:pad_top + H, pad_left:pad_left + W, :] = image
        out_masks = torch.ones((B, padded_height, padded_width), dtype=image.dtype, device=image.device)
        if mask is not None:
            out_masks[:, pad_top:pad_top + H, pad_left:pad_left + W] = mask
        else:
            out_masks[:, pad_top:pad_top + H, pad_left:pad_left + W] = 0.0
        return out_image, out_masks

    if pad_mode == "edge_pixel":
        # Repeat the outermost row/column (and corner pixels) outwards: exactly
        # replicate padding, done in one call instead of per-row Python loops.
        out_image = F.pad(image.movedim(-1, 1), (pad_left, pad_right, pad_top, pad_bottom), mode="replicate").movedim(1, -1)
    elif pad_mode == "edge":
        out_image = torch.zeros((B, padded_height, padded_width, C), dtype=image.dtype, device=image.device)
        for b in range(B):
            out_image[b, :pad_top, :, :] = image[b, 0, :, :].mean(dim=0)
            out_image[b, pad_top + H:, :, :] = image[b, H - 1, :, :].mean(dim=0)
            out_image[b, :, :pad_left, :] = image[b, :, 0, :].mean(dim=0)
            out_image[b, :, pad_left + W:, :] = image[b, :, W - 1, :].mean(dim=0)
        out_image[:, pad_top:pad_top + H, pad_left:pad_left + W, :] = image
    else:
        out_image = bg_color.expand(B, padded_height, padded_width, C).clone()
        out_image[:, pad_top:pad_top + H, pad_left:pad_left + W, :] = image

    if mask is not None:
        out_masks = F.pad(mask, (pad_left, pad_right, pad_top, pad_bottom), mode='replicate')
    else:
        out_masks = torch.ones((B, padded_height, padded_width), dtype=image.dtype, device=image.device)
        out_masks[:, pad_top:pad_top + H, pad_left:pad_left + W] = 0.0

    return out_image, out_masks


def _upscale(samples, width, height, method):
    """common_upscale without a crop that always returns [B, C, H, W]."""
    if samples.shape[0] == 0:
        method = "bilinear"  # lanczos goes frame by frame and fails when there are none
    if method != "lanczos" or samples.shape[1] != 1:
        return common_upscale(samples, width, height, method, crop="disabled")
    # One channel: ComfyUI's lanczos fails before 0.9.2, swaps width and height from 0.9.2 to 0.22.3 and
    # drops the channel axis since. The same 8-bit resize, done here.
    frames = [Image.fromarray(np.clip(255. * frame.cpu().numpy(), 0, 255).astype(np.uint8)) for frame in samples[:, 0]]
    frames = [np.asarray(frame.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 for frame in frames]
    return torch.from_numpy(np.stack(frames)).unsqueeze(1).to(samples.device, samples.dtype)


def round_to_divisible(value, divisible_by):
    """Round to the nearest multiple of divisible_by (never below one multiple / 1 px)."""
    # Drop float noise first (e.g. 2000.0000001 from a sqrt) so an exact halfway value
    # rounds the same way however it was computed.
    value = round(float(value), 6)
    if divisible_by > 1:
        return max(divisible_by, int(round(value / divisible_by)) * divisible_by)
    return max(1, int(round(value)))


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

# Pixels per chunk (16 MP), counted on the larger of the input and output frame: 64 frames of
# 512x512, 16 of 1024x1024, two of 3840x2160. More at once only costs memory; the output is the same.
_CHUNK_PIXELS = 1 << 24


class ResizeImageV2Advanced:
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos", "nvidia_rtx_vsr"]
    keep_proportion_modes = ["stretch", "resize", "pad", "pad_edge", "pad_edge_pixel", "crop", "pillarbox_blur", "total_pixels"]
    upscale_modes = ["disabled", "upscale_by", "total_megapixels"]
    input_size_modes = ["off", "image_1", "image_2"]
    scale_directions = ["both", "downscale_only", "upscale_only"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image_1": ("IMAGE", {"tooltip": "The image that gets resized."}),
                "use_input_size": (s.input_size_modes, {"default": "off", "tooltip": "Use image_1's or image_2's width and height as the width/height settings (image_2 is only used for its size). Combined with divisible_by this outputs the closest valid resolution to that image."}),
                "width": ("INT", {"default": 512, "min": 0, "max": MAX_RESOLUTION, "step": 1, "tooltip": "Target width in pixels. 0 means automatic: it follows image_1's aspect ratio from height. Only with keep_proportion on stretch or crop and upscale_mode disabled does it keep image_1's own width instead. If both width and height are 0, the target is image_1's size."}),
                "height": ("INT", {"default": 512, "min": 0, "max": MAX_RESOLUTION, "step": 1, "tooltip": "Target height in pixels. 0 means automatic: it follows image_1's aspect ratio from width. Only with keep_proportion on stretch or crop and upscale_mode disabled does it keep image_1's own height instead. If both width and height are 0, the target is image_1's size."}),
                "upscale_mode": (s.upscale_modes, {"default": "disabled", "tooltip": "disabled: use width/height as-is.\nupscale_by: multiply both edges of the target size.\ntotal_megapixels: scale the target size to the nearest total pixel count."}),
                "upscale_by": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "Edge multiplier used when upscale_mode is 'upscale_by'."}),
                "total_megapixels": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "Target total pixel count in megapixels (1 MP = 1024*1024 px) used when upscale_mode is 'total_megapixels'."}),
                "upscale_method": (s.upscale_methods, {"default": "lanczos", "tooltip": "How pixels are interpolated. lanczos runs on the CPU only: with device set to gpu it raises an error. nvidia_rtx_vsr uses NVIDIA RTX Video Super Resolution and needs the nvidia-vfx package and an NVIDIA GPU."}),
                "keep_proportion": (s.keep_proportion_modes, {"default": "crop", "tooltip": "stretch: scale to width and height exactly, changing the aspect ratio.\nresize: fit inside width and height, keeping the aspect ratio.\npad: fit inside width and height and fill the rest with pad_color.\npad_edge: like pad, but each side is filled with the average colour of that edge row or column.\npad_edge_pixel: like pad, but the outermost pixels are repeated outwards.\ncrop: cut image_1 to the target aspect ratio, then scale it to width and height.\npillarbox_blur: like pad, but the fill is a blurred, darkened copy of the image.\ntotal_pixels: keep image_1's aspect ratio and use the pixel count of width x height."}),
                "pad_color": ("STRING", {"default": "0, 0, 0", "tooltip": "Colour used for padding when keep_proportion is pad. Color name, hex like #ff8800, comma-separated values like 255, 128, 0, or one grey value from 0 to 255. If every value is between 0 and 1, they are read as fractions, so 1 is white. A colour that cannot be read becomes black."}),
                "crop_position": (["center", "top", "bottom", "left", "right"], {"default": "center", "tooltip": "crop: which part of image_1 is kept. The pad modes: which side the image sits against, with the padding on the opposite side. center splits the padding evenly."}),
                "divisible_by": ("INT", {"default": 32, "min": 0, "max": 512, "step": 1, "tooltip": "Rounds the output width and height to the nearest multiple of this value. 0 or 1 turns the rounding off. With the pad modes the whole canvas is rounded."}),
            },
            "optional": {
                "image_2": ("IMAGE", {"tooltip": "Optional. Only its width/height are used (when use_input_size = image_2); the output is always a resized image_1."}),
                "mask": ("MASK", {"tooltip": "Optional. Flipped, cropped, scaled and padded together with image_1. It is scaled to image_1's size first if it differs. An empty 64x64 mask counts as no mask (unless image_1 is 64x64 too)."}),
                "device": (["cpu", "gpu"], {"tooltip": "Where the resize runs. gpu uses ComfyUI's GPU but cannot be combined with the lanczos upscale_method. nvidia_rtx_vsr always runs on the NVIDIA GPU."}),
                "scale_direction": (s.scale_directions, {"default": "both", "tooltip": "Limits upscale_by and total_megapixels against image_1's own pixel count.\nThe limit is on the target size (width x height). With keep_proportion resize, an image of another shape is fitted inside that target and comes out smaller; set use_input_size to image_1 to avoid that.\nboth: scale up or down freely.\ndownscale_only: never larger than image_1; a smaller target is kept, a larger one stays at image_1's pixel count.\nupscale_only: never smaller than image_1; a larger target is kept, a smaller one stays at image_1's pixel count.\nThe result is still rounded to divisible_by."}),
                # Keep new inputs last: saved workflows store the settings by position.
                "flip_horizontal": ("BOOLEAN", {"default": False, "tooltip": "Mirror image_1 and its mask left to right. This happens before the crop or padding, so crop_position applies to the mirrored image."}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "MASK",)
    RETURN_NAMES = ("image", "width", "height", "mask",)
    OUTPUT_TOOLTIPS = (
        "The resized image_1.",
        "Width of the output image in pixels.",
        "Height of the output image in pixels.",
        "The mask resized the same way. Without a mask input, the pad modes give a mask that is 1 on the padding and 0 on the image; the other modes give an empty 64x64 mask.",
    )
    FUNCTION = "resize"
    CATEGORY = "RulZnodes"
    # ComfyUI then sends the resolution text again when it takes the node from its cache.
    HAS_INTERMEDIATE_OUTPUT = True
    DESCRIPTION = """Resizes the image to the specified width and height.
Size can be taken from image_1 or image_2 (use_input_size), multiplied
(upscale_by) or fitted to a total pixel count (total_megapixels).
scale_direction can limit those two to downscaling only or upscaling
only, relative to image_1's size.
flip_horizontal mirrors the image and its mask left to right.
All target sizes are rounded to the nearest multiple of divisible_by.
The resulting output resolution is shown on the node."""

    # ------------------------------------------------------------------
    def compute_target_size(self, W, H, width, height, use_input_size, upscale_mode, upscale_by, total_megapixels, divisible_by, W2=None, H2=None, scale_direction="both"):
        """Resolve the requested width/height after the advanced options are applied."""
        if use_input_size == "image_1":
            width, height = W, H
        elif use_input_size == "image_2":
            if W2 is None or H2 is None:
                raise ValueError("RulZ Resize Image Advanced: use_input_size is image_2, but nothing is connected to "
                                 "image_2. Connect an image there, or set use_input_size to off or image_1.")
            width, height = W2, H2

        if upscale_mode == "disabled":
            return width, height

        # Resolve zeros (auto dimension) from the input aspect ratio so scaling has something to work on.
        if width == 0 and height == 0:
            base_w, base_h = float(W), float(H)
        elif width == 0:
            base_h = float(height)
            base_w = height * W / H
        elif height == 0:
            base_w = float(width)
            base_h = width * H / W
        else:
            base_w, base_h = float(width), float(height)

        if upscale_mode == "upscale_by":
            base_w *= upscale_by
            base_h *= upscale_by
        elif upscale_mode == "total_megapixels":
            target_pixels = total_megapixels * 1024 * 1024
            scale = math.sqrt(target_pixels / (base_w * base_h))
            base_w *= scale
            base_h *= scale

        # scale_direction: keep the scaled target's pixel count on the allowed side of
        # image_1's own pixel count. A target on the wrong side is rescaled (keeping its
        # aspect ratio) to image_1's pixel count, i.e. image_1 is left at its own size.
        input_pixels = float(W * H)
        target_pixels = base_w * base_h
        if (scale_direction == "downscale_only" and target_pixels > input_pixels) or \
           (scale_direction == "upscale_only" and target_pixels < input_pixels):
            clamp = math.sqrt(input_pixels / target_pixels)
            base_w *= clamp
            base_h *= clamp

        return round_to_divisible(base_w, divisible_by), round_to_divisible(base_h, divisible_by)

    # ------------------------------------------------------------------
    def resize(self, image_1, use_input_size, width, height, upscale_mode, upscale_by, total_megapixels,
               keep_proportion, upscale_method, divisible_by, pad_color, crop_position, unique_id,
               device="cpu", image_2=None, mask=None, scale_direction="both", flip_horizontal=False, per_batch=64):
        image = image_1
        B, H, W, C = image.shape
        if mask is not None:
            if mask.dim() == 2:
                mask = mask[None]
            elif mask.dim() == 4:
                # [B,1,H,W] or [B,H,W,1] (same as Mask Intelligent Crop)
                if mask.shape[1] == 1:
                    mask = mask[:, 0]
                elif mask.shape[-1] == 1:
                    mask = mask[..., 0]
                else:
                    raise ValueError(f"RulZ Resize Image Advanced: unsupported mask shape {tuple(mask.shape)}, connect a MASK ([B,H,W])")
            elif mask.dim() != 3:
                raise ValueError(f"RulZ Resize Image Advanced: unsupported mask shape {tuple(mask.shape)}, connect a MASK ([B,H,W])")
            if 1 < mask.shape[0] != B:
                # ComfyUI's convention: a shorter mask batch cycles over the images, and a longer one is cut to
                # them (pillarbox_blur would fail on it, the other modes would return more masks than images).
                mask = mask[torch.arange(B) % mask.shape[0]]
        H2, W2 = (image_2.shape[1], image_2.shape[2]) if image_2 is not None else (None, None)

        width, height = self.compute_target_size(
            W, H, width, height, use_input_size, upscale_mode, upscale_by, total_megapixels, divisible_by, W2, H2, scale_direction
        )

        # Treat ComfyUI's 64x64 placeholder mask as no mask
        if mask is not None and mask.shape[-2:] == (64, 64) and (H != 64 or W != 64) and not torch.any(mask):
            mask = None

        # Scale mask to match image dimensions if they differ
        if mask is not None and mask.shape[-2:] != (H, W):
            mask = common_upscale(mask.unsqueeze(1), W, H, "bilinear", crop="disabled").squeeze(1)

        if device == "gpu":
            if upscale_method == "lanczos":
                raise ValueError("RulZ Resize Image Advanced: lanczos runs on the CPU only. Set device to cpu, or "
                                 "set upscale_method to another method such as bicubic.")
            device = model_management.get_torch_device()
        else:
            device = torch.device("cpu")

        pillarbox_blur = keep_proportion == "pillarbox_blur"
        pad_modes = keep_proportion.startswith("pad") or pillarbox_blur
        pad_left = pad_right = pad_top = pad_bottom = 0

        if pad_modes:
            # The canvas is the requested size (a 0 follows image_1's aspect ratio)
            # snapped to divisible_by. The image is fitted inside it without rounding
            # and the rest is padding, so the output is exactly the canvas.
            if width == 0 and height == 0:
                canvas_w, canvas_h = W, H
            elif width == 0:
                canvas_w, canvas_h = W * height / H, height
            elif height == 0:
                canvas_w, canvas_h = width, H * width / W
            else:
                canvas_w, canvas_h = width, height
            canvas_w = round_to_divisible(canvas_w, divisible_by)
            canvas_h = round_to_divisible(canvas_h, divisible_by)

            ratio = min(canvas_w / W, canvas_h / H)
            width = min(canvas_w, max(1, round(W * ratio)))
            height = min(canvas_h, max(1, round(H * ratio)))

            # crop_position picks the side the image sits against.
            extra_w, extra_h = canvas_w - width, canvas_h - height
            pad_left = {"left": 0, "right": extra_w}.get(crop_position, extra_w // 2)
            pad_top = {"top": 0, "bottom": extra_h}.get(crop_position, extra_h // 2)
            pad_right, pad_bottom = extra_w - pad_left, extra_h - pad_top
        elif keep_proportion in ["resize", "total_pixels"]:
            if keep_proportion == "total_pixels":
                # A 0 dimension follows image_1's aspect ratio.
                target_w = width or (height * W / H if height else W)
                target_h = height or (width * H / W if width else H)
                total_pixels = target_w * target_h
                aspect_ratio = W / H
                # The small addition absorbs float error: sqrt can give 255.99999999999997 for an exact 256.
                new_height = max(1, int(math.sqrt(total_pixels / aspect_ratio) + 1e-9))
                new_width = max(1, int(math.sqrt(total_pixels * aspect_ratio) + 1e-9))
            elif width == 0 and height == 0:
                new_width = W
                new_height = H
            # max(1, ...): a thin strip (10 x 4000 px to height 100) would round to 0 px.
            elif width == 0 and height != 0:
                ratio = height / H
                new_width = max(1, round(W * ratio))
                new_height = height
            elif height == 0 and width != 0:
                ratio = width / W
                new_width = width
                new_height = max(1, round(H * ratio))
            else:
                ratio = min(width / W, height / H)
                new_width = max(1, round(W * ratio))
                new_height = max(1, round(H * ratio))

            width = new_width
            height = new_height
        else:
            if width == 0:
                width = W
            if height == 0:
                height = H

        # Snap to the nearest multiple of divisible_by (KJ's original floors; "advanced" picks the closest).
        # The pad modes snapped their canvas above; the image inside it stays unrounded.
        if divisible_by > 1 and not pad_modes:
            width = round_to_divisible(width, divisible_by)
            height = round_to_divisible(height, divisible_by)

        # NVIDIA RTX Video Super Resolution setup
        nvvfx_sr = None
        nvvfx_ctx = None
        if upscale_method == "nvidia_rtx_vsr":
            try:
                import nvvfx
            except ImportError:
                raise ImportError("RulZ Resize Image Advanced: nvidia_rtx_vsr needs the nvidia-vfx package and an NVIDIA RTX GPU. "
                                  "Install the package in ComfyUI's Python, or set upscale_method to another method such as lanczos.")
            nvvfx_ctx = nvvfx.VideoSuperRes(nvvfx.effects.QualityLevel.ULTRA)
            nvvfx_sr = nvvfx_ctx.__enter__()
            try:
                nvvfx_sr.output_width = max(8, round(width / 8) * 8)
                nvvfx_sr.output_height = max(8, round(height / 8) * 8)
                nvvfx_sr.load()
            except BaseException:
                nvvfx_ctx.__exit__(None, None, None)    # the finally below is not reached yet: don't leak the effect
                raise

        def _process_subbatch(in_image, in_mask, pad_left, pad_right, pad_top, pad_bottom):
            model_management.throw_exception_if_processing_interrupted()
            out_image = in_image if in_image.device == device else in_image.to(device)
            out_mask = None if in_mask is None else (in_mask if in_mask.device == device else in_mask.to(device))

            if flip_horizontal:
                # Before the crop and padding, so crop_position means the same side as in the output.
                out_image = out_image.flip(-2)
                if out_mask is not None:
                    out_mask = out_mask.flip(-1)

            if keep_proportion == "crop":
                old_height = out_image.shape[-3]
                old_width = out_image.shape[-2]
                old_aspect = old_width / old_height
                new_aspect = width / height
                if old_aspect > new_aspect:
                    crop_w = max(1, round(old_height * new_aspect))
                    crop_h = old_height
                else:
                    crop_w = old_width
                    crop_h = max(1, round(old_width / new_aspect))
                if crop_position == "center":
                    x = (old_width - crop_w) // 2
                    y = (old_height - crop_h) // 2
                elif crop_position == "top":
                    x = (old_width - crop_w) // 2
                    y = 0
                elif crop_position == "bottom":
                    x = (old_width - crop_w) // 2
                    y = old_height - crop_h
                elif crop_position == "left":
                    x = 0
                    y = (old_height - crop_h) // 2
                elif crop_position == "right":
                    x = old_width - crop_w
                    y = (old_height - crop_h) // 2
                out_image = out_image.narrow(-2, x, crop_w).narrow(-3, y, crop_h)
                if out_mask is not None:
                    out_mask = out_mask.narrow(-1, x, crop_w).narrow(-2, y, crop_h)

            if upscale_method == "nvidia_rtx_vsr":
                frames_chw = out_image.movedim(-1, 1).cuda().contiguous()
                # Each upscaled frame goes straight to the CPU batch (.cpu() copies it out of the
                # effect's reused buffer): the GPU holds one output frame at a time instead of the
                # whole upscaled batch twice (the frames, then their stack).
                upscaled = None
                for j in range(frames_chw.shape[0]):
                    model_management.throw_exception_if_processing_interrupted()
                    frame = torch.from_dlpack(nvvfx_sr.run(frames_chw[j]).image)
                    if upscaled is None:
                        upscaled = torch.empty((frames_chw.shape[0],) + tuple(frame.shape), dtype=frame.dtype)
                    upscaled[j].copy_(frame)
                del frames_chw
                out_image = upscaled.movedim(1, -1)
                # VSR outputs multiples of 8; bring it to the exact size the rest expects.
                if out_image.shape[1] != height or out_image.shape[2] != width:
                    out_image = common_upscale(out_image.movedim(-1, 1), width, height, "bilinear", crop="disabled").movedim(1, -1)
                if out_mask is not None:
                    out_mask = common_upscale(out_mask.unsqueeze(1), width, height, "bilinear", crop="disabled").squeeze(1)
            else:
                out_image = _upscale(out_image.movedim(-1, 1), width, height, upscale_method).movedim(1, -1)
                if out_mask is not None:
                    out_mask = _upscale(out_mask.unsqueeze(1), width, height, upscale_method).squeeze(1)

            if pad_modes and (pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0):
                pad_mode = (
                    "pillarbox_blur" if pillarbox_blur else
                    "edge" if keep_proportion == "pad_edge" else
                    "edge_pixel" if keep_proportion == "pad_edge_pixel" else
                    "color"
                )
                out_image, out_mask = pad_image(out_image, pad_left, pad_right, pad_top, pad_bottom, pad_color, pad_mode, mask=out_mask)

            return out_image, out_mask

        # A single mask for a whole batch (e.g. one mask for a video) is resized with the first
        # chunk only and returned once, as it is when the batch fits in one chunk.
        shared_mask = mask is not None and mask.shape[0] == 1

        # A plain interpolation on the CPU writes the output directly, so it gains nothing from small
        # chunks. The others hold extra copies of a chunk: lanczos' 8-bit frames, the frames before
        # padding or flipping, or the GPU's share.
        extra_copies = (upscale_method in ("lanczos", "nvidia_rtx_vsr") or pad_modes or flip_horizontal
                        or device.type != "cpu")
        if per_batch > 0 and extra_copies:
            out_pixels = (width + pad_left + pad_right) * (height + pad_top + pad_bottom)
            per_batch = max(1, min(per_batch, _CHUNK_PIXELS // max(H * W, out_pixels)))

        try:
            if per_batch == 0 or B <= per_batch:
                out_image, out_mask = _process_subbatch(image, mask, pad_left, pad_right, pad_top, pad_bottom)
            else:
                out_image = out_mask = None     # filled chunk by chunk: no list of chunks plus their cat
                total_batches = (B + per_batch - 1) // per_batch
                current_batch = 0
                for start_idx in range(0, B, per_batch):
                    current_batch += 1
                    end_idx = min(start_idx + per_batch, B)
                    sub_img = image[start_idx:end_idx]
                    if shared_mask:
                        sub_mask = mask if start_idx == 0 else None
                    else:
                        sub_mask = None if mask is None else mask[start_idx:end_idx]
                    sub_out_img, sub_out_mask = _process_subbatch(sub_img, sub_mask, pad_left, pad_right, pad_top, pad_bottom)
                    if out_image is None:
                        out_image = torch.empty((B,) + tuple(sub_out_img.shape[1:]), dtype=sub_out_img.dtype)
                    out_image[start_idx:end_idx] = sub_out_img
                    del sub_out_img
                    # Includes the mask the pad modes generate when no mask is connected.
                    if shared_mask:
                        if start_idx == 0:
                            out_mask = sub_out_mask.cpu()
                    elif sub_out_mask is not None:
                        if out_mask is None:
                            out_mask = torch.empty((B,) + tuple(sub_out_mask.shape[1:]), dtype=sub_out_mask.dtype)
                        out_mask[start_idx:end_idx] = sub_out_mask
                    del sub_out_mask
                    if unique_id and PromptServer is not None:
                        try:
                            PromptServer.instance.send_progress_text(
                                f"<tr><td>RulZ Resize Image Advanced</td><td>batch {current_batch}/{total_batches} · images {end_idx}/{B}</td></tr>",
                                unique_id
                            )
                        except Exception:
                            pass
                    else:
                        logging.info(f"[RulZ Resize Image Advanced] batch {current_batch}/{total_batches} · images {end_idx}/{B}")
                if shared_mask and pillarbox_blur and pad_left + pad_right + pad_top + pad_bottom > 0:
                    out_mask = out_mask[:1].repeat(B, 1, 1)     # this mode gives a mask per frame
        finally:
            if nvvfx_ctx is not None:
                nvvfx_ctx.__exit__(None, None, None)

        out_w, out_h = out_image.shape[2], out_image.shape[1]
        out_mp = (out_w * out_h) / (1024 * 1024)
        resolution_text = f"{out_w} x {out_h}  ({out_mp:.2f} MP)  |  image_1 {W} x {H}"
        if image_2 is not None:
            resolution_text += f"  |  image_2 {W2} x {H2}"

        if unique_id and PromptServer is not None:
            try:
                memory_size_mb = (out_image.numel() * out_image.element_size()) / (1024 * 1024)
                PromptServer.instance.send_progress_text(
                    f"<tr><td>Output: </td><td><b>{out_image.shape[0]}</b> x <b>{out_w}</b> x <b>{out_h} | {memory_size_mb:.2f}MB</b></td></tr>",
                    unique_id
                )
            except Exception:
                pass

        if out_mask is not None:
            out_mask = out_mask.cpu()
        elif pad_modes:
            # The pad modes' mask marks the padding. With nothing to pad it is an empty
            # mask of the output size, as it is the output size when there was padding.
            # One frame is enough for an empty mask (a video batch would need GBs).
            out_mask = torch.zeros(1, out_h, out_w, dtype=torch.float32)
        else:
            out_mask = torch.zeros(1, 64, 64, device=torch.device("cpu"), dtype=torch.float32)

        return {
            "ui": {"text": [resolution_text]},
            "result": (out_image.cpu(), out_w, out_h, out_mask),
        }


NODE_CLASS_MAPPINGS = {"ResizeImageV2Advanced": ResizeImageV2Advanced}
NODE_DISPLAY_NAME_MAPPINGS = {"ResizeImageV2Advanced": "RulZ Resize Image Advanced"}
