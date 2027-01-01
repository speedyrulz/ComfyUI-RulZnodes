"""RulZ OFT + LoRA + LoKr Sweep and RulZ Labeled Grid: compare one adapter file at several strengths in one queue.

The sweep node takes a model and a RulZ combined adapter file (the same files as RulZ OFT + LoRA + LoKr Loader)
and a list of values such as "0, 0.5, 0.75, 1.0". It gives one patched model per value, and a label for each.
ComfyUI runs every node after it once per model (a node is mapped over list inputs), so one queue renders the same
prompt at every strength. The labeled grid node then puts all the pictures in one image, each with its label under it.

    sweep (model list, label list) -> KSampler -> VAE Decode -> Labeled Grid (images + labels) -> Save Image

Every model is made by the loader node's own code, from its own copy of the input model, so the strengths cannot
mix. The input model is never changed.
"""
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import comfy.lora
import comfy.model_management
import folder_paths

from .oftlora_loader import PART_LABELS, PART_ORDER, RulZOFTLoRALoader, lora_problem, prepared_patches

MAX_VALUES = 32
STRENGTH_LIMIT = 100.0
VARY_MODES = ["all together", "OFT only", "LoRA only", "LoKr only"]
_VARY_PART = {"OFT only": "oft", "LoRA only": "lora", "LoKr only": "lokr"}
_STRENGTH = {"default": 1.0, "min": -STRENGTH_LIMIT, "max": STRENGTH_LIMIT, "step": 0.01}
_SPLIT_RE = re.compile(r"[,;\s]+")


# ---------------------------------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------------------------------

def format_number(value):
    """0, 0.5, 0.75, 1, -0.25: no trailing zeros and no float noise."""
    text = f"{value:.10f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def parse_values(text):
    """Split `text` on commas, semicolons, spaces and line breaks into a list of floats (repeats are kept)."""
    items = [item for item in _SPLIT_RE.split(str(text)) if item]
    if not items:
        raise ValueError("RulZ OFT + LoRA + LoKr Sweep: the values box is empty. Type some numbers, for example 0, 0.5, 0.75, 1.0.")
    if len(items) > MAX_VALUES:
        raise ValueError(
            f"RulZ OFT + LoRA + LoKr Sweep: {len(items)} values were typed, but at most {MAX_VALUES} are allowed in one sweep."
        )
    values = []
    for item in items:
        try:
            if "_" in item:  # Python would read 1_0 as 10
                raise ValueError
            value = float(item)
        except ValueError:
            raise ValueError(f"RulZ OFT + LoRA + LoKr Sweep: '{item}' is not a number. Use numbers such as 0, 0.5 or -0.25.") from None
        if not math.isfinite(value):
            raise ValueError(f"RulZ OFT + LoRA + LoKr Sweep: '{item}' is not a usable number (not a number or infinite).")
        if abs(value) > STRENGTH_LIMIT:
            raise ValueError(
                f"RulZ OFT + LoRA + LoKr Sweep: the value '{item}' is outside the allowed range -{STRENGTH_LIMIT:g} to "
                f"{STRENGTH_LIMIT:g}."
            )
        values.append(value)
    return values


def _parts_text(parts):
    return " + ".join(PART_LABELS[p] for p in parts) if parts else "nothing"


class RulZStrengthSweep:
    def __init__(self):
        # One loader for the node's life, so its one-file cache works across values and across queues.
        self.loader = RulZOFTLoRALoader()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": (
                    "The diffusion model. Put this node straight after the model loader, before any other LoRA: "
                    "the OFT part rotates whatever patches came before it. This model is never changed."
                )}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": (
                    "A RulZ AI Trainer combined adapter file: OFT + LoRA, OFT + LoKr, LoRA + LoKr or "
                    "OFT + LoRA + LoKr. The same files as RulZ OFT + LoRA + LoKr Loader."
                )}),
                "strength_oft": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "The OFT strength that goes with a value of 1. In 'all together' every value multiplies it. "
                    "In 'OFT only' it is replaced by each value."
                )}),
                "strength_lora": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "The LoRA strength that goes with a value of 1. In 'all together' every value multiplies it. "
                    "In 'LoRA only' it is replaced by each value."
                )}),
                "strength_lokr": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "The LoKr strength that goes with a value of 1. In 'all together' every value multiplies it. "
                    "In 'LoKr only' it is replaced by each value."
                )}),
                "vary": (VARY_MODES, {"default": "all together", "tooltip": (
                    "all together: each value multiplies the three strengths above. OFT only, LoRA only or "
                    "LoKr only: each value replaces that one strength and the other two stay as set."
                )}),
                "values": ("STRING", {"default": "0, 0.5, 0.75, 1.0", "multiline": False, "tooltip": (
                    f"The values to try, separated by commas, semicolons or spaces (or new lines, from a connected "
                    f"text node). At most "
                    f"{MAX_VALUES}, each from -{STRENGTH_LIMIT:g} to {STRENGTH_LIMIT:g}. "
                    "Write decimals with a point: 0.5. 0,5 is read as the two values 0 and 5. One picture is made per value. "
                    "With 'all together' a value of 0 gives the model without the adapter; with one part only "
                    "it turns that part off."
                )}),
            },
        }

    OUTPUT_IS_LIST = (True, True)
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "label")
    OUTPUT_TOOLTIPS = (
        "One model per value, in the order typed. Every node after this one runs once per model.",
        "A short text for each model, such as 'strength 0.5'. Connect it to the labels input of RulZ Labeled Grid.",
    )
    FUNCTION = "sweep"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Makes the same model at several adapter strengths, so one queue renders the same prompt at every "
        "strength. Connect the model output to a sampler and the label output to RulZ Labeled Grid. Put this node "
        "straight after the model loader, before any other LoRA."
    )
    SEARCH_ALIASES = [
        "strength sweep", "lora sweep", "oft sweep", "lokr sweep", "lora strength comparison", "xy plot lora",
        "compare lora strengths", "rulz sweep", "adapter strength list",
    ]

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name=""):  # "": the browser leaves an empty dropdown out of the request
        return lora_problem(lora_name) or True

    @classmethod
    def IS_CHANGED(cls, lora_name=None, **kwargs):
        # A file retrained under the same name must give new models, not ComfyUI's cached ones.
        try:
            st = os.stat(folder_paths.get_full_path_or_raise("loras", lora_name))
            return f"{st.st_mtime_ns}:{st.st_size}"
        except Exception:  # a missing file is reported by the run itself
            return ""

    def sweep(self, model, lora_name, strength_oft, strength_lora, strength_lokr, vary, values):
        if vary not in VARY_MODES:
            raise ValueError(f"RulZ OFT + LoRA + LoKr Sweep: unknown 'vary' setting '{vary}'.")
        typed = [item for item in _SPLIT_RE.split(str(values)) if item]
        numbers = parse_values(values)
        base = {"oft": strength_oft, "lora": strength_lora, "lokr": strength_lokr}

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        layout, file_parts, metadata = self.loader._file(lora_path)
        held = tuple(p for p in PART_ORDER if p in file_parts)
        self._check_something_to_sweep(vary, base, held)

        models, labels, strengths_list = [], [], []
        for item, value in zip(typed, numbers):
            if vary == "all together":
                strengths = {part: base[part] * value for part in PART_ORDER}
                label = f"strength {format_number(value)}"
            else:
                part = _VARY_PART[vary]
                strengths = dict(base, **{part: value})
                label = f"{PART_LABELS[part]} {format_number(value)}"
            for part, strength in strengths.items():
                if abs(strength) > STRENGTH_LIMIT:
                    raise ValueError(
                        f"RulZ OFT + LoRA + LoKr Sweep: the value '{item}' gives a {PART_LABELS[part]} strength of "
                        f"{format_number(strength)}, which is outside the allowed range -{STRENGTH_LIMIT:g} to "
                        f"{STRENGTH_LIMIT:g}. Use a smaller value or a smaller base strength."
                    )
            strengths_list.append(strengths)
            labels.append(label)
        # The model's key map and each part's patches are made once and shared by every value: they do not
        # depend on the strength.
        prepared = {}
        self._check_file_fits(model, vary, base, held, file_parts, prepared)

        for strengths in strengths_list:
            comfy.model_management.throw_exception_if_processing_interrupted()
            (patched,) = self.loader.apply(model, layout, file_parts, metadata, strengths, prepared)
            models.append(patched)
        return (models, labels)

    @staticmethod
    def _check_file_fits(model, vary, base, held, file_parts, prepared=None):
        """The loader only logs a warning when a part patches no layer. In a sweep that would be a row of equal
        pictures, so stop when nothing that varies fits this model."""
        prepared = {} if prepared is None else prepared
        varied = [_VARY_PART[vary]] if vary != "all together" else [p for p in held if base[p] != 0]
        for part in varied:
            if model.clone().add_patches(prepared_patches(prepared, model, file_parts, part), 1.0):
                return
        raise ValueError(
            f"RulZ OFT + LoRA + LoKr Sweep: the {_parts_text(varied)} part of this file fits no layer of this model, so every "
            f"picture would look the same. Is the file for another model?"
        )

    @staticmethod
    def _check_something_to_sweep(vary, base, held):
        if vary != "all together":
            part = _VARY_PART[vary]
            if part not in held:
                raise ValueError(
                    f"RulZ OFT + LoRA + LoKr Sweep: '{vary}' needs a {PART_LABELS[part]} part, but this file holds only "
                    f"{_parts_text(held)}. Every picture would look the same. Choose another 'vary' setting."
                )
            return
        if all(base[p] == 0 for p in PART_ORDER):
            raise ValueError(
                "RulZ OFT + LoRA + LoKr Sweep: all three strengths are 0, so every picture would be the plain model. Set at "
                "least one strength to a value other than 0."
            )
        if not any(base[p] != 0 for p in held):
            used = _parts_text(tuple(p for p in PART_ORDER if base[p] != 0))
            raise ValueError(
                f"RulZ OFT + LoRA + LoKr Sweep: the strengths that are set ({used}) belong to parts this file does not hold. "
                f"The file holds only {_parts_text(held)}. Every picture would look the same."
            )


# ---------------------------------------------------------------------------------------------------------------
# Labeled grid
# ---------------------------------------------------------------------------------------------------------------

THEMES = {
    # name: (background "bg", label "text"), from the RulZ AI Tools design guide.
    "dark": ((0x05, 0x05, 0x05), (0xF2, 0xF2, 0xF3)),
    "light": ((0xFF, 0xFF, 0xFF), (0x11, 0x11, 0x14)),
}
FONT_FILES = ("segoeui.ttf", "DejaVuSans.ttf")
MAX_LINES = 3
MAX_PIXELS = 200_000_000
MAX_LABEL_CHARS = 2000


def _colour(rgb):
    return torch.tensor([np.float32(c) / np.float32(255) for c in rgb], dtype=torch.float32)


def _load_font(size):
    for name in FONT_FILES:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, ValueError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # an old Pillow without a size argument, or no FreeType
        return ImageFont.load_default()


def _auto_columns(count):
    return count if count <= 4 else math.ceil(math.sqrt(count))


def _fit_prefix(word, font, max_w):
    """The longest start of `word` (at least one character) that fits in max_w. A binary search: text gets no
    narrower as characters are added, and a long word without spaces made the old scan from the end quadratic."""
    lo, hi = 1, len(word)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.getlength(word[:mid]) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return word[:lo]


def wrap_label(text, font, max_w, max_lines=MAX_LINES):
    """Break a label into at most `max_lines` lines no wider than max_w; the last line ends with '...' if cut."""
    text = text[:MAX_LABEL_CHARS].replace("\r\n", "\n").replace("\r", "\n").rstrip()
    lines = []
    # One line more than is shown is enough to know the label is cut, so wrapping stops there.
    for paragraph in text.split("\n"):
        if len(lines) > max_lines:
            break
        current = ""
        for word in paragraph.split():
            if len(lines) > max_lines:
                break
            while font.getlength(word) > max_w and len(word) > 1 and len(lines) <= max_lines:
                piece = _fit_prefix(word, font, max_w)
                if current:
                    lines.append(current)
                    current = ""
                lines.append(piece)
                word = word[len(piece):]
            candidate = word if not current else current + " " + word
            if not current or font.getlength(candidate) <= max_w:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1].rstrip()
        while last and font.getlength(last + "...") > max_w:
            last = last[:-1].rstrip()
        lines[-1] = last + "..."
    return lines


def _frame_shapes(images):
    """[(item index, height, width, channels)] for every frame of every list item, from shapes only."""
    frames = []
    for index, image in enumerate(images):
        if not torch.is_tensor(image) or image.dim() not in (3, 4):
            raise ValueError("RulZ Labeled Grid: every item of 'images' must be an image (or a batch of images).")
        shape = image.shape if image.dim() == 4 else (1, *image.shape)
        count, height, width, channels = shape
        if height < 1 or width < 1:
            raise ValueError("RulZ Labeled Grid: an image is empty (it has no pixels).")
        if channels not in (1, 3, 4):
            raise ValueError(f"RulZ Labeled Grid: an image has {channels} colour channels; 1, 3 or 4 are supported.")
        frames.extend((index, height, width, channels) for _ in range(count))
    return frames


def _assign_labels(labels, item_of_frame, n_items):
    """One label text per frame ('' for none), following the count rules."""
    n_frames = len(item_of_frame)
    if not labels:
        return [""] * n_frames
    texts = [str(label) for label in labels]
    if len(texts) == n_items:
        return [texts[item] for item in item_of_frame]
    if len(texts) == n_frames:
        return list(texts)
    return [texts[i] if i < len(texts) else "" for i in range(n_frames)]


def _scaled_size(height, width, cell_size):
    longest = max(height, width)
    if cell_size <= 0 or longest <= cell_size:
        return height, width
    scale = cell_size / longest
    return max(1, round(height * scale)), max(1, round(width * scale))


def _prepare_frame(frame, new_h, new_w, background):
    """One [H, W, C] frame as clean float32 [h, w, 3] RGB at its grid size (alpha composited on the background)."""
    pic = frame.detach().to("cpu", torch.float32)
    pic = torch.nan_to_num(pic, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
    if (new_h, new_w) != tuple(pic.shape[:2]):
        pic = F.interpolate(pic.permute(2, 0, 1)[None], size=(new_h, new_w), mode="area")[0].permute(1, 2, 0)
        pic = pic.clamp_(0.0, 1.0)
    channels = pic.shape[-1]
    if channels == 1:
        return pic.expand(-1, -1, 3)
    if channels == 4:
        alpha = pic[..., 3:4]
        return pic[..., :3] * alpha + background * (1.0 - alpha)
    return pic


class RulZLabeledGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The pictures to put in the grid, for example the VAE Decode output of a sweep."}),
                "columns": ("INT", {"default": 0, "min": 0, "max": 32, "tooltip": (
                    "How many pictures go side by side. 0 = automatic: one row for up to 4 pictures, "
                    "otherwise a square-like grid."
                )}),
                "cell_size": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 8, "tooltip": (
                    "The longest side of each picture in the grid, in pixels. Bigger pictures are made smaller "
                    "and keep their proportions; smaller ones are never enlarged. 0 = keep the full size."
                )}),
                "gap": ("INT", {"default": 16, "min": 0, "max": 256, "tooltip": (
                    "Space in pixels between the pictures and around the grid."
                )}),
                "theme": (list(THEMES), {"default": "dark", "tooltip": (
                    "dark: near-black background with light text. light: white background with dark text."
                )}),
            },
            "optional": {
                "labels": ("STRING", {"forceInput": True, "tooltip": (
                    "A text for each picture, shown under it, for example the label output of RulZ OFT + LoRA + "
                    "LoKr Sweep. Long text is cut after 3 lines. Give one for each picture, or one for each batch when "
                    "a list of batches is connected. Extra ones are left out, and a picture without one stays blank."
                )}),
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("One picture with all the images in a grid and a label under each.",)
    FUNCTION = "build"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Puts a list of pictures in one grid picture with a label under each. Pictures keep their proportions "
        "and are never stretched. Use it after a sampler that ran once per strength of RulZ OFT + LoRA + LoKr Sweep."
    )
    SEARCH_ALIASES = ["image grid", "labeled grid", "grid with labels", "contact sheet", "compare images", "xy grid"]

    def build(self, images, columns=(0,), cell_size=(1024,), gap=(16,), theme=("dark",), labels=None):
        columns, cell_size, gap, theme = int(columns[0]), int(cell_size[0]), int(gap[0]), theme[0]
        if theme not in THEMES:
            raise ValueError(f"RulZ Labeled Grid: unknown theme '{theme}'.")
        if not images:
            raise ValueError("RulZ Labeled Grid: there are no images to put in the grid.")
        bg_rgb, text_rgb = THEMES[theme]

        frames = _frame_shapes(images)
        n = len(frames)
        if not n:
            raise ValueError("RulZ Labeled Grid: there are no images to put in the grid.")
        texts = _assign_labels(labels, [f[0] for f in frames], len(images))
        sizes = [_scaled_size(h, w, cell_size) for _, h, w, _ in frames]
        cell_h = max(s[0] for s in sizes)
        cell_w = max(s[1] for s in sizes)

        cols = _auto_columns(n) if columns <= 0 else min(columns, n)
        rows = math.ceil(n / cols)
        font_size = max(12, round(cell_w / 24))
        font = _load_font(font_size)
        line_h = round(font_size * 1.3)
        pad = max(4, font_size // 3)

        # Lines of every label and the strip height of every row, before the canvas exists.
        lines = [wrap_label(t, font, max(1, cell_w - 2 * pad)) if t.strip() else [] for t in texts]
        strip_h = []
        for r in range(rows):
            most = max(len(x) for x in lines[r * cols:(r + 1) * cols])
            strip_h.append(most * line_h + 2 * pad if most else 0)

        width = gap + cols * (cell_w + gap)
        height = gap + sum(cell_h + s + gap for s in strip_h)
        if width * height > MAX_PIXELS:
            raise ValueError(
                f"RulZ Labeled Grid: the grid would be {width} x {height} pixels ({width * height / 1e6:.0f} "
                f"megapixels), which is too big. Use a smaller cell_size or fewer pictures."
            )

        background = _colour(bg_rgb)
        foreground = _colour(text_rgb)
        canvas = torch.empty((height, width, 3), dtype=torch.float32)
        canvas[:] = background

        # Pictures, one frame at a time.
        counters = {}
        y = gap
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                if i >= n:
                    break
                comfy.model_management.throw_exception_if_processing_interrupted()
                item = frames[i][0]
                k = counters.get(item, 0)
                counters[item] = k + 1
                image = images[item]
                frame = image[k] if image.dim() == 4 else image
                new_h, new_w = sizes[i]
                pic = _prepare_frame(frame, new_h, new_w, background)
                x0 = gap + c * (cell_w + gap) + (cell_w - new_w) // 2
                y0 = y + (cell_h - new_h) // 2
                canvas[y0:y0 + new_h, x0:x0 + new_w] = pic
                del pic
                if lines[i]:
                    self._draw_label(canvas, lines[i], font, line_h, pad, foreground, background,
                                     gap + c * (cell_w + gap), y + cell_h, cell_w, strip_h[r])
            y += cell_h + strip_h[r] + gap
        return (canvas.unsqueeze(0),)

    @staticmethod
    def _draw_label(canvas, lines, font, line_h, pad, foreground, background, x, y, cell_w, strip_h):
        """Centred text in a strip of cell_w x strip_h at (x, y). Text is drawn on a strip-sized mask, so it
        cannot reach outside the strip."""
        mask_img = Image.new("L", (cell_w, strip_h), 0)
        draw = ImageDraw.Draw(mask_img)
        for n, line in enumerate(lines):
            if line:
                draw.text(((cell_w - font.getlength(line)) / 2, pad + n * line_h), line, font=font, fill=255)
        mask = torch.from_numpy(np.asarray(mask_img, dtype=np.uint8).copy()).to(torch.float32) / 255.0
        mask = mask[..., None]
        canvas[y:y + strip_h, x:x + cell_w] = background * (1.0 - mask) + foreground * mask


NODE_CLASS_MAPPINGS = {"RulZStrengthSweep": RulZStrengthSweep, "RulZLabeledGrid": RulZLabeledGrid}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RulZStrengthSweep": "RulZ OFT + LoRA + LoKr Sweep",
    "RulZLabeledGrid": "RulZ Labeled Grid",
}
