"""
RulZ Dataset Check

Goes between an image loader and a captioning node when you prepare a training dataset.
It finds images that are too small, blurry, or near-copies of another image, and gives
the good ones and the rejected ones as two separate lists, plus a text report.

  * too small : the shorter side is below min_side
  * blurry    : the focus score is below min_sharpness. The score is the variance of a
                Laplacian on a greyscale copy (0..255) scaled down to 512 px on the long
                side, taken per tile (32 px tiles that cover the whole picture, edges
                included). The mean of the sharpest 5% of the tiles is the score, so a small
                sharp subject on a blurred or smooth background still scores high.
  * duplicate : a 64-bit difference hash (dHash) of a greyscale 9x8 thumbnail, plus an 8x8
                and a 15x15 colour thumbnail and the shape of the image, so flat pictures
                of different colours, or the same plain background with a different small
                subject, are not called equal. That last comparison also tries small shifts, so
                burst shots with a little camera shake still count. Of a group, the one with
                the most pixels is kept; at equal size the earlier one, unless a later one
                is clearly sharper (a re-saved JPEG can score higher than its original).

Everything is measured on a small CPU copy, one frame at a time. The images that come out
are the original tensors (views, not copies).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management

PREFIX = "[RulZ Dataset Check]"

SCORE_SIDE = 512      # the long side the focus score is measured at (never scaled up)
TILE = 32             # tile size at that scale
TILE_SHARE = 0.05     # the score is the mean of this share of the sharpest tiles (at least one)
HASH_W, HASH_H = 9, 8  # grey thumbnail: 8 comparisons per row x 8 rows = 64 bits
HASH_MARGIN = 0.5     # grey levels (0..255) two neighbouring cells must differ by to set a bit; ignores noise in flat areas
THUMB = 8             # colour thumbnail side
THUMB_LIMIT = 0.08    # largest mean colour difference (0..1) between two copies of one picture
FINE = 64             # fine colour thumbnail side for the local check
SHIFT = 2             # camera shake it allows, in cells of that thumbnail (each 1/64 of the picture) to every side
LOCAL = (FINE - 2 * SHIFT) // 4  # the comparison itself is done on blocks of 4x4 of those cells
LOCAL_LIMIT = 0.12    # largest difference in any one block (0..1) once the overall offset is removed
ASPECT_LIMIT = 0.05   # largest log difference of width/height between two copies
CLEARLY_SHARPER = 2.0  # at equal size, a later copy needs this many times the score to be kept instead (a JPEG
                       # re-save of a soft photo scored up to 1.9x its original, a visible focus difference 2.3x and up)
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


def _first(value, default=None):
    """INPUT_IS_LIST hands every widget over as a list: take its first element."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


def _blocker():
    # Imported here, not at the top, so this module also loads outside ComfyUI (tests).
    from comfy_execution.graph_utils import ExecutionBlocker

    return ExecutionBlocker(None)


def _small(frame, side):
    """frame [H,W,C] -> float32 CPU tensor [3,h,w] in 0..1, scaled down (never up) so its long
    side is at most `side`. Only this small copy is moved, cleaned and kept."""
    x = frame[..., :3] if frame.shape[-1] >= 3 else frame[..., :1].expand(-1, -1, 3)
    x = x.permute(2, 0, 1).unsqueeze(0)
    if not x.dtype.is_floating_point or x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    height, width = x.shape[-2:]
    scale = side / max(height, width)
    if scale < 1.0:
        size = (max(1, round(height * scale)), max(1, round(width * scale)))
        x = F.interpolate(x, size=size, mode="area")
    x = x.detach().to("cpu", torch.float32)
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)[0]


def _grey(rgb):
    """[3,h,w] 0..1 -> [h,w] on a 0..255 scale."""
    return (rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114) * 255.0


def _starts(size, tile):
    """Tile start positions that cover 0..size: back to back, plus one flush with the far edge."""
    starts = list(range(0, size - tile + 1, tile))
    if not starts or starts[-1] + tile < size:
        starts.append(size - tile)
    return np.array(starts)


def focus_score(grey):
    """Focus score of a greyscale [h,w] picture (0..255): the mean Laplacian variance of the
    sharpest TILE_SHARE of its tiles. Higher is sharper. Tiles cover the whole picture; the last
    row and column of tiles overlap their neighbours."""
    h, w = grey.shape
    if h < 3 or w < 3:
        return 0.0
    lap = F.conv2d(grey[None, None], _LAPLACIAN)[0, 0]
    h, w = lap.shape
    th, tw = min(TILE, h), min(TILE, w)
    rows = torch.from_numpy(_starts(h, th)[:, None] + np.arange(th))
    cols = torch.from_numpy(_starts(w, tw)[:, None] + np.arange(tw))
    tiles = lap[rows][:, :, cols]  # [rows, th, cols, tw]
    variances = tiles.permute(0, 2, 1, 3).reshape(-1, th * tw).var(dim=1, unbiased=False).numpy()
    best = max(1, int(np.ceil(TILE_SHARE * len(variances))))
    return float(np.sort(variances)[-best:].mean())


def _pool(plane, size):
    return F.adaptive_avg_pool2d(plane.unsqueeze(0), size)[0]


def _bits(hashes, one):
    """How many of the 64 hash bits differ, for each row of `hashes`."""
    return _POPCOUNT[np.bitwise_xor(hashes, one)].sum(axis=1, dtype=np.int32)


def _local_view(fine, dy=0, dx=0):
    """The fine thumbnail [3,FINE,FINE] moved by (dy, dx) cells, without its border, as flat blocks with
    the overall colour offset removed."""
    size = FINE - 2 * SHIFT
    part = fine[:, SHIFT + dy:SHIFT + dy + size, SHIFT + dx:SHIFT + dx + size]
    blocks = part.reshape(3, LOCAL, 4, LOCAL, 4).mean(axis=(2, 4)).reshape(3, -1)
    return (blocks - blocks.mean(axis=1, keepdims=True)).reshape(-1)


def local_gap(views, fine):
    """For each picture in `views` [n, blocks] (their unmoved _local_view): how much the worst block differs
    from the picture `fine`, at the small shift that fits best."""
    best = np.full(len(views), np.inf, dtype=np.float32)
    for dy in range(-SHIFT, SHIFT + 1):
        for dx in range(-SHIFT, SHIFT + 1):
            best = np.minimum(best, np.abs(views - _local_view(fine, dy, dx)).max(axis=1))
    return best


def picture_hash(rgb, grey):
    """(dHash as 8 bytes, colour thumbnail as a flat float array, fine thumbnail) from the small copy."""
    thumb = _pool(grey.unsqueeze(0), (HASH_H, HASH_W))[0]
    bits = (thumb[:, :-1] - thumb[:, 1:] > HASH_MARGIN).numpy().astype(np.uint8).reshape(-1)
    return np.packbits(bits), _pool(rgb, (THUMB, THUMB)).numpy().reshape(-1), _pool(rgb, (FINE, FINE)).numpy()


def analyse(frame, want_hash=True):
    """Everything the node needs to know about one [H,W,C] frame."""
    height, width = int(frame.shape[0]), int(frame.shape[1])
    rgb = _small(frame, SCORE_SIDE)
    grey = _grey(rgb)
    info = {"h": height, "w": width, "score": focus_score(grey), "hash": None, "thumb": None, "fine": None}
    if want_hash:
        info["hash"], info["thumb"], info["fine"] = picture_hash(rgb, grey)
    return info


def _flatten(images, names):
    """-> list of (frame view [1,H,W,C], name) in input order. One name per list item; the frames
    of a batch get _01, _02, ...; a missing name becomes image_001 by overall position. When there are
    as many names as frames in all the batches together, each frame gets its own."""
    if isinstance(images, torch.Tensor):
        images = [images]
    if isinstance(names, str):
        names = [names]
    names = list(names) if names is not None else []
    images = [item.unsqueeze(0) if item.dim() == 3 else item for item in images]
    if len(names) != len(images) and len(names) == sum(item.shape[0] for item in images):
        images = [item[j:j + 1] for item in images for j in range(item.shape[0])]
    frames = []
    for i, item in enumerate(images):
        count = item.shape[0]
        name = names[i] if i < len(names) and names[i] is not None and str(names[i]).strip() else None
        width = max(2, len(str(count)))
        for j in range(count):
            position = len(frames) + 1
            if name is None:
                label = f"image_{position:03d}"
            elif count == 1:
                label = str(name)
            else:
                label = f"{name}_{j + 1:0{width}d}"
            frames.append((item[j:j + 1], label))
    return frames


def _plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _fmt_limit(value):
    return f"{value:g}"


def _fmt_score(score):
    """One decimal, rounded down: a score just under the limit must not read as the limit."""
    return f"{math.floor(score * 10) / 10:.1f}"


class RulZDatasetCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to check. They can have different sizes."}),
                "min_side": ("INT", {
                    "default": 512, "min": 0, "max": 16384, "step": 1,
                    "tooltip": "Reject an image when its shorter side has fewer pixels than this. "
                               "0 turns the check off.",
                }),
                "min_sharpness": ("FLOAT", {
                    "default": 40.0, "min": 0.0, "max": 100000.0, "step": 1.0,
                    "tooltip": "Reject an image whose sharpness is below this. Higher is stricter. "
                               "The report shows each image's sharpness, so you can pick a value. The sharpest parts "
                               "of the picture count, so a sharp subject on a blurred background normally passes. "
                               "0 turns the check off.",
                }),
                "duplicates": ("BOOLEAN", {
                    "default": True, "label_on": "reject", "label_off": "keep",
                    "tooltip": "When several images look the same, keep the best one (most pixels; at the same "
                               "size the first, unless another is clearly sharper) and reject the others.",
                }),
                "duplicate_distance": ("INT", {
                    "default": 10, "min": 0, "max": 32, "step": 1,
                    "tooltip": "How much two pictures may differ and still count as the same one. "
                               "0 finds only near-identical copies; the default also finds burst shots "
                               "with a little camera shake. Lower it if pictures you want are called duplicates.",
                }),
            },
            "optional": {
                "filename": ("STRING", {
                    "forceInput": True,
                    "tooltip": "The file names, one per image, e.g. from a RulZ loader. Used in the report "
                               "and passed on. A batch with one name gets _01, _02, ... Missing names become "
                               "image_001, ...",
                }),
            },
        }

    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, True, True, True, False)
    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "filename", "rejected", "rejected_filename", "report")
    OUTPUT_TOOLTIPS = (
        "The images that passed every check, in the original order. When none passed, the nodes connected here do not run; "
        "the report says why.",
        "The names of the images that passed.",
        "The images that failed at least one check, in the original order. When none was rejected, the nodes connected here "
        "do not run.",
        "The names of the rejected images.",
        "What was checked and why each rejected image failed. One line per image.",
    )
    FUNCTION = "check"
    CATEGORY = "RulZnodes"
    SEARCH_ALIASES = ["dataset check", "blur", "blurry", "duplicate", "too small", "filter images", "training dataset"]
    DESCRIPTION = (
        "Checks images for a training dataset. Finds images that are too small, blurry or near-copies "
        "of another image. Gives the good images and the rejected ones separately, with a report."
    )

    def check(self, images, min_side=(512,), min_sharpness=(40.0,), duplicates=(True,),
              duplicate_distance=(10,), filename=None):
        min_side = int(_first(min_side, 512) or 0)
        min_sharp = float(_first(min_sharpness, 0.0) or 0.0)
        use_dupes = bool(_first(duplicates, True))
        distance = int(_first(duplicate_distance, 10) or 0)

        frames = _flatten(images, filename)
        n = len(frames)
        infos = []
        for frame, label in frames:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if frame.shape[1] == 0 or frame.shape[2] == 0:
                raise ValueError(f"RulZ Dataset Check: the image '{label}' is empty "
                                 f"({frame.shape[2]}x{frame.shape[1]} px). Remove it or check the loader.")
            infos.append(analyse(frame[0], want_hash=use_dupes))

        reasons = [[] for _ in range(n)]  # (kind, text)
        for i, info in enumerate(infos):
            if min_side > 0 and min(info["h"], info["w"]) < min_side:
                reasons[i].append(("small", f"too small: shorter side is {min(info['h'], info['w'])} px, "
                                            f"needs at least {min_side} px"))
            if min_sharp > 0 and info["score"] < min_sharp:
                reasons[i].append(("blurry", f"blurry: sharpness {_fmt_score(info['score'])} is below "
                                             f"{_fmt_limit(min_sharp)}"))
        if use_dupes:
            self._find_duplicates(frames, infos, reasons, distance)

        kept = [i for i in range(n) if not reasons[i]]
        rejected = [i for i in range(n) if reasons[i]]
        report = self._report(frames, infos, reasons, kept)
        print(f"{PREFIX} {report.splitlines()[0]}")

        def pair(indexes):
            if not indexes:
                return [_blocker()], [_blocker()]
            return [frames[i][0] for i in indexes], [frames[i][1] for i in indexes]

        kept_images, kept_names = pair(kept)
        rejected_images, rejected_names = pair(rejected)
        return (kept_images, kept_names, rejected_images, rejected_names, report)

    @staticmethod
    def _find_duplicates(frames, infos, reasons, distance):
        """Among the frames that passed the other checks, reject the ones that look like a better
        frame that is kept. A frame is only compared with the frame kept for each group, so a chain
        of look-alikes (A like B, B like C, A not like C) is normally not merged. When a clearly
        sharper copy takes over a group, the earlier members stay in it without a new comparison."""
        pool = [i for i in range(len(frames)) if not reasons[i]]
        pool.sort(key=lambda i: (-(infos[i]["h"] * infos[i]["w"]), i))
        hashes = np.zeros((len(pool), 8), dtype=np.uint8)
        thumbs = np.zeros((len(pool), THUMB * THUMB * 3), dtype=np.float32)
        views = np.zeros((len(pool), 3 * LOCAL * LOCAL), dtype=np.float32)
        logs = np.zeros(len(pool), dtype=np.float64)
        groups = []  # per kept image: [its index, the copies of it...]
        for i in pool:
            comfy.model_management.throw_exception_if_processing_interrupted()
            info, count = infos[i], len(groups)
            log_ratio = float(np.log(info["w"] / info["h"]))
            slot = None
            if count:
                diff = _bits(hashes[:count], info["hash"])
                near = (diff <= distance) & (np.abs(logs[:count] - log_ratio) <= ASPECT_LIMIT)
                if near.any():
                    colour = np.abs(thumbs[:count] - info["thumb"]).mean(axis=1)
                    near &= colour <= THUMB_LIMIT
                at = np.flatnonzero(near)
                if at.size:
                    # Same plain background, different small subject: no single place may differ much.
                    near[at] = local_gap(views[at], info["fine"]) <= LOCAL_LIMIT
                if near.any():
                    slot = int(np.flatnonzero(near)[np.argmin(diff[near])])
            if slot is not None:
                best = infos[groups[slot][0]]
                same_size = best["h"] * best["w"] == info["h"] * info["w"]
                if not (same_size and info["score"] > best["score"] * CLEARLY_SHARPER):
                    groups[slot].append(i)
                    continue
                groups[slot].insert(0, i)  # the new one takes the place of the softer copy
            else:
                slot = count
                groups.append([i])
            hashes[slot], thumbs[slot], logs[slot] = info["hash"], info["thumb"], log_ratio
            views[slot] = _local_view(info["fine"])

        for best, *copies in groups:
            for i in copies:
                bits = int(_bits(infos[best]["hash"][None], infos[i]["hash"])[0])
                reasons[i].append(("duplicate", f"duplicate of {frames[best][1]} (difference {bits} of 64)"))

    @staticmethod
    def _report(frames, infos, reasons, kept):
        n = len(frames)
        counts = {"small": 0, "blurry": 0, "duplicate": 0}
        for r in reasons:
            for kind, _ in r:
                counts[kind] += 1
        rejected = n - len(kept)
        summary = f"{_plural(n, 'image')}: {len(kept)} kept, {rejected} rejected"
        if rejected:
            parts = [f"{counts['blurry']} blurry", f"{counts['small']} too small", f"{counts['duplicate']} duplicate"]
            summary += " (reasons: " + ", ".join(p for p in parts if not p.startswith("0 ")) + ")"
        lines = [summary]
        for (_, name), info, why in zip(frames, infos, reasons):
            verdict = "kept" if not why else "rejected - " + "; ".join(text for _, text in why)
            lines.append(f"{name}: {info['w']}x{info['h']} px, sharpness {_fmt_score(info['score'])}, {verdict}")
        return "\n".join(lines)


NODE_CLASS_MAPPINGS = {"RulZDatasetCheck": RulZDatasetCheck}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZDatasetCheck": "RulZ Dataset Check"}
