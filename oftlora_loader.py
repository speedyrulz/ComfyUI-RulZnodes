"""RulZ OFT + LoRA + LoKr Loader: apply a RulZ AI Trainer combined adapter file to a model.

A combined file holds two or three plain adapters on the same layers in one safetensors file, told apart by a key
prefix. Four kinds exist:

    network_type   parts, in apply order    layout   key prefixes
    oftlora        oft, lora                1        rz_oft.  rz_lora.
    oftlokr        oft, lokr                2        rz2_oft. rz2_lora. rz2_lokr.
    loralokr       lora, lokr               2
    oftloralokr    oft, lora, lokr          2

Every key is the prefix plus the key a plain file of that part holds (diag-OFT blocks, LoRA pairs, LoKr factors).
ComfyUI's own loader hands one `.alpha` per stem to every adapter and keeps one adapter per layer, so the parts
cannot share keys. This node splits the file, reads each part with ComfyUI's own `load_lora` and adds the patches in
the fixed order OFT, LoRA, LoKr. ComfyUI applies the patches of a weight in the order they were added, each on the
running weight, so the rotation acts on the base weight only and the added changes are not rotated:

    W' = W + s_oft * (R - I)^T W + s_lora * delta_lora + s_lokr * kron(w1, w2)

with only the terms whose part the file holds. Only ComfyUI's stock functions do the patching, so its bf16
handling, dynamic VRAM and offloading all apply. Its OFT adapter multiplies by the strength twice, so that one runs
at strength 1 and in float32, and its change is scaled here (LinearOFTAdapter).
"""
import logging
import os
import re

import torch

import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths

try:
    from comfy.weight_adapter import OFTAdapter
except ImportError:  # a ComfyUI too old to know OFT
    OFTAdapter = None

PART_ORDER = ("oft", "lora", "lokr")
PART_LABELS = {"oft": "OFT", "lora": "LoRA", "lokr": "LoKr"}
# Key prefix family -> layout number and the parts it may name.
FAMILIES = {
    "rz": ("1", ("oft", "lora")),
    "rz2": ("2", ("oft", "lora", "lokr")),
}
# The parts a layout-2 file may hold, by network_type.
LAYOUT2_NETWORKS = {
    "oftlokr": ("oft", "lokr"),
    "loralokr": ("lora", "lokr"),
    "oftloralokr": ("oft", "lora", "lokr"),
}
ALL_NETWORKS = dict(LAYOUT2_NETWORKS, oftlora=("oft", "lora"))
# The first tensor-key prefix of a combined file: rz_oft., rz2_lokr., rz3_...
_PREFIX_RE = re.compile(r"^(rz(\d*))_([A-Za-z0-9]+)\.")
_SUFFIXES = (
    ".oft_blocks", ".alpha", ".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight",
    ".lokr_w1", ".lokr_w2",
)
_UPDATE_HINT = "The file may come from a newer RulZ AI Trainer: update ComfyUI-RulZnodes."

_STRENGTH = {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}


def _prefix_text(family, part):
    return f"{family}_{part}."


def split_combined(state_dict, metadata=None):
    """Split a RulZ combined adapter state dict into (layout, parts, stray_keys).

    `layout` is "1" or "2"; `parts` maps each part name present ("oft", "lora", "lokr") to its state dict with the
    prefix stripped; `stray_keys` are the keys of a layout-1 file with no prefix (they are ignored with a warning).
    Raises ValueError when the file is not a combined file or is one this node cannot read safely."""
    layout_meta = (metadata or {}).get("rulztrainer_oftlora_layout")
    if layout_meta is not None and str(layout_meta) not in ("1", "2"):
        raise ValueError(
            f"Unknown RulZ combined adapter layout {layout_meta!r} in the file's metadata (this node reads 1 and 2). "
            + _UPDATE_HINT
        )

    families, parts, stray = set(), {}, []
    for key, value in state_dict.items():
        match = _PREFIX_RE.match(key)
        if match is None:
            stray.append(key)
            continue
        family, part = match.group(1), match.group(3)
        if family not in FAMILIES or part not in FAMILIES[family][1]:
            raise ValueError(
                f"Unknown key prefix '{match.group(0)}' in a RulZ combined adapter file (key '{key}'). "
                + _UPDATE_HINT
            )
        families.add(family)
        parts.setdefault(part, {})[key[match.end():]] = value

    if not families:
        raise ValueError(
            "This is not a RulZ OFT + LoRA + LoKr file: no key starts with 'rz_oft.', 'rz_lora.', 'rz2_oft.', "
            "'rz2_lora.' or 'rz2_lokr.'. Load it with a normal LoRA loader instead."
        )
    if len(families) > 1:
        raise ValueError(
            "The file mixes keys of two RulZ combined adapter layouts ('rz_' and 'rz2_' prefixes). It is damaged "
            "or was merged by hand; this node cannot read it."
        )
    family = next(iter(families))
    layout = FAMILIES[family][0]

    if layout == "1":
        if stray:
            shown = ", ".join(stray[:5]) + (", ..." if len(stray) > 5 else "")
            logging.warning(
                "[RulZnodes] OFT + LoRA + LoKr Loader: ignoring %d key(s) with no rz_ prefix: %s", len(stray), shown
            )
        return layout, parts, stray

    # Layout 2: strict.
    if stray:
        shown = ", ".join(stray[:5]) + (", ..." if len(stray) > 5 else "")
        raise ValueError(
            f"{len(stray)} key(s) of a RulZ layout-2 file have no 'rz2_' prefix ({shown}). A layout-2 file must "
            "have a prefix on every key. " + _UPDATE_HINT
        )
    present = tuple(p for p in PART_ORDER if p in parts)
    if present not in LAYOUT2_NETWORKS.values():
        raise ValueError(
            "A RulZ layout-2 file must hold OFT + LoKr, LoRA + LoKr or OFT + LoRA + LoKr; this one holds "
            + " + ".join(PART_LABELS[p] for p in present) + ". " + _UPDATE_HINT
        )
    # Every part must cover exactly the same layers (stems), or a layer would get only some of its parts.
    stems = {}
    for part in present:
        stems[part] = set()
        for key in parts[part]:
            for suffix in _SUFFIXES:
                if key.endswith(suffix):
                    stems[part].add(key[:-len(suffix)])
                    break
            else:
                raise ValueError(
                    f"Unknown tensor '{key}' in the {PART_LABELS[part]} part of a RulZ layout-2 file. "
                    + _UPDATE_HINT
                )
    union = set().union(*stems.values())
    short = {p: union - stems[p] for p in present if union - stems[p]}
    if short:
        part = next(iter(short))
        layer = sorted(short[part])[0]
        raise ValueError(
            f"The parts of this RulZ layout-2 file cover different layers: layer '{layer}' has no "
            f"{PART_LABELS[part]} keys ({len(union - set.intersection(*stems.values()))} of {len(union)} layers "
            "differ). Applying it would give some layers only some of their parts. The file is damaged or was "
            "edited by hand."
        )
    network = (metadata or {}).get("rulztrainer_network")
    if network in ALL_NETWORKS and ALL_NETWORKS[network] != present:
        logging.warning(
            "[RulZnodes] OFT + LoRA + LoKr Loader: the file's metadata says network type '%s' (%s) but its keys "
            "hold %s. The keys decide: applying %s.", network, " + ".join(ALL_NETWORKS[network]),
            " + ".join(present), " + ".join(PART_LABELS[p] for p in present),
        )
    return layout, parts, stray


if OFTAdapter is not None:
    class LinearOFTAdapter(OFTAdapter):
        """ComfyUI's OFT adapter with the strength applied once: weight + strength * (R - I)^T weight.

        ComfyUI scales the change by the strength twice, so 0.5 would give a quarter of it and -1 the same as 1.
        Here its own code makes the change at strength 1 and the change is scaled once, which stays right if ComfyUI
        ever does the same. The constructor must stay (loaded_keys, weights): comfy.lora makes copies with it."""

        def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                             intermediate_dtype=torch.float32, original_weight=None):
            # A file with DoRA scales is left to ComfyUI: there the strength is more than a factor of the change.
            if strength != 1.0 and self.weights[3] is None:
                full, scale = function, strength
                strength, function = 1.0, lambda change: full(change.mul_(scale))  # in place: nothing else holds it
            # Always float32 for the rotation. Dynamic VRAM and offloading ask for the model's bf16 or fp16, and with
            # those ComfyUI's code stops on mixed types, logs an error and leaves the layer without its rotation.
            return super().calculate_weight(
                weight, key, strength, strength_model, offset, function, torch.float32, original_weight
            )


def _load_part(state_dict, key_map):
    """One part through ComfyUI's own conversion and loader; returns its patch dict."""
    if not state_dict:
        return {}
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state_dict), key_map)
    if OFTAdapter is not None:
        for key, patch in patches.items():
            if isinstance(patch, OFTAdapter):
                patches[key] = LinearOFTAdapter(patch.loaded_keys, patch.weights)
    return patches


def prepared_patches(prepared, model, parts, part):
    """The patch dict of `part` for `model`, made once per `prepared` dict (with the model's key map)."""
    if part not in prepared:
        if "key_map" not in prepared:
            prepared["key_map"] = comfy.lora.model_lora_keys_unet(model.model, {})
        prepared[part] = _load_part(parts[part], prepared["key_map"])
    return prepared[part]


def lora_problem(lora_name):
    """What is wrong with the picked file, or None. Naming lora_name in VALIDATE_INPUTS makes ComfyUI skip its own
    dropdown check, so this makes the same one. None: the name comes from a connected node."""
    if lora_name is None or lora_name in folder_paths.get_filename_list("loras"):
        return None
    if not lora_name:
        return "No adapter file is selected. Put a RulZ AI Trainer combined file in models/loras, press R, then pick it."
    return f"'{lora_name}' was not found in models/loras. Pick another file, or put it there and press R."


class RulZOFTLoRALoader:
    def __init__(self):
        self.loaded = None  # (path, layout, parts, metadata) of the last file

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": (
                    "The diffusion model. Put this node straight after the model loader, before any other LoRA: "
                    "the OFT part rotates whatever patches came before it."
                )}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": (
                    "A RulZ AI Trainer combined adapter file: OFT + LoRA, OFT + LoKr, LoRA + LoKr or "
                    "OFT + LoRA + LoKr (keys start with rz_ or rz2_ and the part name)."
                )}),
                "strength_oft": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "How strongly to apply the OFT part (the rotation): 0.5 applies half of its change. Ignored when "
                    "the file has no OFT part. This value can be negative."
                )}),
                "strength_lora": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "How strongly to apply the LoRA part, which is added after the rotation. Ignored when the file "
                    "has no LoRA part. This value can be negative."
                )}),
            },
            "optional": {
                "strength_lokr": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "How strongly to apply the LoKr part, which is added after the rotation and the LoRA part. "
                    "Ignored when the file has no LoKr part. This value can be negative."
                )}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The modified diffusion model.",)
    FUNCTION = "load"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Loads a RulZ AI Trainer combined adapter file: OFT + LoRA, OFT + LoKr, LoRA + LoKr or OFT + LoRA + LoKr. "
        "The OFT part rotates each trained layer; the LoRA and LoKr parts are added on top, with a strength for "
        "each. Put it straight after the model loader, before any other LoRA, because the OFT part rotates "
        "whatever patches came before it. The console says how many layers each part changed; 0 means the file is for "
        "another model."
    )
    SEARCH_ALIASES = [
        "oft lora", "oft + lora", "oft and lora", "rulz trainer lora", "rulz oft lora loader",
        "oft lokr", "lora lokr", "oft lora lokr", "oft + lora + lokr", "lokr", "combined adapter",
        "rulz oft lora lokr loader",
    ]

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name=""):  # "": the browser leaves an empty dropdown out of the request
        return lora_problem(lora_name) or True

    @classmethod
    def IS_CHANGED(cls, lora_name=None, **kwargs):
        # A file retrained under the same name must give a new model, not ComfyUI's cached one.
        try:
            st = os.stat(folder_paths.get_full_path_or_raise("loras", lora_name))
            return f"{st.st_mtime_ns}:{st.st_size}"
        except Exception:  # a missing file is reported by the run itself
            return ""

    def _file(self, lora_path):
        # The file's time and size are part of the key, so a file retrained under the same name is read again.
        try:
            st = os.stat(lora_path)
            key = (lora_path, st.st_mtime_ns, st.st_size)
        except OSError:
            key = (lora_path, None, None)
        if self.loaded is not None:
            if self.loaded[0] == key:
                return self.loaded[1:]
            self.loaded = None
        state_dict, metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
        layout, parts, _ = split_combined(state_dict, metadata)
        self.loaded = (key, layout, parts, metadata)
        return self.loaded[1:]

    def load(self, model, lora_name, strength_oft, strength_lora, strength_lokr=None):
        # None means "not supplied" (an API prompt made for 1.17.0): it counts as 1.0, except that with both other
        # strengths at 0 the file is not read, as in 1.17.0.
        if strength_oft == 0 and strength_lora == 0 and (strength_lokr is None or strength_lokr == 0):
            return (model,)
        strengths = {
            "oft": strength_oft, "lora": strength_lora, "lokr": 1.0 if strength_lokr is None else strength_lokr,
        }

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        layout, parts, metadata = self._file(lora_path)
        return self.apply(model, layout, parts, metadata, strengths)

    def apply(self, model, layout, parts, metadata, strengths, prepared=None):
        """A patched clone of `model` with the parts of a split file at `strengths` ({"oft": s, ...}).

        `prepared` is an optional dict that keeps the model's key map and each part's patches, so more calls with
        the same model and file (a strength sweep) do not convert the file and map the model's keys again. The
        patches do not depend on the strength: add_patches takes it separately."""
        if prepared is None:
            prepared = {}
        todo = []
        for part in PART_ORDER:
            strength = strengths[part]
            if strength == 0:
                continue
            label = PART_LABELS[part]
            if part not in parts:
                if layout == "1" and part != "lokr":  # a layout-1 file never has LoKr: nothing to warn about
                    logging.warning(
                        "[RulZnodes] OFT + LoRA + LoKr Loader: the file has no %s part (no %s keys), so only the "
                        "other part is applied.", label, _prefix_text("rz", part),
                    )
                continue
            todo.append(part)
        if not todo:
            return (model,)

        new_model = model.clone()
        # The order is the point: OFT first (it rotates the weight as it is), LoRA and LoKr after (not rotated).
        applied = []
        for part in todo:
            strength = strengths[part]
            label = PART_LABELS[part]
            patches = prepared_patches(prepared, model, parts, part)
            patched = set(new_model.add_patches(patches, strength))
            applied.append((label, patched))
            if not patched:
                logging.warning(
                    "[RulZnodes] OFT + LoRA + LoKr Loader: the %s part patched no layer of this model. "
                    "Is the file for another model?", label,
                )
        if metadata and applied:
            new_model.set_attachments("lora_metadata", metadata)

        logging.info(
            "[RulZnodes] OFT + LoRA + LoKr Loader: %s",
            ", ".join(f"{label} part patched {len(p)} layers" for label, p in applied),
        )
        if len(applied) > 1 and any(p != applied[0][1] for _, p in applied[1:]):
            union = set().union(*(p for _, p in applied))
            detail = ", ".join(f"{len(union - p)} not by {label}" for label, p in applied)
            if layout == "2":
                raise ValueError(
                    f"The applied parts of this RulZ layout-2 file patched different layers of this model ({detail}). "
                    "Applying it would give some layers only some of their parts. Is the file for another model?"
                )
            logging.warning(
                "[RulZnodes] OFT + LoRA + LoKr Loader: the parts patched different layers (%s).", detail
            )
        return (new_model,)


NODE_CLASS_MAPPINGS = {"RulZOFTLoRALoader": RulZOFTLoRALoader}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZOFTLoRALoader": "RulZ OFT + LoRA + LoKr Loader"}
