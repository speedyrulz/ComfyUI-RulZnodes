"""RulZ OFT + LoRA Loader: apply a RulZ AI Trainer OFT + LoRA file to a model.

The file holds two plain adapters in one safetensors file, told apart by a key prefix: `rz_oft.` + the keys of a
LyCORIS diag-OFT file, and `rz_lora.` + the keys of a LoRA file. ComfyUI's own loader reads one adapter per layer
(a layer with both LoRA and OFT keys keeps only the OFT one), so the prefixes keep it from mixing the two up. This
node splits the file, reads each half with ComfyUI's own `load_lora` and adds the patches in order: OFT first, LoRA
second. ComfyUI applies the patches of a weight in the order they were added, each on the running weight, so the
rotation acts on the base weight only and the LoRA change that follows is not rotated:

    W' = W + s_oft * (R - I)^T W + s_lora * delta_lora

Only ComfyUI's stock functions do the patching, so its bf16 handling, dynamic VRAM and offloading all apply.
"""
import logging

import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths

OFT_PREFIX = "rz_oft."
LORA_PREFIX = "rz_lora."

_STRENGTH = {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}


def split_oftlora(state_dict):
    """Split a RulZ OFT + LoRA state dict into (oft, lora, stray_keys), the prefixes stripped.

    Raises ValueError when no key has either prefix."""
    oft, lora, stray = {}, {}, []
    for key, value in state_dict.items():
        if key.startswith(OFT_PREFIX):
            oft[key[len(OFT_PREFIX):]] = value
        elif key.startswith(LORA_PREFIX):
            lora[key[len(LORA_PREFIX):]] = value
        else:
            stray.append(key)
    if not oft and not lora:
        raise ValueError(
            "This is not an OFT + LoRA file: no key starts with 'rz_oft.' or 'rz_lora.'. "
            "Load it with a normal LoRA loader instead."
        )
    if stray:
        shown = ", ".join(stray[:5]) + (", ..." if len(stray) > 5 else "")
        logging.warning(
            "[RulZnodes] OFT + LoRA Loader: ignoring %d key(s) with neither prefix: %s", len(stray), shown
        )
    return oft, lora, stray


def _load_half(state_dict, key_map):
    """One half through ComfyUI's own conversion and loader; returns its patch dict."""
    if not state_dict:
        return {}
    return comfy.lora.load_lora(comfy.lora_convert.convert_lora(state_dict), key_map)


class RulZOFTLoRALoader:
    def __init__(self):
        self.loaded = None  # (path, oft state dict, lora state dict, metadata) of the last file

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": (
                    "The diffusion model. Put this node straight after the model loader, before any other LoRA: "
                    "the OFT half rotates whatever patches came before it."
                )}),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": (
                    "A RulZ AI Trainer OFT + LoRA file (keys start with rz_oft. and rz_lora.)."
                )}),
                "strength_oft": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "How strongly to apply the OFT half (the rotation). This value can be negative."
                )}),
                "strength_lora": ("FLOAT", {**_STRENGTH, "tooltip": (
                    "How strongly to apply the LoRA half, which is added after the rotation. This value can be "
                    "negative."
                )}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The modified diffusion model.",)
    FUNCTION = "load"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Loads a RulZ AI Trainer OFT + LoRA file: the OFT half rotates each trained layer and the LoRA half is "
        "added on top, with a strength for each. Put it straight after the model loader, before any other LoRA, "
        "because the OFT half rotates whatever patches came before it."
    )
    SEARCH_ALIASES = ["oft lora", "oft + lora", "oft and lora", "rulz trainer lora", "rulz oft lora loader"]

    def _file(self, lora_path):
        if self.loaded is not None:
            if self.loaded[0] == lora_path:
                return self.loaded[1:]
            self.loaded = None
        state_dict, metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
        oft, lora, _ = split_oftlora(state_dict)
        self.loaded = (lora_path, oft, lora, metadata)
        return self.loaded[1:]

    def load(self, model, lora_name, strength_oft, strength_lora):
        if strength_oft == 0 and strength_lora == 0:
            return (model,)

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        oft_sd, lora_sd, metadata = self._file(lora_path)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        new_model = model.clone()
        # The order is the point: OFT first (it rotates the weight as it is), the LoRA after (not rotated).
        halves = []
        for label, state_dict, strength in (("OFT", oft_sd, strength_oft), ("LoRA", lora_sd, strength_lora)):
            if strength == 0:
                continue
            if not state_dict:
                logging.warning(
                    "[RulZnodes] OFT + LoRA Loader: the file has no %s half (no %s keys), so only the other half "
                    "is applied.", label, OFT_PREFIX if label == "OFT" else LORA_PREFIX,
                )
                continue
            patches = _load_half(state_dict, key_map)
            patched = set(new_model.add_patches(patches, strength))
            halves.append((label, patched))
            if not patched:
                logging.warning(
                    "[RulZnodes] OFT + LoRA Loader: the %s half patched no layer of this model. "
                    "Is the file for another model?", label,
                )
        if metadata and halves:
            new_model.set_attachments("lora_metadata", metadata)

        logging.info(
            "[RulZnodes] OFT + LoRA Loader: %s", ", ".join(f"{label} half patched {len(p)} layers" for label, p in halves)
        )
        if len(halves) == 2 and halves[0][1] != halves[1][1]:
            only_oft = len(halves[0][1] - halves[1][1])
            only_lora = len(halves[1][1] - halves[0][1])
            logging.warning(
                "[RulZnodes] OFT + LoRA Loader: the OFT and LoRA halves patched different layers "
                "(%d only OFT, %d only LoRA).", only_oft, only_lora,
            )
        return (new_model,)


NODE_CLASS_MAPPINGS = {"RulZOFTLoRALoader": RulZOFTLoRALoader}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZOFTLoRALoader": "RulZ OFT + LoRA Loader"}
