# Installation

**ComfyUI-Manager:** open **Custom Nodes Manager**, search for **RulZnodes** and install it. Or, with
[comfy-cli](https://github.com/Comfy-Org/comfy-cli): `comfy node install comfyui-rulznodes`.

**Manually**, using ComfyUI's own Python for the `pip install`:

```
cd ComfyUI/custom_nodes
git clone https://github.com/speedyrulz/ComfyUI-RulZnodes
pip install -r ComfyUI-RulZnodes/requirements.txt
```

Then restart ComfyUI and hard-refresh the browser. All nodes are in the **RulZnodes** category.

`requirements.txt` installs two packages and nothing else:

| Package | Minimum version | Used for |
|---|---|---|
| `pillow-heif` | 1.3.0 | HEIC/HEIF support. Without it the HEIC loaders handle the usual formats only and the console says so. |
| `anthropic` | 0.108.0 | RulZ Claude Vision only. |

After an update, run the `pip install` again: it also upgrades a copy that is too old.

## Extra requirements

Some nodes need more than the install above:

| Node | Needs |
|---|---|
| RulZ Person Select (SAM3) | A ComfyUI version with built-in SAM 3 support and a SAM 3 or SAM 3.1 checkpoint in `models/checkpoints`. |
| RulZ Qwen Sparse Sage Attention | SageAttention 2.1 or newer (`sageattention`), an RTX 40, RTX 50 or DGX Spark GPU, the CUDA toolkit (`nvcc`), `ninja` and a C++ compiler. |
| RulZ Sol-Attn2 Sparse Attention | An RTX 50 or RTX PRO Blackwell card, `nvcc` 12.8 or newer (from the CUDA toolkit or pip) and a C++ compiler. |
| RulZ Resize Image Advanced (`nvidia_rtx_vsr` method only) | The `nvidia-vfx` library and an NVIDIA RTX GPU. |
| RulZ Generate Text | A ComfyUI version with the built-in **Generate Text** node and a text encoder that writes text. Its speed needs an NVIDIA GPU. |
| RulZ Claude Vision | An Anthropic API key. |
| RulZ Grok Vision | An xAI API key. |
| RulZ OpenRouter Vision | An OpenRouter API key. |
| RulZ LLM Suite Vision | RulZ LLM Suite running with its API server on and a model loaded (a vision model with its mmproj file for images). |

> **Coming from the standalone packs?** Remove `ComfyUI-image-load-filename-heic`, `load-image-batch-simple`,
> `mask-intelligent-crop`, `resize-image-v2-advanced`, `ComfyUI-DeSkin` and `ComfyUI-DisableComfyCompiler` from
> `custom_nodes`. Node IDs are unchanged, so existing workflows keep working, but with both installed the same
> nodes are registered twice.

## Credits

- RulZ Resize Image Advanced is based on the Resize Image v2 node, its pad helpers and its colour parser from
  [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) by kijai.
- RulZ DeskinTexture is based on ComfyUI-DeSkin 1.4.0 (MIT).
- RulZ Qwen Sparse Sage Attention's kernel in `sparse_sage/csrc` is
  [SageAttention 2](https://github.com/thu-ml/SageAttention), changed to skip key blocks.
- RulZ Sol-Attn2 Sparse Attention's kernel in `sol_attn2/csrc` is Sol-Attn2 from
  [NVlabs/Sana](https://github.com/NVlabs/Sana) by NVIDIA, unchanged.
- RulZ Generate Text started from the Fast Generate Text node of
  [WAS Node Suite](https://github.com/WASasquatch/was-node-suite-comfyui) by WASasquatch (MIT).
- The photos in the screenshots were generated for the README and this wiki.

## License

[GPL-3.0](https://github.com/speedyrulz/ComfyUI-RulZnodes/blob/main/LICENSE). RulZ Resize Image Advanced is derived from GPL-3.0 code in ComfyUI-KJNodes, so the pack as a
whole is released under the same license. `sparse_sage/csrc` keeps SageAttention's
[Apache-2.0](https://github.com/speedyrulz/ComfyUI-RulZnodes/blob/main/sparse_sage/LICENSE) license, and `sol_attn2/csrc` keeps NVIDIA's
[Apache-2.0](https://github.com/speedyrulz/ComfyUI-RulZnodes/blob/main/sol_attn2/LICENSE) license.
