<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/logo-dark.png">
    <img alt="RulZ" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/logo.png" width="520">
  </picture>
</p>

<h1 align="center">ComfyUI-RulZnodes</h1>

<p align="center">
  A pack of ComfyUI nodes for loading images (including HEIC), masking and cropping, resizing, skin cleanup,
  faster
  sampling, LoRA tools, and text generation with local or cloud language models.
</p>

## Install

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

## Nodes

Click a node for its full reference. The same pages are on the
[wiki](https://github.com/speedyrulz/ComfyUI-RulZnodes/wiki).

### Loading and saving images

| Node | What it does |
|---|---|
| [**RulZ Load Image (HEIC)**](docs/image-loading.md#rulz-load-image-heic) | Load images, including `.heic` / `.heif`, with a filename output. |
| [**RulZ Load Image Batch (HEIC)**](docs/image-loading.md#rulz-load-image-batch-heic) | The same loader with a list: each queued run uses the next image. |
| [**RulZ Load Image (HEIC) - Reference**](docs/image-loading.md#rulz-load-image-heic---reference) | Up to 16 image slots on one node, for reference images. |
| [**RulZ Image Browser**](docs/image-loading.md#rulz-image-browser) | Sidebar tab (not a node): browse and search a folder and its subfolders, and send images to the batch, reference, single-image or Person Select node, or the folder to Simple Load Image Batch. |
| [**RulZ Simple Load Image Batch**](docs/image-loading.md#rulz-simple-load-image-batch) | Steps through a folder (HEIC too, subfolders optional) one image per run and resumes where it stopped. |
| [**RulZ Dataset Check**](docs/image-loading.md#rulz-dataset-check) | Finds blurry, too small and duplicate images in a training dataset and sorts them out, with a report. |
| [**RulZ Save Image**](docs/image-loading.md#rulz-save-image) | Saves under the loader's file name as PNG, JPEG or WebP, with an optional caption `.txt` for datasets. |

### Masking, cropping and editing images

| Node | What it does |
|---|---|
| [**RulZ Mask Intelligent Crop**](docs/image-editing.md#rulz-mask-intelligent-crop) | Crops to a mask with padding, an aspect limit and divisible-by snapping. |
| [**RulZ Mask Stitch**](docs/image-editing.md#rulz-mask-stitch) | Pastes an edited crop back into the original, resized and feathered; can combine one crop per person into one image. |
| [**RulZ Resize Image Advanced**](docs/image-editing.md#rulz-resize-image-advanced) | Resize Image v2 with megapixel, scale-factor and input-size targets, and a horizontal flip. |
| [**RulZ DeskinTexture**](docs/image-editing.md#rulz-deskintexture) | Removes honeycomb skin texture and restores natural grain. |
| [**RulZ Person Select (SAM3)**](docs/image-editing.md#rulz-person-select-sam3) | Click a person in the preview to get a mask of them and a mask of everyone else, or get one mask per person with no clicking. |
| [**RulZ Labeled Grid**](docs/image-editing.md#rulz-labeled-grid) | Puts images in one grid picture with a label under each, for example the results of a strength sweep. |

### Models, LoRAs and sampling

| Node | What it does |
|---|---|
| [**RulZ Disable Comfy Compiler**](docs/model-tools.md#rulz-disable-comfy-compiler) | Per-workflow replacement for the `--disable-comfy-compiler` flag. |
| [**RulZ Qwen Sparse Sage Attention**](docs/model-tools.md#rulz-qwen-sparse-sage-attention) | Block-sparse SageAttention for Qwen Image 2.1, about 23% faster steps at 4 MP. |
| [**RulZ Sol-Attn2 Sparse Attention**](docs/model-tools.md#rulz-sol-attn2-sparse-attention) | NVIDIA's 4-bit block-sparse attention for long videos and very large pictures on RTX 50 cards, about 30% faster steps at 4 MP. |
| [**RulZ Load Model, CLIP and VAE**](docs/model-tools.md#rulz-load-model-clip-and-vae) | Load Diffusion Model, Load CLIP and Load VAE in one node. |
| [**RulZ OFT + LoRA + LoKr Loader**](docs/model-tools.md#rulz-oft--lora--lokr-loader) | Loads a RulZ AI Trainer combined file (OFT + LoRA, OFT + LoKr, LoRA + LoKr or all three): rotation first, the rest on top, a strength for each. |
| [**RulZ OFT + LoRA + LoKr Sweep**](docs/model-tools.md#rulz-oft--lora--lokr-sweep) | Renders one prompt at several strengths of such a file in one queue, all parts together or one at a time. |
| [**RulZ Late LoRA Start**](docs/model-tools.md#rulz-late-lora-start) | Keeps LoRAs off for the first, noisiest steps, so the base model sets the composition and seeds differ more. |
| [**RulZ KSampler Step**](docs/model-tools.md#rulz-ksampler-step) | KSampler that can select the next sampler and / or scheduler in the list after each run. |

### Text and prompts

| Node | What it does |
|---|---|
| [**RulZ Random Prompt Selector**](docs/text-and-prompts.md#rulz-random-prompt-selector) | A line from a text file of prompts, at random or in order, with `{a\|b}` and `__file__` wildcards. |
| [**RulZ Generate Text**](docs/text-and-prompts.md#rulz-generate-text) | Writes several answers in one pass; eight take about as long as one. |
| [**RulZ Claude Vision**](docs/text-and-prompts.md#rulz-claude-vision) | Asks Claude about images through the Anthropic API (paid). |
| [**RulZ Grok Vision**](docs/text-and-prompts.md#rulz-grok-vision) | Asks Grok about images through the xAI API (paid). |
| [**RulZ OpenRouter Vision**](docs/text-and-prompts.md#rulz-openrouter-vision) | Asks any OpenRouter model about images (paid, except `:free` models). |
| [**RulZ LLM Suite Vision**](docs/text-and-prompts.md#rulz-llm-suite-vision) | Asks the model already loaded in RulZ LLM Suite about images (free, local). |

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
- The photos in the screenshots were generated for this README.

## License

[GPL-3.0](LICENSE). RulZ Resize Image Advanced is derived from GPL-3.0 code in ComfyUI-KJNodes, so the pack as a
whole is released under the same license. `sparse_sage/csrc` keeps SageAttention's
[Apache-2.0](sparse_sage/LICENSE) license, and `sol_attn2/csrc` keeps NVIDIA's
[Apache-2.0](sol_attn2/LICENSE) license.
