# ComfyUI-RulZnodes

A pack of ComfyUI nodes for loading images (including HEIC), masking and cropping, resizing, skin cleanup, faster sampling, LoRA tools, and text generation with local or cloud language models.

Source and issues: [GitHub](https://github.com/speedyrulz/ComfyUI-RulZnodes).

## Nodes

Click a node for its full reference. Pages: [[Image-Loading]], [[Image-Editing]], [[Model-Tools]], [[Text-and-Prompts]].

### Loading and saving images

| Node | What it does |
|---|---|
| [**RulZ Load Image (HEIC)**](Image-Loading#rulz-load-image-heic) | Load images, including `.heic` / `.heif`, with a filename output. |
| [**RulZ Load Image Batch (HEIC)**](Image-Loading#rulz-load-image-batch-heic) | The same loader with a list: each queued run uses the next image. |
| [**RulZ Load Image (HEIC) - Reference**](Image-Loading#rulz-load-image-heic---reference) | Up to 16 image slots on one node, for reference images. |
| [**RulZ Image Browser**](Image-Loading#rulz-image-browser) | Sidebar tab (not a node): browse and search a folder and its subfolders, and send images to the batch, reference, single-image or Person Select node, or the folder to Simple Load Image Batch. |
| [**RulZ Simple Load Image Batch**](Image-Loading#rulz-simple-load-image-batch) | Steps through a folder (HEIC too, subfolders optional) one image per run and resumes where it stopped. |
| [**RulZ Dataset Check**](Image-Loading#rulz-dataset-check) | Finds blurry, too small and duplicate images in a training dataset and sorts them out, with a report. |
| [**RulZ Save Image**](Image-Loading#rulz-save-image) | Saves under the loader's file name as PNG, JPEG or WebP, with an optional caption `.txt` for datasets. |

### Masking, cropping and editing images

| Node | What it does |
|---|---|
| [**RulZ Mask Intelligent Crop**](Image-Editing#rulz-mask-intelligent-crop) | Crops to a mask with padding, an aspect limit and divisible-by snapping. |
| [**RulZ Mask Stitch**](Image-Editing#rulz-mask-stitch) | Pastes an edited crop back into the original, resized and feathered; can combine one crop per person into one image. |
| [**RulZ Resize Image Advanced**](Image-Editing#rulz-resize-image-advanced) | Resize Image v2 with megapixel, scale-factor and input-size targets, and a horizontal flip. |
| [**RulZ DeskinTexture**](Image-Editing#rulz-deskintexture) | Removes honeycomb skin texture and restores natural grain. |
| [**RulZ Person Select (SAM3)**](Image-Editing#rulz-person-select-sam3) | Click a person in the preview to get a mask of them and a mask of everyone else, or get one mask per person with no clicking. |
| [**RulZ Labeled Grid**](Image-Editing#rulz-labeled-grid) | Puts images in one grid picture with a label under each, for example the results of a strength sweep. |

### Models, LoRAs and sampling

| Node | What it does |
|---|---|
| [**RulZ Disable Comfy Compiler**](Model-Tools#rulz-disable-comfy-compiler) | Per-workflow replacement for the `--disable-comfy-compiler` flag. |
| [**RulZ Qwen Sparse Sage Attention**](Model-Tools#rulz-qwen-sparse-sage-attention) | Block-sparse SageAttention for Qwen Image 2.1, about 23% faster steps at 4 MP. |
| [**RulZ Sol-Attn2 Sparse Attention**](Model-Tools#rulz-sol-attn2-sparse-attention) | NVIDIA's 4-bit block-sparse attention for long videos and very large pictures on RTX 50 cards, about 30% faster steps at 4 MP. |
| [**RulZ Load Model, CLIP and VAE**](Model-Tools#rulz-load-model-clip-and-vae) | Load Diffusion Model, Load CLIP and Load VAE in one node. |
| [**RulZ OFT + LoRA + LoKr Loader**](Model-Tools#rulz-oft--lora--lokr-loader) | Loads a RulZ AI Trainer combined file (OFT + LoRA, OFT + LoKr, LoRA + LoKr or all three): rotation first, the rest on top, a strength for each. |
| [**RulZ OFT + LoRA + LoKr Sweep**](Model-Tools#rulz-oft--lora--lokr-sweep) | Renders one prompt at several strengths of such a file in one queue, all parts together or one at a time. |
| [**RulZ Late LoRA Start**](Model-Tools#rulz-late-lora-start) | Keeps LoRAs off for the first, noisiest steps, so the base model sets the composition and seeds differ more. |
| [**RulZ KSampler Step**](Model-Tools#rulz-ksampler-step) | KSampler that can select the next sampler and / or scheduler in the list after each run. |

### Text and prompts

| Node | What it does |
|---|---|
| [**RulZ Random Prompt Selector**](Text-and-Prompts#rulz-random-prompt-selector) | A line from a text file of prompts, at random or in order, with `{a\|b}` and `__file__` wildcards. |
| [**RulZ Generate Text**](Text-and-Prompts#rulz-generate-text) | Writes several answers in one pass; eight take about as long as one. |
| [**RulZ Claude Vision**](Text-and-Prompts#rulz-claude-vision) | Asks Claude about images through the Anthropic API (paid). |
| [**RulZ Grok Vision**](Text-and-Prompts#rulz-grok-vision) | Asks Grok about images through the xAI API (paid). |
| [**RulZ OpenRouter Vision**](Text-and-Prompts#rulz-openrouter-vision) | Asks any OpenRouter model about images (paid, except `:free` models). |
| [**RulZ LLM Suite Vision**](Text-and-Prompts#rulz-llm-suite-vision) | Asks the model already loaded in RulZ LLM Suite about images (free, local). |

See [[Installation]] for setup and extra requirements.
