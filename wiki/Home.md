# ComfyUI-RulZnodes

A pack of ComfyUI nodes for loading images (including HEIC), masking and cropping, resizing, skin cleanup, faster Qwen Image 2.1 sampling, and text generation with local or cloud language models.

Source and issues: [GitHub](https://github.com/speedyrulz/ComfyUI-RulZnodes).

## Nodes

Click a node for its full reference. Pages: [[Image-Loading]], [[Image-Editing]], [[Model-Tools]], [[Text-and-Prompts]].

| Node | What it does |
|---|---|
| [**RulZ Load Image (HEIC)**](Image-Loading#rulz-load-image-heic) | Load images, including `.heic` / `.heif`, with a filename output. |
| [**RulZ Load Image Batch (HEIC)**](Image-Loading#rulz-load-image-batch-heic) | The same loader with a list: each queued run uses the next image. |
| [**RulZ Load Image (HEIC) - Reference**](Image-Loading#rulz-load-image-heic---reference) | Up to 16 image slots on one node, for reference images. |
| [**RulZ Image Browser**](Image-Loading#rulz-image-browser) | Sidebar tab (not a node): browse a folder and send images to the batch loader. |
| [**RulZ Simple Load Image Batch**](Image-Loading#rulz-simple-load-image-batch) | Steps through a folder one image per run and resumes where it stopped. |
| [**RulZ Mask Intelligent Crop**](Image-Editing#rulz-mask-intelligent-crop) | Crops to a mask with padding, an aspect limit and divisible-by snapping. |
| [**RulZ Resize Image Advanced**](Image-Editing#rulz-resize-image-advanced) | Resize Image v2 with megapixel, scale-factor and input-size targets. |
| [**RulZ DeskinTexture**](Image-Editing#rulz-deskintexture) | Removes honeycomb skin texture and restores natural grain. |
| [**RulZ Person Select (SAM3)**](Image-Editing#rulz-person-select-sam3) | Click a person in the preview to get a mask of them and a mask of everyone else. |
| [**RulZ Disable Comfy Compiler**](Model-Tools#rulz-disable-comfy-compiler) | Per-workflow replacement for the `--disable-comfy-compiler` flag. |
| [**RulZ Qwen Sparse Sage Attention**](Model-Tools#rulz-qwen-sparse-sage-attention) | Block-sparse SageAttention for Qwen Image 2.1, about 23% faster steps at 4 MP. |
| [**RulZ Load Model, CLIP and VAE**](Model-Tools#rulz-load-model-clip-and-vae) | Load Diffusion Model, Load CLIP and Load VAE in one node. |
| [**RulZ Random Prompt Selector**](Text-and-Prompts#rulz-random-prompt-selector) | A random line from a text file of prompts, chosen by the seed. |
| [**RulZ Generate Text**](Text-and-Prompts#rulz-generate-text) | Writes several answers in one pass; eight take about as long as one. |
| [**RulZ Claude Vision**](Text-and-Prompts#rulz-claude-vision) | Asks Claude about images through the Anthropic API (paid). |
| [**RulZ OpenRouter Vision**](Text-and-Prompts#rulz-openrouter-vision) | Asks any OpenRouter model about images (paid, except `:free` models). |
| [**RulZ LLM Suite Vision**](Text-and-Prompts#rulz-llm-suite-vision) | Asks the model already loaded in RulZ LLM Suite about images (free, local). |


See [[Installation]] for setup and extra requirements.
