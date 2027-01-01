# Model tools

Detailed reference. For install and an overview, see the [README](../README.md).

**On this page**

- [RulZ Disable Comfy Compiler](#rulz-disable-comfy-compiler)
- [RulZ Qwen Sparse Sage Attention](#rulz-qwen-sparse-sage-attention)
- [RulZ Sol-Attn2 Sparse Attention](#rulz-sol-attn2-sparse-attention)
- [RulZ Load Model, CLIP and VAE](#rulz-load-model-clip-and-vae)
- [RulZ OFT + LoRA + LoKr Loader](#rulz-oft--lora--lokr-loader)
- [RulZ OFT + LoRA + LoKr Sweep](#rulz-oft--lora--lokr-sweep)
- [RulZ Late LoRA Start](#rulz-late-lora-start)
- [RulZ KSampler Step](#rulz-ksampler-step)

## RulZ Disable Comfy Compiler

<img alt="RulZ Disable Comfy Compiler after a Load Diffusion Model node" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/disable_comfy_compiler.png" width="560">

`DisableComfyCompiler`: a per-workflow replacement for the `--disable-comfy-compiler` launch flag.

Start ComfyUI without `--disable-comfy-compiler` and place the node right before the sampler, after any other nodes that
patch the model. `disable` is on by default; set it to off to pass the model through untouched.

<details>
<summary>How it works and what it covers</summary>

- The node takes a `MODEL` and returns a clone that turns the Comfy model compiler (and its CUDA graph subfeature) off
  only while that model's diffusion forward pass runs. The flags are restored afterwards, so other workflows are
  unaffected.
- It keeps model wrappers set before it, but a node after it that sets its own model function wrapper replaces it.
- Only the diffusion model is covered; text encoders, the VAE and latent previews are not affected.
- Tested on ComfyUI 0.37.0 with Qwen Image 2.1.

</details>

## RulZ Qwen Sparse Sage Attention

<img alt="RulZ Qwen Sparse Sage Attention after a Load Diffusion Model node" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/qwen_sparse_sage_attention.png" width="580">

`QwenSparseSageAttention`: makes Qwen Image 2.1 sampling faster with block-sparse SageAttention 2. It computes attention
only for the parts of the picture and references that matter.

**Needs:**

- SageAttention 2.1 or newer (`sageattention`, tested with 2.2).
- An RTX 40 (sm89) or RTX 50 / DGX Spark (sm120 / sm121) GPU.
- The CUDA toolkit (`nvcc`), `ninja` and a C++ compiler. The first run builds the kernel, which takes 2 to 3 minutes, and
  later runs load it.

Without SageAttention the node changes nothing. Without the rest, attention stays dense and the console says why.

| Input | Description |
|---|---|
| `model` | A Qwen Image 2.1 model. Other models are not made sparse, and the console says so. |
| `tau` | Share of the estimated attention kept. 0.9 to 1, default `0.99`, which matched plain SageAttention's quality in testing; lower is faster and less exact. |
| `dense_layers` | Transformer blocks that always run dense, e.g. `0, 30-31`. Default `0`: block 0 attends almost everywhere. Use numbers from 0 and ranges. |

**Output:** `model`.

Use it instead of **Patch Sage Attention KJ**, or after it. A Sage patch placed after this node replaces it.

<details>
<summary>How it works</summary>

- From the second sampling step on, Qwen Image 2.1 reuses cached text and reference-image keys, and the image being
  generated puts most of its attention on a minority of them.
- On that step the node estimates, for every layer, head and block of 128 queries (separately for the positive and
  negative prompt), the fewest 64-token key blocks that hold `tau` of the attention. Text blocks are always kept.
- For the rest of the run it computes only those blocks, with a copy of SageAttention's kernel that skips the others.
- With every block kept the kernel is as accurate as SageAttention (the same error against exact attention in testing,
  though not bit-for-bit the same output).
- The extra blocks of a Qwen Image 2.1 Fun Control patch get an estimate of their own, and several target images in one
  latent are made sparse together.
- After the second step the console reports how many layers run sparse and the average share of key blocks they keep.

</details>

<details>
<summary>What still runs dense</summary>

These run dense:

- the first step
- masked attention
- the `dense_layers`
- layers where the estimate keeps more than 85% of the blocks anyway
- attention that isn't fp16 / bf16 with a head size of 64 or 128

Dense attention goes through the attention patch before this node if there is one. Otherwise unmasked fp16 / bf16
attention uses SageAttention, and the rest uses ComfyUI's own attention. So does attention that a model asks to run in
full precision, such as the image attention of Wan image-to-video.

</details>

<details>
<summary>Measured speed</summary>

On an RTX 5060 Ti with an int8 Qwen Image 2.1 Edit model, 8 steps:

| Size | Result |
|---|---|
| 1728x2304 (4 MP) with one 4 MP reference | Sampling steps took 3.45 s instead of 4.5 s |
| 1 MP | Steps are about 18% faster, but the one-time block estimate on the second step takes most of that back |

The output matched plain SageAttention as closely as SageAttention matches full-precision attention.

</details>

<details>
<summary>Flux 2 (Klein): use ComfyUI's own node</summary>

Flux 2 (Klein) is not made sparse by this node: every token, reference included, attends every other token, and
ComfyUI's built-in **Model Sparse Attention** node (method `sol-attn`) handles that layout faster.

With Klein 9B int8 at 1792x2336 and a 4 MP reference, 4 steps, at `tau` 0.8, with no visible change:

| Card | Before | After |
|---|---|---|
| RTX 5060 Ti | 10.8 s per step | 8.4 s per step |
| RTX 4060 Ti | 14.4 s per step | 10.8 s per step |

</details>

<details>
<summary>When something goes wrong</summary>

- A failed build is not tried again until ComfyUI restarts, and its full log is printed once.
- If the kernel stops with an error while sampling, the console says so once and the run goes on with dense attention.
  Running out of memory is still an error.
- If the first start was stopped during the build, an older PyTorch (2.12 has this, 2.14 does not) waits at every later
  start. The console then names the lock file: close ComfyUI, delete that file and start again.
- The console warns about text in `dense_layers` that it cannot read.
- Tested on Linux (WSL2) with ComfyUI 0.44.0, PyTorch 2.15 and CUDA 13.4.

</details>

## RulZ Sol-Attn2 Sparse Attention

`RulZSolAttn2`: NVIDIA's [Sol-Attn2](https://nvlabs.github.io/Sana/Sol-Attn2/) attention for long videos and very large
pictures on RTX 50 cards.

**Needs:**

- An RTX 50 or RTX PRO Blackwell card (sm120). RTX 40 and older cards and the DGX Spark cannot run this kernel.
- `nvcc` 12.8 or newer and a C++ compiler. The first run builds the kernel, which takes up to a minute, and later runs
  load it.
- Without the CUDA toolkit, `nvcc` can come from pip, in ComfyUI's Python:
  `pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl`. That is CUDA 13, which needs NVIDIA driver 580 or
  newer.

When something is missing the node changes nothing and the console says what.

| Input | Description |
|---|---|
| `model` | The diffusion model. |
| `sparsity` | Share of the picture's key blocks that are replaced by their average. 0 to 0.95, default `0.5`. Higher is faster and less exact; 0.8 is only a little faster than 0.5. 0 replaces none and only computes in 4 bits. |
| `start_percent` / `end_percent` | The part of the sampling where the node works. Default `0.2` to `1.0`: the first steps set the composition and run with normal attention. |
| `dense_blocks` | Transformer blocks that always run with normal attention, e.g. `0-1, 47`. Default `0-1`. |
| `min_tokens` | Shorter sequences run with normal attention, which is usually faster for them. Default `12288`, about a 3 megapixel picture. |

**Output:** `model`.

Connect it after other nodes that change the attention, such as **Patch Sage Attention KJ**. Do not combine it with
ComfyUI's built-in **Model Sparse Attention**, which takes the same work.

**Works with:**

- **Video:** MiniMax-H3, PAN2, HunyuanVideo, Wan, LTX, Kandinsky 5, Cosmos.
- **Pictures:** Flux.1, Flux 2 (Klein), Flux 3, Chroma, Qwen Image (not 2.1), Krea 2, Z-Image, HiDream I1 and E1,
  JoyImage, Mage Flow.

Other models are left as they are, and the console says so. For Qwen Image 2.1 use
[RulZ Qwen Sparse Sage Attention](#rulz-qwen-sparse-sage-attention).

<details>
<summary>How it works</summary>

- The picture's tokens are split into blocks. Each block of 128 queries looks token by token at the key blocks that
  matter most to it and sees the others as one average each, all in 4-bit numbers.
- Text and audio are never approximated: every token sees all of them, and what they themselves see is computed with the
  model's normal attention.
- Changing the order of the tokens, which NVIDIA's own code does for some models to skip more, is not included.

</details>

<details>
<summary>What still runs with normal attention</summary>

- Masked attention, attention whose heads do not have 128 channels, seamless tiling and training.
- An attention patch before this node does what this node leaves. An attention patch placed after it can replace it.
- `dense_blocks`: models with double and single blocks count each kind from 0. LTX, HiDream and Cosmos 1 do not number
  their blocks, so it does nothing for them.

</details>

<details>
<summary>Measured speed and quality</summary>

Measured on an RTX 5060 Ti with ComfyUI 0.50, PyTorch 2.16 and CUDA 13 on Linux, in seconds per step while the node
works. `sol-attn` is ComfyUI's built-in **Model Sparse Attention** at its default `tau`, with the same start and dense
blocks.

| Test | Tokens | Normal | `sparsity` 0.5 | `sparsity` 0.8 | Built-in `sol-attn` |
|---|---|---|---|---|---|
| Z-Image Turbo, 2048x2048 | 16,448 | 7.2 | 5.0 | 4.9 | 4.8 |
| Z-Image Turbo, 1024x1024, `min_tokens` 1024 | 4,160 | 1.30 | 1.18 | 1.17 | 1.18 |
| Flux 2 Klein 4B edit, 2048x2048 with a 4 MP reference | 33,280 | 12.4 | 7.0 | 6.6 | 6.7 |
| Wan 2.2 5B, 1280x704, 81 frames | 18,480 | 13.6 | 9.5 | 9.1 | 9.4 |

The first steps run with normal attention, so a whole run gains less: 258 s became 204 s for the Wan video and 56 s
became 44 s for the Klein edit (at 0.8).

- The pictures were as sharp and clean as with normal attention. Small things in the scene change, more so at 0.8 than at
  0.5, and the built-in node changes them about as much.
- In the Wan video 0.8 was visibly less clean in the moving fox and in thin branches. The built-in node stayed closest to
  normal attention there, so try it too for video.

</details>

<details>
<summary>Errors and what was tested</summary>

- A failed build is not tried again until ComfyUI restarts.
- If the kernel stops with an error while sampling, the console says so once and attention runs dense from then on.
- Run on a graphics card with Z-Image Turbo, Flux 2 Klein 4B and Wan 2.2 5B. The other models were only checked on a CPU,
  with small versions and normal attention in place of the kernel.
- The build on Windows is untested.

</details>

## RulZ Load Model, CLIP and VAE

`RulZLoadModelClipVae`: **Load Diffusion Model**, **Load CLIP** and **Load VAE** in one node.

| Input | Description |
|---|---|
| `unet_name` | The diffusion model. |
| `weight_dtype` | As on Load Diffusion Model. Default `default`. In Nodes 2.0, click **Show advanced inputs** on the node to see it. |
| `clip_name` | The text encoder. |
| `type` | The kind of model the text encoder is for, as on Load CLIP. |
| `device` | Where the text encoder runs, `default` or `cpu`. In Nodes 2.0, click **Show advanced inputs** on the node to see it. |
| `vae_name` | The VAE. |

**Outputs:** `MODEL`, `CLIP` and `VAE`.

- The lists are those of the three nodes, so a type that a later ComfyUI adds is here as well.
- The node hands its settings to the three nodes, and ComfyUI caches each part on its own: choosing another VAE does not
  load the model again.

## RulZ OFT + LoRA + LoKr Loader

`RulZOFTLoRALoader`: loads a combined adapter file trained with RulZ AI Trainer. Four kinds exist: OFT + LoRA,
OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr. ComfyUI's own LoRA loaders cannot apply any of them.

Put the node straight after the model loader, before any other LoRA: an OFT part rotates whatever patches came before it.

| Input | Description |
|---|---|
| `model` | The diffusion model. |
| `lora_name` | The combined file, from the `loras` folder. |
| `strength_oft` | How strongly to apply the rotation: `0.5` applies half of its change. Default `1.0`; can be negative. |
| `strength_lora` | How strongly to apply the LoRA part. Default `1.0`; can be negative. |
| `strength_lokr` | Optional. How strongly to apply the LoKr part. Default `1.0`; can be negative. Workflows made for 1.17.0 have no such input and still run. |

**Output:** `MODEL`. There is no CLIP input: the Trainer trains only the diffusion model.

> **Changed after 1.34.0:** pictures made with 1.34.0 or older and an OFT strength other than 0 or 1 come out
> differently now. Type the old strength times itself to get the same rotation again (0.7 becomes 0.49).

<details>
<summary>How the parts are applied</summary>

- On every trained layer such an adapter rotates the layer's own output in blocks (OFT) and adds a LoRA change and / or a
  LoKr change on top, trained together.
- This node splits the file, reads each part with ComfyUI's own loader and adds the patches in the order OFT, LoRA, LoKr.
- The rotation acts on the base weight, and the added changes are not rotated. The result per layer, with only the terms
  whose part the file holds, is:

  `W' = W + strength_oft * (R - I)^T W + strength_lora * delta_lora + strength_lokr * kron(w1, w2)`
- An OFT strength of 0.5 applies half of the rotation's change and -1 takes the change away instead of adding it.

</details>

<details>
<summary>Strengths of 0 and missing parts</summary>

- A strength for a part the file does not have is ignored.
- A part with strength 0 is skipped, and with all three at 0 the model passes through.
- A file you retrain under the same name is picked up on the next run.

</details>

<details>
<summary>The file format, and files that are refused</summary>

The file holds the parts as plain adapters in one file, told apart by key prefixes:

| Kind | Prefixes |
|---|---|
| OFT + LoRA | `rz_oft.` and `rz_lora.` |
| The three kinds that have a LoKr part | `rz2_oft.`, `rz2_lora.` and `rz2_lokr.` |

ComfyUI's own LoRA loaders patch nothing and log `lora key not loaded` for every key, because a layer with several kinds
of keys keeps only one adapter.

These files are refused with a message saying what is wrong:

- A file with none of the prefixes (the message says to use a normal LoRA loader).
- A file with an unknown prefix or tensor name (from a newer RulZ AI Trainer).
- A mix of both prefix families.
- A layout number other than 1 and 2.
- In the `rz2_` family: an unprefixed key, an impossible set of parts, parts that cover different layers, or applied
  parts that patch different layers of the model.

These give only a warning:

- The file's metadata names another kind than its keys hold: the keys decide.
- In an `rz_` file, keys with no prefix are ignored.
- A part patched no layer (a file for another model), or the parts patched different layers. The console reports how many
  layers each part patched.

</details>

<details>
<summary>Older versions</summary>

- The node was called "RulZ OFT + LoRA Loader" up to 1.17.0; saved workflows keep working.
- ComfyUI's own OFT code multiplies by the strength twice (0.5 gives a quarter, and -1 the same as 1), and so did this
  node up to 1.34.0.
- Up to 1.34.0 the rotation was also left out, with a line `ERROR oft` in the console, on the layers that ComfyUI patches
  while sampling (Dynamic VRAM, or a model that does not fit in VRAM) when the model runs in bf16 or fp16.

</details>

## RulZ OFT + LoRA + LoKr Sweep

`RulZStrengthSweep`: renders the same prompt at several strengths of one RulZ AI Trainer combined file, in one queue. It
reads the same files as **RulZ OFT + LoRA + LoKr Loader** and gives one model per value, so a KSampler after it runs once
for each.

Add **RulZ Labeled Grid** to see the results side by side, and connect the sweep's `label` output to its `labels` input:

`Load Diffusion Model -> RulZ OFT + LoRA + LoKr Sweep -> KSampler -> VAE Decode -> RulZ Labeled Grid -> Save Image`

| Input | Description |
|---|---|
| `model` | The diffusion model. Put the node straight after the model loader, before any other LoRA. |
| `lora_name` | The combined file, from the `loras` folder. |
| `strength_oft`, `strength_lora`, `strength_lokr` | The strength of each part, as in the loader. Default `1.0`. |
| `vary` | **all together** (default): each value multiplies the three strengths above. **OFT only**, **LoRA only** or **LoKr only**: each value replaces that one strength and the other two stay as set. |
| `values` | The values to try, separated by commas, semicolons or spaces (or new lines, when a text node is connected to it). Write decimals with a point: `0,5` is read as the two values 0 and 5. Default `0, 0.5, 0.75, 1.0`. At most 32, each from -100 to 100. |

| Output | Description |
|---|---|
| `model` | One model per value, in the order typed. Every node after this one runs once per model. |
| `label` | A short text for each, such as `strength 0.5` or `OFT 0.5`. |

Use the same fixed seed for every picture: set the KSampler's `control after generate` to **fixed**. One queue already
uses one seed for all values.

<details>
<summary>Good to know</summary>

- With **all together**, a value of 0 gives the model without the adapter, which is handy as a first picture to
  compare with. With one part only, 0 turns just that part off.
- Each value takes one full render, so 4 values take about 4 times as long as one. The file itself is read and
  converted once, for all values.
- The models are separate: no value carries anything over from the one before, and the input model is not changed.
- These stop the run with a message, because they would give a row of equal pictures: a part the file does not hold, all
  strengths at 0, or a file made for another model. So do values that are not numbers or are out of range.
- A file you retrain under the same name is picked up on the next run.

</details>

## RulZ Late LoRA Start

`RulZLateLoRAStart`: keeps LoRAs off for the first, noisiest steps of a picture and switches them on for the rest.

The first steps set the composition, and a strong LoRA can pull them towards the same few pictures whatever the seed.
Here the base model does those steps, so seeds can differ more, and the LoRA works on the later ones.

`Load Diffusion Model -> LoRA loader(s) -> RulZ Late LoRA Start -> KSampler`

A speed LoRA (Lightning, Turbo) has to be on for every step. Load it after this node:

`Load Diffusion Model -> LoRA loader(s) -> RulZ Late LoRA Start -> speed LoRA -> KSampler`

| Input | Description |
|---|---|
| `model` | The model with the LoRAs on it, from the last LoRA loader. |
| `start_by` | **noise level** (default): the LoRA starts at the first step at or below `noise_level`, whatever the number of steps. **steps**: it starts after `skip_steps` steps, which is easier to set with few steps. |
| `noise_level` | Used with **noise level**. `1` is only noise and `0` is the finished picture. Default `0.96`. Lower holds the LoRA back longer: more variety, and less of the LoRA. `1` has it on from the first step. `0` leaves it off for the whole run. |
| `skip_steps` | Used with **steps**. How many steps run without the LoRA. Default `1`. `0` has it on from the first step. As many as the run has steps, or more, leaves it off for the whole run. |
| `base_model` | Optional, for LoRAs in front of this node that should stay on for every step. Load those first and the late ones after them, and connect the output between the two. Not connected: everything merged into the model in front of this node starts late. |

**Output:** `MODEL`, for the sampler.

**Does not work with** Dual Model CFG Guider, Sampler AR Video, context windows with `sequential_steps`, or a model split
over several GPUs. The run then stops with a message.

<details>
<summary>How many steps the default holds the LoRA back</summary>

The console says at which step the LoRA starts, for example `1 of 8 steps without the LoRA, which starts at step 2
(noise level 0.933)`. With ComfyUI's own settings for each model and the **simple** scheduler, a noise level of 0.96
holds the LoRA back for this many steps:

| Model | 8 steps | 20 steps | 40 steps |
|---|---|---|---|
| Qwen Image 2.1 | 1 | 2 | 4 |
| Qwen Image, Krea 2, Z-Image, Flux.1, Chroma | 1 | 3 | 5 |
| Wan 2.1 | 2 | 5 | 10 |
| SDXL, SD 1.5 | none | none | none |

SDXL and SD 1.5 start at a noise level of 0.936, so 0.96 changes nothing there. Try 0.9 (1, 2 and 4 steps) or use
**steps**. Another scheduler or a shift node gives other numbers.

</details>

<details>
<summary>Choosing the setting</summary>

- For image to image (denoise below 1), or a run split over two samplers, use **noise level**. **steps** counts from the
  first step of each run.
- If the likeness gets weaker, raise the noise level or skip fewer steps.
- Samplers such as heun look ahead to the next step, so the last step without the LoRA already uses it in part. Skip
  one step more to avoid that.
- EasyCache, LazyCache and Forecast Cache can go on using results from before the switch for some steps, more so with a low
  noise level or a high `reuse_threshold`.

</details>

<details>
<summary>Which LoRAs it works with</summary>

- It works with every loader that adds its LoRA the usual ComfyUI way, including **RulZ OFT + LoRA + LoKr Loader** and its
  sweep, which still go straight after the model loader.
- Nunchaku's own LoRA loaders and ComfyUI's Load LoRA (Bypass) do it another way, so their LoRAs stay on.
- Only the model part of a LoRA starts late. With ComfyUI's Load LoRA (Model and CLIP), the text encoder part is in the
  prompt for every step. To leave it out, take CLIP from before the LoRA or set `strength_clip` to 0.

</details>

<details>
<summary>Two LoRAs, model merges and saving</summary>

- To start two LoRAs at different moments, use two of these nodes: first LoRA, this node, second LoRA, this node.
- With a model merge, the order is: merge, late LoRA(s), this node, and `base_model` connected to the output of the merge.
  Without that wire, the merge starts late too.
- A node after it that saves the model saves it without the LoRA, and a merge node that gets it as `model2` leaves the
  LoRA out.

</details>

<details>
<summary>Speed, and what was tested</summary>

- The model's weights change during each picture and back again for the next, which takes about as long as changing a
  LoRA between two runs. A batch changes them once for all its pictures.
- The idea and the default come from [Late Activation](https://arxiv.org/abs/2612.02142). It was tested on Stable Diffusion
  3.5 Medium at 40 steps with LoRAs trained on a reward: they kept 96% of their gain, and pictures of one prompt differed
  about 25% more.
- Character and style LoRAs, other models and runs of few steps were not tested, so compare a few seeds with and without
  it.

</details>

## RulZ KSampler Step

`RulZKSamplerStep`: ComfyUI's **KSampler** with a switch under the sampler and one under the scheduler. On
**increment**, the next entry in that list is selected after each run, so you can queue several runs and compare them.

| Input | Description |
|---|---|
| `sampler_name`, `scheduler` | As on KSampler, with the same lists. |
| `sampler_after_run` | **fixed** (default): the sampler stays. **increment**: the next one is selected after each run, and after the last one the first. |
| `scheduler_after_run` | The same for the scheduler. |

The other inputs are those of KSampler.

| Output | Description |
|---|---|
| `LATENT` | The denoised latent. |
| `sampler_name`, `scheduler` | The names this run used, as text, for a label or a file name. |

- To compare fairly, set the seed's **control after generate** to **fixed**. It starts on randomize.
- With both on **increment**, both move together on each run. To try every combination, step one through its whole list
  with the other fixed, then change the other and repeat.

<details>
<summary>When the dropdowns move</summary>

- The dropdowns move on as soon as a run is queued, as the seed does, so they show the next run's values.
- The **last run** line on the node shows what the last finished run used, and a saved image's workflow has its own
  values.
- A dropdown whose input is connected does not move. That includes one shown on the outside of a subgraph.
- Stepping is done by the ComfyUI page: a workflow sent through the API runs with the values it holds.

</details>

<details>
<summary>Why a switch does not sample again</summary>

- Changing a switch on the node alone does not sample again: a queued run always says **fixed** for both, so ComfyUI
  reuses the finished result when nothing else changed.
- The saved workflow and the workflow in an image keep your setting; a file made with **Export (API)** says **fixed**.
- This does not hold for a switch that is connected or shown on the outside of a subgraph: its value is sent as it is, and
  it does not step the dropdown.

</details>
