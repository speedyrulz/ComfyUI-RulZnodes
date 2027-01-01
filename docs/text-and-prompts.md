# Text and prompts

Detailed reference. For install and an overview, see the [README](../README.md).

**On this page**

- [RulZ Random Prompt Selector](#rulz-random-prompt-selector)
- [RulZ Generate Text](#rulz-generate-text)
- [RulZ Claude Vision](#rulz-claude-vision)
- [RulZ Grok Vision](#rulz-grok-vision)
- [RulZ OpenRouter Vision](#rulz-openrouter-vision)
- [RulZ LLM Suite Vision](#rulz-llm-suite-vision)
- [Answer cache](#answer-cache)

## RulZ Random Prompt Selector

<img alt="RulZ Random Prompt Selector reading prompts.txt with seed 42, its output shown in a Preview as Text node" src="https://raw.githubusercontent.com/speedyrulz/ComfyUI-RulZnodes/main/assets/screenshots/random_prompt_selector.png" width="600">

`RandomPromptSelector`: outputs one line from a text file of prompts, chosen by the seed, either at random or in
order, and can fill in wildcards.

| Input | Description |
|---|---|
| `prompt_file` | The `.txt` file to read, one prompt per line. Lists the `.txt` files at the top level of ComfyUI's `input` folder. |
| `seed` | Picks the prompt. The same seed and file always give the same prompt. Adding or removing prompts can change which one a seed picks. |
| `mode` | `random` (default): the seed picks a prompt at random. `sequential`: the seed is the prompt number, counted from 0 without the blank lines, starting over after the last one (with 10 prompts, seed 0 is the first, 9 the last and 13 the fourth). |
| `wildcards` | Default off. On (**expand**): fills in `{a\|b\|c}` and `__name__` in the chosen line; see below. |

**Outputs:** `prompt`, `index` (the prompt's number, from 0) and `total` (how many prompts the file has). After a run the
node shows `prompt n of total`; blank lines are not counted.

- **For a random prompt each run**, set `control after generate` to `randomize`, or to `fixed` to keep the same one.
- **To go through the file in order**, set `mode` to `sequential` and `control after generate` to `increment`. Set the
  seed to `0` to start again from the first prompt.

<details>
<summary>The prompt file</summary>

- **Browse for text file** uploads a file from your computer into ComfyUI's `input` folder and selects it. A file with the
  same name in `input` is overwritten. A message says whether the file was added or replaced.
- Browsers can't give a node the path of a local file, so the node reads that copy: after editing the original, browse for
  it again to replace the copy.
- Editing the file in `input` is picked up on the next run.
- The file is read as UTF-8, or as UTF-16 when it starts with a byte order mark (Notepad's "Unicode"). Blank lines and
  spaces around a line are ignored. A file with no prompts stops the run with an error.
- A saved workflow or image keeps its seed, so it gives the same prompt again as long as the file and the settings stay the
  same.
- Workflows saved before 1.22.0 load in `random` mode with wildcards off, and every seed picks the same line as
  before.

</details>

<details>
<summary>Wildcards</summary>

With `wildcards` on:

- `{red|blue|green}` becomes one of the options. Options can be empty (`{|shiny }car`) and braces can be nested
  (`{red|{dark|light} blue}`). Braces without a `|` are left as they are.
- `__colour__` becomes a random line of `colour.txt`, looked for in `input/wildcards` first and then in `input`.
  `__animals/pets__` reads `input/wildcards/animals/pets.txt`.
- A name can't reach outside those folders, but files and folders you link into them (symbolic links) are read.
- A missing or empty file stops the run with an error that names it.
- A line from a wildcard file can contain choices and wildcards too; they are filled in up to 10 levels deep.
  A file that names itself stops the run with an error instead of looping.
- The choices come from the seed after the line is picked, so the same seed gives the same text, and a
  different seed gives a different mix.
- Editing a wildcard file is picked up on the next run. When `seed` is connected, this holds for `input/wildcards` and
  the files directly in `input`, not for other subfolders of `input`.

</details>

## RulZ Generate Text

`RulZGenerateText`: writes text with the language model inside a loaded CLIP, as ComfyUI's **Generate Text**
does, and writes several answers in one pass.

Eight answers take about as long as one, because most of each step is spent reading the model's weights from VRAM.

Three things make a batch:

- **A list** wired into `prompt`, `image`, `video`, `audio`, `system_prompt` or `seed`: one answer per item. Lists
  are paired up by position, and a shorter list repeats its last item. The other inputs use their first value.
- **`image_mode` = `one answer per image`**: an image batch is asked the prompt once per image.
- **`variations`**: several answers to the same prompt, variation *n* drawn with `seed + n`.

They multiply: 4 prompts with 3 variations are 12 answers. Both outputs are lists with one entry per answer, in
the order prompt, then image, then variation, so a node after this one runs once per answer.

| Input | Description |
|---|---|
| `clip` | A CLIP holding a language model, such as `qwen3vl_4b` from **Load CLIP** with type `krea2`. |
| `prompt` | What to ask. Wire a list to ask several things at once. |
| `max_length` | The most tokens to write per answer. A token is about three quarters of a word. 1 to 32768, default `512`. |
| `sampling` | `on` (default) draws each token at random within the limits below. `off` always takes the likeliest token. |
| `temperature`, `top_k`, `top_p`, `min_p` | The sampling limits, as in Generate Text. Defaults `0.7`, `64`, `0.95` and `0.05`. Read only with `sampling` on. |
| `repetition_penalty`, `presence_penalty` | Make tokens an answer already used less likely. Each answer counts its own tokens. Defaults `1.05` and `0`. `1.0` turns the repetition penalty off and `0` the presence penalty; a repetition penalty of `0` is an error. |
| `seed` | The same seed, settings and batch write the same text. A list of seeds asks the prompt once per seed. |
| `variations` | Answers per prompt, 1 to 64, default `1`. Needs `sampling` on: with it off every variation would be the same text, so one is written. |
| `batch_size` | The most answers decoded at once, 1 to 64, default `8`. More answers than this are written in several passes. |
| `image` (optional) | A picture to ask about, for a model that reads images. |
| `image_mode` (optional) | What an image batch means: `all images in one prompt` (default, as Generate Text) or `one answer per image`. |
| `video`, `audio` (optional) | Video frames as an image batch, or sound, for a model that takes them. |
| `thinking` (optional) | Lets a model that reasons think before it answers. Default `off`. |
| `use_default_template` (optional) | Wraps the prompt in the model's own chat template and system prompt. Default on. An advanced input. |
| `mtp` (optional) | Multi-token prediction, for a checkpoint that carries those heads. Default `auto`. An advanced input. |
| `system_prompt` (optional) | Replaces the system prompt in the model's chat template. It is an input socket only (connect a text node); there is no box to type in. Read only with `use_default_template` on. |

**Outputs:** `generated_text` and `thinking` (what a reasoning model thought before answering, empty otherwise).

After a run the node shows a status line (answers, tokens, tokens per second and anything worth knowing) and
the answers themselves.

In Nodes 2.0, click **Show advanced inputs** on the node to see `use_default_template` and `mtp`.

<details>
<summary>Speed of several answers at once</summary>

One decode step reads the model's weights from VRAM, and that costs almost the same for many answers as for one. With
Qwen3-VL 4B int8 on an RTX 4060 Ti, 200 tokens per answer:

| Answers at once | Tokens per second, all answers together |
|---|---|
| 1 | about 45 |
| 8 | about 320 |
| 32 | about 1,050 |

</details>

<details>
<summary>How it decodes</summary>

- The node switches the model onto ComfyUI's fixed-cache, graph-captured decode for the run, as
  [WAS Node Suite](https://github.com/WASasquatch/was-node-suite-comfyui)'s Fast Generate Text does, and puts the model back
  afterwards.
- ComfyUI already uses that decode for Qwen3-VL. For models it leaves on the plain decode the difference is large: Qwen3 8B
  int8 on an RTX 4060 Ti wrote about 2.4 tokens/s with Generate Text and about 20 with this node.
- Prompts of different lengths share a batch. Text-only prompts are padded and masked; prompts with images
  share a batch when their images have the same size and their texts the same number of tokens.
- The image of a prompt (or its video or sound) is encoded once for all its variations (not with the Gemma 3 text
  encoder of LTX-2, see the limits below).

</details>

<details>
<summary>Seeds, and writing one answer again</summary>

- Each answer draws its random numbers from its own seed, whichever batch it lands in.
- A batch still changes the rounding of the model's arithmetic a little, so an answer written in a batch can differ from the
  same prompt and seed in another batch, usually after the first ten to fifty tokens.
- A run that writes a single answer writes exactly what Generate Text writes for that seed on the same decode.
- That single answer is drawn in another way than the answers of a larger run, so `seed + n` with `variations` at `1` gives
  a different text from variation *n*.
- **To write one variation again**, set the seed to `seed + n` and `variations` to `2`, and take the first answer. The first
  variation has *n* = 0, so the fourth is `seed + 3`.
- A model that runs one answer at a time (see *Limits*) writes the same text either way.

</details>

<details>
<summary>VRAM and batch size</summary>

- The key/value cache of a batch takes VRAM for every answer's `max_length`, whether or not the answers get that long: about
  150 KB per token and answer for a 4B model. Keep `max_length` near what you need when you write many answers at once.
- The node cuts the batch to what fits in free VRAM, and halves a batch that still runs out.
- A model that does not fit in VRAM writes very slowly, because the missing weights are read from RAM again for
  every token: Qwen3-VL 8B int8 fell from 28 tokens/s to 0.6 when 5 GB of it had no room. Batching helps there
  too, since every answer in the batch shares that cost.

</details>

<details>
<summary>Limits</summary>

Some models run one answer at a time, and the status line says so:

- **Qwen 3.5** (Qwen Image 2.1 prompt enhancers, with or without a multi-token-prediction head), which writes through its
  own decoder.
- **Gemma 4**, whose decoder takes inputs that cannot be stacked. Untested.
- **The Gemma 3 text encoder of LTX-2**, because its CLIP keeps the model where this node does not look for it. Untested.

Other limits:

- What a model does not take is left out, and the status line says so (`image not used`). Qwen3-VL takes images but no
  video, for example.
- With `use_default_template` off, a prompt for Qwen3-VL has to hold the image tokens itself for the image to be used.
- If the CLIP was already loaded for encoding before this node first ran, the node loads a second copy of the model for
  writing, which takes that much more RAM while both are in use, and says so in the status line. ComfyUI has then laid the
  weights out in a way the graph decode cannot use (switching it on in place makes the model write garbage, so the node
  never does that). Qwen3-VL is not affected.
- Needs an NVIDIA GPU and ComfyUI's dynamic VRAM for the graph decode. Without them, or with
  `--disable-cuda-graphs`, the node still batches where it can and the status line names the decode that ran.
- Tested on Linux (WSL2) with ComfyUI 0.45.0 and PyTorch 2.15 on an RTX 4060 Ti, with Qwen3-VL 4B and 8B and
  Qwen3 8B, all int8.

</details>

## RulZ Claude Vision

`RulZClaudeVision`: asks Claude about an image (or several) through the Anthropic API, using the official `anthropic`
Python package. It sends an optional image or image batch, a system prompt and a prompt, and returns Claude's reply and a
summary of its thinking. You pick the model and how hard it thinks.

**This node costs money:** every request it sends is billed to your Anthropic account (an answer from the cache costs
nothing).

| Input | Description |
|---|---|
| `model` | Which Claude model answers. Default `claude-opus-5-5`. |
| `thinking` | `off`, `low`, `medium`, `high`, `xhigh` or `max`. Default `medium`. Sent the way each model accepts it; see below. |
| `system_prompt` | Standing instructions for Claude. Can stay empty. |
| `prompt` | What to ask. Wire a list to ask several things, one answer each. |
| `max_tokens` | The most tokens Claude may write, thinking included. 1 to 128000, default `16000`. |
| `seed` | Not sent to Claude, which has no seed. It only lets you force the node to run again. Its `control after generate` starts on `randomize`, so every run sends a new request and is billed; set it to `fixed` to keep the answer you have while nothing else changes. |
| `image` (optional) | A picture or an image batch to ask about. Up to 100 images per request. |
| `image_mode` (optional) | `all images in one request`, or `one answer per image`, which asks the prompt once per image. |
| `api_key` (optional) | Your API key. See the warning below. |
| `cache` (optional) | `off` (default), `read and write` or `refresh`. Keeps answers on disk so an identical request is not sent again; see [Answer cache](#answer-cache). |

**Outputs:** `text` and `thinking` (a summary of what Claude thought, empty when thinking is off). Both are lists with one
entry per request, so a node after this one runs once per answer.

After a run the node shows the answers and a status line with the model that answered, the effort, the tokens used and any
note, so no preview node is needed.

**API key.** The node looks in this order and uses the first it finds:

1. the `api_key` input;
2. the `ANTHROPIC_API_KEY` environment variable;
3. the first line of `anthropic_api_key.txt` in this node pack's folder, `custom_nodes/ComfyUI-RulZnodes` (the file is git-ignored);
4. whatever the Anthropic SDK finds itself: `ANTHROPIC_AUTH_TOKEN`, or a profile from `ant auth login`.

> **Warning:** a key typed into `api_key` is saved in the workflow file and in the metadata of every PNG that
> ComfyUI saves, so anyone you share those with gets your key. Use the environment variable or the key file instead.

<details>
<summary>The model list</summary>

- The list is fetched from your account once per ComfyUI run, in the background when ComfyUI starts, when a key is set in the
  environment variable or the key file. Without a key, or while the list has not come, a built-in list is shown.
- A failed fetch is tried again by the first page load. After that, a page load at least five minutes later starts a new one
  in the background; reload once more (or press **R**) a few seconds after that to see the list.
- A workflow saved with a model that is not in the list still runs.

</details>

<details>
<summary>Thinking by model</summary>

**Thinking by model.** The status line shows the effort used, or *thinking off*. The API rejects some combinations, so the node adjusts the request and says so in the status line:

| Model | `off` | Other levels |
|---|---|---|
| Opus 5.6 and 5.5, Sonnet 5.6, Fable 5.x, Mythos | Cannot be turned off: runs at `low` | Adaptive thinking at that effort |
| Sonnet 5.5 | Thinking between tool calls only, at `low` | Adaptive thinking at that effort |
| Haiku 5.5, Opus 5 | Thinking disabled | Adaptive thinking at that effort |
| Opus 4.8 and 4.7, Sonnet 5 | Thinking disabled | Adaptive thinking at that effort |
| Opus 4.6, Sonnet 4.6 | Thinking disabled | Adaptive; `xhigh` is lowered to `high` |
| Haiku 4.5 and older | No thinking | A token budget instead of an effort: 2048 tokens for `low`, 8000 for `medium`, 16000 for `high` and 32000 for both `xhigh` and `max` |
| Any newer model | As Opus 5.5 | As Opus 5.5 |

- The thinking summary is requested with `display: summarized`, otherwise the API returns none. Temperature and the other
  sampling settings are not sent.
- When the token budget does not fit in `max_tokens`, the node raises `max_tokens` to the budget plus 4096, and the status
  line says so.
- Haiku 4.5 writes at most 64000 tokens, so a higher `max_tokens` is lowered to that.

</details>

<details>
<summary>Images and request size</summary>

- Images are sent as PNG. An image over 8000 pixels on an edge is scaled down to fit, and one whose PNG is over 5 MB is
  sent as JPEG and, if still too big, shrunk until it fits. Alpha is dropped.
- In a request of more than 20 images, each one is scaled to at most 3000 pixels on an edge, the API's smaller limit for such
  requests.
- Claude takes at most 128 MB in one request. When the images of a request are bigger together, they are sent as JPEG and the
  status line says so; if that is still too big, nothing is sent and an error asks for fewer or smaller images.
- When `image` is connected but the batch holds no image, the prompt is sent alone and the status line says so.

</details>

<details>
<summary>Cancel, errors and refusals</summary>

- The **Cancel** button of ComfyUI stops the node at once, also while Claude is thinking and sends nothing, and closes
  the connection. What Claude did until then can still be billed.
- An answer that is cut off because the connection closes early is an error, not a short answer, and is not cached.
- An empty prompt with no image is an error. A reply cut off at `max_tokens` is returned with a note.
- When one request of a run fails, the error says which one. Set `cache` to `read and write` to keep the answers before it.
- An API key with spaces, line breaks or characters that are not plain ASCII is refused with an error that says so
  (copied keys sometimes carry these), instead of failing later as a network error.
- For Opus 5.6, 5.5 and 5, Sonnet 5.6 and 5.5, Fable 5.x and Mythos 5.1 and 5.2 the node asks the API to re-run a refused
  request on a fallback model, which the API does for some kinds of refusal only. The status line names the model that
  answered when it was not the one you picked.
- A request that is still refused raises an error with Claude's reason.

</details>

## RulZ Grok Vision

`RulZGrokVision`: asks Grok about an image (or several) through the xAI API. It is **RulZ Claude Vision** for Grok, with the
same inputs and outputs: an optional image or image batch, a system prompt and a prompt go in, and Grok's reply comes back
with, when the model shows it, a summary of its thinking. It needs no extra Python package.

**This node costs money:** every request it sends is billed to your xAI account (an answer from the cache costs nothing).

| Input | Description |
|---|---|
| `model` | Which Grok model answers. Default `grok-4.7`. |
| `thinking` | `off`, `low`, `medium`, `high`, `xhigh` or `max`. Default `medium`. Sent the way each model accepts it; see below. |
| `system_prompt` | Standing instructions for Grok. Can stay empty. |
| `prompt` | What to ask. Wire a list to ask several things, one answer each. |
| `max_tokens` | The most tokens Grok may write in its answer. 1 to 128000, default `16000`. Unlike on the Claude node, thinking is not counted. It is still billed, so use `thinking` to limit it. |
| `seed` | Not sent to Grok. It only lets you force the node to run again. Its `control after generate` starts on `randomize`, so every run sends a new request and is billed; set it to `fixed` to keep the answer you have while nothing else changes. |
| `image` (optional) | A picture or an image batch to ask about. Up to 100 images per request. |
| `image_mode` (optional) | `all images in one request`, or `one answer per image`, which asks the prompt once per image. |
| `api_key` (optional) | Your API key. See the warning below. |
| `cache` (optional) | `off` (default), `read and write` or `refresh`. Keeps answers on disk so an identical request is not sent again; see [Answer cache](#answer-cache). |

**Outputs:** `text` and `thinking` (a summary of what Grok thought, empty when the model shows none; xAI documents it for
Grok 4.7). Both are lists with one entry per request, so a node after this one runs once per answer.

After a run the node shows the answers and a status line with the model that answered, the thinking level in effect, the
tokens used, the cost in dollars and any note, so no preview node is needed.

**API key.** The node looks in this order and uses the first it finds:

1. the `api_key` input;
2. the `XAI_API_KEY` environment variable;
3. the first line of `xai_api_key.txt` in this node pack's folder, `custom_nodes/ComfyUI-RulZnodes` (the file is git-ignored).

Without a key the node stops with an error before anything is sent. Create a key at
[console.x.ai](https://console.x.ai).

> **Warning:** a key typed into `api_key` is saved in the workflow file and in the metadata of every PNG that
> ComfyUI saves, so anyone you share those with gets your key. Use the environment variable or the key file instead.

<details>
<summary>The model list</summary>

- The list is fetched from your account in the background when a key is set (environment variable or key file), from when
  ComfyUI starts. Until it is there, and without a key, a built-in list is shown.
- A workflow saved with a model that is not in the list still runs.

</details>

<details>
<summary>Thinking by model</summary>

**Thinking by model.** When the node has to change the level, the status line says so. When the model list came from
your account, the levels it gives for a model are used instead of this table:

| Model | `off` | Other levels |
|---|---|---|
| Grok 4.7, 4.6 and any newer model | Cannot be turned off: runs at `low` | As set; `max` is lowered to `xhigh` |
| Grok 4.5 | Cannot be turned off: runs at `low` | As set; `xhigh` and `max` are lowered to `high` |
| Grok 4.3 | Thinking off | As set; `max` is lowered to `xhigh` |
| Grok 4.20 multi-agent | Runs at `low` | The level sets how many agents work on the answer, all of them billed; `max` is lowered to `xhigh` |
| Grok 4.20 reasoning, and models older than 4.20 | Not sent: the model decides | Not sent: the model decides |
| Grok 4.20 non-reasoning | No thinking | No thinking |

</details>

<details>
<summary>Images</summary>

- Images are sent as PNG. An image over 8000 pixels on an edge is scaled down to fit, and one whose PNG is over 5 MB is
  sent as JPEG and, if still too big, shrunk until it fits. Alpha is dropped.
- An image smaller than xAI takes (8 pixels per edge, 512 pixels in all) is enlarged.

</details>

<details>
<summary>Cancel, retries and errors</summary>

- The request is streamed, so the **Cancel** button of ComfyUI stops the node at once and ends the connection, also
  while it waits for Grok to start. What Grok wrote until then may still be billed.
- A request is tried again, up to twice, only when xAI answers 408, 429, 502 or 503 before any text arrives.
- When a rate limit (429) lasts longer than about a minute, the node stops at once and the error says when to run again.
- After a lost connection it is not tried again, because the request may already have been billed.
- When nothing of an answer arrives for 15 minutes, the node gives up with an error.
- An empty prompt with no image is an error. A connected image batch that holds no image counts as no image, and the status
  line says so.
- A reply cut off at `max_tokens` is returned with a note. A request that Grok declines raises an error with its reason.

</details>

<details>
<summary>Privacy</summary>

- Requests are sent with `store: false`, so xAI does not keep them for later retrieval (otherwise it does for 30
  days).

</details>

## RulZ OpenRouter Vision

`RulZOpenRouterVision`: asks any model on [OpenRouter](https://openrouter.ai/models) about an image (or several). It is the
sibling of **RulZ Claude Vision** for the hundreds of models OpenRouter offers: Claude, Gemini, GPT, Grok, Qwen, Gemma and
more, through one key. It sends an optional image or image batch, a system prompt and a prompt, and returns the model's reply
and, when the model shows it, a summary of its thinking.

**This node costs money:** every request it sends is billed to your OpenRouter account, except requests to free models (ids
ending in `:free`). An answer from the cache costs nothing.

| Input | Description |
|---|---|
| `model` | Which model answers. The list holds the models that take images and answer in text. Default `~openai/gpt-mini-latest`. |
| `thinking` | `off`, `low`, `medium`, `high`, `xhigh` or `max`. Default `medium`. Sent the way each model accepts it; see below. |
| `system_prompt` | Standing instructions for the model. Can stay empty. |
| `prompt` | What to ask. Wire a list to ask several things, one answer each. |
| `max_tokens` | The most tokens the model may write, thinking included. 1 to 128000, default `16000`. OpenRouter holds back credit for all of it, so lower it on a small balance. |
| `temperature` | `-1` (the default) sends nothing and the model uses its own setting. Otherwise 0 to 2. |
| `seed` | Sent to models that take a seed, lowered to 31 bits. It makes their answers repeatable, not guaranteed identical. It also lets you force the node to run again. Its `control after generate` starts on `randomize`, so every run sends a new request and is billed; set it to `fixed` to keep the answer you have while nothing else changes. |
| `image` (optional) | A picture or an image batch to ask about. Up to 100 images per request. |
| `image_mode` (optional) | `all images in one request`, or `one answer per image`, which asks the prompt once per image. |
| `data_policy` (optional) | Which providers OpenRouter may use for your prompt and images; see below. Default `no training on data`. |
| `api_key` (optional) | Your API key. See the warning below. |
| `cache` (optional) | `off` (default), `read and write` or `refresh`. Keeps answers on disk so an identical request is not sent again; see [Answer cache](#answer-cache). |

**Outputs:** `text` and `thinking` (what the model showed of its thinking, empty when it shows none). Both are lists with one
entry per request, so a node after this one runs once per answer.

After a run the node shows the answers and a status line, so no preview node is needed. The line has the model that answered
(and the one you asked for, when they differ), the provider, the thinking level in effect, the tokens used, the cost in
dollars and any note.

**API key.** The node looks in this order and uses the first it finds:

1. the `api_key` input;
2. the `OPENROUTER_API_KEY` environment variable;
3. the first line of `openrouter_api_key.txt` in this node pack's folder, `custom_nodes/ComfyUI-RulZnodes` (the file is git-ignored).

Without a key the node stops with an error before anything is sent. Create a key at
[openrouter.ai/keys](https://openrouter.ai/keys).

> **Warning:** a key typed into `api_key` is saved in the workflow file and in the metadata of every PNG that
> ComfyUI saves, so anyone you share those with gets your key. Use the environment variable or the key file instead.

**Data policy.** The stricter the setting, the fewer providers a model has.

| `data_policy` | Providers OpenRouter may use |
|---|---|
| `any provider` | Any; nothing extra is sent. |
| `no training on data` (default) | Only providers that do not train on your data. |
| `zero data retention` | Only providers that keep nothing. |

Some models then have no provider left: the request fails with a "no provider" error that says to try `any provider`.

<details>
<summary>The model list</summary>

- The list is fetched from openrouter.ai, without a key and without any information about you, when ComfyUI starts. The full
  list is on [openrouter.ai/models](https://openrouter.ai/models).
- When it has not arrived after about two seconds, the page shows a built-in list; a list that comes later shows up the next
  time you refresh the node list (**R**). A failed fetch is tried again at most every five minutes in the background.
- The list is not refreshed during a ComfyUI run once it is in.
- It leaves out batch-priced `:batch` entries and models that output images, audio or video.
- It also holds what each model accepts (temperature, seed, thinking levels, the most tokens it writes), and the node leaves
  out what a model does not accept and says so in the status line. A run still works when the list could not be fetched, only
  without that knowledge.
- A workflow saved with a model that is not in the list still runs.

</details>

<details>
<summary>Thinking levels</summary>

OpenRouter reports for each model which thinking levels it accepts, and the node sends only those. When it has to bend a
setting, the status line says so:

- A model with no thinking gets no thinking setting, and a note when you asked for a level above `off`.
- `off` is sent as such where the model allows it. Where thinking cannot be turned off, the node uses the lowest level
  the model accepts and says so.
- A level the model does not accept is replaced by the nearest one it does (the lower one when two are equally near).
- A router such as `openrouter/auto` chooses the model that answers, and that model decides whether it thinks.
- A model that is not in the list gets the level as you set it.

</details>

<details>
<summary>Images</summary>

- Images are sent as PNG. An image over 8000 pixels on an edge is scaled down to fit, and one whose PNG is over 5 MB is
  sent as JPEG and, if still too big, shrunk until it fits. Alpha is dropped.
- Sending an image to a model that OpenRouter lists as text-only is an error before anything is sent.

</details>

<details>
<summary>Cancel, retries and rate limits</summary>

- The request is streamed, so the **Cancel** button of ComfyUI stops the node at once and ends the connection, also
  while it waits for the model to start. Whether the provider then stops generating, and stops billing, depends on the
  provider.
- A request is tried again, up to twice, only when OpenRouter answers 408, 429, 502 or 503 before any text arrives. After a
  lost connection it is not tried again, because the request may already have been billed.
- When no data at all arrives for 5 minutes, or nothing of an answer for 15, the node gives up with an error.
- OpenRouter lets you send only a few requests per minute to a free model. A run with more prompts or images than that waits
  up to a minute until the limit ends and then goes on. When the limit lasts longer (the daily limit, for example), the node
  stops at once and the error says when to run again.

</details>

<details>
<summary>Empty, cut off and declined answers</summary>

- An empty prompt with no image is an error. A connected image batch that holds no image counts as no image, and the status
  line says so.
- A reply cut off at `max_tokens` is returned with a note, and when thinking used up all the tokens and no text is left, the
  note says so.
- A model that declines the request raises an error with its reason.

</details>

## RulZ LLM Suite Vision

`RulZLLMSuiteVision`: asks the model that is already loaded in **RulZ LLM Suite** about an image (or several). It is the
sibling of **RulZ Claude Vision** and **RulZ OpenRouter Vision** for a model that runs on your own PC, so it costs nothing per
run.

It sends an optional image or image batch, a system prompt and a prompt to LLM Suite's local API server and returns the
model's reply and, when the model shows it, its thinking. The idea: keep a model loaded in LLM Suite on one GPU and ask it from
ComfyUI while ComfyUI renders on the other, without the model being reloaded.

**This node never loads a model.** Load one in LLM Suite first; when there is none to use, the node stops with an error and
sends no request.

> **Rented computers:** LLM Suite can also run a model on a rented cloud computer. If you pick such a model by name, your
> prompt and images go to that computer, and its rental is not free. `loaded model` never picks one.

| Input | Description |
|---|---|
| `model` | `loaded model` (the default) or the name of a model; see below. A workflow saved with a name that is not in the list still runs. |
| `thinking` | `model default`, `off`, `on`, `low`, `medium` or `high`; see below. Default `model default`. |
| `system_prompt` | Standing instructions for the model. Can stay empty. |
| `prompt` | What to ask. Wire a list to ask several things, one answer each. |
| `max_tokens` | The most tokens the model may write, thinking included. 1 to 131072, default `16000`. |
| `temperature` | `-1` (the default) sends nothing and the model uses its own setting. Otherwise 0 to 2. |
| `seed` | Sent to the model, lowered to 31 bits. It makes answers repeatable, not guaranteed identical. It also lets you force the node to run again. |
| `image` (optional) | A picture or an image batch to ask about. Up to 100 images per request. Needs a vision model; see below. |
| `image_mode` (optional) | `all images in one request`, or `one answer per image`, which asks the prompt once per image. |
| `server_url` (optional) | Leave it empty for `http://127.0.0.1:1234`, or for the address in `RULZ_LLM_SUITE_URL` when that is set. No other address is used; see **Server address** below. |
| `api_key` (optional) | The API key of LLM Suite's API server, only needed when you set one there. See the warning below. |
| `cache` (optional) | `off` (default), `read and write` or `refresh`. Keeps answers on disk so an identical request is not sent again; see [Answer cache](#answer-cache). |

**Outputs:** `text` and `thinking` (what the model showed of its thinking, empty when it shows none). Both are lists with one
entry per request, so a node after this one runs once per answer.

After a run the node shows the answers and a status line, so no preview node is needed. The line has the model that answered,
the thinking setting sent, the tokens in and out, the speed in tokens per second, where the model runs and any note.

**Images** need a vision model, loaded in LLM Suite with its mmproj file (the vision projector). When LLM Suite says the loaded
model has none, the node stops before sending anything and says so.

**API key.** Only needed when LLM Suite's API server has one. The node looks in this order and uses the first it finds:

1. the `api_key` input;
2. the `RULZ_LLM_SUITE_API_KEY` environment variable;
3. the first line of `llm_suite_api_key.txt` in this node pack's folder, `custom_nodes/ComfyUI-RulZnodes` (the file is git-ignored);
4. none: no key is sent.

> **Warning:** a key typed into `api_key` is saved in the workflow file and in the metadata of every PNG that
> ComfyUI saves, so anyone you share those with gets your key. Use the environment variable or the key file instead.

<details>
<summary>Which model answers</summary>

- `loaded model` uses the one local model that is loaded in LLM Suite. It is an error when no model is loaded, and when more
  than one is: the message lists them, so pick one by name.
- A model on a rented cloud computer is skipped by `loaded model`, but you can pick it by name.
- A name picks the model whose id (or library path) is exactly that, and only when it is loaded.
- OpenRouter models that LLM Suite lists are never used: they cost money, and **RulZ OpenRouter Vision** is for them.
- With `loaded model`, the node asks again when you load another model in LLM Suite, even if nothing in the workflow changed.
  ComfyUI checks that each time you queue the workflow. When LLM Suite is closed or has no model loaded, the node keeps the
  answer it has.

**How it avoids loading one:** LLM Suite loads a model when a request names none, or names one that is not loaded. So before
each run the node reads the list of models from LLM Suite and names only a model that is listed as loaded, by its exact library
path, which LLM Suite matches before anything else.

</details>

<details>
<summary>The model dropdown</summary>

- The dropdown lists the local models LLM Suite knows when ComfyUI loads the node list, and is read again when it is older than
  about 10 seconds, so a model you load later shows up.
- When LLM Suite is not running, the list is just `loaded model`.
- ComfyUI never waits for an LLM Suite that was off at the last read: the list is fetched in the background and shows up the
  next time you refresh the node list (**R**) or reload the page.

</details>

<details>
<summary>Thinking</summary>

| `thinking` | What is sent |
|---|---|
| `model default` | Nothing. |
| `off`, `on` | Turns the model's thinking switch off or on. |
| `low`, `medium`, `high` | Turns it on and also sets the effort. |

- Not every model has thinking or effort levels: a chat template without the switch ignores the setting. The status line shows
  what was sent.
- Thinking that a model writes into its answer between `<think>` tags goes to the `thinking` output, also when it was cut off
  before the closing tag.

</details>

<details>
<summary>Which GPU the model runs on</summary>

- The GPU a model runs on is set in LLM Suite, in the load settings under **GPUs**: choose the card ComfyUI does not render on.
- The node reads those settings and shows in the status line which card the model is on (or that it is on the CPU, on a rental,
  or split over several cards), and adds "same GPU as ComfyUI" when it is the card ComfyUI uses.
- This is a best-effort note: it never stops a run.

</details>

<details>
<summary>Server address, and LLM Suite on another PC</summary>

- The default is `http://127.0.0.1:1234`. ComfyUI in WSL with mirrored networking reaches LLM Suite on Windows there too.
- For an LLM Suite on another PC or port, set the `RULZ_LLM_SUITE_URL` environment variable to its address, for example
  `http://192.168.1.20:1234`, restart ComfyUI and leave `server_url` empty. On another PC, LLM Suite's API server must also
  listen on the network, and should have an API key.
- The node only uses `http://127.0.0.1:1234` and the address in `RULZ_LLM_SUITE_URL`. Any other `server_url` is an error and
  nothing is sent: a workflow from someone else could otherwise send your prompts, images and key to its own server.
- The node ignores proxy settings: a call to your own PC never goes through a proxy.

</details>

<details>
<summary>Image size</summary>

- Images are sent as PNG. An image over 8000 pixels on an edge is scaled down to fit, and one whose PNG is over 5 MB is
  sent as JPEG and, if still too big, shrunk until it fits. Alpha is dropped.
- LLM Suite takes requests up to 64 MiB: with many large images, send fewer or use `one answer per image`.

</details>

<details>
<summary>Cancel, errors and limits</summary>

- The request is streamed, so the **Cancel** button of ComfyUI stops the node at once and ends the connection. LLM Suite then
  stops as well, also when it was still reading the prompt and the images.
- A request is never tried again, because a retry could make LLM Suite load a model.
- When LLM Suite sends no data at all for 10 minutes, or nothing but keep-alive signals for 30, the node gives up with an
  error.
- There is one small gap: when you unload the model between the node's check and its request, LLM Suite would load
  it again. Nothing in LLM Suite's API can forbid that.
- When **API server sampling override** is on for a model in LLM Suite, it replaces the `temperature` the node sends.
- A model that LLM Suite's API server loaded itself is unloaded again after the server's idle timeout. This node never
  loads one, and a model you loaded in LLM Suite stays loaded.
- An empty prompt with no image is an error. A connected image batch that holds no image counts as no image, and the status
  line says so.
- A reply cut off at `max_tokens` is returned with a note, and when thinking used up all the tokens and no text is left, the
  note says so.

</details>

## Answer cache

The four Vision nodes (**RulZ Claude Vision**, **RulZ Grok Vision**, **RulZ OpenRouter Vision** and
**RulZ LLM Suite Vision**) can keep their answers on disk. Running a workflow again (after a restart, a crash or a change
further down the graph) then does not ask, or bill, for answers you already have.

| `cache` | What happens |
|---|---|
| `off` (default) | Every request is sent. |
| `read and write` | A request identical to one answered before gets the stored answer and is not sent. New answers are stored. |
| `refresh` | Every request is sent, and its answer replaces the stored one. Use it when you want a fresh answer to the same request. |

**Set the seed's `control after generate` to `fixed`** when you use the cache. It starts on `randomize`, which changes the seed
after every run, so every run is a new request and nothing comes from the cache. This is also true where the seed itself is not
sent to the model.

<details>
<summary>What counts as identical</summary>

- The same node, model, thinking setting, system prompt, prompt, `max_tokens`, `seed` and every image's pixels, plus
  `temperature` and `data_policy` where the node has them.
- For LLM Suite the model is the one actually loaded (its file), so loading another model gives new answers even with
  `loaded model` picked.
- Change the `seed` to get a new answer without leaving `read and write`.
- Each request is looked up on its own: in a run with a list of prompts or **one answer per image**, only the new
  ones are sent.

</details>

<details>
<summary>What is stored, and where</summary>

- Only complete answers are stored: not errors, refusals, cancelled requests, or replies cut off at `max_tokens`
  or without text.
- Answers are kept in `ComfyUI/user/rulznodes/llm_cache`, up to 200 MB; past that the least recently used ones are deleted.
  Delete the folder to empty the cache.
- Each file holds one answer, its thinking and its status line in plain text. The prompts and images are not stored, only a hash
  of the request as the file name, and keys are in neither.

</details>

<details>
<summary>Runs that fail, and runs answered from the cache</summary>

- When one request of a run with several fails, the error says which one. With `read and write`, the finished answers before it
  are in the cache, so running again with the same seed sends only the rest. With `off` they are lost.
- An answer from the cache shows *from cache: nothing sent* at the end of its status line (the rest of the line,
  tokens and cost included, is from when it was first answered).
- When every answer of a run comes from the cache, the node needs no API key for that run.
- LLM Suite Vision is the exception: it asks LLM Suite which model is loaded on every run, so LLM Suite must be running (and its
  API key, if you set one there, is needed) also then.

</details>
