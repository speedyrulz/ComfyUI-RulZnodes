"""RulZ Late LoRA Start: sample the first, noisiest steps without the LoRA and switch it on for the rest.

The first steps set the composition, and a strong LoRA pulls them towards the same few pictures for every seed. The
idea and the default noise level come from "Late Activation" (arXiv 2612.02142), which tested it on Stable Diffusion
3.5 Medium with LoRAs trained on a reward.

    Load Diffusion Model -> LoRA loader(s) -> Late LoRA Start -> (speed LoRA) -> KSampler

The LoRAs to hold back are the weight patches that `model` has and `base_model` does not (all of them when base_model
is not connected), so any loader works that adds patches the ComfyUI way. The node takes them off the model and keeps
them aside. While sampling, at the first step at or below the chosen noise level, they are put back in the places they
came from and ComfyUI loads the model again, the same way it does when a LoRA changes between two runs. The sampler
does not notice: its steps, noise and history go on, and inpainting masks and previews work as always.

Some of a run is made only once, with the weights of its first step: the prompt and references where a model has
layers of its own for them (Flux 3, Anima, MOSS Image), the text keys of Qwen Image 2.1, recorded CUDA graphs. The
switch clears those or makes them again, so the rest of the run is as if it had started with the LoRA on.
"""
import logging
import uuid

import comfy.model_management
import comfy.model_sampling
import comfy.patcher_extension
import comfy.sampler_helpers
import comfy.samplers

try:
    import comfy.memory_management as memory_management
    import comfy.model_prefetch as model_prefetch
except ImportError:  # a ComfyUI from before Dynamic VRAM
    memory_management = model_prefetch = None
try:
    from comfy.configurable import ConfigurableModule
except ImportError:  # a ComfyUI from before LoRAs with a .config part
    ConfigurableModule = ()

KEY = "rulz_late_lora_start"
NAME = "RulZ Late LoRA Start"
START_BY = ["noise level", "steps"]
SLOTS = "prefix_cache"  # Qwen Image 2.1: room for the text and reference keys, made once for the whole run
NEVER = float("-inf")  # the starting sigma of a LoRA that stays off for a whole run


def split_patches(model_patches, base_patches):
    """What `model_patches` has on top of `base_patches`: {key: (position, [patch, ...])}.

    ComfyUI only appends to a weight's patches, so a model made from the base starts with the very same patches.
    Returns None when that is not so."""
    late = {}
    for key, patches in model_patches.items():
        base = base_patches.get(key, [])
        if len(base) > len(patches) or any(a is not b for a, b in zip(base, patches)):
            return None
        if len(patches) > len(base):
            late[key] = (len(base), patches[len(base):])
    if any(base_patches[key] and key not in model_patches for key in base_patches):
        return None
    return late


def split_modules(model_objects, base_objects):
    """The modules a LoRA replaced through its .config keys, which are no weight patches: {name: (module, the one it
    replaced on the base, or None)}."""
    return {name: (module, base_objects.get(name)) for name, module in model_objects.items()
            if isinstance(module, ConfigurableModule) and base_objects.get(name) is not module}


def merge_patches(patches, stages, active):
    """A copy of `patches` with the held-back patches of the `active` stages in the places they were taken from. The
    order matters: an OFT part rotates what came before it, and a model merge scales it."""
    merged = {key: [(None, patch) for patch in value] for key, value in patches.items()}
    for stage in reversed(stages):  # the last node first: a place counts from the list that node was given
        for key, (at, held) in stage.patches.items():
            merged.setdefault(key, [])[at:at] = [(stage, patch) for patch in held]
    merged = {key: [patch for stage, patch in value if stage is None or stage in active]
              for key, value in merged.items()}
    return {key: value for key, value in merged.items() if value or key in patches}


def level_of(model_sampling, sigma):
    """0 (clean) to 1 (only noise). Flow models use that scale already; for the others (SDXL, SD 1.5) it is the level
    with the same signal to noise ratio."""
    return sigma if isinstance(model_sampling, comfy.model_sampling.CONST) else sigma / (1.0 + sigma)


class Stage:
    """The LoRAs one node holds back, and when they start."""

    def __init__(self, patches, start_by, level, steps, modules=None):
        self.patches = patches
        self.modules = modules or {}
        self.start_by = start_by
        self.level = level
        self.steps = steps
        self.id = uuid.uuid4().hex

    def first_step(self, sigmas, levels):
        """The index of the first step that has the LoRA; the number of steps when none has."""
        total = len(sigmas) - 1
        if not sigmas[0] > sigmas[-1]:  # a schedule that adds noise (unsampling): nothing to hold back
            return 0
        if self.start_by == "steps":
            return min(self.steps, total)
        return next((i for i in range(total) if levels[i] <= self.level + 1e-6), total)


def copy_conds(conds):
    return {key: [cond.copy() for cond in group] for key, group in conds.items()}


class Run:
    """One sampling run: which stage starts at which sigma, and which have started."""

    def __init__(self, patcher, conds, noise_shape, starts, options):
        self.patcher = patcher
        self.conds = copy_conds(conds)
        self.noise_shape = noise_shape
        self.starts = starts  # [(stage, sigma)], in the order of the nodes
        self.active = [stage for stage, sigma in starts if sigma is None]
        self.inputs = None  # what ComfyUI prepares the conds with, known once the sampler starts
        self.options = options

    @property
    def stages(self):
        return [stage for stage, _ in self.starts]

    @property
    def switches(self):
        return any(sigma not in (None, NEVER) for _, sigma in self.starts)

    def due(self, sigma):
        return [stage for stage, start in self.starts if stage in self.active or sigma <= start]


def _with_stages(patcher, stages, active):
    """A clone of `patcher`, which has the LoRAs of all `stages` taken off, with those of the `active` ones on."""
    with patcher.use_ejected():  # a clone copies the 'injected' mark, and this one is not
        full = patcher.clone()
    full.patches = merge_patches(patcher.patches, stages, active)
    for stage in reversed(active):
        for name, (module, replaced) in stage.modules.items():
            if full.object_patches.get(name) is replaced:  # otherwise a LoRA after the node has set it, and wins
                full.object_patches[name] = module
    # The same LoRAs on the same model keep one id, so ComfyUI does not load them again when they are still loaded.
    full.patches_uuid = uuid.uuid5(patcher.patches_uuid, " ".join(stage.id for stage in active))
    return full


def _forget_model_cache(patcher):
    """HiDream O1 keeps the prompt's keys on the model itself, and nothing drops them when the weights change."""
    clear = getattr(getattr(patcher.model, "diffusion_model", None), "clear_kv_cache", None)
    if clear is not None:
        clear()


def _forget_step_caches(conds):
    """Drop what ComfyUI keeps from step to step and made with the weights before the switch."""
    if getattr(memory_management, "aimdo_enabled", False):
        # As after every node (execution.py). A recorded CUDA graph would go on with the old weights.
        model_prefetch.cleanup_prefetch_queues()
        comfy.model_management.reset_cast_buffers()
    for group in conds.values():
        for cond in group:
            # The rest is made again. With many references it is large (MOSS Image), so it goes before the load.
            cond["model_conds"] = {key: value for key, value in cond.get("model_conds", {}).items() if key == SLOTS}
            for slot in getattr(cond["model_conds"].get(SLOTS), "cond", {}).values():
                slot.key = None  # one without a key is filled anew


def _prepare_conds_again(guider, run):
    """What ComfyUI does with the conds at the start of a run, on the weights that are loaded now. Some models run
    layers here (the prompt of Flux 3 and Anima, the references of MOSS Image), a Flux control LoRA decides here whether
    there is a control image, and a Control-LoRA copies the model's weights."""
    noise, latent_image, denoise_mask, seed = run.inputs
    # It also winds the strength schedules of LoRAs on a prompt (hooks) back to their start: leave them where they are.
    schedules = {id(hook.hook_keyframe): hook.hook_keyframe for group in run.conds.values() for cond in group
                 for hook in getattr(cond.get("hooks"), "hooks", ())}.values()
    places = [dict(vars(schedule)) for schedule in schedules]
    conds = comfy.samplers.process_conds(guider.inner_model, noise, copy_conds(run.conds), run.patcher.load_device,
                                         latent_image, denoise_mask, seed, **run.options)
    for schedule, place in zip(schedules, places):
        vars(schedule).update(place)
    for key, group in conds.items():
        for old, new in zip(guider.conds.get(key, ()), group):
            if SLOTS in old["model_conds"]:
                new["model_conds"][SLOTS] = old["model_conds"][SLOTS]
    guider.conds = conds


class LateStart:
    """The sampling wrappers of a model with LoRAs held back."""

    def __init__(self, stages):
        self.stages = stages
        self.running = 0

    def add_to(self, model):
        kinds, on_pre_run = comfy.patcher_extension.WrappersMP, comfy.patcher_extension.CallbacksMP.ON_PRE_RUN
        model.set_attachments(KEY, self)
        for kind, wrapper in ((kinds.OUTER_SAMPLE, self.outer_sample), (kinds.SAMPLER_SAMPLE, self.sampler_sample),
                              (kinds.PREDICT_NOISE, self.predict_noise)):
            model.remove_wrappers_with_key(kind, KEY)
            model.add_wrapper_with_key(kind, KEY, wrapper)
        model.remove_callbacks_with_key(on_pre_run, KEY)
        model.add_callback_with_key(on_pre_run, KEY, self.pre_run)

    def pre_run(self, patcher):
        """A run that goes past the wrappers, as that of Dual Model CFG Guider's second model, never gets the LoRA."""
        if not self.running:
            raise ValueError(f"{NAME}: this model is sampled in a way that would leave its LoRA off for every step. "
                             "Dual Model CFG Guider does that. Use CFG Guider or KSampler.")

    def outer_sample(self, executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
        guider = executor.class_obj
        inner = executor.wrappers[executor.idx + 1:]
        if inner:  # those of nodes after this one. They may change the conds or sample several times, so they go first.
            return executor.new_class_executor(executor.original, guider, inner + [self.outer_sample]).execute(
                noise, latent_image, sampler, sigmas, *args, **kwargs)
        patcher = guider.model_patcher
        if getattr(guider, "uncond_model_patcher", None) is not None:
            raise ValueError(f"{NAME} does not work with Dual Model CFG Guider. Use CFG Guider or KSampler.")
        # An older ComfyUI has no latent_shapes, neither here nor for process_conds.
        options = {key: value for key, value in kwargs.items() if key == "latent_shapes"}
        run = Run(patcher, guider.conds, noise.shape, self._starts(patcher, sigmas), options)
        if run.switches:
            self._check_can_switch(guider, sampler)
        _forget_model_cache(patcher)
        guider.rulz_late_lora_run = run
        self.running += 1
        try:
            if run.active:
                guider.model_patcher = _with_stages(patcher, run.stages, run.active)
            return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
        finally:
            guider.model_patcher = patcher
            del guider.rulz_late_lora_run
            self.running -= 1

    @staticmethod
    def sampler_sample(executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
                       *args, **kwargs):
        run = getattr(guider, "rulz_late_lora_run", None)
        if run is not None:
            run.inputs = (noise, latent_image, denoise_mask, extra_args.get("seed"))
        return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, *args, **kwargs)

    def predict_noise(self, executor, x, timestep, *args, **kwargs):
        guider = executor.class_obj
        run = getattr(guider, "rulz_late_lora_run", None)
        if run is not None and len(run.active) < len(run.starts):
            due = run.due(float(timestep.max()))
            if len(due) > len(run.active):
                self._switch(guider, run, due)
        return executor(x, timestep, *args, **kwargs)

    def _starts(self, patcher, sigmas):
        """At which sigma each stage starts: None is from the first step."""
        sigmas = [float(s) for s in sigmas]
        sampling = patcher.get_model_object("model_sampling")
        levels = [level_of(sampling, s) for s in sigmas]
        total = len(sigmas) - 1
        starts = []
        for stage in self.stages:
            first = stage.first_step(sigmas, levels)
            if first <= 0:
                sigma = None  # on from the start
                logging.info("[RulZnodes] Late LoRA Start: the LoRA is on from the first step (this run starts at "
                             "noise level %.3f).", levels[0])
            elif first >= total:
                sigma = NEVER
                # Normal for the first of two samplers that share the steps, a mistake when this run ends the picture.
                logging.log(logging.INFO if levels[-1] > 0 else logging.WARNING,
                            "[RulZnodes] Late LoRA Start: the LoRA stays off for all %d steps of this run (they end at "
                            "noise level %.3f).", total, levels[-1])
            else:
                # Just above the step's own sigma: some samplers work it out again and miss it by a rounding error.
                sigma = sigmas[first] + 0.01 * (sigmas[first - 1] - sigmas[first])
                logging.info("[RulZnodes] Late LoRA Start: %d of %d steps without the LoRA, which starts at step %d "
                             "(noise level %.3f).", first, total, first + 1, levels[first])
            starts.append((stage, sigma))
        return starts

    @staticmethod
    def _check_can_switch(guider, sampler):
        if guider.model_patcher.get_additional_models_with_key("multigpu"):
            raise ValueError(f"{NAME} does not work with a model split over several GPUs. Take one of the two out.")
        # These two go through all the steps several times in one run, once for each part of the video.
        if getattr(getattr(sampler, "sampler_function", None), "__name__", "") == "sample_ar_video":
            raise ValueError(f"{NAME} does not work with Sampler AR Video. Use another sampler, or take the node out.")
        if getattr(guider.model_options.get("context_handler"), "sequential_steps", 0) > 0:
            raise ValueError(f"{NAME} does not work with context windows that are sampled one after another. Set "
                             "sequential_steps to 0, or take the node out.")

    @staticmethod
    def _switch(guider, run, due):
        """End the run on the old weights and begin it on the new ones, between two calls of the model."""
        guider.model_patcher.cleanup()
        _forget_step_caches(guider.conds)
        _forget_model_cache(run.patcher)
        guider.model_patcher = _with_stages(run.patcher, run.stages, due)
        _, _, guider.loaded_models = comfy.sampler_helpers.prepare_sampling(
            guider.model_patcher, run.noise_shape, copy_conds(run.conds), guider.model_options
        )
        guider.model_patcher.pre_run()
        _prepare_conds_again(guider, run)
        run.active = due


class RulZLateLoRAStart:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model with the LoRAs on it, from the last LoRA loader."}),
                "start_by": (START_BY, {"default": "noise level", "tooltip": (
                    "noise level: the LoRA starts at the first step at or below noise_level, whatever the number of "
                    "steps. steps: it starts after skip_steps steps, which is easier to set on models with few steps."
                )}),
                "noise_level": ("FLOAT", {"default": 0.96, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": (
                    "Used with 'noise level'. 1 is only noise and 0 is the finished picture. Lower holds the LoRA back "
                    "longer: more variety between seeds, and less of the LoRA. 1 has it on from the first step. "
                    "0 leaves it off for the whole run."
                )}),
                "skip_steps": ("INT", {"default": 1, "min": 0, "max": 10000, "tooltip": (
                    "Used with 'steps'. How many steps run without the LoRA, counted from the first step of the run. "
                    "0 has it on from the first step. As many as the run has steps, or more, leaves it off for the "
                    "whole run."
                )}),
            },
            "optional": {
                "base_model": ("MODEL", {"tooltip": (
                    "Only for LoRAs in front of this node that should stay on for every step. Load those first and the "
                    "late ones after them, and connect the output between the two. Not connected: every LoRA in front "
                    "of this node starts late."
                )}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The model, for the sampler. Its LoRAs switch on during sampling.",)
    FUNCTION = "patch"
    CATEGORY = "RulZnodes"
    DESCRIPTION = (
        "Keeps LoRAs off for the first, noisiest steps and switches them on for the rest. The base model then sets the "
        "composition, so seeds differ more, and the LoRA does its work on the later steps. Put it after the LoRA "
        "loaders. Load a speed LoRA (Lightning, Turbo) after this node, so it stays on for every step. The console "
        "says at which step the LoRA starts."
    )
    SEARCH_ALIASES = [
        "late lora", "late activation", "lora start", "lora schedule", "lora start step", "delay lora",
        "lora diversity", "seed variety", "lora timestep",
    ]

    def patch(self, model, start_by, noise_level, skip_steps, base_model=None):
        if start_by not in START_BY:
            raise ValueError(f"{NAME}: unknown 'start_by' setting '{start_by}'.")
        base_patches, base_objects = {}, {}
        if base_model is not None:
            if not model.is_clone(base_model):
                raise ValueError(
                    f"{NAME}: model and base_model come from two different model loaders. Connect base_model to the "
                    "same loader, from before the LoRAs."
                )
            base_patches, base_objects = base_model.patches, base_model.object_patches
        late = split_patches(model.patches, base_patches)
        if late is None:
            raise ValueError(
                f"{NAME}: base_model has a LoRA that model does not have, or has it at another strength or in another "
                "order. Connect base_model to the output that the first late LoRA loader takes its model from."
            )
        modules = split_modules(model.object_patches, base_objects)
        if not late and not modules and base_model is not None:
            logging.warning("[RulZnodes] Late LoRA Start: base_model has everything that model has, so nothing is held "
                            "back. That is right at strength 0. Otherwise load the LoRAs that stay on first, then the "
                            "late ones, and connect base_model to the output between the two.")
            return (model,)
        if not late and not modules:
            logging.info("[RulZnodes] Late LoRA Start: there is no LoRA to hold back (none on the model, strength 0, "
                         "or a loader that does not patch the weights).")
            return (model,)

        m = model.clone()
        m.patches = {key: list(value) for key, value in base_patches.items()}
        for name, (_, replaced) in modules.items():
            if replaced is None:
                del m.object_patches[name]
            else:
                m.object_patches[name] = replaced
        # With the id of the base, ComfyUI does not load the weights again when the base's are still loaded. Not when a
        # node in between changed how they are loaded (Model Compute Dtype).
        same = base_model is not None and all(getattr(model, name, None) == getattr(base_model, name, None)
                                              for name in ("force_cast_weights", "weight_wrapper_patches"))
        m.patches_uuid = base_model.patches_uuid if same else uuid.uuid5(model.patches_uuid, KEY)
        earlier = model.get_attachment(KEY)  # another Late LoRA Start before this one
        stages = list(earlier.stages) if earlier is not None else []
        LateStart(stages + [Stage(late, start_by, noise_level, skip_steps, modules)]).add_to(m)
        return (m,)


NODE_CLASS_MAPPINGS = {"RulZLateLoRAStart": RulZLateLoRAStart}
NODE_DISPLAY_NAME_MAPPINGS = {"RulZLateLoRAStart": "RulZ Late LoRA Start"}
