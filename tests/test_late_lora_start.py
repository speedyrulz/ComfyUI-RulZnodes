"""late_lora_start: which patches it holds back, at which step they come back, and what a sampling run leaves behind.

A small model patcher and guider stand in for ComfyUI's. They call the wrappers the way ComfyUI 0.50 does: OUTER_SAMPLE
once around a run, after the conds are set, SAMPLER_SAMPLE around the sampler, once the conds are prepared for the
model, and PREDICT_NOISE around every call of the model.
"""
import contextlib
import logging
import sys
import types
import uuid

import pytest
import torch

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import load


class CONST:
    """Marks a flow model's sampling, as in ComfyUI."""


def _stub(name, **attributes):
    module = sys.modules.setdefault(f"comfy.{name}", types.ModuleType(f"comfy.{name}"))
    for key, value in attributes.items():
        if not hasattr(module, key):
            setattr(module, key, value)
    setattr(sys.modules["comfy"], name, module)
    return module


_stub("model_sampling", CONST=CONST)
_stub("patcher_extension",
      WrappersMP=types.SimpleNamespace(
          OUTER_SAMPLE="outer_sample", SAMPLER_SAMPLE="sampler_sample", PREDICT_NOISE="predict_noise"),
      CallbacksMP=types.SimpleNamespace(ON_PRE_RUN="on_pre_run"))
_stub("sampler_helpers", prepare_sampling=None)
_stub("samplers", process_conds=None)

lls = load("late_lora_start")
CONST = sys.modules["comfy.model_sampling"].CONST
KINDS = sys.modules["comfy.patcher_extension"].WrappersMP
ON_PRE_RUN = sys.modules["comfy.patcher_extension"].CallbacksMP.ON_PRE_RUN

QWEN = [1.0, 0.933, 0.857, 0.769, 0.666, 0.545, 0.399, 0.222, 0.0]  # Qwen Image 2.1, simple, 8 steps
SDXL = [14.61, 7.0, 4.0, 2.4, 1.5, 0.9, 0.5, 0.2, 0.0]


class Patcher:
    """The parts of ComfyUI's ModelPatcher the node uses."""

    def __init__(self, model=None, sampling=None):
        self.model = model or types.SimpleNamespace(diffusion_model=types.SimpleNamespace())
        self.sampling = sampling if sampling is not None else CONST()
        self.patches, self.patches_uuid = {}, uuid.uuid4()
        self.attachments, self.wrappers, self.callbacks, self.additional = {}, {}, {}, {}
        self.object_patches, self.force_cast_weights, self.weight_wrapper_patches = {}, False, {}
        self.injected = False
        self.load_device = "cuda:0"
        self.log = []

    def clone(self):
        assert not self.injected, "a clone made while injected keeps the mark"
        n = Patcher(self.model, self.sampling)
        n.patches = {key: value[:] for key, value in self.patches.items()}
        n.patches_uuid = self.patches_uuid
        n.attachments = dict(self.attachments)
        n.wrappers = {kind: {key: value[:] for key, value in w.items()} for kind, w in self.wrappers.items()}
        n.callbacks = {kind: {key: value[:] for key, value in c.items()} for kind, c in self.callbacks.items()}
        n.object_patches = dict(self.object_patches)
        n.force_cast_weights, n.weight_wrapper_patches = self.force_cast_weights, dict(self.weight_wrapper_patches)
        n.additional = self.additional
        n.log = self.log
        return n

    def is_clone(self, other):
        return self.model is getattr(other, "model", None)

    def lora(self, name, keys=("a", "b")):
        n = self.clone()
        for key in keys:
            n.patches.setdefault(key, []).append((1.0, name, 1.0, None, None))
        n.patches_uuid = uuid.uuid4()
        return n

    @contextlib.contextmanager
    def use_ejected(self):
        was, self.injected = self.injected, False
        try:
            yield
        finally:
            self.injected = was

    def get_model_object(self, name):
        assert name == "model_sampling"
        return self.sampling

    def get_attachment(self, key):
        return self.attachments.get(key)

    def set_attachments(self, key, value):
        self.attachments[key] = value

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.get(kind, {}).pop(key, None)

    def add_callback_with_key(self, kind, key, callback):
        self.callbacks.setdefault(kind, {}).setdefault(key, []).append(callback)

    def remove_callbacks_with_key(self, kind, key):
        self.callbacks.get(kind, {}).pop(key, None)

    def get_additional_models_with_key(self, key):
        return self.additional.get(key, [])

    def load(self):
        """As ComfyUI: loading one copy of a model takes the loaded one off it, and the new one stays injected."""
        loaded = getattr(self.model, "loaded", None)
        if loaded is not None:
            loaded.injected = False
        self.model.loaded, self.injected = self, True

    def names(self, key="a"):
        return [patch[1] for patch in self.patches.get(key, [])]

    def cleanup(self):
        self.log.append(("cleanup", self.names()))

    def pre_run(self):
        self.log.append(("pre_run", self.names()))
        for callback in [c for group in self.callbacks.get(ON_PRE_RUN, {}).values() for c in group]:
            callback(self)


class Executor:
    """ComfyUI's WrapperExecutor."""

    def __init__(self, original, class_obj, wrappers, idx=0):
        self.original, self.class_obj, self.wrappers, self.idx = original, class_obj, wrappers.copy(), idx

    @classmethod
    def new_class_executor(cls, original, class_obj, wrappers, idx=0):
        return cls(original, class_obj, wrappers, idx)

    def __call__(self, *args, **kwargs):
        return Executor(self.original, self.class_obj, self.wrappers, self.idx + 1).execute(*args, **kwargs)

    def execute(self, *args, **kwargs):
        if self.idx == len(self.wrappers):
            return self.original(*args, **kwargs)
        return self.wrappers[self.idx](self, *args, **kwargs)


class Guider:
    """Runs a schedule like ComfyUI's CFGGuider and writes down the patches each call of the model had."""

    def __init__(self, patcher, calls=None, fail_at=None):
        self.model_patcher, self.model_options = patcher, {"transformer_options": {}}
        self.conds, self.loaded_models = {}, None
        self.calls, self.fail_at = calls, fail_at
        self.seen = []

    def _wrapped(self, kind, original):
        wrappers = [w for group in self.model_patcher.wrappers.get(kind, {}).values() for w in group]
        return Executor(original, self, wrappers).execute

    def sample(self, sigmas, conds=None, sampler=None):
        # As ComfyUI hands them out: the encoded prompt is in model_conds before the model adds its own.
        self.conds = conds or {key: [{"model_conds": {"c_crossattn": key}}] for key in ("positive", "negative")}
        noise = torch.zeros(2, 4, 8, 8)
        return self._wrapped(KINDS.OUTER_SAMPLE, self.outer)(
            noise, "latent", sampler, torch.tensor(sigmas), "mask", None, True, 1, latent_shapes=[(2, 4, 8, 8)])

    def outer(self, noise, latent, sampler, sigmas, mask=None, callback=None, disable_pbar=False, seed=None,
              latent_shapes=None):
        self.inner_model = self.model_patcher.model
        self.model_patcher.load()
        self.loaded_models = [self.model_patcher]
        self.model_patcher.pre_run()
        self.conds = sys.modules["comfy.samplers"].process_conds(
            self.inner_model, noise, self.conds, self.model_patcher.load_device, latent, mask, seed,
            latent_shapes=latent_shapes)
        self.after_conds()
        return self._wrapped(KINDS.SAMPLER_SAMPLE, self.steps)(
            self, sigmas, {"seed": seed, "model_options": self.model_options}, callback, noise, latent, mask, True)

    def after_conds(self):
        pass

    def steps(self, guider, sigmas, extra_args, callback, noise, latent, mask, disable_pbar):
        try:
            for i, sigma in enumerate(self.calls or sigmas[:-1].tolist()):
                if i == self.fail_at:
                    raise conftest.InterruptProcessingException()
                self._wrapped(KINDS.PREDICT_NOISE, self.predict)(noise, torch.full((2,), sigma))
        finally:
            self.model_patcher.cleanup()
        return "samples"

    def predict(self, x, timestep):
        assert self.model_patcher.model.loaded is self.model_patcher and self.model_patcher.injected
        self.seen.append(self.model_patcher.names())
        # What the model gets as prompt was made with the LoRAs that are on now.
        assert all(cond["model_conds"]["made with"] == self.model_patcher.names()
                   for group in self.conds.values() for cond in group)


@pytest.fixture(autouse=True)
def loads(monkeypatch):
    """The model loads the node asks for, as (LoRA names, noise shape)."""
    done = []

    def prepare_sampling(model, noise_shape, conds, model_options=None):
        assert not model.injected
        model.load()
        done.append((model.names(), tuple(noise_shape)))
        return model.model, conds, [model]

    def process_conds(model, noise, conds, device, latent_image, denoise_mask, seed, latent_shapes=None):
        """Models such as Flux 3 run some of their layers here, on the weights that are loaded."""
        assert (tuple(noise.shape), device, latent_image, denoise_mask, seed, latent_shapes) == (
            (2, 4, 8, 8), "cuda:0", "latent", "mask", 1, [(2, 4, 8, 8)])
        for cond in [cond for group in conds.values() for cond in group]:
            assert list(cond["model_conds"]) == ["c_crossattn"], "not the conds that the run was given"
            cond["model_conds"] = {**cond["model_conds"], "made with": model.loaded.names()}  # in place, as it once did
        return conds

    monkeypatch.setattr(sys.modules["comfy.sampler_helpers"], "prepare_sampling", prepare_sampling)
    monkeypatch.setattr(sys.modules["comfy.samplers"], "process_conds", process_conds)
    monkeypatch.setattr(lls, "memory_management", None)
    return done


def late(model, base=None, start_by="steps", noise_level=0.96, skip_steps=1):
    return lls.RulZLateLoRAStart().patch(model, start_by, noise_level, skip_steps, base_model=base)[0]


# ---- which patches are held back ----

def test_only_the_loras_after_base_model_are_taken_off():
    base = Patcher().lora("speed", keys=("a",))
    model = base.lora("char", keys=("a", "c"))
    out = late(model, base)
    assert out.names("a") == ["speed"] and "c" not in out.patches
    assert model.names("a") == ["speed", "char"] and base.names("a") == ["speed"]  # the inputs are not changed
    assert not model.attachments and not model.wrappers
    assert out.patches is not base.patches and out.patches["a"] is not base.patches["a"]
    assert out.patches_uuid == base.patches_uuid  # the same weights, so ComfyUI can keep them loaded


def test_without_base_model_everything_is_taken_off():
    model = Patcher().lora("speed").lora("char")
    out = late(model)
    assert out.patches == {} and out.patches_uuid != model.patches_uuid
    assert late(model).patches_uuid == out.patches_uuid


def test_a_model_without_a_lora_passes_through(caplog):
    base = Patcher().lora("speed")
    with caplog.at_level(logging.INFO):
        assert late(base, base) is base
        assert "base_model has everything that model has" in caplog.text
        assert [r.levelname for r in caplog.records] == ["WARNING"]  # the speed LoRA may have been loaded last
        plain = Patcher()
        assert late(plain) is plain
    assert "no LoRA to hold back" in caplog.text


def test_wrong_wiring_is_refused():
    base = Patcher()
    model = base.lora("char")
    with pytest.raises(ValueError, match="two different model loaders"):
        late(model, Patcher())
    with pytest.raises(ValueError, match="base_model has a LoRA that model does not have"):
        late(base, model)  # the two inputs swapped
    with pytest.raises(ValueError, match="base_model has a LoRA that model does not have"):
        late(model, base.lora("char"))  # the same LoRA loaded a second time
    with pytest.raises(ValueError, match="base_model has a LoRA that model does not have"):
        late(model.lora("style"), base.lora("other", keys=("z",)))
    with pytest.raises(ValueError, match="start_by"):
        late(model, start_by="sigma")


def test_empty_patch_lists_do_not_count():
    assert lls.split_patches({"a": []}, {"b": []}) == {}


def test_patches_go_back_where_they_were():
    held = lls.Stage({"a": (1, ["x", "y"]), "b": (0, ["z"])}, "steps", 1.0, 1)
    patches = {"a": ["before", "after"], "c": ["other"]}
    assert lls.merge_patches(patches, [held], [held]) == {
        "a": ["before", "x", "y", "after"], "b": ["z"], "c": ["other"]}
    assert lls.merge_patches(patches, [held], []) == patches == {"a": ["before", "after"], "c": ["other"]}
    # A place past the end (a node after it dropped patches): at the end, nothing lost.
    assert lls.merge_patches({"a": []}, [held], [held])["a"] == ["x", "y"]


@pytest.mark.parametrize("first_base, second_base", [(True, True), (True, False), (False, True), (False, False)])
def test_two_nodes_keep_the_order_of_the_patches(first_base, second_base):
    """A model merge or an OFT part works on what came before it, so the order has to be that without the nodes."""
    merge = Patcher().lora("merge")
    one = late(merge.lora("one"), merge if first_base else None)
    two = late(one.lora("two"), one if second_base else None)
    stages = two.get_attachment(lls.KEY).stages
    for model, after in ((two, []), (two.lora("after"), ["after"])):
        for active in ([], stages[:1], stages[1:], stages):
            held = {0: ["one"] if first_base else ["merge", "one"],
                    1: ["merge", "two"] if first_base and not second_base else ["two"]}
            on = [name for i, stage in enumerate(stages) if stage in active for name in held[i]]
            if first_base and second_base:
                on.append("merge")
            expected = [name for name in ["merge", "one", "two"] if name in on] + after
            assert lls._with_stages(model, stages, active).names() == expected


class Module(torch.nn.Module):
    """A module that a LoRA replaced through a .config key."""


@pytest.fixture
def configurable(monkeypatch):
    monkeypatch.setattr(lls, "ConfigurableModule", Module)


def test_the_config_part_of_a_lora_is_held_back_too(configurable, caplog):
    base = Patcher()
    base.object_patches = {"model_sampling": "shift", "x": Module()}
    model = base.lora("char")
    model.object_patches.update(x=Module(), y=Module(), model_sampling="another shift")
    out = late(model, base, skip_steps=2)
    # Only the LoRA's modules: a setting of another node, such as a shift, stays.
    assert out.object_patches == {"model_sampling": "another shift", "x": base.object_patches["x"]}
    assert set(model.object_patches) == {"model_sampling", "x", "y"}
    seen = []
    guider = Guider(out)
    guider.predict = lambda x, t: seen.append(dict(guider.model_patcher.object_patches))
    guider.sample(QWEN)
    assert seen == [out.object_patches] * 2 + [model.object_patches] * 6

    only = Patcher()
    only.object_patches = {"y": Module()}  # no weights at all
    with caplog.at_level(logging.INFO):
        out = late(only)
    assert out is not only and out.object_patches == {} and "no LoRA to hold back" not in caplog.text


def test_the_last_lora_wins_a_config_part(configurable):
    def add(patcher, name):
        n, n_module = patcher.lora(name), Module()
        n.object_patches["y"] = n_module
        return n, n_module

    one, _ = add(Patcher(), "one")
    one = late(one)
    two, second = add(one, "two")
    two = late(two, one)
    stages = two.get_attachment(lls.KEY).stages
    both = lls._with_stages(two, stages, stages)
    assert both.names() == ["one", "two"] and both.object_patches["y"] is second
    three, third = add(two, "three")  # after the nodes, on for every step
    assert lls._with_stages(three, stages, stages).object_patches["y"] is third
    # The first node with base_model and the second without: it takes the module of the LoRA that stays on off as well.
    always, _ = add(Patcher(), "always")
    one, first = add(always, "one")
    two = late(late(one, always).lora("two"))
    stages = two.get_attachment(lls.KEY).stages
    assert "y" not in two.object_patches and lls._with_stages(two, stages, stages).object_patches["y"] is first


def test_the_base_id_only_when_the_weights_load_the_same_way():
    """ComfyUI skips loading weights it has loaded under the same id, so Model Compute Dtype gives a new one."""
    base = Patcher()
    for name, value in (("force_cast_weights", True), ("weight_wrapper_patches", {"a": ["wrap"]})):
        model = base.lora("char")
        setattr(model, name, value)
        assert late(model, base).patches_uuid not in (base.patches_uuid, model.patches_uuid)
        same = base.clone()
        setattr(same, name, value)
        assert late(model, same).patches_uuid == base.patches_uuid


# ---- when the LoRA starts ----

def test_noise_level_scale():
    assert lls.level_of(CONST(), 0.7) == 0.7
    assert lls.level_of(object(), 14.61) == pytest.approx(0.936, abs=1e-3)


@pytest.mark.parametrize("start_by, level, steps, sigmas, first", [
    ("noise level", 0.96, 9, QWEN, 1),
    ("noise level", 0.86, 9, QWEN, 2),
    ("noise level", 0.857, 9, QWEN, 2),  # at the level counts as reached
    ("noise level", 1.0, 9, QWEN, 0),
    ("noise level", 0.0, 9, QWEN, 8),
    ("noise level", 0.96, 9, QWEN[4:], 0),  # image to image, or the second of two samplers
    ("noise level", 0.5, 9, QWEN[:5], 4),  # the first of two samplers
    ("steps", 0.0, 0, QWEN, 0),
    ("steps", 0.0, 3, QWEN, 3),
    ("steps", 0.0, 99, QWEN, 8),
    ("steps", 0.0, 3, QWEN[::-1], 0),  # adding noise to a picture
    ("steps", 0.0, 3, [1.0], 0),
])
def test_first_step(start_by, level, steps, sigmas, first):
    assert lls.Stage({}, start_by, level, steps).first_step(sigmas, sigmas) == first


def test_a_level_typed_as_the_log_shows_it():
    sigmas = torch.tensor(QWEN).tolist()  # 0.933 is 0.93300003 in the sampler's 32 bits
    assert sigmas[1] > 0.933
    assert lls.Stage({}, "noise level", 0.933, 9).first_step(sigmas, sigmas) == 1


def test_the_lora_switches_on_once(loads, caplog):
    base = Patcher().lora("speed")
    guider = Guider(late(base.lora("char"), base, "noise level", 0.86))
    before = guider.model_patcher
    with caplog.at_level(logging.INFO):
        assert guider.sample(QWEN) == "samples"
    assert guider.seen == [["speed"]] * 2 + [["speed", "char"]] * 6
    assert loads == [(["speed", "char"], (2, 4, 8, 8))]  # one load for a batch of two
    # The run on the base weights is ended before the one with the LoRA begins.
    assert before.log == [("pre_run", ["speed"]), ("cleanup", ["speed"]),
                          ("pre_run", ["speed", "char"]), ("cleanup", ["speed", "char"])]
    assert guider.model_patcher is before and not hasattr(guider, "rulz_late_lora_run")
    assert guider.loaded_models[0].names() == ["speed", "char"]
    assert "2 of 8 steps without the LoRA, which starts at step 3 (noise level 0.857)" in caplog.text


def test_sdxl_type_model():
    guider = Guider(late(Patcher(sampling=object()).lora("char"), start_by="noise level", noise_level=0.81))
    guider.sample(SDXL)
    assert guider.seen == [[]] * 2 + [["char"]] * 6  # levels 0.936, 0.875, 0.8


def test_a_sampler_that_asks_between_the_steps_or_goes_back():
    # Heun and others also call the model at the next sigma; adaptive ones can try a step again at a higher one.
    guider = Guider(late(Patcher().lora("char"), skip_steps=2),
                    calls=[1.0, 0.933, 0.933, QWEN[2] + 1e-5, 0.9, 0.769])
    guider.sample(QWEN)
    assert guider.seen == [[]] * 3 + [["char"]] * 3


def test_on_from_the_first_step(loads, caplog):
    guider = Guider(late(Patcher().lora("char"), skip_steps=0))
    with caplog.at_level(logging.INFO):
        guider.sample(QWEN)
    assert guider.seen == [["char"]] * 8 and loads == []  # ComfyUI's own load has the LoRA already
    assert "on from the first step" in caplog.text
    assert guider.model_patcher.names() == []


def test_off_for_the_whole_run(loads, caplog):
    guider = Guider(late(Patcher().lora("char"), skip_steps=50))
    with caplog.at_level(logging.INFO):
        guider.sample(QWEN[:4])
        assert [r.levelname for r in caplog.records] == ["INFO"]  # another sampler goes on from here
        guider.sample(QWEN)
    assert guider.seen == [[]] * 11 and loads == []
    assert [r.levelname for r in caplog.records] == ["INFO", "WARNING"]
    assert "stays off for all 8 steps" in caplog.text


def test_a_second_run_starts_without_the_lora_again():
    model = late(Patcher().lora("char"), skip_steps=2)
    for _ in range(2):
        guider = Guider(model)
        guider.sample(QWEN)
        assert guider.seen == [[]] * 2 + [["char"]] * 6


@pytest.mark.parametrize("fail_at", [0, 1, 2, 5])
def test_a_stopped_run_leaves_the_model_as_it_was(fail_at):
    model = late(Patcher().lora("char"), skip_steps=2)
    guider = Guider(model, fail_at=fail_at)
    with pytest.raises(conftest.InterruptProcessingException):
        guider.sample(QWEN)
    assert guider.model_patcher is model and not hasattr(guider, "rulz_late_lora_run")
    assert model.names() == []
    assert model.injected == (fail_at <= 2)  # only the loaded copy counts as injected; the switch loads another


def test_a_lora_loaded_after_the_node_is_on_for_every_step():
    guider = Guider(late(Patcher().lora("char"), skip_steps=2).lora("style"))
    guider.sample(QWEN)
    assert guider.seen == [["style"]] * 2 + [["char", "style"]] * 6  # and in the order it was wired


@pytest.mark.parametrize("first, second, seen", [
    (1, 3, [[]] + [["one"]] * 2 + [["one", "two"]] * 5),
    (3, 1, [[]] + [["two"]] * 2 + [["one", "two"]] * 5),
    (2, 2, [[]] * 2 + [["one", "two"]] * 6),
    (0, 2, [["one"]] * 2 + [["one", "two"]] * 6),
])
def test_two_nodes_with_a_start_of_their_own(first, second, seen):
    one = late(Patcher().lora("one"), skip_steps=first)
    for base in (None, one):
        guider = Guider(late(one.lora("two"), base, skip_steps=second))
        guider.sample(QWEN)
        assert guider.seen == seen
    alone = Guider(one)  # the first node's own output still knows only its LoRA
    alone.sample(QWEN)
    assert alone.seen == [[]] * first + [["one"]] * (8 - first)


def test_the_weights_have_one_id_per_set_of_loras():
    model = late(Patcher().lora("char"), skip_steps=2)
    stages = model.get_attachment(lls.KEY).stages
    full = lls._with_stages(model, stages, stages)
    assert full.patches_uuid == lls._with_stages(model, stages, stages).patches_uuid != model.patches_uuid
    other = late(Patcher().lora("char"), skip_steps=2).get_attachment(lls.KEY).stages
    assert lls._with_stages(model, other, other).patches_uuid != full.patches_uuid


# ---- what ComfyUI keeps from step to step ----

def test_keys_made_with_the_old_weights_are_dropped(monkeypatch):
    order = []
    monkeypatch.setattr(lls, "memory_management", types.SimpleNamespace(aimdo_enabled=True))
    monkeypatch.setattr(lls, "model_prefetch", types.SimpleNamespace(
        cleanup_prefetch_queues=lambda: order.append("queues")))
    management = sys.modules["comfy.model_management"]
    monkeypatch.setattr(management, "reset_cast_buffers", lambda: order.append("buffers"), raising=False)
    slot = types.SimpleNamespace(key="made with the base")
    cache = types.SimpleNamespace(cond={"cuda:0": slot})
    keys = []
    base = Patcher(model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(
        clear_kv_cache=lambda: keys.append(True))))
    guider = Guider(late(base.lora("char"), skip_steps=2))

    seen = []
    def after_conds():
        guider.conds["positive"][0]["model_conds"]["prefix_cache"] = cache

    def predict(x, timestep):
        assert guider.conds["positive"][0]["model_conds"]["prefix_cache"] is cache  # ComfyUI goes on using it
        assert "prefix_cache" not in guider.conds["negative"][0]["model_conds"]
        seen.append((slot.key, list(order), len(keys)))

    guider.after_conds, guider.predict = after_conds, predict
    guider.sample(QWEN)
    assert seen[1] == ("made with the base", [], 1)
    assert seen[2] == (None, ["queues", "buffers"], 2)
    assert seen[-1][1:] == (["queues", "buffers"], 2)  # once, not at every step


def test_old_conds_are_gone_before_the_model_is_loaded(monkeypatch):
    """The reference keys of MOSS Image are gigabytes, and the load needs the room."""
    guider = Guider(late(Patcher().lora("char"), skip_steps=2))
    prepare, left = sys.modules["comfy.sampler_helpers"].prepare_sampling, []

    def prepare_sampling(*args):
        left.extend(cond["model_conds"] for group in guider.conds.values() for cond in group)
        return prepare(*args)

    monkeypatch.setattr(sys.modules["comfy.sampler_helpers"], "prepare_sampling", prepare_sampling)
    guider.sample(QWEN)
    assert left == [{}, {}]


def test_strength_schedules_of_prompt_loras_go_on(monkeypatch):
    """process_conds winds them back to their first keyframe, and ComfyUI then moves on by one keyframe per step."""
    schedule = types.SimpleNamespace(index=0, strength=1.0)
    hooks = types.SimpleNamespace(hooks=[types.SimpleNamespace(hook_keyframe=schedule)])
    prepare = sys.modules["comfy.samplers"].process_conds

    def process_conds(model, noise, conds, *args, **kwargs):
        schedule.index, schedule.strength = 0, 1.0
        return prepare(model, noise, conds, *args, **kwargs)

    monkeypatch.setattr(sys.modules["comfy.samplers"], "process_conds", process_conds)
    guider = Guider(late(Patcher().lora("char"), skip_steps=2))
    seen = []

    def predict(x, timestep):
        seen.append((schedule.index, schedule.strength))
        schedule.index += 1
        schedule.strength /= 2

    guider.predict = predict
    guider.sample(QWEN, conds={"positive": [{"model_conds": {"c_crossattn": "a"}, "hooks": hooks}]})
    assert seen == [(i, 0.5 ** i) for i in range(8)]


# ---- other nodes that wrap the run ----

@pytest.mark.parametrize("before", [True, False])
def test_wrappers_of_other_nodes(before):
    """Advanced-ControlNet replaces the conds for a run, and AnimateDiff-Evolved can sample several times."""
    def other(executor, *args, **kwargs):
        guider = executor.class_obj
        given = {key: [{**cond, "swapped": True} for cond in group] for key, group in guider.conds.items()}
        for _ in range(2):
            guider.conds = {key: [cond.copy() for cond in group] for key, group in given.items()}
            result = executor(*args, **kwargs)
        return result

    model = Patcher().lora("char")
    if before:
        model.add_wrapper_with_key(KINDS.OUTER_SAMPLE, "other", other)
    model = late(model, skip_steps=2)
    if not before:
        model.add_wrapper_with_key(KINDS.OUTER_SAMPLE, "other", other)
    guider = Guider(model)
    predict = guider.predict

    def checked(x, timestep):
        assert all(cond["swapped"] for group in guider.conds.values() for cond in group)
        predict(x, timestep)

    guider.predict = checked
    assert guider.sample(QWEN) == "samples"
    assert guider.seen == ([[]] * 2 + [["char"]] * 6) * 2


# ---- setups that cannot switch ----

@pytest.mark.parametrize("skip_steps", [0, 2])
def test_dual_model_guider_is_refused(skip_steps):
    """It samples the negative prompt on a second model and runs only the wrappers of the first one."""
    guider = Guider(late(Patcher().lora("char"), skip_steps=skip_steps))
    guider.uncond_model_patcher = Patcher()
    with pytest.raises(ValueError, match="Dual Model CFG Guider"):
        guider.sample(QWEN)
    # The node on the second model alone: only its pre_run is called.
    second = late(Patcher().lora("char"), skip_steps=skip_steps)
    with pytest.raises(ValueError, match="leave its LoRA off for every step"):
        second.pre_run()
    Guider(second).sample(QWEN)  # and a normal run with it is fine, also after that
    with pytest.raises(ValueError, match="leave its LoRA off for every step"):
        second.pre_run()


def test_samplers_that_repeat_the_steps_are_refused():
    def sample_ar_video():
        pass

    model = late(Patcher().lora("char"), skip_steps=2)
    ar_video = types.SimpleNamespace(sampler_function=sample_ar_video)
    with pytest.raises(ValueError, match="Sampler AR Video"):
        Guider(model).sample(QWEN, sampler=ar_video)
    guider = Guider(model)
    guider.model_options["context_handler"] = types.SimpleNamespace(sequential_steps=3)
    with pytest.raises(ValueError, match="sequential_steps"):
        guider.sample(QWEN)
    guider.model_options["context_handler"].sequential_steps = 0
    guider.sample(QWEN)
    guider = Guider(late(Patcher().lora("char"), skip_steps=0))  # nothing to switch in this run
    guider.sample(QWEN, sampler=ar_video)
    assert guider.seen == [["char"]] * 8


def test_refused_on_several_gpus():
    model = late(Patcher().lora("char"), skip_steps=2)
    model.additional = {"multigpu": [object()]}
    with pytest.raises(ValueError, match="several GPUs"):
        Guider(model).sample(QWEN)
    on = late(Patcher().lora("char"), skip_steps=0)  # nothing to switch in this run
    on.additional = {"multigpu": [object()]}
    guider = Guider(on)
    guider.sample(QWEN)
    assert guider.seen == [["char"]] * 8


# ---- the node in ComfyUI ----

def test_the_node_explains_itself():
    cls = lls.NODE_CLASS_MAPPINGS["RulZLateLoRAStart"]
    spec = cls.INPUT_TYPES()
    inputs = {**spec["required"], **spec["optional"]}
    assert list(inputs) == ["model", "start_by", "noise_level", "skip_steps", "base_model"]
    assert all(definition[1]["tooltip"].strip() for definition in inputs.values())
    assert cls.DESCRIPTION and len(cls.OUTPUT_TOOLTIPS) == len(cls.RETURN_TYPES) == 1
