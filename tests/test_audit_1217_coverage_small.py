"""Coverage for small modules that had little or no testing: disable_comfy_compiler, load_model_clip_vae,
load_image_reference, heic_preview (the /view middleware) and the pure helpers of qwen_sparse_attention.

Modules that need ComfyUI pieces conftest does not stub (comfy.cli_args, comfy_execution) are imported fresh
with stand-ins that are removed again, so other test files are not affected."""
import asyncio
import hashlib
import importlib
import os
import sys
import threading
import types

import numpy as np
import pytest
import torch
from PIL import Image

import conftest
from conftest import load


@pytest.fixture
def fresh(monkeypatch):
    """fresh(name, **stub_modules) -> the pack module imported anew with the given sys.modules stand-ins."""
    imported = []

    def _fresh(name, **stubs):
        for mod_name, mod in stubs.items():
            monkeypatch.setitem(sys.modules, mod_name.replace("__", "."), mod)
        sys.modules.pop(f"rulznodes.{name}", None)
        imported.append(name)
        return importlib.import_module(f"rulznodes.{name}")

    yield _fresh
    for name in imported:
        sys.modules.pop(f"rulznodes.{name}", None)


# ---------------------------------------------------------------- disable_comfy_compiler

class FakeModel:
    def __init__(self, options=None):
        self.model_options = dict(options or {})

    def clone(self):
        return FakeModel(self.model_options)

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


@pytest.fixture
def dcc(fresh):
    args = types.SimpleNamespace(disable_comfy_compiler=False, disable_cuda_graphs=False)
    mod = fresh("disable_comfy_compiler", comfy__cli_args=types.SimpleNamespace(args=args))
    return mod, args


def _call(model, apply_model):
    return model.model_options["model_function_wrapper"](
        apply_model, {"input": "x", "timestep": "t", "c": {"k": 1}}
    )


def test_compiler_disable_false_returns_the_same_model(dcc):
    mod, _ = dcc
    model = FakeModel()
    assert mod.DisableComfyCompiler().patch(model, disable=False) == (model,)
    assert "model_function_wrapper" not in model.model_options


def test_compiler_disable_true_wraps_a_clone_and_leaves_the_original(dcc):
    mod, _ = dcc
    model = FakeModel()
    (patched,) = mod.DisableComfyCompiler().patch(model, disable=True)
    assert patched is not model
    assert "model_function_wrapper" in patched.model_options
    assert "model_function_wrapper" not in model.model_options


def test_compiler_flags_are_true_only_while_the_forward_runs(dcc):
    mod, args = dcc
    (patched,) = mod.DisableComfyCompiler().patch(FakeModel())
    seen = []

    def apply_model(x, t, **c):
        seen.append((args.disable_comfy_compiler, args.disable_cuda_graphs, x, t, c))
        return "out"

    assert _call(patched, apply_model) == "out"
    assert seen == [(True, True, "x", "t", {"k": 1})]
    assert (args.disable_comfy_compiler, args.disable_cuda_graphs) == (False, False)


def test_compiler_flags_are_restored_when_apply_model_raises(dcc):
    mod, args = dcc
    (patched,) = mod.DisableComfyCompiler().patch(FakeModel())

    def boom(x, t, **c):
        raise RuntimeError("oom")

    with pytest.raises(RuntimeError):
        _call(patched, boom)
    assert (args.disable_comfy_compiler, args.disable_cuda_graphs) == (False, False)
    assert mod._active == 0


def test_compiler_restores_flags_that_were_already_set_by_the_launch_option(dcc):
    mod, args = dcc
    args.disable_comfy_compiler = True  # e.g. --disable-comfy-compiler on the command line
    (patched,) = mod.DisableComfyCompiler().patch(FakeModel())
    _call(patched, lambda x, t, **c: None)
    assert args.disable_comfy_compiler is True
    assert args.disable_cuda_graphs is False


def test_compiler_chains_a_previous_model_function_wrapper(dcc):
    mod, args = dcc
    calls = []

    def previous(apply_model, wrapper_args):
        calls.append((args.disable_comfy_compiler, wrapper_args))
        return "from previous"

    (patched,) = mod.DisableComfyCompiler().patch(FakeModel({"model_function_wrapper": previous}))

    def apply_model(*a, **k):
        raise AssertionError("the previous wrapper decides whether apply_model runs")

    assert _call(patched, apply_model) == "from previous"
    assert calls[0][0] is True  # flags were already on while the previous wrapper ran
    assert calls[0][1]["input"] == "x"
    assert args.disable_comfy_compiler is False


def test_compiler_works_when_comfyui_has_no_such_flags(fresh):
    args = types.SimpleNamespace()  # an older ComfyUI build
    mod = fresh("disable_comfy_compiler", comfy__cli_args=types.SimpleNamespace(args=args))
    (patched,) = mod.DisableComfyCompiler().patch(FakeModel())
    inside = []
    _call(patched, lambda x, t, **c: inside.append(args.disable_comfy_compiler))
    assert inside == [True]
    # Restored to the value it was read as (False), not left unset or True.
    assert args.disable_comfy_compiler is False and args.disable_cuda_graphs is False


def test_compiler_overlapping_passes_restore_only_when_the_last_one_exits(dcc):
    mod, args = dcc
    (patched,) = mod.DisableComfyCompiler().patch(FakeModel())
    a_inside, release_a, b_done = threading.Event(), threading.Event(), threading.Event()
    log = {}

    def pass_a(x, t, **c):
        a_inside.set()
        assert release_a.wait(5)
        log["a_flag_after_b_left"] = args.disable_comfy_compiler

    def run_a():
        _call(patched, pass_a)

    def run_b():
        _call(patched, lambda x, t, **c: log.update(b_flag=args.disable_comfy_compiler))
        b_done.set()

    ta = threading.Thread(target=run_a)
    ta.start()
    assert a_inside.wait(5)
    tb = threading.Thread(target=run_b)
    tb.start()
    assert b_done.wait(5)
    # B started and finished while A was still running: flags must still be on for A.
    assert args.disable_comfy_compiler is True
    release_a.set()
    ta.join(5)
    tb.join(5)
    assert log == {"b_flag": True, "a_flag_after_b_left": True}
    assert (args.disable_comfy_compiler, args.disable_cuda_graphs) == (False, False)
    assert mod._active == 0


# ---------------------------------------------------------------- load_model_clip_vae

class FakeGraph:
    last = None

    def __init__(self):
        self.calls = []
        FakeGraph.last = self

    def node(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return types.SimpleNamespace(out=lambda i, name=name: (name, i))

    def finalize(self):
        return "FINAL"


def _loader(required, optional=None):
    types_ = {"required": required}
    if optional:
        types_["optional"] = optional
    return type("L", (), {"INPUT_TYPES": classmethod(lambda cls: types_)})


@pytest.fixture
def lmcv(fresh, monkeypatch):
    import nodes
    mapping = {
        "UNETLoader": _loader({"unet_name": (["a.safetensors"],)}, {"weight_dtype": (["default", "fp8"],)}),
        "CLIPLoader": _loader({"clip_name": (["c"],), "type": (["qwen"],)}, {"device": (["default"],)}),
        "VAELoader": _loader({"vae_name": (["v"],)}),
    }
    monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", mapping, raising=False)
    graph_utils = types.SimpleNamespace(GraphBuilder=FakeGraph)
    return fresh(
        "load_model_clip_vae",
        comfy_execution=types.ModuleType("comfy_execution"),
        comfy_execution__graph_utils=graph_utils,
    )


def test_model_clip_vae_input_types_merge_required_and_optional_of_all_three(lmcv):
    required = lmcv.RulZLoadModelClipVae.INPUT_TYPES()["required"]
    assert list(required) == ["unet_name", "weight_dtype", "clip_name", "type", "device", "vae_name"]


def test_model_clip_vae_load_routes_each_setting_only_to_its_loader(lmcv):
    result = lmcv.RulZLoadModelClipVae().load(
        unet_name="a", weight_dtype="fp8", clip_name="c", type="qwen", device="default", vae_name="v"
    )
    assert FakeGraph.last.calls == [
        ("UNETLoader", {"unet_name": "a", "weight_dtype": "fp8"}),
        ("CLIPLoader", {"clip_name": "c", "type": "qwen", "device": "default"}),
        ("VAELoader", {"vae_name": "v"}),
    ]
    assert result["result"] == (("UNETLoader", 0), ("CLIPLoader", 0), ("VAELoader", 0))
    assert result["expand"] == "FINAL"


def test_model_clip_vae_load_passes_only_the_settings_it_was_given(lmcv):
    lmcv.RulZLoadModelClipVae().load(unet_name="a", vae_name="v")
    assert FakeGraph.last.calls == [
        ("UNETLoader", {"unet_name": "a"}),
        ("CLIPLoader", {}),
        ("VAELoader", {"vae_name": "v"}),
    ]


# ---------------------------------------------------------------- load_image_reference

@pytest.fixture
def ref(monkeypatch):
    progress = types.SimpleNamespace(update=lambda n: None)
    monkeypatch.setattr(sys.modules["comfy.utils"], "ProgressBar", lambda total: progress, raising=False)
    return load("load_image_reference")


def _png(dirs, name, color=(10, 20, 30), size=(4, 3)):
    Image.new("RGB", size, color).save(os.path.join(dirs["input"], name))
    return name


@pytest.mark.parametrize(
    "value, expected",
    [(1, 1), (5, 5), (16, 16), (17, 16), (999, 16), (0, 1), (-4, 1), ("3", 3), (2.9, 2), (None, 1), ("x", 1), ([], 1)],
)
def test_reference_count_is_clamped_and_bad_input_gives_one(ref, value, expected):
    assert ref._count_of(value) == expected


def test_reference_validate_rejects_a_bad_count(ref):
    v = ref.LoadImageReferenceHEIC.VALIDATE_INPUTS
    assert "Invalid count" in v(count="abc", image_1="a.png")
    assert v(count=None, image_1="a.png").startswith("Image 1: 'a.png' was not found")  # wired: only slot 1
    assert v(count=None, image_1=None) is True  # both wired: known only when the node runs
    assert "from 1 to 16" in v(count=0, image_1="a.png")
    assert "from 1 to 16" in v(count=17, image_1="a.png")


def test_reference_validate_checks_every_visible_slot(ref, dirs):
    v = ref.LoadImageReferenceHEIC.VALIDATE_INPUTS
    _png(dirs, "a.png")
    _png(dirs, "b.png")
    assert v(count=2, image_1="a.png", image_2="b.png") is True
    assert "Image 2: no image file selected" in v(count=2, image_1="a.png")
    assert "Image 2: no image file selected" in v(count=2, image_1="a.png", image_2="")
    assert v(count=1, image_1=None) is True  # a linked slot: checked when it loads
    assert "Image 2: 'nope.png' was not found" in v(count=2, image_1="a.png", image_2="nope.png")


def test_reference_validate_ignores_hidden_slots(ref, dirs):
    v = ref.LoadImageReferenceHEIC.VALIDATE_INPUTS
    _png(dirs, "a.png")
    assert v(count=1, image_1="a.png", image_2="stale.png", image_3="") is True


def test_reference_is_changed_follows_visible_file_content(ref, dirs):
    ic = ref.LoadImageReferenceHEIC.IS_CHANGED
    _png(dirs, "a.png", (1, 1, 1))
    before = ic(count=1, image_1="a.png")
    assert ic(count=1, image_1="a.png") == before
    _png(dirs, "a.png", (200, 1, 1))
    assert ic(count=1, image_1="a.png") != before


def test_reference_is_changed_ignores_hidden_slots_but_not_count(ref, dirs):
    ic = ref.LoadImageReferenceHEIC.IS_CHANGED
    _png(dirs, "a.png")
    _png(dirs, "b.png", (9, 9, 9))
    base = ic(count=1, image_1="a.png", image_2="b.png")
    _png(dirs, "b.png", (99, 9, 9))  # slot 2 is hidden: its content does not matter
    assert ic(count=1, image_1="a.png", image_2="b.png") == base
    assert ic(count=1, image_1="a.png", image_2="other.png") == base
    assert ic(count=2, image_1="a.png", image_2="b.png") != base


def test_reference_is_changed_survives_a_missing_file(ref, dirs):
    ic = ref.LoadImageReferenceHEIC.IS_CHANGED
    first = ic(count=1, image_1="gone.png")
    assert isinstance(first, str) and first == ic(count=1, image_1="gone.png")
    assert first != ic(count=1, image_1="gone2.png")  # the name is part of the hash
    # a bad count does not raise either
    assert isinstance(ic(count="junk", image_1="gone.png"), str)


def test_reference_load_images_gives_none_for_hidden_slots(ref, dirs):
    _png(dirs, "a.png", (255, 0, 0), size=(5, 2))
    _png(dirs, "b.png", (0, 0, 255), size=(3, 3))
    out = ref.LoadImageReferenceHEIC().load_images(count=2, image_1="a.png", image_2="b.png", image_3="stale.png")
    assert len(out) == ref.MAX_SLOTS
    assert out[0].shape == (1, 2, 5, 3) and out[1].shape == (1, 3, 3, 3)
    assert torch.allclose(out[0][0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(out[1][0, 0, 0], torch.tensor([0.0, 0.0, 1.0]))
    assert all(o is None for o in out[2:])


def test_reference_input_types_only_require_the_first_slot(ref, dirs):
    _png(dirs, "a.png")
    types_ = ref.LoadImageReferenceHEIC.INPUT_TYPES()
    assert set(types_["required"]) == {"count", "image_1"}
    assert list(types_["optional"]) == [f"image_{i}" for i in range(2, 17)]
    # The file list comes first; the options dict after it carries the tooltip.
    assert types_["required"]["image_1"][0] == ["a.png"]
    assert all(types_["optional"][name][0] == ["a.png"] for name in types_["optional"])


# ---------------------------------------------------------------- heic_preview

hp = load("heic_preview")


def _client_get(url, tmp_handler_text="handler"):
    """GET url through an app that has only the HEIC middleware; returns (status, content-type, body)."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def handler(request):
        return web.Response(text=tmp_handler_text, content_type="text/plain")

    async def run():
        app = web.Application(middlewares=[hp.heic_view_middleware])
        app.router.add_get("/view", handler)
        app.router.add_get("/api/view", handler)
        app.router.add_post("/view", handler)
        app.router.add_get("/other", handler)
        async with TestClient(TestServer(app)) as client:
            resp = await client.get(url)
            return resp.status, resp.content_type, await resp.read()

    return asyncio.run(run())


@pytest.fixture
def heic(dirs):
    """A real small .heic in the input folder (skipped when pillow_heif cannot write one)."""
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    path = os.path.join(dirs["input"], "photo.heic")
    try:
        Image.new("RGB", (16, 8), (120, 60, 30)).save(path, format="HEIF")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"cannot write HEIC here: {e}")
    return path


@pytest.fixture(autouse=True)
def _clean_cache():
    hp._cache.clear()
    yield
    hp._cache.clear()


def test_heic_view_non_heic_goes_to_the_handler(dirs):
    _png(dirs, "a.png")
    status, ctype, body = _client_get("/view?filename=a.png&type=input")
    assert (status, ctype, body) == (200, "text/plain", b"handler")


def test_heic_view_other_paths_go_to_the_handler(heic):
    assert _client_get("/other?filename=photo.heic&type=input")[2] == b"handler"


def test_heic_view_returns_a_jpeg_for_a_heic_in_the_input_folder(heic):
    status, ctype, body = _client_get("/view?filename=photo.heic&type=input")
    assert (status, ctype) == (200, "image/jpeg")
    assert body[:2] == b"\xff\xd8"
    import io
    with Image.open(io.BytesIO(body)) as img:
        assert img.format == "JPEG" and img.size == (16, 8)


def test_heic_view_is_also_served_on_api_view_and_is_case_insensitive(heic, dirs):
    os.replace(heic, os.path.join(dirs["input"], "PHOTO.HEIC"))
    status, ctype, body = _client_get("/api/view?filename=PHOTO.HEIC&type=input")
    assert (status, ctype) == (200, "image/jpeg") and body[:2] == b"\xff\xd8"


def test_heic_view_post_is_not_intercepted(heic):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def run():
        async def handler(request):
            return web.Response(text="handler")
        app = web.Application(middlewares=[hp.heic_view_middleware])
        app.router.add_post("/view", handler)
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/view?filename=photo.heic&type=input")
            return await resp.read()

    assert asyncio.run(run()) == b"handler"


def test_heic_view_subfolder_is_honoured_inside_the_folder(heic, dirs):
    sub = os.path.join(dirs["input"], "sub")
    os.mkdir(sub)
    os.replace(heic, os.path.join(sub, "photo.heic"))
    assert _client_get("/view?filename=photo.heic&type=input&subfolder=sub")[1] == "image/jpeg"
    assert _client_get("/view?filename=photo.heic&type=input")[2] == b"handler"  # not in the top folder


def test_heic_view_path_traversal_falls_through_to_the_handler(heic, dirs, tmp_path):
    # A real HEIC just outside the input folder, plus one inside a sibling folder with the same name prefix.
    outside = tmp_path / "secret.heic"
    os.replace(heic, outside)
    sibling = tmp_path / "input2"
    sibling.mkdir()
    (sibling / "secret.heic").write_bytes(outside.read_bytes())
    for query in (
        "filename=secret.heic&type=input&subfolder=..",
        "filename=secret.heic&type=input&subfolder=../..",
        "filename=secret.heic&type=input&subfolder=../input2",
        f"filename=secret.heic&type=input&subfolder={tmp_path}",  # absolute subfolder replaces the base
        "filename=../secret.heic&type=input",  # directories in the filename are dropped: not in input
        "filename=..%2Fsecret.heic&type=input",
    ):
        assert _client_get(f"/view?{query}")[2] == b"handler", query


def test_heic_view_filename_with_directories_uses_only_the_basename(heic):
    status, ctype, _ = _client_get("/view?filename=../../photo.heic&type=input")
    # Same as ComfyUI's own /view: only the base name counts, and it is looked up inside the folder.
    assert (status, ctype) == (200, "image/jpeg")


def test_heic_view_unknown_type_or_missing_file_falls_through(heic):
    assert _client_get("/view?filename=photo.heic&type=bogus")[2] == b"handler"
    assert _client_get("/view?filename=missing.heic&type=input")[2] == b"handler"
    assert _client_get("/view?filename=&type=input")[2] == b"handler"


def test_heic_view_corrupt_heic_falls_through_instead_of_erroring(dirs):
    with open(os.path.join(dirs["input"], "bad.heic"), "wb") as f:
        f.write(b"not an image")
    assert _client_get("/view?filename=bad.heic&type=input")[2] == b"handler"


def test_heic_view_cache_hit_returns_the_same_bytes(heic, monkeypatch):
    first = _client_get("/view?filename=photo.heic&type=input")[2]
    assert len(hp._cache) == 1
    monkeypatch.setattr(hp.Image, "open", lambda *a, **k: pytest.fail("converted again on a cache hit"))
    assert _client_get("/view?filename=photo.heic&type=input")[2] == first


def test_heic_convert_cache_is_keyed_by_mtime_and_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(hp, "_CACHE_MAX", 3)
    paths = []
    for i in range(5):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (4, 4), (i * 40, 0, 0)).save(p)
        paths.append(str(p))
        hp._convert(str(p))
        assert len(hp._cache) <= 3
    assert len(hp._cache) == 3
    # the oldest entries were dropped, the newest are kept
    assert [k[0] for k in hp._cache] == paths[2:]
    # changing the file changes the key, so new content is converted
    old = hp._convert(paths[4])
    Image.new("RGB", (4, 4), (0, 255, 0)).save(paths[4])
    os.utime(paths[4], (1_000_000_000, 1_000_000_000))
    assert hp._convert(paths[4]) != old
    assert len(hp._cache) == 3


def test_heic_install_adds_the_middleware_once(monkeypatch):
    server = sys.modules["server"].PromptServer
    monkeypatch.setattr(server.instance, "app", types.SimpleNamespace(middlewares=[]))
    hp.install()
    hp.install()
    assert server.instance.app.middlewares == [hp.heic_view_middleware]


# ---------------------------------------------------------------- qwen_sparse_attention helpers

sys.modules.setdefault("comfy.patcher_extension", types.ModuleType("comfy.patcher_extension"))
qsa = load("qwen_sparse_attention")
BK = qsa.BK


@pytest.mark.parametrize(
    "text, expected",
    [
        ("0, 30-31", {0, 30, 31}),
        ("5", {5}),
        ("3-5", {3, 4, 5}),
        ("5-3", {3, 4, 5}),  # reversed range
        ("7-7", {7}),
        ("1 - 3, 10", {1, 2, 3, 10}),
        ("1,2;3 4", {1, 2, 3, 4}),
        ("1-2-4", {1, 2, 4}),  # chained dashes: the first pair is a range, the rest stands alone
        ("a, b", set()),
        ("-3", {3}),  # a leading dash is not a sign
        ("", set()),
        (None, set()),
        ("007", {7}),
    ],
)
def test_parse_layers(text, expected):
    assert qsa.parse_layers(text) == expected


def _x(h, w):
    return torch.zeros(1, 4, 1, h, w)


def _ref(h, w):
    return torch.zeros(1, 4, 1, h, w)


def _ctx(n):
    return torch.zeros(1, n, 8)


def test_sequence_layout_without_references_is_text_then_target():
    target, total, blocks = qsa.sequence_layout(_x(4, 8), _ctx(130), None, None)
    assert target == 32
    assert total == 130 + 32
    assert blocks == [0, 1, 2]  # 130 tokens = two full blocks plus a partial one
    assert qsa.sequence_layout(_x(4, 8), _ctx(130), [], [])[:2] == (32, 162)


def test_sequence_layout_empty_text_has_no_text_blocks():
    assert qsa.sequence_layout(_x(2, 2), _ctx(0), None, None) == (4, 4, [])


def test_sequence_layout_reference_without_slots_goes_after_the_text():
    refs = [_ref(8, 16)]  # 128 tokens
    target, total, blocks = qsa.sequence_layout(_x(8, 8), _ctx(100), refs, None)
    assert target == 64
    assert total == 100 + 128 + 64
    assert blocks == [0, 1]  # text only occupies positions 0..99


def test_sequence_layout_reference_spliced_into_the_text_shifts_later_text_blocks():
    # text of 100 tokens, one reference of 128 tokens spliced in at text position 40:
    # text 0..39, reference 40..167, text 168..227 (blocks 2..3), then the target.
    refs = [_ref(8, 16)]
    target, total, blocks = qsa.sequence_layout(_x(8, 8), _ctx(100), refs, [40])
    assert total == 100 + 128 + 64
    assert blocks == [0, 2, 3]  # block 0 holds text 0..39; block 1 is all reference; 168..227 -> 2 and 3


def test_sequence_layout_two_references_and_missing_slot_defaults_to_the_end_of_the_text():
    refs = [_ref(4, 4), _ref(4, 4)]  # 16 tokens each
    # one slot given, the second reference falls back to the end of the text
    _, total, blocks = qsa.sequence_layout(_x(2, 2), _ctx(70), refs, [10])
    assert total == 70 + 32 + 4
    # text 0..9 (block 0), ref 10..25, text 26..85 (blocks 0..1), ref 86..101
    assert blocks == [0, 1]


def test_sequence_layout_extra_slots_are_ignored_and_slot_at_zero_puts_reference_first():
    refs = [_ref(4, 4)]
    _, total, blocks = qsa.sequence_layout(_x(2, 2), _ctx(64), refs, [0, 5, 6])
    assert total == 64 + 16 + 4
    # reference first (0..15), text 16..79 -> blocks 0 and 1
    assert blocks == [0, 1]


def test_sequence_layout_text_blocks_never_include_pure_reference_blocks():
    refs = [_ref(16, 16)]  # 256 tokens = 4 whole blocks
    _, _, blocks = qsa.sequence_layout(_x(2, 2), _ctx(2 * BK), refs, [BK])
    assert blocks == [0, 5]  # text block, 4 reference blocks (1-4), text block
