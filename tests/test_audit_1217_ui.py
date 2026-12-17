"""UI text audit (2026-12-17): every node explains itself in ComfyUI.

Each node class has a DESCRIPTION, every input has a tooltip, and OUTPUT_TOOLTIPS (where
present) has one entry per output.

disable_comfy_compiler needs comfy.cli_args and qwen_sparse_attention needs
comfy.patcher_extension, which the test stand-ins do not provide. Those two are checked
by parsing the source with ast instead of importing it.
"""
import ast
import os

import pytest

from conftest import ROOT, load

IMPORTED = [
    ("resize_image_advanced", "ResizeImageV2Advanced"),
    ("load_image_heic", "LoadImageWithFilenameHEIC"),
    ("load_image_heic", "LoadImageBatchHEIC"),
    ("load_image_batch", "LoadImageBatchSimple"),
    ("load_image_reference", "LoadImageReferenceHEIC"),
    ("random_prompt_selector", "RandomPromptSelector"),
    ("mask_intelligent_crop", "MaskIntelligentCrop"),
    ("deskin_texture", "DeSkinTexture"),
    ("save_image", "RulZSaveImage"),
]
PARSED = [
    ("disable_comfy_compiler", "DisableComfyCompiler"),
    ("qwen_sparse_attention", "QwenSparseSageAttention"),
]


def _text(value):
    return isinstance(value, str) and value.strip() != ""


@pytest.mark.parametrize("module, cls_name", IMPORTED)
def test_node_explains_itself(dirs, module, cls_name):
    cls = getattr(load(module), cls_name)
    assert _text(getattr(cls, "DESCRIPTION", None)), f"{cls_name} has no DESCRIPTION"
    spec = cls.INPUT_TYPES()
    for section in ("required", "optional"):
        for name, definition in spec.get(section, {}).items():
            options = definition[1] if len(definition) > 1 else {}
            assert _text(options.get("tooltip")), f"{cls_name}.{name} has no tooltip"
    tips = getattr(cls, "OUTPUT_TOOLTIPS", None)
    if tips is not None:
        assert len(tips) == len(cls.RETURN_TYPES)
        assert all(_text(t) for t in tips)


def test_resize_image_advanced_outputs(dirs):
    cls = load("resize_image_advanced").ResizeImageV2Advanced
    assert cls.RETURN_NAMES[0] == "image"
    assert len(cls.OUTPUT_TOOLTIPS) == len(cls.RETURN_TYPES) == 4


def _class_node(module, cls_name):
    path = os.path.join(ROOT, f"{module}.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)


@pytest.mark.parametrize("module, cls_name", PARSED)
def test_unimportable_node_explains_itself(module, cls_name):
    cls = _class_node(module, cls_name)
    assigned = {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert "DESCRIPTION" in assigned, f"{cls_name} has no DESCRIPTION"

    input_types = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "INPUT_TYPES")
    spec = next(n.value for n in ast.walk(input_types) if isinstance(n, ast.Return))
    checked = 0
    for section, inputs in zip(spec.keys, spec.values):
        assert isinstance(inputs, ast.Dict)
        for name, definition in zip(inputs.keys, inputs.values):
            assert isinstance(definition, ast.Tuple) and len(definition.elts) > 1, f"{cls_name}.{name.value} has no options"
            options = definition.elts[1]
            assert isinstance(options, ast.Dict)
            tooltips = [v for k, v in zip(options.keys, options.values) if getattr(k, "value", None) == "tooltip"]
            assert tooltips, f"{cls_name}.{name.value} has no tooltip"
            checked += 1
    assert checked >= 1
