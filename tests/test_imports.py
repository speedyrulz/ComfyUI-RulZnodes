"""Every module of the pack compiles and, where the test stand-ins allow, imports.

This catches a syntax error or a broken import in a module that has no tests of its own.
The module list is read from the pack's __init__.py, so a new module is covered as soon as
it is registered there.
"""
import ast
import os
import py_compile

import pytest

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import ROOT, load

# Packages only a real ComfyUI install (or an optional GPU package) provides. A module that
# needs one the stand-ins lack is skipped, not failed: its own tests stub what they use.
EXTERNAL = {"comfy", "comfy_execution", "comfy_api", "comfy_extras", "sageattention"}


def _registered_modules():
    tree = ast.parse(open(os.path.join(ROOT, "__init__.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_MODULES" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise AssertionError("_MODULES not found in __init__.py")


MODULES = _registered_modules()
# Imported by __init__.py outside _MODULES (sidebar backend, /view middleware, helpers).
EXTRA = ["image_browser", "heic_preview", "image_utils"]


def _python_files():
    skip = {".git", "tests", "__pycache__", ".github"}
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in files:
            if name.endswith(".py"):
                yield os.path.relpath(os.path.join(folder, name), ROOT)


@pytest.mark.parametrize("path", sorted(_python_files()))
def test_compiles(path, tmp_path):
    py_compile.compile(os.path.join(ROOT, path), cfile=str(tmp_path / "out.pyc"), doraise=True)


def test_every_module_file_exists():
    for name in MODULES + EXTRA:
        assert os.path.isfile(os.path.join(ROOT, f"{name}.py")), f"{name}.py is registered but missing"


@pytest.mark.parametrize("name", MODULES + EXTRA)
def test_imports(name):
    try:
        module = load(name)
    except ModuleNotFoundError as e:
        root = (e.name or "").split(".")[0]
        if root in EXTERNAL:
            pytest.skip(f"needs {e.name} from ComfyUI")
        raise
    if name in MODULES:
        classes = module.NODE_CLASS_MAPPINGS
        names = module.NODE_DISPLAY_NAME_MAPPINGS
        assert classes, f"{name} registers no nodes"
        assert set(names) == set(classes), f"{name}: display names and node classes differ"
        for node_id, cls in classes.items():
            assert callable(getattr(cls, "INPUT_TYPES", None)), f"{node_id} has no INPUT_TYPES"
            assert hasattr(cls, getattr(cls, "FUNCTION", "")), f"{node_id}: FUNCTION is not a method"


def test_node_ids_are_unique():
    seen = {}
    for name in MODULES:
        try:
            module = load(name)
        except ModuleNotFoundError as e:
            if (e.name or "").split(".")[0] in EXTERNAL:
                continue
            raise
        for node_id in module.NODE_CLASS_MAPPINGS:
            assert node_id not in seen, f"{node_id} is registered by both {seen[node_id]} and {name}"
            seen[node_id] = name
