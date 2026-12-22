"""ksampler_step: KSampler's settings plus the two switches, handed on unchanged to ComfyUI's sampling; and the
browser part that selects the next entry, run in node with a stand-in for the page."""
import json
import os
import shutil
import subprocess
import sys

import pytest

import conftest  # noqa: F401  (stubs comfy, folder_paths, ...)
from conftest import ROOT, load

ks = load("ksampler_step")


class FakeKSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "seed": ("INT", {"control_after_generate": True}), "steps": ("INT", {}),
            "cfg": ("FLOAT", {}), "sampler_name": (["euler", "heun"], {}), "scheduler": (["simple", "beta"], {}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "latent_image": ("LATENT",),
            "denoise": ("FLOAT", {}),
        }}


@pytest.fixture
def comfy_nodes(monkeypatch):
    nodes = sys.modules["nodes"]
    calls = []

    def common_ksampler(*args, **kwargs):
        calls.append((args, kwargs))
        return ({"samples": "out"},)

    monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", {"KSampler": FakeKSampler}, raising=False)
    monkeypatch.setattr(nodes, "common_ksampler", common_ksampler, raising=False)
    return calls


def test_inputs_are_ksamplers_with_a_switch_after_each_list(comfy_nodes):
    required = ks.RulZKSamplerStep.INPUT_TYPES()["required"]
    assert list(required) == [
        "model", "seed", "steps", "cfg", "sampler_name", "sampler_after_run", "scheduler", "scheduler_after_run",
        "positive", "negative", "latent_image", "denoise",
    ]
    for name in ("sampler_after_run", "scheduler_after_run"):
        assert required[name][0] == ["fixed", "increment"]
        assert required[name][1]["default"] == "fixed"


def test_samples_with_the_selected_values(comfy_nodes):
    out = ks.RulZKSamplerStep().sample(
        model="m", seed=7, steps=20, cfg=4.5, sampler_name="heun", sampler_after_run="increment",
        scheduler="beta", scheduler_after_run="fixed", positive="p", negative="n", latent_image="l", denoise=0.6)
    assert comfy_nodes == [(("m", 7, 20, 4.5, "heun", "beta", "p", "n", "l"), {"denoise": 0.6})]
    assert out["result"] == ({"samples": "out"}, "heun", "beta")
    assert out["ui"]["text"] == ["heun / beta"]


SCRIPT = r"""
let ext;
globalThis.app = { registerExtension: (e) => (ext = e), graph: { setDirtyCanvas() {} } };
await import("./ksampler_step.mjs");
class Node {}
await ext.beforeRegisterNodeDef(Node, { name: "RulZKSamplerStep" });
function make(sampler, scheduler) {
  const n = new Node();
  n.mode = 0;
  n.size = [10, 10];
  n.inputs = [];
  n.computeSize = () => [200, 100];
  n.setSize = (s) => (n.size = s);
  n.addWidget = (type, name, value, cb, options) => {
    const w = { type, name, value, options };
    n.widgets.push(w);
    return w;
  };
  n.widgets = [
    { name: "sampler_name", value: "a", options: { values: ["a", "b", "c"] } },
    { name: "sampler_after_run", value: sampler },
    { name: "scheduler", value: "y", options: { values: () => ["x", "y"] } },
    { name: "scheduler_after_run", value: scheduler },
  ];
  n.onNodeCreated();
  return n;
}
const run = (n, times) => {
  const seen = [];
  for (let i = 0; i < times; i++) {
    n.widgets.forEach((w) => w.afterQueued?.({}));
    seen.push(n.widgets[0].value + n.widgets[2].value);
  }
  return seen;
};
const out = {};
out.fixed = run(make("fixed", "fixed"), 2);
out.sampler = run(make("increment", "fixed"), 4);
out.scheduler = run(make("fixed", "increment"), 3);
out.both = run(make("increment", "increment"), 3);
const muted = make("increment", "increment");
muted.mode = 2;
out.muted = run(muted, 1);
const linked = make("increment", "increment");
linked.inputs = [{ widget: { name: "sampler_name" }, link: 5 }];
out.linked = run(linked, 1);
const gone = make("increment", "fixed");
gone.widgets[0].value = "removed";
out.gone = run(gone, 1);
const shown = make("fixed", "fixed");
shown.onExecuted({ text: ["a / x"] });
shown.onExecuted({ text: ["b / x"] });
out.shown = shown.widgets.slice(4).map((w) => [w.name, w.value, w.options.serialize]);
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_part_selects_the_next_entry(tmp_path):
    with open(os.path.join(ROOT, "web", "ksampler_step.js"), encoding="utf-8") as f:
        source = f.read()
    line = 'import { app } from "../../scripts/app.js";'
    assert line in source
    (tmp_path / "ksampler_step.mjs").write_text(source.replace(line, "const app = globalThis.app;"), encoding="utf-8")
    (tmp_path / "run.mjs").write_text(SCRIPT, encoding="utf-8")
    done = subprocess.run(["node", "run.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "fixed": ["ay", "ay"],
        "sampler": ["by", "cy", "ay", "by"],  # wraps after the last
        "scheduler": ["ax", "ay", "ax"],
        "both": ["bx", "cy", "ax"],
        "muted": ["ay"],
        "linked": ["ax"],  # a connected input is left alone, the other still moves
        "gone": ["ay"],  # a value no longer in the list: start at the first
        "shown": [["last run", "b / x", False]],
    }
