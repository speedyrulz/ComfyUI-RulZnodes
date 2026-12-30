"""DeskinTexture with dimmed and empty masks, and Person Select: the text SAM 3 gets, odd
`mode` values, many prompts, running out of VRAM, waiting previews, and what the node's
page (web/person_select.js) does, run in Node.js with stand-ins for the browser.

No SAM 3 is run: FakeSam below stands in for it.
"""
import asyncio
import contextlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from PIL import Image

from conftest import ROOT, load

# --------------------------------------------------------------------------- DeskinTexture


def _silhouette(h=128, w=128, B=1):
    """Fine texture everywhere and a hard edge half way down."""
    gen = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    image = 0.7 + 0.012 * torch.sin(xx * 0.8) * torch.sin(yy * 0.8) + 0.01 * torch.randn(B, h, w, generator=gen)
    image[:, h // 2:] -= 0.45
    return image.clamp(0, 1)[..., None].repeat(1, 1, 1, 3)


DESKIN_ARGS = dict(detect="manual", period_px=8.0, band_width=1.0, strength=1.0, grain=0.0, mask_mode="auto_skin", seed=0)


def _change_at_the_edge(image, mask):
    out, _, _, info = load("deskin_texture").DeSkinTexture().run(image, mask=mask, **DESKIN_ARGS)
    middle = image.shape[1] // 2
    return (out - image).abs()[:, middle - 12:middle + 12].max().item(), info


def test_edge_protection_works_with_a_dimmed_mask():
    image = _silhouette()
    full = torch.ones(1, 128, 128)
    assert _change_at_the_edge(image, full * 0.51)[0] < 0.001
    for level in (0.5, 0.4):  # a weaker mask must not change the edge more (without protection: 23/255 at 0.5)
        change, info = _change_at_the_edge(image, full * level)
        assert change < 0.001
        assert "(0% of mask held back)" not in info


def test_dimmed_mask_gives_the_same_result_in_chunks():
    dk = load("deskin_texture")
    rgb = _silhouette(B=3).permute(0, 3, 1, 2)
    ramp = torch.linspace(0, 0.45, 128).expand(3, 1, 128, 128) * torch.tensor([0.0, 0.7, 1.0]).view(3, 1, 1, 1)
    whole = dk.deskin(rgb, ramp, period_px=8.0, grain=0.0)
    chunks = dk.deskin(rgb, ramp, period_px=8.0, grain=0.0, chunk=1)
    assert torch.allclose(whole[0], chunks[0], atol=1e-6)
    assert whole[3] == chunks[3] and "(0% of mask held back)" not in whole[3]


@pytest.mark.parametrize("shape", [(0, 128, 128), (0, 64, 80), (0, 1, 128, 128)])
def test_a_mask_without_frames_passes_the_image_through(shape):
    # What SAM3 Detect gives with individual_masks on when it finds nothing.
    image = _silhouette(B=2)
    out, _, used, info = load("deskin_texture").DeSkinTexture().run(image, mask=torch.zeros(shape), **DESKIN_ARGS)
    assert torch.equal(out, image)
    assert used.shape == (2, 128, 128) and not used.any()
    assert "mask is empty, nothing done" in info


# --------------------------------------------------------------------------- Person Select


def comfy_prompt_parts(text):
    """[(text SAM 3 gets, maximum)] as ComfyUI's SAM 3 tokenizer reads a prompt: with one part
    and a maximum of 1 it uses the text exactly as given."""
    parts = []
    for part in (p.strip() for p in text.replace("(", "").replace(")", "").split(",") if p.strip()):
        m = re.match(r"^(.+?)\s*:\s*([\d.]+)\s*$", part)
        parts.append((m.group(1).strip(), max(1, round(float(m.group(2))))) if m else (part, 1))
    if len(parts) <= 1 and (not parts or parts[0][1] == 1):
        return [(text, 1)]
    return parts


class FakeTrunk:
    def forward(self, x):
        return x


class FakeSam(torch.nn.Module):
    """Finds two boxes, left and right, for every prompt. Counts its passes and how many run at once."""

    def __init__(self):
        super().__init__()
        self.detector = types.SimpleNamespace(backbone={"vision_backbone": types.SimpleNamespace(trunk=FakeTrunk())})
        self.detected = self.running = self.most_running = 0
        self.wait = 0.0
        self.on_pass = None

    def forward(self, frame, text_embeddings=None, **kwargs):
        self.detected += 1
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            if self.on_pass is not None:
                self.on_pass()
            time.sleep(self.wait)
        finally:
            self.running -= 1
        masks = torch.full((1, 2, 8, 8), -5.0)
        masks[0, 0, :, :3] = masks[0, 1, :, 5:] = 5.0
        boxes = torch.tensor([[[0, 0, 0.375, 1], [0.625, 0, 1, 1]]])
        return {"scores": torch.tensor([[3.0, 2.0]]), "boxes": boxes, "masks": masks}


@pytest.fixture
def ps(monkeypatch, dirs):
    for name in ("comfy.ops", "comfy.sd"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    comfy = sys.modules["comfy"]
    for sub in ("ops", "sd"):
        if not hasattr(comfy, sub):
            monkeypatch.setattr(comfy, sub, sys.modules[f"comfy.{sub}"], raising=False)
    from server import PromptServer
    monkeypatch.setattr(PromptServer.instance, "prompt_queue", types.SimpleNamespace(currently_running={}))
    mod = load("person_select")
    for name in ("_images", "_latest", "_text_keys"):
        monkeypatch.setattr(mod, name, OrderedDict())

    def encode(handle, text):
        return [(torch.tensor([[float(b) for b in part.encode()]]), torch.ones(1, 1), most)
                for part, most in comfy_prompt_parts(text)]

    mod.sam = FakeSam()
    handle = {"key": "sam3", "clip": None, "sam": mod.sam, "dtype": torch.float32, "at": torch.device("cpu"), "target": None}
    monkeypatch.setattr(mod, "_models", {"sam3": handle})
    monkeypatch.setattr(mod, "_get_model", lambda name, device: handle)
    monkeypatch.setattr(mod, "_encode", encode)
    monkeypatch.setattr(mod, "_sam3_helpers", lambda: (
        lambda cond, device, dtype: cond,
        lambda sam, image, coarse, box, H, W, device, dtype, iterations: (coarse > 0)[None].float()))
    Image.fromarray(np.full((16, 16, 3), 90, np.uint8)).save(os.path.join(dirs["input"], "a.png"))
    return mod


def _resolve(ps, prompt="person", max_detections=20, device=None):
    return ps._resolve("a.png", "sam3", device, prompt, max_detections, 0.5, [])


@pytest.mark.parametrize("prompt, max_detections, expected", [
    ("person", 1, [("person", 1)]),
    ("person:1", 20, [("person", 1)]),
    ("person : 1.0", 20, [("person", 1)]),
    ("person:0", 20, [("person", 1)]),
    ("(tall person)", 1, [("tall person", 1)]),
    ("", 1, [("person", 1)]),
    ("person", 2, [("person", 2)]),
    ("person:1.6", 1, [("person", 2)]),
    ("person, dog", 1, [("person", 1), ("dog", 1)]),
    ("person:1, dog:3", 20, [("person", 1), ("dog", 3)]),
    ("(person:3)", 1, [("person", 1)]),
    ("(person:1.2)", 1, [("person", 1)]),
    ("person:3:1", 20, [("person", 1)]),
])
def test_the_maximum_is_never_part_of_the_text_sam3_gets(ps, prompt, max_detections, expected):
    assert comfy_prompt_parts(ps._prompt_text(prompt, max_detections)) == expected


def test_a_maximum_of_one_uses_what_was_found_already(ps):
    assert len(_resolve(ps, max_detections=20)["masks"]) == 2
    assert len(_resolve(ps, max_detections=1)["masks"]) == 1
    assert ps.sam.detected == 1


def test_an_empty_mode_counts_as_clicked_and_a_misspelled_one_is_refused(ps, monkeypatch, capsys):
    node = ps.RulZPersonSelect
    # ComfyUI leaves an input's value to VALIDATE_INPUTS only when it is a named parameter there.
    assert "mode" in inspect.signature(node.VALIDATE_INPUTS).parameters
    assert node.VALIDATE_INPUTS("a.png", mode="") is True
    assert node.VALIDATE_INPUTS("a.png", mode=None) is True  # connected
    assert node.VALIDATE_INPUTS("a.png", mode="each detected") is True
    assert node.VALIDATE_INPUTS("a.png", mode="each_detected") == "mode: 'each_detected' not in ['clicked', 'each detected']"
    run = dict(image="a.png", sam3_model="sam3", prompt="person", max_detections=20, threshold=0.5)
    clicked = node().select(**run, selection="[[0.1, 0.5]]", mode="clicked")
    capsys.readouterr()
    for mode in ("", None, "each"):
        out = node().select(**run, selection="[[0.1, 0.5]]", mode=mode)
        assert torch.equal(out[1], clicked[1]) and len(out[4]) == 1
        assert ("there is no mode 'each'" in capsys.readouterr().out) == (mode == "each")
        with pytest.raises(ValueError, match="nothing is selected"):
            node().select(**run, selection="[]", mode=mode)
    assert len(node().select(**run, selection="[]", mode="each detected")[4]) == 2


def test_many_prompts_are_all_kept_for_the_next_click(ps):
    prompt = ", ".join(f"thing {i}" for i in range(ps._DETS_PER_IMAGE + 3))
    first = _resolve(ps, prompt)
    ps.sam.detected = 0
    again = _resolve(ps, prompt)
    assert ps.sam.detected == 0
    assert again["shown"] == first["shown"]
    # Another prompt later brings the image back to the usual number.
    _resolve(ps, "cat")
    assert len(again["cached"].dets) == ps._DETS_PER_IMAGE


def test_many_prompts_respect_the_size_limit(ps, monkeypatch):
    monkeypatch.setattr(ps, "_CACHE_MAX_BYTES", 1)
    result = _resolve(ps, ", ".join(f"thing {i}" for i in range(ps._DETS_PER_IMAGE + 3)))
    assert len(result["cached"].dets) == ps._DETS_PER_IMAGE
    assert result["n_detected"] == 2 * (ps._DETS_PER_IMAGE + 3)


@pytest.mark.parametrize("second_gpu", [False, True])
def test_out_of_memory_frees_the_failed_pass_before_the_cache_is_emptied(ps, monkeypatch, second_gpu):
    left, alive = [], []

    def out_of_memory():
        activations = torch.zeros(1000)
        left.append(weakref.ref(activations))
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20 MiB.")

    ps.sam.on_pass = out_of_memory

    def note():
        alive.append(left[-1]() is not None)

    if second_gpu:
        monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "empty_cache", note)
        monkeypatch.setattr(ps, "_prepare", lambda handle: (torch.device("cpu"), torch.float32))
    else:
        monkeypatch.setattr(ps, "_prepare", lambda handle: handle.update(at="gpu") or (torch.device("cpu"), torch.float32))
        monkeypatch.setattr(ps, "_empty_cache", note)
    with pytest.raises(RuntimeError, match="Not enough free VRAM"):
        _resolve(ps, device=torch.device("cuda", 1) if second_gpu else None)
    assert alive == [False]


# ---------------------------------------------------------------- waiting previews


class _Request:
    def __init__(self, **body):
        self.body = dict({"image": "a.png", "sam3_model": "sam3"}, **body)

    async def json(self):
        return self.body


def _body(response):
    return json.loads(response.text)


def test_waiting_previews_leave_the_servers_threads_free(ps):
    ps.sam.wait = 0.6

    async def main():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))  # what the server sends files with
        previews = []
        for i in range(6):
            previews.append(asyncio.ensure_future(ps.detect(_Request(prompt=f"thing {i}", client="node", seq=i))))
            while not ps.sam.running and not previews[-1].done():  # the first one is in SAM 3 before the next is sent
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)  # the others are handed over to their thread
        await loop.run_in_executor(None, int)
        free = not any(p.done() for p in previews)  # a thread was free while the first preview still ran
        return free, await asyncio.gather(*previews)

    free, answers = asyncio.run(main())
    assert free
    # The one that had started ends at its next step, the ones in between never start.
    assert [a.status for a in answers] == [409] * 5 + [200]
    assert _body(answers[0]) == {"error": "stale"} and _body(answers[-1])["n_detected"] == 2
    assert ps.sam.detected == 2


def test_previews_and_a_run_use_sam3_one_at_a_time(ps):
    ps.sam.wait = 0.02
    results = []

    def node_runs():
        for i in range(8):
            results.append(ps.RulZPersonSelect().select("a.png", "sam3", f"run {i}", 20, 0.5, "[]", mode="each detected"))

    async def main():
        run = threading.Thread(target=node_runs)
        run.start()
        answers = await asyncio.gather(*(ps.detect(_Request(prompt=f"preview {i}", client=f"node {i}", seq=1)) for i in range(8)))
        await asyncio.get_running_loop().run_in_executor(None, run.join)
        return answers

    answers = asyncio.run(main())
    assert [_body(a)["n_detected"] for a in answers] == [2] * 8
    assert [len(r[4]) for r in results] == [2] * 8
    assert ps.sam.most_running == 1 and ps.sam.detected == 16
    assert getattr(ps._tls, "preview", False) is False  # the marks of a preview stay on its thread


# ---------------------------------------------------------------- web/person_select.js

BROWSER = r"""
const wait = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const requests = []; // everything asked of the server: [method, route or URL]
const files = {}; // file name -> its version
let headTime = 0; // how long a HEAD request takes
let detect; // answers a preview request
const recorded = [];

class El {
  constructor(tag) { Object.assign(this, { tag, style: {}, on: {}, children: [], width: 0, height: 0 }); }
  append(...c) { this.children.push(...c); }
  setAttribute() {}
  removeAttribute() {}
  addEventListener(type, fn) { (this.on[type] ??= []).push(fn); }
  fire(type, more = {}) { for (const fn of this.on[type] ?? []) fn({ preventDefault() {}, stopPropagation() {}, ...more }); }
  click() { this.fire("click"); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
  getContext() { return this.ctx ??= new Ctx(this); }
}
// An <img>: asks for its src; the test says whether it can show it.
class Img extends El {
  get src() { return this._src ?? ""; }
  set src(url) { this._src = url; requests.push(["GET", url]); }
  answer(type) { [this.naturalWidth, this.naturalHeight] = type === "load" ? [800, 1200] : [0, 0]; this.fire(type); }
}
// A 10x10 label map: one person at the left, one at the right.
class Ctx {
  constructor(canvas) { this.canvas = canvas; }
  drawImage() {}
  getImageData() { return { data: Uint8Array.from({ length: 400 }, (_, i) => (i % 4 ? 0 : (i / 4) % 10 < 5 ? 1 : 2)) }; }
  createImageData(w, h) { return { data: new Uint8Array(w * h * 4) }; }
  putImageData({ data }) { this.canvas.green = 0; for (let i = 0; i < data.length; i += 4) if (data[i + 1] === 230) this.canvas.green++; }
  beginPath() {} arc() {} fill() {} stroke() {} moveTo() {} lineTo() {}
}
globalThis.Image = class { naturalWidth = 10; naturalHeight = 10; set src(_) { setTimeout(() => this.onload()); } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.requestAnimationFrame = (fn) => fn();
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "" });
globalThis.document = { getElementById: () => ({}), createElement: (tag) => (tag === "img" ? new Img(tag) : new El(tag)) };
globalThis.FormData = class { append(_, file) { this.file = file; } };

let extension;
globalThis.app = {
  registerExtension: (e) => { extension = e; },
  graph: { setDirtyCanvas() {} },
  extensionManager: { workflow: { activeWorkflow: { changeTracker: { captureCanvasState: () => recorded.push(selection()) } } } },
};
globalThis.api = {
  addEventListener() {}, removeEventListener() {}, apiURL: (route) => `/api${route}`,
  fetchApi: async (route, options) => {
    if (route === "/upload/image") {
      requests.push(["upload", options.body.file.name]);
      return { status: 200, json: async () => ({ name: options.body.file.name }) };
    }
    requests.push([options.method, route]);
    if (options.method === "HEAD") {
      if (headTime) await wait(headTime);
      const file = new URLSearchParams(route.split("?")[1]).get("filename");
      return { ok: file in files, headers: { get: (h) => (h === "ETag" ? files[file] : null) } };
    }
    return detect(JSON.parse(options.body), options);
  },
};
const found = (body) => {
  const point_labels = body.points.map(([x]) => (x < 0.5 ? 0 : 1));
  const data = { width: 10, height: 10, count: 2, n_detected: 2, labels: "map", point_labels, selected: [...new Set(point_labels)] };
  return { ok: true, status: 200, json: async () => data };
};

await import("./person_select.mjs");
class NodeType {}
await extension.beforeRegisterNodeDef(NodeType, { name: "RulZPersonSelect" });

let node, img, overlay, status, clear;
const widget = (name) => node.widgets.find((w) => w.name === name);
const selection = () => widget("selection").value;
function newNode(saved) {
  node?.onRemoved();
  requests.length = recorded.length = 0;
  detect = async (body) => found(body);
  for (const name of Object.keys(files)) delete files[name];
  files["a.png"] = files["b.png"] = '"1"';
  node = Object.assign(new NodeType(), {
    size: [300, 100],
    widgets: Object.entries({ image: "a.png", sam3_model: "sam3", prompt: "person", max_detections: 20, threshold: 0.5, selection: "[]", device: "default", mode: "clicked" })
      .map(([name, value]) => ({ name, value, options: name === "mode" ? { values: ["clicked", "each detected"] } : {} })),
    addDOMWidget(name, type, element, options) { this.widgets.push({ name, element, options, value: "" }); },
    computeSize() { return [200, 150 + this.widgets.at(-1).options.getMinHeight()]; },
    setSize(size) { this.size = size; },
  });
  node.onNodeCreated();
  const [bar, stage] = widget("preview").element.children;
  [, clear, status] = bar.children;
  [img, overlay] = stage.children[0].children;
  if (saved) {
    node.size = saved.size;
    for (const [name, value] of Object.entries(saved.values)) widget(name).value = value;
    node.onConfigure();
  }
}
const pick = (name) => { widget("image").value = name; widget("image").callback(name); };
const drop = (...names) => { widget("preview").element.fire("drop", { dataTransfer: { files: names.map((name) => ({ name, type: "" })) } }); };
const pictures = () => requests.filter(([method, url]) => method === "GET").map(([, url]) => url);

const scenarios = {
  async mode() {
    const seen = [];
    for (const mode of ["", "each detected"]) { newNode({ size: [300, 100], values: { mode } }); seen.push(widget("mode").value); }
    return seen;
  },
  async replacedFile() {
    newNode(); await wait(200); // the first preview is asked for after 150 ms
    const first = pictures(); img.answer("load"); const height = node.size[1]; node.size = [300, 700];
    widget("threshold").callback(0.4); await wait(550);
    const unchanged = pictures().slice(first.length);
    files["a.png"] = '"2"'; widget("threshold").callback(0.3); await wait(550); img.answer("load");
    const replaced = pictures().slice(first.length);
    return { first: first.length, unchanged, replaced: replaced.length, differs: replaced[0] !== first[0], keptHeight: node.size[1] === 700 };
  },
  async cannotShow() {
    newNode(); pick("a.png"); await wait(30);
    img.answer("error"); // the browser cannot show the file: ask for a converted one
    const url = pictures().at(-1); img.answer("error"); // that failed as well
    const message = status.textContent; widget("threshold").callback(0.4); await wait(550);
    const after = status.textContent; pick("b.png"); await wait(30); img.answer("load");
    return { url: url.replace(/&v=[^&]*/, ""), message, after, next: status.textContent };
  },
  async missingFile() {
    newNode(); detect = async () => ({ ok: false, status: 400, json: async () => ({ error: "'gone.png' was not found. Pick another image or upload it again." }) });
    pick("gone.png"); await wait(200); // the server's answer comes before the browser gives up
    img.answer("error"); img.answer("error");
    return status.textContent;
  },
  async picturesFirst() {
    newNode(); await wait(200); const other = node, otherImg = img; node = null; // keep it: two nodes on the page
    headTime = 300; requests.length = 0;
    const kept = newNode; kept(); await wait(200);
    const early = requests.map(([method]) => method);
    await wait(300); headTime = 0;
    const all = requests.map(([method]) => method); other.onRemoved();
    return { early, order: [all.indexOf("GET"), all.indexOf("POST")] };
  },
  async clearDuringARun() {
    newNode(); await wait(200); overlay.fire("click", { clientX: 20, clientY: 50 }); await wait(30);
    const green = overlay.green; detect = async () => ({ ok: false, status: 409, json: async () => ({ error: "busy" }) });
    clear.click(); await wait(30);
    const cleared = [overlay.green, selection()];
    overlay.fire("click", { clientX: 20, clientY: 50 }); node.onRemoved();
    return { green, cleared, clickedAgain: [overlay.green, selection()] };
  },
  async undo() {
    newNode(); await wait(200); overlay.fire("click", { clientX: 20, clientY: 50 }); clear.click(); drop("new.png"); await wait(30);
    const now = [...recorded];
    const tracker = app.extensionManager.workflow.activeWorkflow.changeTracker;
    app.extensionManager.workflow.activeWorkflow.changeTracker = { checkState: () => recorded.push("old frontend") };
    clear.click(); app.extensionManager.workflow.activeWorkflow = null; clear.click();
    app.extensionManager.workflow.activeWorkflow = { changeTracker: tracker }; node.onRemoved();
    return { now, older: recorded.slice(now.length) };
  },
  async dropped() {
    newNode({ size: [300, 600], values: { selection: "[[0.2,0.5]]" } }); await wait(200);
    drop("workflow.json"); node.onDragDrop({ dataTransfer: { files: [{ name: "clip.mp4", type: "video/mp4" }] } }); await wait(30);
    const refused = [widget("image").value, selection(), status.textContent];
    drop("notes.pdf", "photo.HEIC", "other.png"); await wait(30);
    // by its type: a picture from a web page can be an AVIF or have no extension
    node.onDragDrop({ dataTransfer: { files: [{ name: "person", type: "image/avif" }] } }); await wait(30);
    return { refused, uploads: requests.filter(([method]) => method === "upload").map(([, name]) => name), image: widget("image").value, selection: selection() };
  },
  async flipping() {
    newNode(); const open = []; let answer;
    detect = (body, { signal }) => new Promise((resolve, reject) => {
      open.push(signal); signal?.addEventListener("abort", () => reject(signal.reason)); answer = () => resolve(found(body));
    });
    for (const name of ["a.png", "b.png", "a.png"]) { pick(name); await wait(30); }
    const waiting = open.filter((s) => !s?.aborted).length; answer(); await wait(30);
    const text = status.textContent; pick("b.png"); await wait(30); node.onRemoved();
    return { sent: open.length, waiting, text, afterRemoval: open.filter((s) => !s?.aborted).length };
  },
  async height() {
    newNode(); await wait(30); img.answer("load"); const fresh = node.size[1];
    newNode({ size: [300, 1200], values: {} }); await wait(30); img.answer("load"); const saved = node.size[1];
    pick("b.png"); await wait(30); img.answer("load"); const picked = node.size[1];
    newNode({ size: [300, 90], values: {} }); await wait(30); img.answer("load");
    return { fresh, saved, picked, tooSmall: node.size[1] };
  },
  async keyboard() {
    newNode(); await wait(200);
    const press = async (key, more) => { overlay.fire("keydown", { key, ...more }); await wait(30); return [status.textContent, selection()]; };
    const early = await press("Enter");
    const first = await press("ArrowRight"), one = await press("Enter");
    await press("ArrowRight"); const both = await press(" ", { shiftKey: true });
    let stopped = 0; overlay.fire("keydown", { key: "Delete", preventDefault: () => stopped++, stopPropagation: () => stopped++ });
    node.onRemoved();
    return { early, first, one, both, stopped };
  },
  async everyMatch() {
    newNode(); await wait(200);
    Object.assign(widget("mode"), { value: "each detected" }).callback();
    const text = status.textContent; overlay.fire("click", { clientX: 20, clientY: 50 }); await wait(30);
    const clicked = selection(), green = overlay.green; widget("selection").value = "[[0.8,0.5]]";
    detect = async () => ({ ok: true, status: 200, json: async () => ({ width: 10, height: 10, count: 2, n_detected: 1, labels: "map", point_labels: [1], selected: [1] }) });
    widget("threshold").callback(0.4); await wait(550); // the second mask is only there because of an old click
    const oldClick = [status.textContent, overlay.green];
    Object.assign(widget("mode"), { value: "clicked" }).callback(); node.onRemoved();
    return { text, clicked, green, oldClick, back: status.textContent };
  },
  async miss() {
    newNode(); await wait(200);
    detect = async () => ({ ok: true, status: 200, json: async () => ({ width: 10, height: 10, count: 2, n_detected: 2, labels: "map", point_labels: [-1], selected: [] }) });
    overlay.fire("click", { clientX: 20, clientY: 50 }); await wait(30); node.onRemoved();
    return status.textContent;
  },
};
const out = {};
for (const [name, run] of Object.entries(scenarios)) {
  try { out[name] = await run(); } catch (e) { out[name] = { failed: String(e?.stack ?? e) }; }
}
console.log(JSON.stringify(out));
process.exit(0);
"""


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("needs Node.js to run the frontend part")
    folder = tmp_path_factory.mktemp("web")
    with open(os.path.join(ROOT, "web", "person_select.js"), encoding="utf-8") as f:
        source = f.read()
    for name in ("app", "api"):
        line = f'import {{ {name} }} from "../../scripts/{name}.js";'
        assert line in source
        source = source.replace(line, f"const {name} = globalThis.{name};")
    (folder / "person_select.mjs").write_text(source, encoding="utf-8")
    (folder / "run.mjs").write_text(BROWSER, encoding="utf-8")
    done = subprocess.run(["node", "run.mjs"], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_page_repairs_an_empty_mode(browser):
    assert browser["mode"] == ["clicked", "each detected"]


def test_page_reloads_the_picture_only_when_the_file_changed(browser):
    assert browser["replacedFile"] == {"first": 1, "unchanged": [], "replaced": 1, "differs": True, "keptHeight": True}


def test_page_asks_for_a_converted_picture_and_keeps_the_message_when_there_is_none(browser):
    r = browser["cannotShow"]
    assert r["url"] == "/api/view?filename=a.png&subfolder=&type=input&preview=jpeg;90"
    assert r["message"] == r["after"] and r["message"].startswith("Could not display this image.")
    assert r["next"] == "2 found. Click one to select it."


def test_page_keeps_the_message_about_a_missing_file(browser):
    assert browser["missingFile"] == "'gone.png' was not found. Pick another image or upload it again."


def test_page_asks_for_pictures_before_previews(browser):
    # The browser opens about six connections, and a preview can hold one for a minute.
    r = browser["picturesFirst"]
    assert "POST" not in r["early"] and 0 <= r["order"][0] < r["order"][1]


def test_page_shows_a_cleared_selection_during_a_run(browser):
    assert browser["clearDuringARun"] == {
        "green": 50, "cleared": [0, "[]"], "clickedAgain": [50, "[[0.2,0.5]]"]}


def test_page_records_selection_changes_for_undo(browser):
    assert browser["undo"] == {"now": ["[[0.2,0.5]]", "[]", "[]"], "older": ["old frontend"]}


def test_page_refuses_dropped_files_that_are_not_images(browser):
    assert browser["dropped"] == {
        "refused": ["a.png", "[[0.2,0.5]]", "clip.mp4 is not a PNG, JPEG, WebP, BMP, GIF, TIFF or HEIC image."],
        "uploads": ["photo.HEIC", "person"], "image": "person", "selection": "[]"}


def test_page_drops_outdated_preview_requests(browser):
    assert browser["flipping"] == {
        "sent": 4, "waiting": 1, "text": "2 found. Click one to select it.", "afterRemoval": 0}


def test_page_keeps_the_saved_height_of_the_node(browser):
    r = browser["height"]
    assert r["saved"] == 1200
    assert r["fresh"] == r["picked"] > r["tooSmall"] == 406  # 406: everything still fits


def test_page_selects_with_the_keyboard(browser):
    r = browser["keyboard"]
    assert r["early"] == ["Press an arrow key first to go to a match.", "[]"]
    assert r["first"] == ["Match 1 of 2. Enter selects it.", "[]"]
    assert r["one"][0].startswith("1 selected of 2") and len(json.loads(r["one"][1])) == 1
    assert r["both"][0].startswith("2 selected of 2") and len(json.loads(r["both"][1])) == 2
    assert r["stopped"] == 0  # the other keys stay ComfyUI's


def test_page_says_that_each_detected_uses_every_match(browser):
    r = browser["everyMatch"]
    assert r["text"] == "2 found, all used. Clicks do not count."
    assert r["clicked"] == "[]" and r["green"] == 100
    assert r["oldClick"] == ["1 found, all used. Clicks do not count.", 50]
    assert r["back"].startswith("1 selected of 2")


def test_page_says_that_a_click_found_nothing(browser):
    assert browser["miss"] == "Nothing found at the red cross. Click the middle of what you want."
