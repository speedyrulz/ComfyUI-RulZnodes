import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// "RulZ Load Image Batch (HEIC)": keeps a list of images on the node. Dropping (or
// picking) images adds them to the list, the `image` combo always shows the first
// one, and every queued run moves on to the next image. The last image stays
// selected (count 1) until more are added, which then replace it. With the
// `output_mode` toggle on, one run sends the whole list as an image list instead and
// marks the list spent.
export const NODE_NAME = "LoadImageBatchHEIC";
const IMAGE_RE = /\.(png|jpe?g|webp|bmp|gif|tiff?|jfif|heic|heif)$/i;
const ACCEPT = "image/*,.heic,.heif,image/heic,image/heif";

// The loaders find files by extension, so go by the name: an .avif or .svg is
// "image/..." too, but it would upload and then never load.
function isImageFile(file) {
  return IMAGE_RE.test(file.name);
}

function skippedNote(all, files) {
  const skipped = all.filter((f) => !files.includes(f)).map((f) => f.name);
  if (!skipped.length) return "";
  return `Skipped ${skipped.length} file${skipped.length === 1 ? "" : "s"} that ${
    skipped.length === 1 ? "is not a" : "are not"
  } PNG, JPEG, WebP, BMP, GIF, TIFF or HEIC image${skipped.length === 1 ? "" : "s"}: ${skipped
    .slice(0, 3)
    .join(", ")}${skipped.length > 3 ? ", ..." : ""}`;
}

function state(node) {
  node.properties ??= {};
  if (!Array.isArray(node.properties.rulz_queue)) node.properties.rulz_queue = [];
  return node.properties;
}

function comboWidget(node) {
  return node.widgets?.find((w) => w.name === "image");
}

function widgetByName(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

// With output_mode connected to another node, that node decides and the toggle means nothing.
function modeLinked(node) {
  return node.inputs?.some((i) => i.name === "output_mode" && i.link != null) ?? false;
}

function listMode(node) {
  return !modeLinked(node) && widgetByName(node, "output_mode")?.value === true;
}

// --- what a queued run really contains -------------------------------------------
// ComfyUI calls `afterQueued` on every node of the graph, also when the node was muted, bypassed or not
// needed for the outputs that were run. The list may only move on when its node is part of the run, so the
// last prompt that was sent is kept to look that up.
let runs = []; // [{ data, targets, ids }]: a pack that wraps api.queuePrompt can send more than one prompt

function watchQueue() {
  const queuePrompt = api.queuePrompt;
  api.queuePrompt = function (number, data, options) {
    // `data` itself, not data.output: other packs that queue a part of the graph replace its output.
    runs = [...runs.slice(-7), { data, targets: options?.partialExecutionTargets }];
    return queuePrompt.apply(this, arguments);
  };
}

// Ids of the nodes a run needs: the output nodes (only the chosen ones, if any) and everything they depend on.
export function neededNodes(output, targets, isOutputNode) {
  const all = Object.keys(output);
  let todo = targets?.length ? targets.map(String) : all.filter((id) => isOutputNode(output[id].class_type));
  if (!todo.length) todo = all; // the node definitions do not say which are output nodes
  const ids = new Set();
  while (todo.length) {
    const id = todo.pop();
    if (ids.has(id) || !output[id]) continue;
    ids.add(id);
    for (const v of Object.values(output[id].inputs ?? {})) {
      if (Array.isArray(v) && v.length === 2) todo.push(String(v[0])); // a link: [node id, output index]
    }
  }
  return ids;
}

// The sent prompt that needs node `id`, if any.
function runWith(id) {
  return runs.find((run) => {
    if (!run.data?.output) return true;
    run.ids ??= neededNodes(
      run.data.output,
      run.targets,
      (type) => globalThis.LiteGraph?.registered_node_types?.[type]?.nodeData?.output_node === true
    );
    return run.ids.has(id);
  });
}

// Whether prompt node `id` ran in list mode. When output_mode is connected, only the value of a node that just
// holds a Boolean can be known here; for any other the list moves on by one image, as in the default mode.
export function ranInListMode(output, id) {
  const mode = output[id]?.inputs?.output_mode;
  if (!Array.isArray(mode)) return mode === true;
  const source = output[mode[0]];
  const values = Object.values(source?.inputs ?? {});
  return values.length === 1 && values[0] === true && !/not|inver|negat/i.test(source.class_type);
}

// Newer frontends give widgets a `hidden` accessor. Mixing it with the legacy
// type swap leaves the widget stuck hidden, so use one or the other.
function hasNativeHidden(widget) {
  for (let o = widget; o; o = Object.getPrototypeOf(o)) {
    if (Object.getOwnPropertyDescriptor(o, "hidden")?.set) return true;
  }
  return false;
}

function setWidgetVisible(widget, visible) {
  if (!widget) return;
  if (hasNativeHidden(widget)) {
    widget.hidden = !visible;
    return;
  }
  if (widget._rulzOrigType === undefined) {
    widget._rulzOrigType = widget.type;
    widget._rulzOrigComputeSize = widget.computeSize;
  }
  widget.type = visible ? widget._rulzOrigType : "hidden";
  widget.computeSize = visible ? widget._rulzOrigComputeSize : () => [0, -4];
}

function updateStatus(node) {
  const { rulz_queue: queue, rulz_spent: spent } = state(node);
  const status = widgetByName(node, "queue");
  const upload = node._rulzUpload;
  if (status && upload) {
    status.value = `uploading ${upload.done + 1} / ${upload.total}`;
  } else if (status) {
    const n = queue.length;
    const count = `${n} image${n === 1 ? "" : "s"}`;
    // With an empty list a run still loads the picture the node shows.
    if (!n) status.value = comboWidget(node)?.value ? "empty, runs image above" : "drop images here";
    else if (modeLinked(node)) status.value = `${count}, output_mode is connected`;
    else if (listMode(node)) status.value = `${count}, ${spent ? "already sent" : "sent as one list"}`;
    else status.value = spent && n === 1 ? "done, last image stays" : `${count} available`;
  }
  app.graph.setDirtyCanvas(true, true);
}

// Point the combo at the head of the list. Calling its callback makes the
// frontend refresh the preview, as when the user picks a file.
function showHead(node) {
  const combo = comboWidget(node);
  const head = state(node).rulz_queue[0];
  if (combo && head && combo.value !== head) {
    const values = combo.options?.values;
    if (Array.isArray(values) && !values.includes(head)) values.push(head);
    node._rulzSyncing = true;
    try {
      combo.value = head;
      combo.callback?.(head);
    } finally {
      node._rulzSyncing = false;
    }
  }
  updateStatus(node);
}

// Also used by the RulZ Image Browser sidebar tab (image_browser.js).
export function addImages(node, paths) {
  if (!paths.length) return;
  const s = state(node);
  // Once the last image has been queued it is spent: new images replace it.
  if (s.rulz_spent) s.rulz_queue = [];
  s.rulz_queue.push(...paths);
  s.rulz_spent = false;
  showHead(node);
}

// Whether `path` is the copy the Mask Editor has just saved. Its name ends in the time it was saved. Pasting an
// image from Clipspace gives the same kind of name, but with the time of an earlier edit.
function justMasked(node, path) {
  if (!String(path).startsWith("clipspace/")) return false;
  // Pasted from another node, which still shows it.
  if (app.graph.nodes?.some((n) => n !== node && n.widgets?.some((w) => w.value === path))) return false;
  const savedAt = Number(/-(\d{13})\.\w+/.exec(path)?.[1]);
  return !savedAt || Math.abs(Date.now() - savedAt) < 60000; // older editors use another number
}

// The masked copy takes the place of the image it was made from.
function replaceHead(node, path) {
  const s = state(node);
  s.rulz_queue[0] = path;
  s.rulz_spent = false;
  updateStatus(node);
}

async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file);
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (resp.status !== 200) throw new Error(`${resp.status} ${resp.statusText}`);
  const data = await resp.json();
  return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

async function uploadFiles(node, fileList) {
  const all = [...(fileList ?? [])];
  const files = all.filter(isImageFile);
  const skipped = skippedNote(all, files);
  if (skipped) showNotice("warn", skipped);
  files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const paths = [];
  const failed = [];
  // Shown in the queue line. A second drop while one is uploading adds to the same count.
  const upload = (node._rulzUpload ??= { done: 0, total: 0 });
  upload.total += files.length;
  // One at a time so the list keeps the sorted order.
  for (const file of files) {
    updateStatus(node);
    try {
      paths.push(await uploadFile(file));
    } catch (e) {
      console.error(`[LoadImageBatchHEIC] upload of ${file.name} failed`, e);
      failed.push(`${file.name}: ${e?.message ?? e}`);
    }
    upload.done++;
  }
  if (upload.done === upload.total) node._rulzUpload = null;
  addImages(node, paths);
  updateStatus(node);
  if (failed.length) reportFailures(failed);
  return files.length > 0;
}

// Without this a failed file just leaves the list one image short.
function reportFailures(failed) {
  const detail = `Could not upload ${failed.length} image${failed.length === 1 ? "" : "s"}: ${failed.slice(0, 3).join("; ")}${
    failed.length > 3 ? "; ..." : ""
  }`;
  showNotice("error", detail);
}

function showNotice(severity, detail) {
  const toast = app.extensionManager?.toast;
  if (toast?.add) toast.add({ severity, summary: "RulZ Load Image Batch (HEIC)", detail, life: 8000 });
  else alert(detail);
}

function openPicker(node) {
  const input = document.createElement("input");
  input.type = "file";
  input.multiple = true;
  input.accept = ACCEPT;
  input.onchange = () => uploadFiles(node, input.files);
  input.click();
}

app.registerExtension({
  name: "RulZnodes.heicBatch",
  init: watchQueue,
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      state(this);

      // Display only. Not `disabled`: current frontends draw a disabled widget
      // without its value. read_only makes it read-only in Vue nodes mode, and the
      // no-op click keeps the canvas from opening an edit prompt.
      const status = this.addWidget("text", "queue", "", () => {}, { serialize: false, read_only: true });
      status.onClick = () => {};

      // The backend gets the list through this hidden text widget. Its stored value
      // is never trusted: it is computed from the node's list at queue time.
      // ComfyUI asks for it only when the node goes into the prompt, so this is also where the node's id in
      // that prompt is noted (inside subgraphs it differs from this.id).
      const promptIds = new Set();
      const listWidget = widgetByName(this, "image_list");
      if (listWidget) {
        listWidget.serializeValue = (promptNode) => {
          promptIds.add(String(promptNode?.id ?? this.id));
          return listMode(this) || modeLinked(this) ? state(this).rulz_queue.join("\n") : "";
        };
        setWidgetVisible(listWidget, false);
      }
      const modeWidget = widgetByName(this, "output_mode");
      if (modeWidget) {
        const modeCallback = modeWidget.callback;
        modeWidget.callback = (...args) => {
          const cr = modeCallback?.apply(modeWidget, args);
          updateStatus(this);
          return cr;
        };
      }

      const combo = comboWidget(this);
      if (combo) {
        // Uploads via the stock button, pastes and dropdown picks all land here.
        const callback = combo.callback;
        combo.callback = (...args) => {
          const cr = callback?.apply(combo, args);
          if (this._rulzSyncing || !combo.value) return cr;
          if (justMasked(this, combo.value) && state(this).rulz_queue.length) {
            replaceHead(this, combo.value);
          } else {
            addImages(this, [combo.value]);
          }
          return cr;
        };

        const beforeQueued = combo.beforeQueued;
        combo.beforeQueued = (...args) => {
          beforeQueued?.apply(combo, args);
          promptIds.clear();
          runs = [];
        };

        const afterQueued = combo.afterQueued;
        combo.afterQueued = (...args) => {
          afterQueued?.apply(combo, args);
          const id = [...promptIds].find((i) => !runs.length || runWith(i)); // nothing seen here: it was in the prompt
          promptIds.clear();
          if (id === undefined) return; // not part of this run: nothing was loaded
          const s = state(this);
          const output = runWith(id)?.data?.output;
          if (output ? ranInListMode(output, id) : listMode(this)) {
            // The whole list went out in this run: keep it shown, and let the next
            // images replace it.
            if (s.rulz_queue.length) s.rulz_spent = true;
          } else if (s.rulz_queue.length > 1) {
            // Images are still waiting, so the list is not spent (it may have been
            // marked spent by a list-mode run before the toggle was switched off).
            s.rulz_spent = false;
            s.rulz_queue.shift();
            showHead(this);
          } else if (s.rulz_queue.length === 1) {
            s.rulz_spent = true;
          }
          updateStatus(this);
        };
      }

      // The stock upload button only takes one file; let it take several.
      const upload = this.widgets?.find((w) => w.type === "button" && w !== status);
      if (upload) {
        upload.callback = () => openPicker(this);
        upload.label = "Choose images to upload";
      }

      const clear = this.addWidget("button", "clear list", null, () => {
        Object.assign(state(this), { rulz_queue: [], rulz_spent: false });
        updateStatus(this);
      }, { serialize: false });
      if (clear) clear.label = "Clear list";

      // Nodes 2.0 does not show the stock button. This one takes its place there and stays out of the classic
      // view, which has the stock one. Last and not saved, so saved widget values keep their positions.
      const perView = "visibility" in (combo ?? {}); // this frontend can show a widget in one view only
      if (perView || globalThis.LiteGraph?.vueNodesMode) {
        const pick = this.addWidget("button", "upload images", null, () => openPicker(this), {
          serialize: false,
          surfaces: { canvas: "never", vueNode: "shown", panel: "shown" },
        });
        pick.serialize = false;
        pick.label = "Choose images to upload";
      }

      // Replace the stock single-file drop handler.
      this.onDragOver = (e) => !!e?.dataTransfer?.types?.includes?.("Files");
      this.onDragDrop = (e) => {
        const files = e?.dataTransfer?.files;
        if (!files?.length) return false;
        uploadFiles(this, files);
        return true;
      };

      updateStatus(this);
      return r;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConnectionsChange?.apply(this, arguments);
      updateStatus(this); // output_mode may have been connected or disconnected
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      // A saved workflow from before the toggle existed can load another widget's
      // value (such as the old status text) into it by position; only a real
      // boolean counts.
      const modeWidget = widgetByName(this, "output_mode");
      if (modeWidget && typeof modeWidget.value !== "boolean") modeWidget.value = false;
      showHead(this);
      return r;
    };
  },
});
