import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// "RulZ Random Prompt Selector": a browser can't hand the server a local file path,
// so the button uploads the chosen file to ComfyUI's input folder and selects it in
// the `prompt_file` combo. Uploading overwrites, so picking an edited copy of a file
// replaces the old one rather than creating "name (1).txt".
const NODE_NAME = "RandomPromptSelector";

async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file);
  body.append("overwrite", "true");
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (resp.status !== 200) throw new Error(`${resp.status} ${resp.statusText}`);
  return (await resp.json()).name;
}

function selectFile(node, name) {
  const combo = node.widgets?.find((w) => w.name === "prompt_file");
  if (!combo) return;
  const values = combo.options?.values;
  if (Array.isArray(values) && !values.includes(name)) {
    values.push(name);
    values.sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
  }
  combo.value = name;
  combo.callback?.(name);
  app.graph.setDirtyCanvas(true, true);
}

function openPicker(node) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".txt,text/plain";
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    // A toast, not alert(): alert() blocks the whole page until it is dismissed.
    const toast = (severity, detail) =>
      app.extensionManager?.toast?.add?.({ severity, summary: "RulZ Random Prompt Selector", detail, life: 8000 });
    // The file dialog lets any file through; the run would only fail later, with ComfyUI's own list error.
    if (!/\.txt$/i.test(file.name)) {
      toast("warn", `${file.name} is not a .txt file. Pick a text file with one prompt per line.`);
      return;
    }
    const values = node.widgets?.find((w) => w.name === "prompt_file")?.options?.values;
    const listed = Array.isArray(values) ? [...values] : [];
    try {
      const name = await uploadFile(file);
      selectFile(node, name);
      // Picking an edited copy leaves the node looking the same, so say that it worked, and what it replaced.
      const replaced = listed.includes(name);
      toast("success", replaced ? `Replaced ${name} in the input folder and selected it.` : `Added ${name} to the input folder and selected it.`);
    } catch (e) {
      console.error(`[RulZ Random Prompt Selector] upload of ${file.name} failed`, e);
      toast("error", `Could not upload ${file.name}: ${e.message}`);
    }
  };
  input.click();
}

app.registerExtension({
  name: "RulZnodes.randomPromptSelector",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const browse = this.addWidget("button", "browse for text file", null, () => openPicker(this));
      browse.label = "Browse for text file";
      browse.serialize = false; // keep it out of the workflow's saved widget values
      return r;
    };

    // Shows "prompt n of total" after each run.
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const text = message?.text?.[0];
      if (!text) return;
      let w = this.widgets?.find((w) => w.name === "status");
      if (!w) {
        // Display only, as on RulZ Simple Load Image Batch: read_only for Vue nodes mode,
        // and the no-op click keeps the canvas from opening an edit prompt.
        w = this.addWidget("text", "status", "", () => {}, { serialize: false, read_only: true });
        w.onClick = () => {};
      }
      w.value = text;
      const size = this.computeSize();
      this.setSize([Math.max(this.size[0], size[0]), Math.max(this.size[1], size[1])]);
      app.graph.setDirtyCanvas(true, true);
    };
  },
});
