import { app } from "../../scripts/app.js";

// "RulZ KSampler Step": after each queued run, selects the next sampler and / or scheduler
// when its switch is on "increment", and shows what the last finished run used.
const NODE_NAME = "RulZKSamplerStep";
const PAIRS = [
  ["sampler_name", "sampler_after_run"],
  ["scheduler", "scheduler_after_run"],
];
const NEVER = 2; // LiteGraph modes: a muted or bypassed node does not run
const BYPASS = 4;

function selectNext(node, name) {
  const combo = node.widgets?.find((w) => w.name === name);
  // A connected input decides the value, not the dropdown.
  if (!combo || node.inputs?.some((i) => i.widget?.name === name && i.link != null)) return;
  let values = combo.options?.values;
  if (typeof values === "function") values = values(combo, node);
  if (!Array.isArray(values) || !values.length) return;
  combo.value = values[(values.indexOf(combo.value) + 1) % values.length];
  combo.callback?.(combo.value);
}

app.registerExtension({
  name: "RulZnodes.ksamplerStep",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      for (const [name, control] of PAIRS) {
        const w = this.widgets?.find((w) => w.name === control);
        if (!w) continue;
        // Only the browser uses the switch. Sent as it is, changing it would make ComfyUI sample a finished
        // image again, so the prompt always says "fixed". The saved workflow keeps the real setting.
        w.serializeValue = () => "fixed";
        // ComfyUI calls this once per queued run, after the run's values were sent.
        const afterQueued = w.afterQueued;
        w.afterQueued = (...args) => {
          afterQueued?.apply(w, args);
          if (w.value !== "increment" || this.mode === NEVER || this.mode === BYPASS) return;
          selectNext(this, name);
          app.graph.setDirtyCanvas(true, true);
        };
      }
      return r;
    };

    // The dropdowns already show the next run's values, so say which ones the last run used.
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const text = message?.text?.[0];
      if (!text) return;
      let w = this.widgets?.find((w) => w.name === "last run");
      if (!w) {
        // Display only, as on RulZ Simple Load Image Batch.
        w = this.addWidget("text", "last run", "", () => {}, { serialize: false, read_only: true });
        w.onClick = () => {};
      }
      w.value = text;
      // A long sampler name leaves no room for the "last run" label: Nodes 2.0 drops it, the classic view cuts it
      // short. The classic view has room for about 20 characters at the default width. Only a longer text than any
      // before widens the node, so one made narrower again stays so.
      const longest = w.rulzLongest ?? (globalThis.LiteGraph?.vueNodesMode ? 0 : 20);
      if (text.length > longest) {
        w.rulzLongest = text.length;
        const width = Math.max(340, 130 + 6.5 * text.length);
        if (this.size[0] < width) this.setSize([width, this.size[1]]);
      }
      const size = this.computeSize();
      this.setSize([Math.max(this.size[0], size[0]), Math.max(this.size[1], size[1])]);
      app.graph.setDirtyCanvas(true, true);
    };
  },
});
