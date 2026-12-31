import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// "RulZ Person Select (SAM3)": shows the image on the node with every mask SAM 3
// found drawn over it. Click a mask to select it (Shift-click for several). The
// clicked points are kept in the hidden `selection` widget; the backend
// (person_select.py) turns them into masks the same way for this preview and for
// the node's outputs.

const NODE_NAME = "RulZPersonSelect";
const ROUTE = "/rulz/person_select/detect";
const DETECT_WIDGETS = ["sam3_model", "prompt", "max_detections", "threshold", "device"];
const MIN_HEIGHT = 256;
const MAX_AUTO_HEIGHT = 596;
const TOOLBAR_HEIGHT = 66; // the buttons, and two lines of status text under them
// While a workflow keeps the main GPU busy, ask again this often in case the
// "queue empty" status event arrives before the busy reply does.
const BUSY_RETRY_MS = 4000;
// The file types the node lists.
const IMAGE_RE = /\.(png|jpe?g|webp|bmp|gif|tiff?|jfif|heic|heif)$/i;
const KEYS_HINT =
  "Matches found in the picture. Arrow keys go through them. Enter selects only that one, or deselects it if it is the " +
  "only one. Shift+Enter adds or removes it.";
const CANNOT_DISPLAY = "Could not display this image. To click on it, use a PNG or JPEG copy.";

const COLOR_SELECTED = [40, 230, 120, 120];
const COLOR_SELECTED_HOVER = [40, 230, 120, 200]; // or the keyboard would not show which selected match it is on
const COLOR_HOVER = [255, 215, 60, 110];
const COLOR_OTHER = [70, 140, 255, 60];

function hasNativeHidden(widget) {
  for (let o = widget; o; o = Object.getPrototypeOf(o)) {
    if (Object.getOwnPropertyDescriptor(o, "hidden")?.set) return true;
  }
  return false;
}

function hideWidget(widget) {
  if (!widget) return;
  if (hasNativeHidden(widget)) {
    widget.hidden = true;
    return;
  }
  widget.type = "hidden";
  widget.computeSize = () => [0, -4];
}

function viewRoute(name) {
  const slash = name.lastIndexOf("/");
  const params = new URLSearchParams({
    filename: slash < 0 ? name : name.slice(slash + 1),
    subfolder: slash < 0 ? "" : name.slice(0, slash),
    type: "input",
  });
  return `/view?${params}`;
}

// The picture's URL, with the file's version as the server reports it. A file replaced under
// the same name gets a new URL; an unchanged one still comes from the browser's cache.
async function viewUrl(name) {
  const route = viewRoute(name);
  let version = null;
  try {
    const resp = await api.fetchApi(route, {
      method: "HEAD",
      cache: "no-store",
      signal: AbortSignal.timeout?.(5000),
    });
    if (resp.ok) version = resp.headers.get("ETag") ?? resp.headers.get("Last-Modified");
  } catch {
    // no answer (in time): the picture's own request will show what is wrong
  }
  return api.apiURL(version ? `${route}&v=${encodeURIComponent(version)}` : route);
}

// ComfyUI records the workflow for undo on mouse up. A click changes the selection after that
// (and an upload ends later still), so record it again, as ComfyUI's own widgets do.
function recordForUndo() {
  const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  if (tracker?.captureCanvasState) tracker.captureCanvasState();
  else tracker?.checkState?.(); // older frontends
}

// Nodes that still look up their picture's URL. The browser opens only about six connections to
// ComfyUI and a preview can hold one for a minute, so previews wait until the pictures have been asked for.
const lookingUp = new Set();

async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file);
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (resp.status !== 200) throw new Error(`${resp.status} ${resp.statusText}`);
  const data = await resp.json();
  return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

function decodeLabels(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, 0, 0);
      const rgba = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      // 16-bit labels: red is the low byte, green the high byte.
      const labels = new Uint16Array(canvas.width * canvas.height);
      for (let i = 0; i < labels.length; i++) labels[i] = rgba[i * 4] | (rgba[i * 4 + 1] << 8);
      resolve({ labels, width: canvas.width, height: canvas.height });
    };
    img.onerror = () => reject(new Error("could not decode the mask preview"));
    img.src = url;
  });
}

// Identifies this node's preview requests to the server, which skips the ones a
// newer request from the same node has replaced. Random rather than the node id:
// two tabs with the same workflow must not replace each other's requests.
function clientId() {
  return globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

// The toolbar buttons use inline styles, which cannot express :focus-visible, so the
// focus ring comes from one stylesheet shared by every node.
function addStyles() {
  if (document.getElementById("rulz-ps-style")) return;
  const style = document.createElement("style");
  style.id = "rulz-ps-style";
  // A lighter tint of the RulZ red on the buttons: the red itself is under 3:1 on a dark node. On the picture the red
  // has a white line beside it, so it shows on every picture.
  style.textContent =
    ".rulz-ps-btn:focus-visible { outline: 2px solid #f8434e; outline-offset: 2px; }" +
    ".rulz-ps-overlay:focus { outline: none; }" +
    ".rulz-ps-overlay:focus-visible { outline: 2px solid #ed000d; outline-offset: -2px; box-shadow: inset 0 0 0 4px #fff; }";
  document.head.append(style);
}

function setup(node) {
  addStyles();
  const widget = (name) => node.widgets?.find((w) => w.name === name);
  const imageWidget = widget("image");
  const selectionWidget = widget("selection");
  hideWidget(selectionWidget);

  // state.map: label map from the server; state.selected / pointLabels: its answer
  // for the current points.
  const state = {
    map: null,
    count: 0, // matches the server found, those at clicked points included
    detected: 0, // the first of them, found without a click: "each detected" takes only these
    areas: null, // the pixels each match covers, in label order; null from a server that does not say
    size: [0, 0], // the picture's own width and height; the label map is scaled down
    selected: new Set(),
    pointLabels: [],
    withClicks: true, // whether the matches shown were looked up with the clicked points
    hover: 0,
    keys: false, // the picture was last used with the keyboard: the status line names keys, not clicks
    seq: 0,
    client: clientId(),
    request: null, // AbortController of the newest preview request
    waiting: false,
    autoHeight: MIN_HEIGHT,
    fitHeight: true, // set the node's height to suit the next picture
    pictureSeq: 0,
    pictureUrl: null, // null: a new picture's URL is being looked up
    pictureFailed: false,
  };

  const root = document.createElement("div");
  root.style.cssText = "display:flex;flex-direction:column;width:100%;height:100%;min-height:0;gap:4px;";
  const bar = document.createElement("div");
  // The padding is room for the buttons' focus ring (2px, 2px away), and the bar grows when the buttons take two rows.
  bar.style.cssText = `display:flex;flex-wrap:wrap;align-content:flex-start;align-items:center;gap:4px 6px;box-sizing:border-box;min-height:${TOOLBAR_HEIGHT - 4}px;padding:4px 4px 0;flex:none;font:12px sans-serif;`;
  const uploadBtn = document.createElement("button");
  uploadBtn.textContent = "Upload image";
  uploadBtn.title = "Upload an image to this node";
  const clearBtn = document.createElement("button");
  clearBtn.textContent = "Clear selection";
  clearBtn.title = "Deselect every mask";
  for (const b of [uploadBtn, clearBtn]) {
    b.className = "rulz-ps-btn";
    b.style.cssText =
      "cursor:pointer;padding:4px 8px;flex:none;font-size:12px;white-space:nowrap;border-radius:4px;" +
      "border:1px solid var(--border-color, #444);background:var(--comfy-input-bg, #222);color:var(--input-text, #ddd);";
  }
  const status = document.createElement("span");
  // 2px closer to the buttons: with the room above them the bar stays as tall as it was.
  status.style.cssText = "flex:1 1 100%;min-width:0;height:32px;min-height:32px;max-height:144px;margin-top:-2px;line-height:16px;overflow:hidden auto;overflow-wrap:anywhere;opacity:0.85;";
  // Screen readers announce each new status ("3 found", errors) without a focus move.
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  bar.append(uploadBtn, clearBtn, status);

  const stage = document.createElement("div");
  stage.style.cssText = "position:relative;flex:1;min-height:0;display:flex;align-items:center;justify-content:center;overflow:hidden;";
  const frame = document.createElement("div");
  frame.style.cssText = "position:relative;flex:none;";
  const img = document.createElement("img");
  img.draggable = false;
  img.alt = "";
  // Transparent text: a picture that cannot be shown keeps the broken-picture mark, without its alt text drawn
  // over the node (the status line names the file).
  img.style.cssText = "display:block;width:100%;height:100%;user-select:none;color:transparent;";
  const overlay = document.createElement("canvas");
  overlay.style.cssText = "position:absolute;inset:0;width:100%;height:100%;cursor:crosshair;";
  overlay.className = "rulz-ps-overlay";
  overlay.tabIndex = 0;
  overlay.setAttribute("role", "group");
  overlay.setAttribute("aria-label", KEYS_HINT);
  frame.append(img, overlay);
  stage.append(frame);
  root.append(bar, stage);

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*,.heic,.heif";
  fileInput.style.display = "none";
  root.append(fileInput);

  const setStatus = (text, isError = false) => {
    state.isError = isError;
    status.textContent = text;
    status.title = text;
    // ComfyUI's error red alone is too dark on a node (about 2:1), so it is mixed with the text colour.
    status.style.color = isError ? "color-mix(in srgb, var(--error-text, #ff8a8e) 45%, var(--input-text, #ddd))" : "var(--input-text, #ddd)";
    status.style.opacity = isError ? "1" : "0.85";
    // An error ends with what to do, so it takes the lines it needs from the picture. Other texts keep their two
    // lines, so the picture does not move with every click.
    status.style.height = isError ? "auto" : "32px";
  };

  const getPoints = () => {
    try {
      const v = JSON.parse(selectionWidget.value || "[]");
      return Array.isArray(v) ? v.filter((p) => Array.isArray(p) && p.length === 2) : [];
    } catch {
      return [];
    }
  };
  const setPoints = (points) => {
    selectionWidget.value = JSON.stringify(points.map(([x, y]) => [+x.toFixed(4), +y.toFixed(4)]));
  };

  // "each detected": the run takes every match and does not look at the clicks.
  const everyMatch = () => widget("mode")?.value === "each detected";
  const minShare = () => Math.max(0, Number(widget("min_area_percent")?.value) || 0);
  const minText = () => `${minShare() < 0.01 ? +minShare().toPrecision(1) : +minShare().toFixed(2)}%`;
  // "each detected" is previewed without the clicks, as it runs: what a click added can lie over a detected match.
  const clicksDiffer = () =>
    state.withClicks === everyMatch() && (everyMatch() ? state.count > state.detected : getPoints().length > 0);
  // "each detected": whether the run takes this match, by the same test as _each_detected in person_select.py.
  function isUsed(label) {
    if (label > state.detected) return false;
    if (!state.areas) return true;
    const area = state.areas[label - 1];
    return area > 0 && area >= (state.size[0] * state.size[1] * minShare()) / 100;
  }

  // Fit the frame (image + overlay) inside the stage, keeping the image's shape.
  function layout() {
    const w = img.naturalWidth, h = img.naturalHeight;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    if (!w || !h || !sw || !sh) return;
    const scale = Math.min(sw / w, sh / h);
    frame.style.width = `${Math.floor(w * scale)}px`;
    frame.style.height = `${Math.floor(h * scale)}px`;
  }
  const resizeObserver = new ResizeObserver(layout);
  resizeObserver.observe(stage);

  function draw() {
    const map = state.map;
    if (!map) {
      overlay.width = overlay.height = 1;
      return;
    }
    if (overlay.width !== map.width || overlay.height !== map.height) {
      overlay.width = map.width;
      overlay.height = map.height;
    }
    const ctx = overlay.getContext("2d");
    const every = everyMatch();
    overlay.style.cursor = every ? "default" : "crosshair";
    overlay.setAttribute("aria-label", every ? "Matches found in the picture. In each detected mode there is nothing to select." : KEYS_HINT);
    const out = ctx.createImageData(map.width, map.height);
    const data = out.data;
    for (let i = 0; i < map.labels.length; i++) {
      const label = map.labels[i];
      if (!label) continue;
      const used = every ? isUsed(label) : state.selected.has(label - 1);
      const on = label === state.hover;
      const c = used ? (on ? COLOR_SELECTED_HOVER : COLOR_SELECTED) : on ? COLOR_HOVER : COLOR_OTHER;
      const o = i * 4;
      data[o] = c[0];
      data[o + 1] = c[1];
      data[o + 2] = c[2];
      data[o + 3] = c[3];
    }
    ctx.putImageData(out, 0, 0);
    if (every) return;
    const r = Math.max(3, map.width / 140);
    getPoints().forEach(([x, y], i) => {
      if (state.pointLabels[i] === undefined) return;
      if (state.pointLabels[i] < 0) {
        // Nothing was found here: a red cross on black, told apart from a white dot by its shape too.
        const [cx, cy, s] = [x * map.width, y * map.height, r * 1.6];
        for (const [width, colour] of [[r * 1.6, "#000"], [r * 0.8, "#ff4d4d"]]) {
          ctx.beginPath();
          ctx.moveTo(cx - s, cy - s);
          ctx.lineTo(cx + s, cy + s);
          ctx.moveTo(cx + s, cy - s);
          ctx.lineTo(cx - s, cy + s);
          ctx.lineWidth = width;
          ctx.strokeStyle = colour;
          ctx.stroke();
        }
        return;
      }
      ctx.beginPath();
      ctx.arc(x * map.width, y * map.height, r, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.lineWidth = r / 2;
      ctx.strokeStyle = "#000";
      ctx.stroke();
    });
  }

  function describe() {
    if (state.pictureFailed) return CANNOT_DISPLAY;
    const count = everyMatch() ? state.detected : state.count;
    const n = state.selected.size;
    if (everyMatch()) {
      if (!count) return "Nothing found. Try a lower threshold.";
      // The pack was updated and ComfyUI not restarted yet: how big each match is, is not known here.
      if (!state.areas && minShare()) return `${count} found. Clicks do not count. Those under ${minText()} are left out.`;
      let used = 0;
      for (let label = 1; label <= count; label++) if (isUsed(label)) used++;
      const left = count - used;
      if (!left) return `${count} found, all used. Clicks do not count.`;
      // With min_area_percent at 0 only an empty mask is left out.
      const why = minShare() ? `under ${minText()}` : "empty";
      if (used) return `${count} found, ${used} used; ${left} ${left === 1 ? "is" : "are"} ${why} and left out. Clicks do not count.`;
      const lower = minShare() ? " Lower min_area_percent." : "";
      return count === 1 ? `1 found, not used: it is ${why}.${lower}` : `${count} found, none used: all are ${why}.${lower}`;
    }
    if (state.pointLabels.some((i) => i < 0)) {
      return `Nothing found at the red cross. Click the middle of what you want.${n ? ` ${n} selected of ${count}.` : ""}`;
    }
    if (!count) return "Nothing found. Try a lower threshold, or click the image.";
    if (state.keys) return n ? `${n} selected of ${count}. Shift+Enter adds more.` : `${count} found. Press an arrow key to go to one.`;
    return n ? `${n} selected of ${count}. Shift-click for more.` : `${count} found. Click one to select it.`;
  }

  async function refresh() {
    const image = imageWidget?.value;
    const model = widget("sam3_model")?.value;
    if (!image || !model) {
      state.map = null;
      state.areas = null;
      draw();
      setStatus(image ? "No checkpoint in models/checkpoints. Put a SAM 3 file there and press R." : "Upload an image to begin.", !!image);
      return;
    }
    const seq = ++state.seq;
    state.waiting = false;
    setStatus(state.map ? "Updating..." : "Looking for matches (first run loads SAM 3)...");
    // The older request's answer would not be shown, and while it waits it holds one of the few
    // connections the browser opens to ComfyUI.
    state.request?.abort();
    const request = (state.request = new AbortController());
    for (let i = 0; lookingUp.size && i < 100; i++) await new Promise((r) => setTimeout(r, 30));
    if (seq !== state.seq) return;
    const withClicks = !everyMatch();
    const body = { image, sam3_model: model, points: withClicks ? getPoints() : [], client: state.client, seq };
    for (const name of ["prompt", "max_detections", "threshold", "device"]) body[name] = widget(name)?.value;
    try {
      const resp = await api.fetchApi(ROUTE, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: request.signal,
        timeoutMs: null, // newer frontends give up after a minute; loading SAM 3 can take longer
      });
      const data = await resp.json().catch(() => null);   // an HTML error page is not JSON
      if (seq !== state.seq) return;
      // Replaced by a newer request from this node; its reply is the one to show.
      if (resp.status === 409 && data?.error === "stale") return;
      if (resp.status === 409) {
        state.waiting = true;
        const moreGpus = (widget("device")?.options?.values?.length ?? 0) > 1;
        setStatus(
          "Waiting for the running workflow to finish." + (moreGpus ? " To see it now, set device to another GPU." : "")
        );
        scheduleRefresh(BUSY_RETRY_MS);
        return;
      }
      if (!resp.ok || !data) throw new Error(data?.error ?? `${resp.status} ${resp.statusText}`);
      const map = await decodeLabels(data.labels);
      if (seq !== state.seq) return;
      state.map = map;
      state.withClicks = withClicks;
      state.pointLabels = withClicks ? data.point_labels : matchesAt(getPoints());
      state.selected = new Set(withClicks ? data.selected : state.pointLabels.filter((i) => i >= 0));
      state.count = data.count;
      state.detected = data.n_detected;
      state.areas = data.areas ?? null;
      state.size = [data.width, data.height];
      draw();
      setStatus(describe(), state.pictureFailed);
      showPicture(); // the file may have been replaced since: these masks are for the new one
      if (clicksDiffer()) scheduleRefresh(0); // mode was changed meanwhile
    } catch (e) {
      if (seq !== state.seq) return;
      setStatus(String(e?.message ?? e), true);
    }
  }

  let timer = null;
  const scheduleRefresh = (delay = 150) => {
    clearTimeout(timer);
    state.seq++; // an answer still on its way is for what was asked before
    state.request?.abort();
    timer = setTimeout(refresh, delay);
  };

  // Load the picture, unless the current version of it is already there.
  async function showPicture() {
    const name = imageWidget?.value;
    const seq = ++state.pictureSeq;
    if (name && !state.pictureUrl) lookingUp.add(node);
    const url = name ? await viewUrl(name) : "";
    if (seq !== state.pictureSeq) return;
    lookingUp.delete(node);
    if (url === state.pictureUrl) return;
    state.pictureUrl = url;
    state.pictureFailed = false;
    img.alt = url ? name.split("/").pop() : "";
    if (url) img.src = url;
    else img.removeAttribute("src");
  }

  function showImage() {
    state.map = null;
    state.areas = null;
    state.selected = new Set();
    state.pointLabels = [];
    draw();
    state.pictureUrl = null;
    state.pictureFailed = false;
    showPicture();
  }

  // In Nodes 2.0 the settings are taller than node.computeSize() says, and the picture would hang out of the node.
  function growToFit() {
    const el = root.closest?.("[data-node-id]");
    if (!el) return;
    const scale = app.canvas?.ds?.scale || 1;
    const over = (root.getBoundingClientRect().bottom - el.getBoundingClientRect().bottom) / scale + 12;
    if (over > 0) node.setSize([node.size[0], node.size[1] + over]);
  }

  img.addEventListener("load", () => {
    if (!state.pictureUrl) return; // the previous picture, just replaced
    // Give the node a height that suits the image, once per picked image. A saved workflow
    // keeps the height it was saved with, as long as everything fits.
    let height = 0;
    const fit = state.fitHeight;
    if (fit) {
      const width = Math.max(node.size[0] - 20, 100);
      state.autoHeight = Math.min(MAX_AUTO_HEIGHT, Math.max(MIN_HEIGHT, (width * img.naturalHeight) / img.naturalWidth + TOOLBAR_HEIGHT));
    } else {
      height = node.size[1];
    }
    node.setSize([node.size[0], Math.max(height, node.computeSize()[1])]);
    state.autoHeight = MIN_HEIGHT;
    state.fitHeight = false;
    app.graph.setDirtyCanvas(true, true);
    requestAnimationFrame(() => {
      layout();
      if (fit) requestAnimationFrame(growToFit);
    });
  });
  img.addEventListener("error", () => {
    if (!state.pictureUrl) return;
    // Most browsers show no TIFF. ComfyUI converts a picture when asked for a preview (a JPEG: its
    // WebP takes seconds for a photo and stops at 16383 pixels).
    if (!img.src.includes("&preview=")) {
      img.src += "&preview=jpeg;90";
      return;
    }
    state.pictureFailed = true;
    if (!state.isError) setStatus(CANNOT_DISPLAY, true); // keep the server's error: it says more
  });

  // The user picked or uploaded a different image: its old selection is meaningless.
  function imageChanged() {
    setPoints([]);
    state.fitHeight = true;
    showImage();
    scheduleRefresh(0);
  }

  // Uploads the first image of `files` and shows it.
  async function upload(files) {
    if (!files?.length) return;
    const file = [...files].find((f) => IMAGE_RE.test(f.name) || (f.type?.startsWith("image/") && !f.type.includes("svg")));
    if (!file) {
      setStatus(`${files[0].name} is not a PNG, JPEG, WebP, BMP, GIF, TIFF or HEIC image.`, true);
      return;
    }
    try {
      setStatus(`Uploading ${file.name}...`);
      const name = await uploadFile(file);
      const values = imageWidget.options?.values;
      if (Array.isArray(values) && !values.includes(name)) values.push(name);
      imageWidget.value = name;
      imageChanged();
      recordForUndo();
    } catch (e) {
      setStatus(`Upload failed: ${e?.message ?? e}`, true);
    }
  }

  const toNorm = (e) => {
    const rect = overlay.getBoundingClientRect();
    return [
      Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)),
      Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)),
    ];
  };
  const labelAt = ([x, y]) => {
    const map = state.map;
    if (!map) return 0;
    const px = Math.min(map.width - 1, Math.floor(x * map.width));
    const py = Math.min(map.height - 1, Math.floor(y * map.height));
    return map.labels[py * map.width + px];
  };

  // The match each point is on, by the map shown. -1: nothing was found there; undefined: not looked up yet.
  const matchesAt = (points) =>
    points.map((p) => labelAt(p) - 1).map((i) => (i < 0 && !state.withClicks ? undefined : i));

  overlay.addEventListener("pointermove", (e) => {
    const label = everyMatch() ? 0 : labelAt(toNorm(e));
    if (label !== state.hover) {
      state.hover = label;
      draw();
    }
  });
  overlay.addEventListener("pointerleave", () => {
    if (state.hover) {
      state.hover = 0;
      draw();
    }
  });
  // Select the match at `point`, or drop it when it is selected.
  function pick(point, additive) {
    const index = labelAt(point) - 1;
    const points = getPoints();
    const isSelected = index >= 0 && state.selected.has(index);
    let next;
    if (additive) {
      // Toggle: clicking a selected mask drops the points that selected it.
      next = isSelected ? points.filter((_, i) => state.pointLabels[i] !== index) : [...points, point];
    } else {
      next = isSelected && state.selected.size === 1 ? [] : [point];
    }
    setPoints(next);
    // Show the result at once when the click is on a mask we already have.
    if (index >= 0 || !next.length) {
      state.pointLabels = matchesAt(next);
      state.selected = new Set(state.pointLabels.filter((i) => i >= 0));
      draw();
    }
    recordForUndo();
    scheduleRefresh(0);
  }
  overlay.addEventListener("click", (e) => {
    if (!state.map) return;
    e.preventDefault();
    e.stopPropagation();
    state.keys = false;
    if (document.activeElement === overlay) passFocusOn(); // the mouse is in use now
    if (!everyMatch()) pick(toNorm(e), e.shiftKey || e.ctrlKey || e.metaKey);
  });
  // Only the keyboard may focus the picture: after a click, Space must still pan ComfyUI's canvas. The focus goes where
  // the click would have put it otherwise: on the node in Nodes 2.0, nowhere in the classic view.
  function passFocusOn() {
    const node = root.closest("[tabindex]");
    if (node) node.focus({ preventScroll: true });
    else overlay.blur();
  }
  overlay.addEventListener("focus", () => {
    if (!overlay.matches(":focus-visible")) passFocusOn();
  });

  // The matches on the picture from left to right, each with a point that is certainly on it: [{ label, point }].
  function matches() {
    const map = state.map;
    if (map.matches) return map.matches;
    const found = new Map();
    const each = (fn) => {
      for (let i = 0; i < map.labels.length; i++) {
        if (map.labels[i]) fn(map.labels[i], i % map.width, Math.floor(i / map.width));
      }
    };
    each((label, x, y) => {
      let m = found.get(label);
      if (!m) found.set(label, (m = { label, x: 0, y: 0, n: 0, best: Infinity, point: null }));
      m.x += x;
      m.y += y;
      m.n++;
    });
    each((label, x, y) => {
      const m = found.get(label);
      const far = (x - m.x / m.n) ** 2 + (y - m.y / m.n) ** 2;
      if (far >= m.best) return;
      m.best = far;
      m.point = [(x + 0.5) / map.width, (y + 0.5) / map.height];
    });
    return (map.matches = [...found.values()].sort((a, b) => a.x / a.n - b.x / b.n));
  }

  // Keyboard: the arrows go through the matches, Enter or Space does what a click does. Other keys are ComfyUI's.
  overlay.addEventListener("keydown", (e) => {
    if (!state.map || everyMatch() || e.ctrlKey || e.metaKey || e.altKey) return;
    const step = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[e.key];
    const press = e.key === "Enter" || e.key === " ";
    if (!step && !press) return;
    e.preventDefault();
    e.stopPropagation();
    state.keys = true;
    const all = matches();
    let at = all.findIndex((m) => m.label === state.hover);
    if (press) {
      if (at >= 0) pick(all[at].point, e.shiftKey);
      else if (all.length) setStatus("Press an arrow key first to go to a match.");
      return;
    }
    if (!all.length) return;
    at = at < 0 ? (step > 0 ? 0 : all.length - 1) : (at + step + all.length) % all.length;
    state.hover = all[at].label;
    draw();
    // What Enter and Shift+Enter do to this match: see pick().
    const where = `Match ${at + 1} of ${all.length}`;
    if (!state.selected.size) setStatus(`${where}. Enter selects it.`);
    else if (!state.selected.has(state.hover - 1)) setStatus(`${where}. Enter selects only this one, Shift+Enter adds it.`);
    else if (state.selected.size === 1) setStatus(`${where}, selected. Enter deselects it.`);
    else setStatus(`${where}, selected. Enter selects only this one, Shift+Enter deselects it.`);
  });
  overlay.addEventListener("blur", () => {
    if (!state.hover) return;
    state.hover = 0;
    draw();
  });

  uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    upload(fileInput.files);
    fileInput.value = "";
  });
  clearBtn.addEventListener("click", () => {
    setPoints([]);
    // Show it at once: during a workflow run the server's answer can take minutes.
    state.selected = new Set();
    state.pointLabels = [];
    draw();
    recordForUndo();
    scheduleRefresh(0);
  });
  root.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes?.("Files")) e.preventDefault();
  });
  root.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (!files?.length) return;
    e.preventDefault();
    e.stopPropagation();
    upload(files);
  });
  node.onDragOver = (e) => !!e?.dataTransfer?.types?.includes?.("Files");
  node.onDragDrop = (e) => {
    const files = e?.dataTransfer?.files;
    if (!files?.length) return false;
    upload(files);
    return true;
  };

  node.addDOMWidget("preview", "rulz_person_select", root, {
    serialize: false,
    hideOnZoom: false,
    getMinHeight: () => state.autoHeight,
  });

  const chain = (w, fn) => {
    if (!w) return;
    const callback = w.callback;
    w.callback = function (...args) {
      const r = callback?.apply(this, args);
      fn();
      return r;
    };
  };
  chain(imageWidget, imageChanged);
  for (const name of DETECT_WIDGETS) chain(widget(name), () => scheduleRefresh(500));
  // These change what the run takes, not what is found.
  for (const name of ["mode", "min_area_percent"]) {
    chain(widget(name), () => {
      if (!state.map) return;
      state.hover = 0;
      draw();
      // Keep an error or the wait for a running workflow: the map is an older one then.
      if (!state.isError && !state.waiting) setStatus(describe());
      if (clicksDiffer()) scheduleRefresh(0);
    });
  }

  // The preview is skipped while a workflow runs; pick it up when the queue empties.
  const onStatus = ({ detail }) => {
    if (state.waiting && detail?.exec_info?.queue_remaining === 0) scheduleRefresh(300);
  };
  api.addEventListener("status", onStatus);
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    api.removeEventListener("status", onStatus);
    resizeObserver.disconnect();
    clearTimeout(timer);
    state.seq++;
    state.pictureSeq++;
    lookingUp.delete(node);
    state.request?.abort();
    return onRemoved?.apply(this, arguments);
  };

  // Called on creation and again after a saved workflow's values and size are restored.
  node._rulzPersonSelectReload = (restored = true) => {
    state.fitHeight = !restored;
    showImage();
    scheduleRefresh();
  };
  node._rulzPersonSelectReload(false);
}

// GPU numbers change with ComfyUI's launch flags, so the list names GPUs only.
// Map a value saved as "cuda:1 - NVIDIA GeForce RTX 4060 Ti" (1.9.x) to the
// entry with that name, or to "default" when that GPU is not available now.
function fixDeviceValue(node) {
  const w = node.widgets?.find((x) => x.name === "device");
  const values = w?.options?.values;
  if (!w || !Array.isArray(values) || values.includes(w.value)) return;
  const name = String(w.value ?? "").replace(/^cuda:\d+\s*-\s*/, "");
  w.value = values.includes(name) ? name : "default";
}

// Workflows saved before the node had a mode can load with an empty one, and ComfyUI
// refuses to queue that.
function fixModeValue(node) {
  const w = node.widgets?.find((x) => x.name === "mode");
  const values = w?.options?.values;
  if (w && Array.isArray(values) && !values.includes(w.value)) w.value = "clicked";
}

app.registerExtension({
  name: "RulZnodes.personSelect",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      setup(this);
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      fixDeviceValue(this);
      fixModeValue(this);
      this._rulzPersonSelectReload?.();
      return r;
    };
  },
});
