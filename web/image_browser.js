import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { addImages, NODE_NAME as BATCH_NODE } from "./heic_batch.js";
import { setReferenceImages, NODE_NAME as REFERENCE_NODE } from "./heic_reference.js";

// "RulZ Image Browser": a sidebar tab that browses a folder on the machine running
// ComfyUI, shows its images as thumbnails, and sends the selected ones to a RulZ
// loader node (the batch loader by default), the same as dropping the files on it.
// For RulZ Simple Load Image Batch it sends the folder instead. The search box and the
// date and file-size menus narrow the thumbnails down; with Subfolders on, the backend
// searches the folder and everything below it.
// The backend is image_browser.py.
const TAB_ID = "rulzImageBrowser";
const STORE_DIR = "RulZnodes.imageBrowser.dir";
const STORE_SORT = "RulZnodes.imageBrowser.sort";
const STORE_TARGET = "RulZnodes.imageBrowser.target";
const STORE_SIZE = "RulZnodes.imageBrowser.size";
const ROUTE = "/rulz/image_browser";

// Set a single-image node's `image` dropdown, the same as picking the file in it.
function setImageWidget(node, paths) {
  const widget = node.widgets?.find((w) => w.name === "image");
  if (!widget) throw new Error("the node has no image input");
  const values = widget.options?.values;
  if (Array.isArray(values) && !values.includes(paths[0])) values.push(paths[0]);
  widget.value = paths[0];
  widget.callback?.(paths[0]);
  app.graph?.setDirtyCanvas(true, true);
  return 1;
}

// Point a folder-reading node at a folder, the same as typing it in its `directory` box.
function setDirectoryWidget(node, folder) {
  if (node.inputs?.some((i) => i.name === "directory" && i.link != null)) {
    throw new Error("its directory is set by a connected node; disconnect that first");
  }
  const widget = node.widgets?.find((w) => w.name === "directory");
  if (!widget) throw new Error("the node has no directory input");
  widget.value = folder;
  widget.callback?.(folder);
  app.graph?.setDirtyCanvas(true, true);
}

const theSelected = (n) => (n === 1 ? "the selected image" : `the ${n} selected images`);
const sendTip = (n, title) => (n === 1 ? `Send the selected image to ${title}` : `Send the first of the ${n} selected images to ${title}`);

// The words of the targets that take one image.
const SEND_WORDS = {
  verb: "Send",
  busy: "Sending...",
  tip: sendTip,
  done: (n, title) => `Sent ${plural(n)} to ${title}`,
  someFailed: "Could not send",
  allFailed: () => "Could not send the image",
};

// Where "Send" puts the selected images. `send` returns how many the node took. A target with
// `folder` takes the folder being shown instead of the selection.
const TARGETS = [
  {
    type: BATCH_NODE,
    label: "Load Image Batch (HEIC)",
    title: "RulZ Load Image Batch (HEIC)",
    verb: "Add to batch",
    busy: "Adding...",
    tip: (n, title) => `Add ${theSelected(n)} to ${title}`,
    done: (n, title) => `Added ${plural(n)} to ${title}`,
    someFailed: "Could not add",
    allFailed: (n) => `Could not add the ${n === 1 ? "image" : "images"}`,
    send: (node, paths) => (addImages(node, paths), paths.length),
  },
  {
    type: REFERENCE_NODE,
    label: "Reference (16 slots)",
    title: "RulZ Load Image (HEIC) - Reference",
    verb: "Set slots",
    busy: "Setting slots...",
    tip: (n, title) => `Set the slots of ${title} to ${theSelected(n)} (it takes 16 at most)`,
    done: (n, title) => `Set ${plural(n, "slot")} of ${title}`,
    someFailed: "Could not use",
    allFailed: (n) => `Could not set the ${n === 1 ? "slot" : "slots"}`,
    max: 16,
    send: setReferenceImages,
  },
  {
    type: "RulZPersonSelect",
    label: "Person Select (SAM3)",
    title: "RulZ Person Select (SAM3)",
    ...SEND_WORDS,
    max: 1,
    send: setImageWidget,
  },
  {
    type: "LoadImageWithFilenameHEIC",
    label: "Load Image (HEIC)",
    title: "RulZ Load Image (HEIC)",
    ...SEND_WORDS,
    max: 1,
    send: setImageWidget,
  },
  {
    type: "LoadImageBatchSimple",
    label: "Simple Load Image Batch",
    title: "RulZ Simple Load Image Batch",
    verb: "Use this folder",
    folder: true, // takes the folder itself, not the selected images
    send: setDirectoryWidget,
  },
];
const SIZES = { S: 3, M: 2, L: 1 }; // thumbnails per row
const SIZE_LABELS = { S: "Small", M: "Medium", L: "Large" };

// Natural order, folder by folder: "img2" before "img10", and a folder's own images
// before those of its subfolders.
const collator = new Intl.Collator(undefined, { numeric: true });
function comparePaths(a, b) {
  const pa = a.split("/");
  const pb = b.split("/");
  const da = pa.length - 1;
  const db = pb.length - 1;
  for (let i = 0; i < Math.min(da, db); i++) {
    const c = collator.compare(pa[i], pb[i]);
    if (c) return c;
  }
  return da - db || collator.compare(pa[da], pb[db]);
}
const byName = (a, b) => comparePaths(a.rel ?? a.name, b.rel ?? b.name);
// Thumbnail order, which is also the order the selected images are sent in.
const SORTS = {
  name: { label: "By name", compare: byName },
  newest: { label: "Newest first", compare: (a, b) => b.mtime - a.mtime || byName(a, b) },
  oldest: { label: "Oldest first", compare: (a, b) => a.mtime - b.mtime || byName(a, b) },
  largest: { label: "Largest first", compare: (a, b) => b.size - a.size || byName(a, b) },
  smallest: { label: "Smallest first", compare: (a, b) => a.size - b.size || byName(a, b) },
};
const DATES = {
  any: "Any date",
  today: "Today",
  week: "Last 7 days",
  month: "Last 30 days",
  year: "This year",
  older: "Older than a year",
};
const MB = 1024 * 1024;
// File sizes: at least `min` and less than `max` bytes.
const FILE_SIZES = {
  any: { label: "Any file size" },
  small: { label: "Under 1 MB", max: MB },
  medium: { label: "1 to 5 MB", min: MB, max: 5 * MB },
  large: { label: "5 to 20 MB", min: 5 * MB, max: 20 * MB },
  huge: { label: "Over 20 MB", min: 20 * MB },
};
// Tells the backend which searches are this pane's, so a new one stops the last.
const CLIENT = Math.random().toString(36).slice(2, 12);

// The words of a search, lower case. An image matches when its name (with Subfolders
// on, its path below the folder) contains every word, as in image_browser.search_terms.
function searchWords(text) {
  return text.toLowerCase().split(/\s+/).filter(Boolean);
}

// The date menu as limits on the file's time, in whole seconds since 1970: `since` or
// later and before `before`. "Today" and "This year" start at local midnight.
function dateLimits(key, now = Date.now()) {
  const day = 86400;
  const secs = Math.floor(now / 1000);
  const d = new Date(now);
  switch (key) {
    case "today":
      return { since: Math.floor(new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime() / 1000) };
    case "week":
      return { since: secs - 7 * day };
    case "month":
      return { since: secs - 30 * day };
    case "year":
      return { since: Math.floor(new Date(d.getFullYear(), 0, 1).getTime() / 1000) };
    case "older":
      return { before: secs - 365 * day };
    default:
      return {};
  }
}

// The date and file-size menus as the backend's search limits (only those set).
function searchLimits(dateKey, sizeKey, now = Date.now()) {
  const { min, max } = FILE_SIZES[sizeKey] ?? {};
  const limits = { ...dateLimits(dateKey, now), min_size: min, max_size: max };
  for (const key of Object.keys(limits)) if (limits[key] === undefined) delete limits[key];
  return limits;
}

function matches(image, words, limits) {
  const text = (image.rel ?? image.name).toLowerCase();
  return (
    words.every((w) => text.includes(w)) &&
    (limits.since === undefined || image.mtime >= limits.since) &&
    (limits.before === undefined || image.mtime < limits.before) &&
    (limits.min_size === undefined || image.size >= limits.min_size) &&
    (limits.max_size === undefined || image.size < limits.max_size)
  );
}

function formatSize(bytes) {
  return bytes < MB ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / MB).toFixed(1)} MB`;
}

const CSS = `
/* Surfaces and text follow ComfyUI's theme. The RulZ red is for the main button, the selection and the focus ring. */
.rulz-ib { --rulz-accent: #ed000d; --rulz-accent-fg: #fff; display: flex; flex-direction: column; height: 100%; min-height: 0; box-sizing: border-box;
  color: var(--fg-color, #ddd); font-size: 13px; }
.rulz-ib * { box-sizing: border-box; }
.rulz-ib-head { padding: 8px; display: flex; flex-direction: column; gap: 6px;
  border-bottom: 1px solid var(--border-color, #444); }
.rulz-ib-title { font-weight: 600; }
.rulz-ib-row { display: flex; gap: 4px; align-items: center; }
.rulz-ib input[type=text], .rulz-ib input[type=search], .rulz-ib select { flex: 1; min-width: 0; padding: 4px 6px; border-radius: 4px;
  border: 1px solid var(--border-color, #444); background: var(--comfy-input-bg, #222);
  color: var(--input-text, #ddd); font-size: 12px; }
.rulz-ib select { flex: 0 1 auto; }
.rulz-ib button { padding: 4px 8px; border-radius: 4px; cursor: pointer; font-size: 12px; white-space: nowrap;
  border: 1px solid var(--border-color, #444); background: var(--comfy-input-bg, #222);
  color: var(--input-text, #ddd); }
.rulz-ib button:hover:not(:disabled) { filter: brightness(1.25); }
.rulz-ib button:disabled { opacity: 0.45; cursor: not-allowed; }
.rulz-ib-dirs { max-height: min(132px, 15vh); overflow-y: auto; border: 1px solid var(--border-color, #444);
  border-radius: 4px; }
.rulz-ib-dirs:empty { display: none; }
.rulz-ib-dir { padding: 3px 8px; cursor: pointer; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.rulz-ib-dir:hover { background: var(--comfy-input-bg, #333); }
.rulz-ib-info { color: var(--descrip-text, #999); font-size: 12px; min-height: 16px;
  overflow-wrap: anywhere; }
/* ComfyUI's error red alone is too dark for small text (about 3:1), so it is mixed with the text colour. */
.rulz-ib-error { color: var(--fg-color, #ddd);
  color: color-mix(in srgb, var(--error-text, #ff8a8e) 50%, var(--fg-color, #ddd)); }
/* Inset for the tiles and folder rows: they sit in scrolling containers that would clip an outer ring. */
.rulz-ib-dir:focus-visible { outline: 2px solid var(--rulz-accent); outline-offset: -2px; }
/* Over the picture and inside the selection border, in black and white, so it shows on every picture and also on
   a selected one. */
.rulz-ib-item:focus-visible { outline: none; }
.rulz-ib-item:focus-visible::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  border-radius: 4px; box-shadow: inset 0 0 0 2px #fff, inset 0 0 0 4px #000; }
.rulz-ib button:focus-visible, .rulz-ib select:focus-visible, .rulz-ib input[type=text]:focus-visible,
.rulz-ib input[type=search]:focus-visible {
  outline: 2px solid var(--rulz-accent); outline-offset: 2px; }
.rulz-ib input[type=text]:focus, .rulz-ib input[type=search]:focus { border-color: var(--rulz-accent); }
.rulz-ib input::placeholder { color: var(--input-text, #ddd); opacity: 0.75; }
/* In a very short window the whole panel scrolls, rather than leave a sliver of a list. */
.rulz-ib-body { flex: 1; min-height: 240px; display: flex; align-items: stretch; }
/* max-content rows: when the list itself scrolls (it has a fixed height), auto rows would share out only
   that height and the tiles would overlap once their thumbnails load. */
.rulz-ib-list { flex: 1; min-width: 0; min-height: 0; overflow-y: auto; padding: 8px; display: grid;
  grid-template-columns: repeat(var(--rulz-ib-cols, 1), minmax(0, 1fr)); grid-auto-rows: max-content;
  align-content: start; align-items: start; gap: 8px; }
.rulz-ib-empty { grid-column: 1 / -1; color: var(--descrip-text, #999); font-size: 12px; padding: 4px; }
.rulz-ib-empty button { margin-top: 6px; display: block; }
.rulz-ib-toggle { display: flex; align-items: center; gap: 4px; flex: none; font-size: 12px; white-space: nowrap;
  cursor: pointer; color: var(--input-text, #ddd); }
.rulz-ib-toggle input { margin: 0; cursor: pointer; accent-color: var(--rulz-accent); }
.rulz-ib-toggle input:focus-visible { outline: 2px solid var(--rulz-accent); outline-offset: 2px; }
.rulz-ib-list.searching .rulz-ib-item { opacity: 0.5; }
/* Beside the thumbnails, which scroll on their own. Sticky for a very short window, where the whole sidebar
   panel scrolls. */
.rulz-ib-rail { flex: none; width: 72px; align-self: flex-start; position: sticky; top: 0; z-index: 1;
  padding: 8px 6px 8px 0; display: flex; flex-direction: column; gap: 6px; text-align: center; }
.rulz-ib-item { position: relative; flex: none; border: 2px solid transparent; border-radius: 6px;
  overflow: hidden; cursor: pointer; background: var(--comfy-input-bg, #222); user-select: none; }
.rulz-ib-item:hover { border-color: var(--border-color, #666); }
.rulz-ib-item.selected { border-color: var(--rulz-accent); }
.rulz-ib-item img { display: block; width: 100%; height: auto; min-height: var(--rulz-ib-min, 120px);
  max-height: var(--rulz-ib-max, 340px); object-fit: contain; pointer-events: none; }
.rulz-ib-item img.loaded { min-height: 0; }
.rulz-ib-item img.failed { display: none; }
.rulz-ib-nopreview { height: 40px; display: flex; align-items: center; justify-content: center; font-size: 12px;
  color: var(--descrip-text, #999); }
.rulz-ib-name { padding: 3px 6px; font-size: 12px; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.rulz-ib-folder { margin-top: -3px; padding: 0 6px 3px; font-size: 12px; color: var(--descrip-text, #999);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rulz-ib-check { position: absolute; top: 6px; right: 6px; width: 22px; height: 22px; border-radius: 50%;
  display: none; align-items: center; justify-content: center; font-size: 13px; font-weight: 700;
  background: var(--rulz-accent); color: var(--rulz-accent-fg); }
.rulz-ib-item.selected .rulz-ib-check { display: flex; }
.rulz-ib-list.small .rulz-ib-check { top: 3px; right: 3px; width: 18px; height: 18px; font-size: 11px; }
.rulz-ib-count { padding: 6px 2px; border-radius: 6px 6px 0 0; background: var(--comfy-input-bg, #222);
  font-size: 12px; line-height: 1.3; color: var(--descrip-text, #999); }
.rulz-ib-count b { display: block; font-size: 22px; line-height: 1.1; color: var(--fg-color, #ddd); }
/* The lower part of the counter's box. Three lines are always kept for it, so the button below does not move
   when the text comes and goes. */
.rulz-ib-why { min-height: calc(3.9em + 6px); margin-top: -6px; padding: 0 2px 6px; border-radius: 0 0 6px 6px;
  background: var(--comfy-input-bg, #222); font-size: 12px; line-height: 1.3; color: var(--fg-color, #ddd);
  overflow-wrap: anywhere; }
.rulz-ib button.rulz-ib-load { padding: 12px 2px; font-size: 13px; font-weight: 600; white-space: normal;
  background: var(--rulz-accent); color: var(--rulz-accent-fg);
  border-color: transparent; }
.rulz-ib button.rulz-ib-load:hover:not(:disabled) { filter: none;
  background: color-mix(in srgb, var(--rulz-accent) 86%, #000); }
.rulz-ib button.rulz-ib-load:disabled { opacity: 1; color: var(--fg-color, #ddd);
  background: color-mix(in srgb, var(--rulz-accent) 35%, var(--comfy-menu-bg, #171718)); }
`;

function h(tag, props = {}, ...children) {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children);
  return el;
}

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function store(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private window or blocked storage: the pane just won't remember.
  }
}

// api.fetchApi, with a message people can use when ComfyUI does not answer (the browser says "Failed to fetch").
async function ask(route, options) {
  try {
    return await api.fetchApi(route, options);
  } catch {
    throw new Error("No answer from ComfyUI. Check that it is running, then try again.");
  }
}

function toast(severity, detail) {
  const add = app.extensionManager?.toast?.add;
  if (add) {
    add.call(app.extensionManager.toast, { severity, summary: "RulZ Image Browser", detail, life: severity === "error" ? 15000 : 5000 });
  } else {
    console.log(`[RulZ Image Browser] ${detail}`);
  }
}

// ---- state -----------------------------------------------------------------
let dir = null; // folder being shown ("" = list of drives)
let parent = null; // its parent, null when there is none
let listing = []; // the folder's own images, as listed
let images = []; // [{name, path, mtime, size, rel?}] in display order: `listing`, or the subfolder search's results
let shown = []; // the images that match the search, as rendered
let shownPaths = new Set(); // their paths
let unreadable = 0; // images and folders left out because their names are not valid UTF-8
let searchText = "";
let dateFilter = "any";
let sizeFilter = "any";
let subfolders = false; // search the subfolders too (on the backend); not remembered, a big tree is slow
let searching = false; // a subfolder search is running
let searchInfo = null; // the last subfolder search's {stopped, folders, skipped, max_results, seconds}
let searchId = 0;
let searchTimer = null;
const selected = new Map(); // path -> image; kept across searches, so it may hold images not shown
let anchor = -1; // last clicked index, for shift-click ranges
let sort = Object.hasOwn(SORTS, stored(STORE_SORT) ?? "") ? stored(STORE_SORT) : "name";
let target = TARGETS.find((t) => t.type === stored(STORE_TARGET)) ?? TARGETS[0];
let size = SIZES[stored(STORE_SIZE)] ? stored(STORE_SIZE) : "L";
let requestId = 0;
let busy = null; // the target being filled, while images are on their way to it
let opening = false; // a folder is being loaded, so `dir` is still the previous one
let limited = false; // the server lets this device open only some folders

// ---- DOM -------------------------------------------------------------------
const pathInput = h("input", { type: "text", placeholder: "Folder path, e.g. D:\\Photos", spellcheck: false });
pathInput.setAttribute("aria-label", "Folder path");
const upButton = h("button", { title: "Parent folder" }, "Up");
const refreshButton = h("button", { title: "Open the path in the box, or reload this folder" }, "Refresh");
const dirList = h("div", { className: "rulz-ib-dirs", role: "group" });
dirList.setAttribute("aria-label", "Folders");
const info = h("div", { className: "rulz-ib-info", role: "status" }); // read out by screen readers when it changes
const sortSelect = h(
  "select",
  { title: "Thumbnail order. Selected images are sent in this order." },
  ...Object.entries(SORTS).map(([k, { label }]) => h("option", { value: k }, label))
);
sortSelect.setAttribute("aria-label", "Thumbnail order");
const searchInput = h("input", {
  type: "search",
  placeholder: "Search names",
  spellcheck: false,
  title: "Shows the images whose name contains every word you type. With Subfolders on, folder names count too. Esc clears it.",
});
searchInput.setAttribute("aria-label", "Search image names");
const subfoldersBox = h("input", { type: "checkbox" });
const subfoldersLabel = h(
  "label",
  {
    className: "rulz-ib-toggle",
    title: "Search this folder and every folder below it. A search stops at 2000 images or after 10 seconds.",
  },
  subfoldersBox,
  "Subfolders"
);
const dateSelect = h(
  "select",
  { title: "Only the images changed in this time (the file's date)", style: "flex: 1" },
  ...Object.entries(DATES).map(([k, label]) => h("option", { value: k }, label))
);
dateSelect.setAttribute("aria-label", "Date");
const bytesSelect = h(
  "select",
  { title: "Only the images of this file size", style: "flex: 1" },
  ...Object.entries(FILE_SIZES).map(([k, { label }]) => h("option", { value: k }, label))
);
bytesSelect.setAttribute("aria-label", "File size");
const sizeSelect = h(
  "select",
  { title: "Thumbnail size" },
  // The stored values stay S/M/L (saved in localStorage); only the text is spelled out.
  ...Object.entries(SIZE_LABELS).map(([k, label]) => h("option", { value: k }, label))
);
sizeSelect.setAttribute("aria-label", "Thumbnail size");
const targetSelect = h(
  "select",
  { title: "The node that gets the selected images, or this folder", style: "flex: 1" },
  ...TARGETS.map((t) => h("option", { value: t.type }, `To: ${t.label}`))
);
targetSelect.setAttribute("aria-label", "The node that gets the selected images, or this folder");
const allButton = h("button", { title: "Select every image the search shows" }, "Select all");
const noneButton = h("button", { title: "Deselect every image, also those the search does not show" }, "Clear selection");
const list = h("div", { className: "rulz-ib-list", role: "listbox", ariaMultiSelectable: "true" });
list.setAttribute("aria-label", "Images in this folder");
const count = h("div", { className: "rulz-ib-count", role: "status" });
const loadButton = h("button", { className: "rulz-ib-load" });
const reason = h("div", { className: "rulz-ib-why", id: "rulz-ib-why" });
loadButton.setAttribute("aria-describedby", reason.id);
const root = h(
  "div",
  { className: "rulz-ib" },
  h(
    "div",
    { className: "rulz-ib-head" },
    h("div", { className: "rulz-ib-title" }, "RulZ Image Browser"),
    h("div", { className: "rulz-ib-row" }, pathInput, upButton, refreshButton),
    dirList,
    h("div", { className: "rulz-ib-row" }, searchInput, subfoldersLabel),
    h("div", { className: "rulz-ib-row" }, dateSelect, bytesSelect, sizeSelect),
    info,
    h("div", { className: "rulz-ib-row" }, sortSelect, allButton, noneButton),
    h("div", { className: "rulz-ib-row" }, targetSelect)
  ),
  h("div", { className: "rulz-ib-body" }, list, h("div", { className: "rulz-ib-rail" }, count, reason, loadButton))
);
sortSelect.value = sort;
targetSelect.value = target.type;
sizeSelect.value = size;

function applySize() {
  const cols = SIZES[size];
  list.style.setProperty("--rulz-ib-cols", cols);
  list.style.setProperty("--rulz-ib-min", `${Math.round(120 / cols)}px`);
  list.style.setProperty("--rulz-ib-max", `${Math.round(340 / cols)}px`);
  list.classList.toggle("small", cols > 1);
}
applySize();

function updateCount() {
  const n = selected.size;
  let label = `${n} image${n === 1 ? "" : "s"} selected`;
  let hidden = 0;
  for (const path of selected.keys()) if (!shownPaths.has(path)) hidden++;
  if (count.dataset.n !== String(n)) {
    count.dataset.n = n; // only when it changed, or screen readers would say it again and again
    count.replaceChildren(h("b", {}, String(n)), "selected");
  }
  if (hidden) label += ` (${hidden} not shown by the search; they are sent too)`;
  count.title = label;
  loadButton.textContent = busy ? busy.busy : target.verb;
  let tip;
  // The line above the button: why it is greyed out, or how many of the images it sends the search hides.
  let why = hidden && !target.folder ? `${hidden} not shown` : "";
  if (target.folder) {
    // A path typed in the box counts too: useFolder() opens it first.
    const typed = pathInput.value;
    const folder = typed.trim() && typed !== dir ? typed : dir;
    loadButton.disabled = !!busy || opening || !folder;
    tip = `Set the folder of ${target.title} to ${folder}`;
    if (!folder) why = "Open a folder first.";
  } else {
    loadButton.disabled = !!busy || n === 0;
    tip = target.tip(n, target.title);
    if (!n) why = target.max === 1 ? "Select an image first." : "Select images first.";
  }
  loadButton.title = loadButton.disabled ? "" : tip;
  reason.textContent = busy || opening ? "" : why;
  noneButton.disabled = n === 0;
  allButton.disabled = shown.length === 0 || shown.every((i) => selected.has(i.path));
}

function setInfo(text, isError = false, title = text) {
  info.textContent = text;
  info.title = title;
  info.classList.toggle("rulz-ib-error", isError);
}

// The end of a long path says which folder this is, so the box shows that rather than the drive.
function showPathEnd() {
  pathInput.title = dir ?? "";
  // A frame later: the browser puts the box back to its start after it loses the focus.
  requestAnimationFrame(() => (pathInput.scrollLeft = pathInput.scrollWidth));
}

function sortImages() {
  images.sort(SORTS[sort].compare);
}

const searchActive = () => searchWords(searchText).length > 0 || dateFilter !== "any" || sizeFilter !== "any";

// Empty the search box and set the date and file-size menus back to "any".
function clearSearch() {
  clearTimeout(searchTimer);
  searchInput.value = searchText = "";
  dateSelect.value = dateFilter = "any";
  bytesSelect.value = sizeFilter = "any";
  refilter();
}

// What the list says when it has no thumbnails to show.
function emptyMessage() {
  if (!dir) return "";
  const elsewhere = upButton.disabled ? " Type another path." : " Press Up, or type another path.";
  if (subfolders) {
    if (searching) return "Searching this folder and its subfolders...";
    if (!searchInfo) return "";
    if (searchInfo.stopped) return "No images found before the search stopped.";
    return searchActive() ? "No images here or in the subfolders match the search." : `No images here or in the subfolders.${elsewhere}`;
  }
  if (images.length) return "No images in this folder match the search.";
  return `No images in this folder.${dirList.children.length ? " Open a subfolder above, or type another path." : elsewhere}`;
}

function renderImages() {
  anchor = -1;
  if (subfolders) {
    shown = images; // the backend applied the search
  } else if (searchActive()) {
    const words = searchWords(searchText);
    const limits = searchLimits(dateFilter, sizeFilter);
    shown = images.filter((i) => matches(i, words, limits));
  } else {
    shown = images;
  }
  shownPaths = new Set(shown.map((i) => i.path));
  list.classList.toggle("searching", searching);
  list.setAttribute("aria-busy", searching ? "true" : "false");
  if (!shown.length) {
    const message = emptyMessage();
    const clear = h("button", { title: "Empty the search box and set the date and file size back to any" }, "Clear search");
    clear.onclick = (e) => {
      const focused = e.detail === 0 && document.activeElement === clear;
      clearSearch();
      if (focused) searchInput.focus(); // the button is gone; for the keyboard only
    };
    list.replaceChildren(
      ...(message ? [h("div", { className: "rulz-ib-empty" }, message, ...(searchActive() && !searching && (subfolders || images.length) ? [clear] : []))] : [])
    );
    list.scrollTop = 0;
    updateCount();
    return;
  }
  list.replaceChildren(
    ...shown.map((image, index) => {
      const img = h("img", { loading: "lazy", decoding: "async", alt: "" });
      img.onload = () => img.classList.add("loaded");
      img.onerror = () => {
        img.classList.add("failed");
        img.after(h("div", { className: "rulz-ib-nopreview" }, "No preview"));
        item.title = `${image.name}: no preview, the file could not be read`;
      };
      img.src = api.apiURL(`${ROUTE}/thumb?path=${encodeURIComponent(image.path)}&t=${image.mtime}`);
      const rel = image.rel ?? image.name;
      const folder = rel.slice(0, rel.length - image.name.length);
      const item = h(
        "div",
        // One Tab stop for the whole grid (see rove); the arrow keys move inside it.
        {
          className: "rulz-ib-item",
          title: `${rel}\n${formatSize(image.size)}, ${new Date(image.mtime * 1000).toLocaleString()}`,
          tabIndex: index === 0 ? 0 : -1,
          role: "option",
        },
        img,
        // aria-selected already says it is picked; a reader would also say "check mark".
        h("div", { className: "rulz-ib-check", ariaHidden: "true" }, "\u2713"),
        h("div", { className: "rulz-ib-name" }, image.name),
        ...(folder ? [h("div", { className: "rulz-ib-folder" }, folder)] : [])
      );
      if (folder) item.setAttribute("aria-label", rel);
      item.dataset.index = index;
      item.classList.toggle("selected", selected.has(image.path));
      item.setAttribute("aria-selected", selected.has(image.path) ? "true" : "false");
      return item;
    })
  );
  list.scrollTop = 0;
  updateCount();
}

function renderDirs(dirs) {
  dirList.replaceChildren(
    ...dirs.map((d, index) => {
      const el = h(
        "div",
        { className: "rulz-ib-dir", title: d.path, tabIndex: index === 0 ? 0 : -1, role: "button" },
        /[\\/]$/.test(d.name) ? d.name : `${d.name}/` // a drive is already named "C:\"
      );
      el.onclick = () => open(d.path);
      el.onkeydown = (e) => {
        if (e.ctrlKey || e.metaKey || e.altKey) return; // Ctrl+Enter still queues the workflow
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          e.stopPropagation();
          (e.key === "ArrowDown" ? el.nextElementSibling : el.previousElementSibling)?.focus();
        } else if (e.key === "Home" || e.key === "End") {
          e.preventDefault();
          e.stopPropagation();
          dirList.children[e.key === "Home" ? 0 : dirList.children.length - 1].focus();
        } else if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          e.stopPropagation(); // keep ComfyUI's canvas shortcuts out of the pane
          open(d.path);
        } else if (e.key === "Delete" || e.key === "Backspace") {
          e.stopPropagation(); // the canvas would delete the selected nodes
        }
      };
      return el;
    })
  );
  dirList.scrollTop = 0;
}

function applySelection() {
  for (const item of list.children) {
    if (item.dataset.index === undefined) continue;
    const on = selected.has(shown[item.dataset.index].path);
    item.classList.toggle("selected", on);
    item.setAttribute("aria-selected", on ? "true" : "false");
  }
  updateCount();
}

// Whether the keyboard focus has fallen out of the page: its element was replaced or disabled.
function focusLost() {
  const el = document.activeElement;
  return !el || el === document.body || el.disabled || !el.isConnected;
}

// The JSON body of a reply, or an error with the server's message (or the HTTP status
// when the body is not JSON, such as an HTML error page).
async function responseData(resp) {
  const data = await resp.json().catch(() => null);
  if (!resp.ok) throw new Error(data?.error ?? `${resp.status} ${resp.statusText}`);
  if (data === null) throw new Error("Invalid JSON response");
  return data;
}

// The folder row or thumbnail that had the keyboard focus is gone. Put the focus on the folder just left
// (after Up), else on the first row or image. A running search still shows the images of the folder before,
// which its answer will replace, so those do not get it.
function placeFocus(from) {
  if (!focusLost() && !(searching && list.contains(document.activeElement))) return;
  const rows = [...dirList.children];
  const next = rows.find((row) => row.title === from) ?? rows[0] ?? (searching ? null : list.querySelector(".rulz-ib-item"));
  (next ?? (upButton.disabled ? pathInput : upButton)).focus();
}

// Show a folder. The selection belongs to one folder, so it is cleared on a change
// of folder and kept on a refresh, less the folder's own images that are gone (images
// in its subfolders, picked with Subfolders on, are not in the listing to check). With
// Subfolders on, the thumbnails come from a search of the folder and its subfolders.
async function open(path) {
  const id = ++requestId;
  opening = true;
  updateCount();
  setInfo("Loading...");
  let data;
  try {
    const resp = await ask(`${ROUTE}/list?path=${encodeURIComponent(path)}`);
    data = await responseData(resp);
  } catch (e) {
    if (id !== requestId) return false;
    opening = false;
    updateCount();
    const typed = dir !== null && pathInput.value !== dir; // else Escape would do nothing
    setInfo((e.message || String(e)) + (typed ? " Press Escape in the path box to go back." : ""), true);
    return false;
  }
  if (id !== requestId) return false; // a newer request has taken over
  opening = false;

  const from = dir;
  const active = document.activeElement;
  // For the keyboard only: after a click, Space must still pan ComfyUI's canvas.
  const keepFocus = (dirList.contains(active) || list.contains(active) || active === upButton) && active.matches(":focus-visible");
  if (data.path !== dir) {
    selected.clear();
    images = []; // or a subfolder search would leave the last folder's thumbnails up, to pick and send, until it is done
  }
  dir = data.path;
  limited = !!data.limited;
  parent = data.parent;
  listing = data.images;
  unreadable = data.unreadable ?? 0;
  const present = new Map(listing.map((i) => [i.path, i]));
  for (const [p, image] of [...selected]) {
    if (present.has(p)) selected.set(p, present.get(p)); // its date or size may be new, and images are sent in that order
    else if (!(image.rel ?? image.name).includes("/")) selected.delete(p);
  }

  pathInput.value = dir;
  showPathEnd();
  upButton.disabled = parent === null || parent === undefined;
  store(STORE_DIR, dir);
  renderDirs(data.dirs);
  if (subfolders && dir) {
    searchSubfolders();
    if (keepFocus) placeFocus(from);
    return true;
  }
  searchId++; // a subfolder search of the folder before is no longer wanted
  searching = false;
  images = listing.slice();
  sortImages();
  renderImages();
  if (keepFocus) placeFocus(from);
  showCount();
  return true;
}

// Search the folder and its subfolders on the backend, with the search box and the
// date and file-size menus. The thumbnails shown stay (dimmed) until the answer is in.
async function searchSubfolders() {
  clearTimeout(searchTimer);
  searchText = searchInput.value; // also what was typed a moment ago, which the timer had not applied yet
  const id = ++searchId;
  if (!dir) return;
  searching = true;
  renderImages();
  showCount();
  const params = new URLSearchParams({ path: dir, q: searchText, client: CLIENT });
  for (const [key, value] of Object.entries(searchLimits(dateFilter, sizeFilter))) params.set(key, String(value));
  let data;
  try {
    data = await responseData(await ask(`${ROUTE}/search?${params}`));
  } catch (e) {
    if (id !== searchId) return;
    searching = false;
    searchInfo = null;
    images = [];
    renderImages();
    setInfo(e.message || String(e), true);
    return;
  }
  if (id !== searchId || data.cancelled) return; // a newer search has taken over
  searching = false;
  searchInfo = data;
  images = data.images;
  for (const i of images) if (selected.has(i.path)) selected.set(i.path, i); // as in open(): the newest date and size
  sortImages();
  renderImages();
  showCount();
}

function showCount() {
  if (dir === "") return setInfo(limited ? "Pick a folder. Other folders open only on the PC that runs ComfyUI." : "Pick a drive.");
  if (subfolders) {
    if (searching) return setInfo("Searching...");
    if (!searchInfo) return;
    const { stopped, folders, skipped, unreadable: odd, max_results: max, seconds } = searchInfo;
    const n = images.length;
    let text = `${n} image${n === 1 ? "" : "s"} in ${folders} folder${folders === 1 ? "" : "s"}`;
    if (stopped === "results") text = `The first ${max} images found. Narrow the search to see others.`;
    else if (stopped === "time") text = `Stopped after ${seconds} s with ${n} found. Narrow the search or open a subfolder.`;
    let title = text;
    if (skipped) title += ` ${skipped} folder${skipped === 1 ? "" : "s"} could not be read.`;
    if (odd) title += ` ${odd} not shown: the name is not valid UTF-8.`;
    return setInfo(text, false, title);
  }
  const total = `${images.length} image${images.length === 1 ? "" : "s"}`;
  const left = unreadable ? ` (${unreadable} not shown: the name is not valid UTF-8)` : "";
  if (!images.length) setInfo(`No images in this folder${left}`);
  else setInfo((shown.length === images.length ? total : `${shown.length} of ${total}`) + left);
}

// Apply a changed search: in the folder's own images at once, or with a new
// subfolder search.
function refilter() {
  if (subfolders && dir) {
    searchSubfolders();
  } else {
    renderImages();
    showCount();
  }
}

// ---- sending to the node ---------------------------------------------------
function nodesOfType(graph, type, out = []) {
  for (const node of graph?.nodes ?? graph?._nodes ?? []) {
    if (node.comfyClass === type || node.type === type) out.push(node);
    if (node.subgraph) nodesOfType(node.subgraph, type, out);
  }
  return out;
}

function createNode(t) {
  const node = globalThis.LiteGraph?.createNode(t.type);
  if (!node) throw new Error(`${t.title} is not available`);
  const canvas = app.canvas;
  const rect = canvas?.canvas?.getBoundingClientRect?.();
  const ds = canvas?.ds;
  if (rect && ds) {
    // Centre of what is currently visible, in graph coordinates.
    node.pos = [
      rect.width / 2 / ds.scale - ds.offset[0] - node.size[0] / 2,
      rect.height / 2 / ds.scale - ds.offset[1] - node.size[1] / 2,
    ];
  }
  (canvas?.graph ?? app.graph).add(node);
  return node;
}

// A selected node of the target type wins; otherwise the first one in the workflow.
// With none in the workflow, one is added.
function targetNode(t) {
  const nodes = nodesOfType(app.graph, t.type);
  if (!nodes.length) return { node: createNode(t), note: ` (added a new ${t.title} node)` };
  const picked = Object.values(app.canvas?.selected_nodes ?? {}).find((n) => nodes.includes(n));
  if (picked) return { node: picked, note: "" };
  const note = nodes.length > 1 ? ` (node #${nodes[0].id}; select one first to send to another)` : "";
  return { node: nodes[0], note };
}

const plural = (n, word = "image") => `${n} ${word}${n === 1 ? "" : "s"}`;

// The images with their date and size read again where the search hides them: a search or refresh
// renews only what it shows. What cannot be read, or not within `wait` ms, keeps what is known.
async function withFreshDates(chosen, wait = 3000) {
  const hidden = new Set(chosen.filter((i) => !shownPaths.has(i.path)));
  const folders = new Set([...hidden].map((i) => i.path.slice(0, i.path.length - i.name.length)));
  const fresh = new Map();
  const reading = Promise.all(
    [...folders].map(async (folder) => {
      try {
        const data = await responseData(await ask(`${ROUTE}/list?path=${encodeURIComponent(folder)}`));
        for (const i of data.images) fresh.set(i.path, i);
      } catch (e) {
        console.warn(`[RulZ Image Browser] could not read ${folder} again`, e);
      }
    })
  );
  let timer; // a network folder that is asleep must not hold the images up
  await Promise.race([reading, new Promise((done) => (timer = setTimeout(done, wait)))]);
  clearTimeout(timer);
  return chosen.map((i) => {
    const now = hidden.has(i) && fresh.get(i.path);
    return now ? { ...i, mtime: now.mtime, size: now.size } : i;
  });
}

async function loadSelected() {
  const t = target;
  let chosen = [...selected.values()];
  if (!chosen.length || busy) return;
  const order = sort;
  let paths = chosen.map((i) => i.path);
  busy = t;
  updateCount();
  try {
    if (order !== "name") chosen = await withFreshDates(chosen);
    // Selected images in the order shown, hidden by the search or not; a node that takes
    // fewer gets the first ones, and only those are copied into the input folder.
    paths = chosen.sort(SORTS[order].compare).map((i) => i.path);
    const left = t.max ? Math.max(0, paths.length - t.max) : 0;
    if (left) paths = paths.slice(0, t.max);
    const resp = await ask(`${ROUTE}/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paths }),
    });
    const data = await responseData(resp);

    if (data.files.length) {
      const { node, note } = targetNode(t);
      const n = t.send(node, data.files);
      toast("success", `${t.done(n, t.title)}${note}.`);
      if (left) {
        const others = left === 1 ? "the other image you selected was left out" : `the other ${left} you selected were left out`;
        toast("warn", `${t.title} takes ${plural(t.max)}: ${others}.`);
      }
      const failed = new Set(data.failed ?? []); // these stay selected, to try again
      // Not what was selected since: it was not sent.
      for (const { path } of chosen) if (!failed.has(path)) selected.delete(path);
    }
    if (data.errors.length) {
      console.error("[RulZ Image Browser] could not load:", data.errors);
      toast("error", `${t.someFailed} ${plural(data.errors.length)}: ${data.errors.slice(0, 3).join("; ")}${data.errors.length > 3 ? "; ..." : ""}`);
    }
  } catch (e) {
    console.error("[RulZ Image Browser] load failed", e);
    toast("error", `${t.allFailed(paths.length)}: ${e.message || e}`);
  } finally {
    busy = null;
    applySelection();
  }
}

// For a target that reads a whole folder: give it the folder being shown. The selection is
// not used, so it stays. A path typed in the box but not opened yet is opened first.
async function useFolder() {
  const t = target;
  if (busy || opening) return;
  const typed = pathInput.value;
  if (typed.trim() && typed !== dir && !(await open(typed))) return;
  if (!dir) return;
  try {
    const { node, note } = targetNode(t);
    t.send(node, dir);
    toast("success", `${t.title} now reads ${dir}${note}.`);
    if (!listing.length) {
      toast("warn", "This folder has no images of its own. To read its subfolders, turn on recursive on the node.");
    }
  } catch (e) {
    console.error("[RulZ Image Browser] could not set the folder", e);
    toast("error", `Could not set the folder: ${e.message || e}`);
  }
}

// ---- events ----------------------------------------------------------------
function toggleItem(item, shiftKey) {
  const index = Number(item.dataset.index);
  if (shiftKey && anchor >= 0 && anchor < shown.length) {
    // Shift-click: select everything between the last clicked image and this one.
    const [from, to] = anchor < index ? [anchor, index] : [index, anchor];
    for (let i = from; i <= to; i++) selected.set(shown[i].path, shown[i]);
  } else {
    const image = shown[index];
    if (!selected.delete(image.path)) selected.set(image.path, image);
  }
  anchor = index;
  applySelection();
}
list.addEventListener("click", (e) => {
  const item = e.target.closest?.(".rulz-ib-item");
  if (item) toggleItem(item, e.shiftKey);
});
// Select every image from..to (inclusive) in `shown`.
function selectRange(from, to) {
  const [a, b] = from < to ? [from, to] : [to, from];
  for (let i = a; i <= b; i++) selected.set(shown[i].path, shown[i]);
}

// Move focus to a thumbnail; with Shift, extend the selection from the anchor to it,
// as Shift-click does (the anchor then moves there, the same as for a click).
function focusItem(from, to, shiftKey) {
  const item = list.children[to];
  if (!item || item.dataset.index === undefined) return;
  item.focus();
  item.scrollIntoView({ block: "nearest" });
  if (!shiftKey) return;
  selectRange(anchor >= 0 && anchor < shown.length ? anchor : from, to);
  anchor = to;
  applySelection();
}

// Keyboard in the thumbnail grid: arrows move focus (up and down by a row, which is
// SIZES[size] thumbnails), Home and End jump to the first and last, Shift with any of
// them extends the selection; Enter or Space does what a click does (Shift for a
// range); Ctrl/Cmd+A selects every shown image and Escape clears the selection.
// The keys handled here, and Delete/Backspace, stop at the pane so ComfyUI's canvas
// shortcuts (select all nodes, delete the selected nodes) do not also fire. Other
// keys, such as Ctrl+Enter to queue the workflow, are left alone.
list.addEventListener("keydown", (e) => {
  const item = e.target.closest?.(".rulz-ib-item");
  const mod = e.ctrlKey || e.metaKey;
  const last = shown.length - 1;
  const cur = item ? Number(item.dataset.index) : -1;
  const cols = SIZES[size];
  let to = null; // the thumbnail to move focus to
  if (mod && e.key.toLowerCase() === "a") {
    e.preventDefault();
    e.stopPropagation();
    allButton.click();
    return;
  }
  if (mod || e.altKey) return;
  switch (e.key) {
    case "Enter":
    case " ":
      if (!item) return;
      e.preventDefault();
      e.stopPropagation();
      toggleItem(item, e.shiftKey);
      return;
    case "Escape":
      if (!selected.size) return; // nothing to clear: let ComfyUI have the key
      e.stopPropagation();
      noneButton.click();
      return;
    case "Delete":
    case "Backspace":
      e.stopPropagation();
      return;
    case "ArrowLeft":
      to = cur - 1;
      break;
    case "ArrowRight":
      to = cur + 1;
      break;
    case "ArrowUp":
      to = cur < cols ? cur : cur - cols; // the first row has nothing above it
      break;
    case "ArrowDown":
      // From the row above a short last row, land on its last thumbnail.
      to = cur + cols > last && Math.floor(cur / cols) < Math.floor(last / cols) ? last : cur + cols;
      break;
    case "Home":
      to = 0;
      break;
    case "End":
      to = last;
      break;
    default:
      return;
  }
  e.preventDefault();
  e.stopPropagation();
  if (!item || last < 0) return;
  focusItem(cur, Math.min(last, Math.max(0, to)), e.shiftKey);
});
// Shift-click would otherwise select the text in between.
list.addEventListener("mousedown", (e) => e.shiftKey && e.preventDefault());

// Roving tab stop: only the last focused thumbnail (or folder row) is in the Tab
// order, so Tab leaves the grid in one step instead of visiting every thumbnail of a
// big folder, and Shift+Tab back lands where the arrow keys left off.
function rove(container, selector) {
  container.addEventListener("focusin", (e) => {
    const el = e.target.closest?.(selector);
    if (!el || el.tabIndex === 0) return;
    for (const other of container.querySelectorAll(`${selector}[tabindex="0"]`)) other.tabIndex = -1;
    el.tabIndex = 0;
  });
}
rove(list, ".rulz-ib-item");
rove(dirList, ".rulz-ib-dir");

// Typing and editing keys stay in the text box: ComfyUI would use them for the canvas. Its other Ctrl shortcuts,
// such as Ctrl+Enter to run and Ctrl+S to save, go on to it. (With Alt too it is AltGr, which types a character.)
function keepEditingKeys(e) {
  const shortcut = (e.ctrlKey || e.metaKey) && !e.altKey;
  if (!shortcut || /^([acvxyz]|Backspace|Delete|Insert|Home|End|Arrow.+)$/i.test(e.key)) e.stopPropagation();
}

pathInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) open(pathInput.value); // the server trims it, unless the name really ends in a space
  if (e.key === "Escape" && dir !== null) {
    pathInput.value = dir; // back to the folder being shown
    showPathEnd();
    updateCount();
  }
  keepEditingKeys(e);
});
pathInput.addEventListener("input", updateCount); // "Use this folder" takes a typed path too
pathInput.addEventListener("blur", showPathEnd);
upButton.onclick = () => parent !== null && parent !== undefined && open(parent);
refreshButton.onclick = () => open(pathInput.value.trim() ? pathInput.value : dir || "");
sortSelect.onchange = () => {
  sort = sortSelect.value;
  store(STORE_SORT, sort);
  sortImages();
  renderImages();
};
// Each render rebuilds a tile per shown image, and a subfolder search reads the disk,
// so typing searches once the typing pauses, not on every key. Enter searches at once.
searchInput.addEventListener("input", () => {
  clearTimeout(searchTimer);
  if (searchInput.value === searchText) return;
  searchTimer = setTimeout(() => {
    searchText = searchInput.value;
    refilter();
  }, subfolders ? 350 : 150);
});
searchInput.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && searchInput.value) {
    e.preventDefault(); // the box would clear itself too, and fire another search
    clearTimeout(searchTimer);
    searchInput.value = searchText = "";
    refilter();
  } else if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) {
    clearTimeout(searchTimer);
    searchText = searchInput.value;
    refilter();
  }
  keepEditingKeys(e);
});
subfoldersBox.onchange = () => {
  subfolders = subfoldersBox.checked;
  searchInfo = null;
  if (subfolders && dir) {
    searchSubfolders();
    return;
  }
  searchId++; // drop the answer of a search still running
  searching = false;
  images = listing.slice();
  sortImages();
  renderImages();
  showCount();
};
dateSelect.onchange = () => {
  dateFilter = dateSelect.value;
  refilter();
};
bytesSelect.onchange = () => {
  sizeFilter = bytesSelect.value;
  refilter();
};
sizeSelect.onchange = () => {
  size = sizeSelect.value;
  store(STORE_SIZE, size);
  applySize();
};
targetSelect.onchange = () => {
  target = TARGETS.find((t) => t.type === targetSelect.value) ?? TARGETS[0];
  store(STORE_TARGET, target.type);
  updateCount();
};
// These three move the focus for the keyboard only (a mouse click has a `detail` of 1 or more).
allButton.onclick = (e) => {
  const focused = e.detail === 0 && document.activeElement === allButton;
  for (const image of shown) selected.set(image.path, image);
  applySelection();
  if (focused && allButton.disabled) noneButton.focus(); // a disabled button cannot keep the focus
};
noneButton.onclick = (e) => {
  const focused = e.detail === 0 && document.activeElement === noneButton;
  selected.clear();
  applySelection();
  if (focused) (allButton.disabled ? searchInput : allButton).focus();
};
loadButton.onclick = async (e) => {
  const focused = e.detail === 0 && document.activeElement === loadButton;
  const sent = list.querySelector(".rulz-ib-item.selected");
  await (target.folder ? useFolder() : loadSelected());
  // The button is disabled while it works, and after sending there is nothing selected.
  if (focused && focusLost()) {
    // Without scrolling, so the place in a long folder is kept.
    (!loadButton.disabled ? loadButton : sent?.isConnected ? sent : targetSelect).focus({ preventScroll: true });
  }
};
// The pane's buttons and menus have no key handlers of their own, so without this
// Delete/Backspace on them would delete the nodes selected on the canvas and Ctrl+A
// would select every node. The list, folder rows and text boxes stop their keys already.
root.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  const selectAll = mod && e.key.toLowerCase() === "a";
  if (e.key === "Delete" || e.key === "Backspace" || selectAll) e.stopPropagation();
  // Outside the text boxes Ctrl+A would otherwise highlight the text of the whole page.
  if (selectAll && e.target.tagName !== "INPUT") e.preventDefault();
});

async function firstOpen() {
  // Last folder used, else the home folder, else the list of drives.
  const last = stored(STORE_DIR);
  // Each open() takes the next number. A bigger jump means something else was opened meanwhile: leave that be.
  let id = requestId;
  if (last && ((await open(last)) || requestId !== id + 1)) return;
  id = requestId;
  const home = await open("~");
  if (!home && (requestId !== id + 1 || !(await open("")))) return;
  if (!last) return;
  store(STORE_DIR, last); // so it opens next time, if its drive is back by then
  let now = dir === "" && !limited ? "Pick a drive." : "Pick a folder.";
  if (home) now = "Showing your home folder instead.";
  setInfo(`Could not open your last folder, ${last}. ${now}`, true);
}

app.registerExtension({
  name: "RulZnodes.imageBrowser",
  async setup() {
    if (!app.extensionManager?.registerSidebarTab) {
      console.warn("[RulZ Image Browser] this ComfyUI frontend has no sidebar tab API; the browser is unavailable.");
      return;
    }
    document.head.append(h("style", { textContent: CSS }));
    updateCount();
    app.extensionManager.registerSidebarTab({
      id: TAB_ID,
      icon: "pi pi-images",
      title: "RulZ Image Browser",
      tooltip: "RulZ Image Browser",
      type: "custom",
      // Called every time the tab is opened; the pane itself is built once and kept.
      render: (el) => {
        el.style.height = "100%"; // so the thumbnails scroll, not the whole pane with the path box and menus
        el.replaceChildren(root);
        showPathEnd(); // the box scrolls back to the start while the tab is closed
        if (dir === null) firstOpen();
      },
    });
  },
});
