// The read-only boxes that show what a node made (the output size of "RulZ Resize Image Advanced", the answers of the
// text nodes). ComfyUI loads every .js file in this folder by itself; this one does nothing until a node calls it.
const STYLE_ID = "rulz-answer-box-style";
const CLASS = "rulz-answer-box";

// Lighter than an answer, and still easy to read (at least 4.5:1) in ComfyUI's dark and light themes.
function addStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent =
    `textarea.${CLASS}::placeholder { color: color-mix(in srgb, var(--input-text, #ddd) 75%, var(--comfy-input-bg, #222)); opacity: 1; }`;
  document.head.append(style);
}

// `label` names the box (Nodes 2.0 shows it); `hint` is what the classic view shows until there is a value.
export function setUpAnswerBox(widget, { label, hint }) {
  widget.label = label;
  // Frontends that draw text widgets without a DOM text box (Vue nodes mode) have no inputEl.
  const box = widget.inputEl;
  if (!box) return;
  addStyle();
  box.readOnly = true;
  box.classList.add(CLASS);
  box.placeholder = hint;
}
