// The sidebar: the nodes to drag onto the canvas, in sections that open and
// close. A drag carries the node's type and name (see canvas.js's drop).
import { h } from "../lib/dom.js";
import { palette } from "./state.js";

function handleDragStart(e) {
  e.dataTransfer.effectAllowed = "copy";
  e.dataTransfer.setData("type", e.target.dataset.type);
  e.dataTransfer.setData("name", e.target.dataset.name);
}

// A palette entry for a node of this type and name, at the end of its
// section, showing `label` (by default the name). The drag carries the name.
export function addPaletteItem(sectionId, type, name, label = name) {
  document.getElementById(`${sectionId}-items`).appendChild(
    h("div", { class: "library-item", draggable: "true", dataset: { type, name }, onDragstart: handleDragStart }, label),
  );
}

function toggleSection(btn, sectionId) {
  const items = document.getElementById(`${sectionId}-items`);
  const toggle = document.getElementById(`${sectionId}-toggle`);
  items.classList.toggle("show");
  toggle.textContent = items.classList.contains("show") ? "▲" : "▼";
  btn.classList.toggle("active");
}

// Open a section (the Blockwise button does, to show where its node came from).
export function showSection(sectionId) {
  const items = document.getElementById(`${sectionId}-items`);
  if (items && !items.classList.contains("show")) {
    items.classList.add("show");
    const toggle = document.getElementById(`${sectionId}-toggle`);
    if (toggle) toggle.textContent = "▲";
  }
}

export function initPalette() {
  // INPUT, OUTPUT and the blockwise config are in the page's markup.
  document.querySelectorAll("#io-items .library-item").forEach((item) => item.addEventListener("dragstart", handleDragStart));
  // A step is shown by the name the Processing tab gives it (its registry
  // entry's display_name, input_normalize.op_listing), and dragged by its
  // class name, which its node and the pipeline keep.
  const addStep = (sectionId, type, item) => {
    if (typeof item === "string") addPaletteItem(sectionId, type, item);
    else addPaletteItem(sectionId, type, item.name, item.display_name || item.name);
  };
  palette.normalizer.forEach((item) => addStep("normalizers", "normalizer", item));
  palette.model.forEach((item) => addPaletteItem("models", "model", typeof item === "string" ? item : item.name || item));
  palette.postprocessor.forEach((item) => addStep("postprocessors", "postprocessor", item));
  document.querySelectorAll("#config-items .library-item").forEach((item) => item.addEventListener("dragstart", handleDragStart));
  document.querySelectorAll(".section-toggle[data-section]").forEach((btn) => {
    btn.addEventListener("click", () => toggleSection(btn, btn.dataset.section));
  });
}
