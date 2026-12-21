// The Models tab's lists of models to tick, as the pieces every such list is
// made of: the tab's own (dashboard/models/: the Local Catalog's groups,
// Hugging Face, the BioImage Model Zoo, Add a model, and the tags of the
// Cellpose and Loaded models lists) and the Finetune tab's Which model to
// start from (dashboard/finetune/rank.js), which lists the same models to
// score rather than to run. So the two look alike and find a model alike: a
// collapsible section per source (modelSection), a row per model (modelRow,
// and zooRow for a zoo model's) under the one name a model is shown by
// (displayName), with what it finds beside it (whatItFinds) and the tags of
// what the model is (factTags), the Hugging Face and zoo sections' search bar, Refresh,
// filters and order (listControls), and the Add a model field
// (addModelField). Under a ticked row of the Models tab, and not of the
// ranking's, which scores each model as it is, the voxel size to run it at
// (voxelField: the zoo's Voxel (nm), and the catalog's and Hugging Face's
// Run at (nm), runAtField).
//
// Each piece is made from what it is given and handed back, for its place
// to put where it goes: none looks up an element of the page, or reads a
// form. A row's tick is its place's own: the row starts as it is told
// (checked) and says when it changes (onTick), and what a tick means, run
// on Submit or score in the ranking, is the place's. So are the ids (a
// row's, and the prefix of a section's and of a control's), so the same
// model listed on both tabs is two boxes, and each label ticks its own.
import { h, hint, setHint } from "../lib/dom.js";
import { matchesWords, searchText } from "../lib/search.js";

// A small tag: a model's dims, weight format, Cellpose name or source.
export function tag(text, title) {
  return h("span", { class: "zoo-tag", title: title || null }, text);
}

// The name a model is shown under, in every list of both modes: the Models
// tab's lists and its Loaded models, and the ranking's list and its table.
// It is the name the model runs as (`name`), which is its layer's in the
// viewer and what the Finetune tab calls it, so one model reads the same
// wherever it is listed. A model with a title of its own (`title`: a zoo
// model's, "Neurons in EM") is its title, with that name after it in
// brackets; either alone when the other is not known.
export function displayName({ name, title }) {
  if (!title || title === name) return name || "";
  return name ? `${title} (${name})` : title;
}

// A voxel size in nm as a row says it: "16 nm", or "40×4×4 nm" (z×y×x) for
// one not the same along every axis.
function nmText(size) {
  return `${size.every((s) => s === size[0]) ? size[0] : size.join("×")} nm`;
}

// The most channels a row names; a model of more says how many more.
const CHANNELS_NAMED = 4;

// What a model finds, in the few words beside its name: "finds mito · 16 nm
// · 3D". From what its listing says of it and nothing else (a server's
// models/hf_catalog.py what_it_is, the browser's web/src/models/metadata.ts
// listFacts, and the ranking's candidates, under the same names): its
// channels' names (`channels`; an affinity model's are named for the
// directions they compare, mito_aff_z, mito_aff_y and mito_aff_x, so what
// it finds is the part before), the voxel size it reads the data at
// (`input_voxel_size_nm`, else its output's, `voxel_size_nm`, which is said
// too when it is another), 2D or 3D (`dims`) and whether it is a finetune
// (`finetuned`). Nothing for what the listing does not say; "" when it says
// none of them.
function whatItFinds(facts) {
  const found = [...new Set((facts.channels || []).map((channel) => (facts.output_type === "affinities" ? channel.replace(/_aff.*$/, "") : channel)))]
    .filter(Boolean);
  const more = found.length - CHANNELS_NAMED;
  const output = (facts.voxel_size_nm || []).length ? nmText(facts.voxel_size_nm) : null;
  const reads = (facts.input_voxel_size_nm || []).length ? nmText(facts.input_voxel_size_nm) : output;
  return [
    found.length && `finds ${more > 0 ? `${found.slice(0, CHANNELS_NAMED).join(", ")} and ${more} more` : found.join(", ")}`,
    reads && (output && output !== reads ? `${reads}, output ${output}` : reads),
    facts.dims && `${facts.dims}D`,
    facts.finetuned && "finetuned",
  ].filter(Boolean).join(" · ");
}

// What a model's output is, as its row's first tag says it and its search
// finds it, by the model's `output_type` (finetune.options' words, as the
// listing gives it): one that leads to separate objects (affinities, or
// Cellpose's flows), or a score for each voxel ("binary"). The annotator's
// first question of a model is whether it tells one object from the next.
const OUTPUT_KINDS = {
  affinities: ["separate objects",
    "Its output says which neighbouring voxels belong to the same object (affinities), so objects that touch can be told apart: "
    + "the Processing tab's steps turn it into separately numbered objects."],
  flows: ["separate objects", "It gives each object a number of its own, so objects that touch are told apart."],
  binary: ["scores each voxel",
    "Its output is a score for each voxel, one for each thing it finds: how strongly the voxel looks like part of one. "
    + "Objects that touch come out joined: by itself it does not tell one from the next."],
};

// The words of a model's output kind ("separate objects"), for a row's
// search text; undefined when its listing does not say.
function outputKindWords(facts) {
  return (OUTPUT_KINDS[facts.output_type] || [])[0];
}

// The words a row's search finds a model by (lib/search.js searchText's
// parts) from what its listing says it is, under the names every listing
// gives them (whatItFinds): its voxel size ("16nm", which "16 nm" finds
// too, from `voxel_size_nm`), its "2d" or "3d" (`dims`), what its output is
// ("separate objects", `output_type`), and "finetuned" for a finetune
// (`finetuned`). The Models tab's Hugging Face rows and the ranking's rows
// both search by them, so a model is found by the same words on either tab.
export function factWords(facts) {
  return [
    ...(facts.voxel_size_nm || []).map((size) => `${size}nm`),
    facts.dims && `${facts.dims}d`, outputKindWords(facts), facts.finetuned && "finetuned",
  ];
}

// What the training form calls each way to finetune (finetune_modes).
const MODE_WORDS = { lora: "LoRA", full: "full", head: "head" };

// A size in MB (1e6 bytes) as a tag says it: "3.2 GB", "56 MB", "7.6 MB".
function mbText(mb) {
  if (mb >= 1000) return `${(mb / 1000).toFixed(1)} GB`;
  return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

// What a model is, as its row's tags, from the fields every listing gives a
// model (a server's models/hf_catalog.py FACTS and what_it_is, the browser's
// web/src/models/metadata.ts, under the same names), so it is known without
// downloading it: what its output is, separate objects or a score for each
// voxel (OUTPUT_KINDS), its weight formats ("TorchScript", "torch.export",
// "ONNX"), the ways it can be finetuned ("LoRA + full", "head + full"), its
// size (its largest weights file, or its parameters when that is not known)
// and its copy that runs in the browser, by the precisions that copy comes in
// ("browser: fp32/fp16/int8w"). Nothing for a field not given. What its
// output is shows on the row; the rest, which matter when choosing how to
// run or finetune it rather than which model to pick, open under an "i"
// after it (the help text's details.more), so a row stays short.
export function factTags(facts) {
  const modes = facts.finetune_modes || [];
  const variants = facts.variants || [];
  const params = facts.params > 0 ? `${(facts.params / 1e6).toFixed(1)}M parameters` : null;
  const size = Number.isFinite(facts.size_mb)
    ? tag(mbText(facts.size_mb), `Its largest weights file${params ? `; ${params}` : ""}`)
    : params && tag(params, "Its parameters");
  const kind = OUTPUT_KINDS[facts.output_type];
  const technical = [
    (facts.formats || []).map((format) => tag(format, "Weight format")),
    modes.length ? tag(modes.map((mode) => MODE_WORDS[mode] || mode).join(" + "), "How it can be finetuned (the training form's Finetune mode)") : null,
    size,
    facts.browser_copy
      ? tag(variants.length ? `browser: ${variants.map((v) => v.variant).join("/")}` : "browser",
        `Runs in the browser, as ${facts.browser_copy}${variants.length ? `: ${variants.map((v) => `${v.variant} ${mbText(v.file_mb)}`).join(", ")}` : ""}`)
      : null,
  ].flat().filter(Boolean);
  return [
    kind ? tag(...kind) : null,
    technical.length
      ? [" ", h("details", { class: "more" }, h("summary", { "aria-label": "Formats and size", title: "Formats and size" }, "i"),
        h("span", { class: "more-body" }, technical))]
      : null,
  ];
}

// Untick ``box`` as a click would: the row is told of the change, so a zoo or
// Cellpose row hides its settings. Nothing happens to a box not ticked.
export function untickBox(box) {
  if (!box.checked) return;
  box.checked = false;
  box.dispatchEvent(new Event("change", { bubbles: true }));
}

// An error or "No models found." in place of a list.
export function notice(text, danger) {
  return h("p", { class: danger ? "text-danger" : "text-muted" }, text);
}

// One collapsible section of models, an accordion item as the Models tab's
// are: its header `title`, with a spinner while it loads (loading) and a
// quiet count beside it (count), over its body, which the place fills with
// the section's controls and rows. `id` names its parts (heading_<id>, and
// collapse_<id>, which the header's toggle targets) and `bodyId` its body,
// for a place that is looked up by it. It starts closed unless `open`.
// onOpen runs each time it starts to open (Bootstrap's show.bs.collapse):
// where a list not loaded yet loads. isOpen says whether it is open now.
export function modelSection({ id, title, bodyId, open = false, onOpen }) {
  const spinner = h("span", { class: "spinner-border spinner-border-sm ms-2 d-none", role: "status" });
  const count = h("span", { class: "zoo-count ms-2" });
  const body = h("div", { class: "accordion-body", id: bodyId || null });
  const collapse = h("div", {
    id: `collapse_${id}`, class: `accordion-collapse collapse${open ? " show" : ""}`, "aria-labelledby": `heading_${id}`,
  }, body);
  if (onOpen) collapse.addEventListener("show.bs.collapse", onOpen);
  const item = h("div", { class: "accordion-item" },
    h("h2", { class: "accordion-header", id: `heading_${id}` },
      h("button", {
        class: `accordion-button${open ? "" : " collapsed"}`, type: "button", "data-bs-toggle": "collapse",
        "data-bs-target": `#collapse_${id}`, "aria-expanded": String(open), "aria-controls": `collapse_${id}`,
      }, title, spinner, count)),
    collapse);
  return {
    item,
    body,
    loading: (on) => spinner.classList.toggle("d-none", !on),
    count: (text) => { count.textContent = text; },
    isOpen: () => collapse.classList.contains("show"),
  };
}

// One model's row, as the Models tab's are: its box, its name (the place
// gives displayName's), a quiet note beside the name of what the model
// finds (whatItFinds of its `facts`, with every channel's name as its
// tooltip, unless the place gives a `note` of its own), its tags after (tag), a link, a
// one-line description under them (the zoo's, a Hugging Face model's), which a
// click shows whole and a second one line again, and whatever the place adds
// under that (`below`: a zoo row's voxel size, say). `value` is the box's
// value, and `boxClass` and `boxName` what a place's Submit finds the ticked
// boxes by; `rowClass` is the row's, for a list's own spacing; `title` the
// name's tooltip. `facts` are what the model's listing says it is
// (factTags), tagged after the place's own tags. `search`, `em` and `dims`
// are the row's data (data-search, data-em, data-dims), which a section's
// controls match (listControls), with its name, size, when it last changed
// on the Hub (`modified`, its facts' last_modified, an ISO date) and whether
// it has a browser copy ("yes", "no", or none when that is not known), from
// `facts`, which they order and filter by.
export function modelRow({
  id, value, name, note, tags, facts, link, description, below, title, checked = false, disabled = false, onTick,
  rowClass = "form-check mb-2", boxClass, boxName, search, em, dims,
}) {
  const browser = facts && "browser_copy" in facts ? (facts.browser_copy ? "yes" : "no") : undefined;
  const size = facts && Number.isFinite(facts.size_mb) ? String(facts.size_mb) : undefined;
  const modified = facts && typeof facts.last_modified === "string" ? facts.last_modified : undefined;
  const data = Object.fromEntries(Object.entries({ search, em, dims, browser, size, modified, name: typeof name === "string" ? name : undefined })
    .filter(([, v]) => v !== undefined));
  const said = note ?? (facts ? whatItFinds(facts) : "");
  const channels = !note && facts && (facts.channels || []).length ? `Its output channels: ${facts.channels.join(", ")}` : null;
  return h("div", { class: rowClass, dataset: data },
    h("input", {
      class: boxClass ? `form-check-input ${boxClass}` : "form-check-input", type: "checkbox", name: boxName, id, value,
      checked, disabled, onChange: onTick && ((e) => onTick(e.target.checked)),
    }),
    // A long name with no spaces (jrc_mus_livers_16nm_to_8nm_peroxisome) wraps
    // rather than running out of the narrow panel.
    h("label", { class: "form-check-label", for: id, title, style: { overflowWrap: "anywhere" } },
      name, said ? [" ", h("small", { style: { color: "#aaa" }, title: channels }, "- " + said)] : null),
    tags, facts && factTags(facts), link,
    description ? descriptionLine(description) : null,
    below);
}

// A row's description: one line, cut short with its whole text as its
// tooltip, and shown whole on a click (a second click, one line again).
export function descriptionLine(description) {
  return h("div", {
    class: "zoo-desc", title: description, onClick: (e) => e.currentTarget.classList.toggle("expanded"),
  }, description);
}

// The voxel size a zoo model was trained at, from cellmap-flow's own table
// (models/bioimage_catalog.py trained_at), as "40×4×4 nm"; "" when not known.
// No zoo model says it in its description.
export function trainedNm(model) {
  const trained = model.trained;
  return trained && trained.voxel_size ? trained.voxel_size.join("×") + " nm" : "";
}

// A BioImage Model Zoo model's row (`model` as the zoo's index lists it,
// models/bioimage_catalog.py normalise, with what it was trained at): its
// title, with the name it runs as when the listing gives it (`run_name`,
// displayName), its dims, the voxel size it was trained at and its weight formats
// as tags, its page on bioimage.io, and its description under them; matched
// by its name, key, id, description, tags and dims, and by its EM tag.
// `options` are modelRow's, for what is the place's: id, checked, onTick,
// boxClass and below, or another name.
export function zooRow(model, options) {
  const trained = trainedNm(model);
  return modelRow({
    value: model.key, name: displayName({ title: model.name, name: model.run_name }), rowClass: "form-check zoo-model-item",
    title: [model.description, model.key, model.license].filter(Boolean).join("\n"),
    tags: [
      model.dims ? tag(model.dims.toUpperCase()) : null,
      trained ? tag(trained, "Trained at (z×y×x) on " + model.trained.trained_on) : null,
      (model.weight_formats || []).map((format) => tag(format, "Weight format")),
    ],
    link: /^https?:\/\//.test(model.url || "")
      ? h("a", { class: "zoo-link", href: model.url, target: "_blank", rel: "noopener noreferrer", title: "Open on bioimage.io" }, "↗")
      : null,
    description: model.description,
    search: searchText(model.name, model.key, model.id, model.description, ...(model.tags || []), model.dims),
    em: model.em ? "1" : "",
    dims: model.dims || "",
    ...options,
  });
}

// A voxel size to give a ticked model, under its row (modelRow's `below`): a
// field labelled `label`, its id `id`, starting at `value` (z, y, x as an
// array, or as typed; none: blank), with `placeholder` and `title`, and
// `note` under it (an element: hint()'s line, say). It is shown only while
// the row is ticked: as `checked` says to start, then as show(on), the
// row's onTick, says. `inputClass` is the field's, for what a place's
// Submit finds it by.
export function voxelField({ id, label, value, placeholder, title, note, checked, inputClass }) {
  const input = h("input", {
    type: "text", class: `form-control form-control-sm zoo-voxel${inputClass ? " " + inputClass : ""}`, id,
    placeholder, title, value: Array.isArray(value) ? value.join(",") : (value || ""),
  });
  const element = h("div", {},
    h("div", { class: "zoo-voxel-row d-flex align-items-center gap-2 mt-1" }, h("label", { for: id }, label), input),
    note);
  const show = (on) => { element.style.display = on ? "" : "none"; };
  show(checked);
  return { element, input, show };
}

const RUN_AT_TITLE = "The voxel size to run it at, in nm: z,y,x or one number for all three.";
const RUN_AT_MORE =
  "It then reads the raw at that size (the level of that size, when the data has one); its output, and "
  + "everything trained or painted for it, follow. A model that reads its input itself refuses it.";

// The voxel size to run a ticked model of the Models tab at (the Local
// Catalog's, or Hugging Face's), a voxelField: blank, its own, which `own`
// ([z, y, x]) shows when its listing says it; `value` is the one it runs at
// already, as the page or the listing says. Submit sends what is typed
// (runVoxelSizes) for the server or the browser to parse.
export function runAtField({ id, value, own, checked }) {
  return voxelField({
    id, label: "Run at (nm)", value, checked, inputClass: "run-voxel", title: RUN_AT_TITLE,
    placeholder: Array.isArray(own) ? own.join(",") : "its own",
    note: h("div", { class: "zoo-trained" }, hint("Blank: its own voxel size.", RUN_AT_MORE)),
  });
}

// POST /api/models' run_voxel_sizes from ticked `boxes` (modelRow's), by each
// box's value: what is typed in its row's runAtField, trimmed. A blank one,
// or a row with none, gives nothing: that model runs at its own.
export function runVoxelSizes(boxes) {
  return Object.fromEntries(boxes.flatMap((box) => {
    const field = box.parentNode.querySelector("input.run-voxel");
    const typed = field ? field.value.trim() : "";
    return typed ? [[box.value, typed]] : [];
  }));
}

// A section's ways to find a model, as the Models tab's Hugging Face and zoo
// sections have them: a search bar (every word typed, lib/search.js) with a
// Refresh beside it; for the zoo (`zoo`) EM only, ticked to start, 2D and
// 3D; for a list of Hugging Face models, Runs in the browser (`browser`, a
// server's: in the browser every model does), unticked to start, as a
// server runs them all, and the
// order of its rows (`sort`: by name, by size or by when each last changed
// on the Hub, either way round); and with
// any of those the count of the rows shown (count). `id` prefixes their ids
// (<id>SearchBar, <id>RefreshBtn, <id>EmOnly, <id>2d, <id>3d, <id>Browser,
// <id>Sort, <id>Count). onChange runs on every change to them, onRefresh on
// Refresh.
// matches(data) is whether a row's data (modelRow's search, em, dims and
// browser) passes them: every word typed is in its search text, it is tagged
// EM when EM only is ticked, its dims are one of those ticked (2D and 3D
// neither: any), and it has a browser copy when Runs in the browser is
// ticked (one not known to have none passes: its listing did not say).
// noCopy(data) is whether that box alone hides it, for the count. sorted(rows)
// gives the rows in the order chosen, by their data's name, size or date (one
// of no size or no date last, then by name); as they came without `sort`. What a row that does not match
// does, and whether a ticked one stays shown regardless, is the place's.
export function listControls({ id, placeholder, title, refreshTitle, onRefresh, onChange, zoo = false, browser = false, sort = false }) {
  const search = h("input", { type: "text", class: "form-control", id: `${id}SearchBar`, placeholder, title, onInput: onChange });
  const refresh = h("button", {
    type: "button", class: "btn btn-sm btn-outline-secondary", id: `${id}RefreshBtn`, style: { whiteSpace: "nowrap" },
    title: refreshTitle, onClick: onRefresh,
  }, "Refresh");
  const box = (suffix, label, boxTitle, checked) => {
    const input = h("input", { class: "form-check-input", type: "checkbox", id: `${id}${suffix}`, checked, onChange });
    return [input, h("div", { class: "form-check mb-0", title: boxTitle }, input, h("label", { class: "form-check-label", for: input.id }, label))];
  };
  const [emOnly, emBox] = zoo ? box("EmOnly", "EM only", "Only models whose tags, name or description say electron microscopy", true) : [];
  const [only2d, box2d] = zoo ? box("2d", "2D", "Models tagged 2D", false) : [];
  const [only3d, box3d] = zoo ? box("3d", "3D", "Models tagged 3D", false) : [];
  const [browserOnly, browserBox] = browser
    ? box("Browser", "Runs in the browser", "Only models with a copy that runs in the browser (an ONNX export, cellmap/onnx-web-models' or a folder of the repo's own). Ticked models are always shown.", false)
    : [];
  const order = sort && h("select", {
    class: "form-select form-select-sm w-auto", id: `${id}Sort`, onChange,
    title: "The order of the models: by name, by size (the largest weights file) or by date (when each last changed on Hugging Face), either way round",
  }, ...[
    ["name", "Name, A to Z"], ["nameDown", "Name, Z to A"],
    ["size", "Smallest first"], ["sizeDown", "Largest first"],
    ["newest", "Newest first"], ["oldest", "Oldest first"],
  ].map(([value, label]) => h("option", { value }, label)));
  const shown = h("span", { class: "zoo-count ms-auto", id: `${id}Count`, title: "Shown / listed. Ticked models are always shown." });
  const element = h("div", {},
    h("div", { class: "d-flex gap-2 mb-2" }, search, refresh),
    (zoo || browser || sort) && h("div", { class: "d-flex align-items-center gap-3 mb-2 flex-wrap" }, emBox, box2d, box3d, browserBox, order, shown));
  const noCopy = (data) => Boolean(browserOnly && browserOnly.checked && data.browser === "no");
  const byName = (a, b) => (a.dataset.name || "").localeCompare(b.dataset.name || "");
  // A row's size in bytes, and when it last changed in milliseconds since
  // the epoch; null when it has none (or an unreadable one).
  const size = (row) => (row.dataset.size ? Number(row.dataset.size) : null);
  const modified = (row) => {
    const time = row.dataset.modified ? Date.parse(row.dataset.modified) : NaN;
    return Number.isNaN(time) ? null : time;
  };
  // By a value, up (1) or down (-1); a row with none last either way, and
  // equal ones by name.
  const by = (value, direction) => (a, b) => {
    const [x, y] = [value(a), value(b)];
    if (x === null || y === null) return (x === null) - (y === null) || byName(a, b);
    return direction * (x - y) || byName(a, b);
  };
  const orders = {
    nameDown: (a, b) => byName(b, a),
    size: by(size, 1), sizeDown: by(size, -1),
    newest: by(modified, -1), oldest: by(modified, 1),
  };
  return {
    element,
    refresh,
    matches(data) {
      if (!matchesWords(data.search || "", search.value)) return false;
      if (noCopy(data)) return false;
      if (!zoo) return true;
      const dims = [[only2d, "2d"], [only3d, "3d"]].filter(([input]) => input.checked).map(([, d]) => d);
      return (!emOnly.checked || Boolean(data.em)) && (!dims.length || dims.includes(data.dims));
    },
    noCopy,
    sorted(rows) {
      if (!order) return [...rows];
      return [...rows].sort(orders[order.value] || byName);
    },
    count: (n, listed, hiddenNoCopy = 0) => {
      shown.textContent = listed ? `${n} / ${listed}${hiddenNoCopy ? `, ${hiddenNoCopy} hidden: no browser copy` : ""}` : "";
    },
  };
}

// How a value a model still needs is asked for (models/resolve.py's
// ``needs``): its label and an example, as a field of addModelField's show.
const NEEDED = {
  voxel_size: ["Voxel (nm)", "8, or 40,4,4"],
  input_voxel_size: ["Input voxel (nm)", "8, or 40,4,4"],
  channels: ["Channels", "mito, er"],
  base_model: ["Base model", '{"type": ...}'],
};

export function neededField(key) {
  const [label, example] = NEEDED[key] || [key.charAt(0).toUpperCase() + key.slice(1).replace(/_/g, " "), ""];
  return { key, label, placeholder: example, title: "Not known from the reference: give it here (numbers as 8 or 40,4,4)." };
}

// Add a model, as the Models tab has it: a field for anything that names a
// model and a button beside it (`button`, what it does: Resolve, or Add),
// which Enter in the field presses too, and which hands what was typed to
// onSubmit. Then, when the place shows them (show), what the reference was
// found to be (summary), its notes under an "i" beside that, a field for each
// value given or still needed ({key, label, value, title, placeholder};
// neededField says how a needed one is asked for), and the button that adds
// the model (`action`), which hands onAction the fields' values by key. `id`
// is the field's, and prefixes the value fields' (<id>_<key>).
export function addModelField({ id, button, placeholder, title, onSubmit }) {
  const input = h("input", {
    type: "text", class: "form-control form-control-sm", id, placeholder, title, autocomplete: "off", spellcheck: "false",
  });
  const go = h("button", { type: "button", class: "btn btn-sm btn-outline-secondary" }, button);
  const summary = h("div", { class: "small" });
  const fields = h("div", { class: "add-model-fields mt-2" });
  const action = h("button", { type: "button", class: "btn btn-sm btn-outline-secondary mt-2" });
  const result = h("div", { class: "add-model-result mt-2", hidden: true }, summary, fields, action);
  let inputs = [];
  let onAction = null;

  const submit = () => {
    const ref = input.value.trim();
    if (ref) onSubmit(ref);
  };
  go.addEventListener("click", submit);
  input.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    submit();
  });
  const values = () => Object.fromEntries(inputs.map((field) => [field.dataset.key, field.value]));
  action.addEventListener("click", () => onAction && onAction(values()));

  return {
    element: h("div", {},
      h("label", { class: "form-label fw-bold mb-1", for: id }, "Add a model"),
      h("div", { class: "d-flex gap-2" }, input, go),
      result),
    input,
    button: go,
    show(found) {
      result.hidden = false;
      setHint(summary, found.summary || "", found.notes);
      const wanted = found.fields || [];
      inputs = wanted.map((field) => h("input", {
        class: "form-control form-control-sm", id: `${id}_${field.key}`, dataset: { key: field.key }, value: field.value || "",
        title: field.title || null, placeholder: field.placeholder || null,
      }));
      fields.replaceChildren(...wanted.flatMap((field, i) => [h("label", { for: inputs[i].id }, field.label), inputs[i]]));
      action.textContent = found.action || "";
      action.title = found.actionTitle || "";
      action.hidden = !found.onAction;
      onAction = found.onAction || null;
    },
    hide() {
      result.hidden = true;
    },
  };
}
