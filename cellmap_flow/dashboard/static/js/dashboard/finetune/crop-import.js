// Use existing annotations: label volumes made elsewhere (annotators' crops)
// copied into the paint, from the dialog's form or from a YAML that lists the
// same crops. Either way the list goes to POST /api/finetune/load-crops, whose
// one reader (finetune/crop_loader.py parse_crops) checks it: the form sends
// its rows as `crops`, each an entry as the YAML writes one, and the YAML is
// sent as `yaml`. The route answers what a person got wrong as sentences
// (`error`, and `errors`, one per crop), which are shown as they come.
//
// Server only: the label volumes are on the server's disks, and the route
// writes them into the paint's zarr there. The browser mode keeps its paint
// in the page and has no such route, so the template hides the dialog and
// its two ways in (server-only).
import { h, setBusy } from "../../lib/dom.js";
import { readText, writeText } from "../../lib/stored.js";
import { getAnswer, postAnswer, watchProgress } from "./requests.js";

// The label numbers typed in a field, "3" or "3, 4" (commas or spaces
// between): a list of whole numbers, or null for a blank field. Throws, in
// words for the person typing, for anything that is not a whole number.
export function labelNumbers(text) {
  const parts = String(text || "").split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) return null;
  return parts.map((part) => {
    if (!/^\d+$/.test(part)) throw new Error(`"${part}" is not a whole number; write label numbers like 3 or 3, 4`);
    return Number(part);
  });
}

// One row of the form as the entry the route reads (crop_loader.CropEntry):
// what is left blank or unticked is left out, and takes the schema's default.
// fields: { path, objectLabels, backgroundLabels, mode, separateObjects }.
// Throws what labelNumbers does, and for a row without a path.
export function cropEntry(fields) {
  const path = String(fields.path || "").trim();
  if (!path) throw new Error("fill in the label volume's path, or remove this crop");
  const entry = { path, mode: fields.mode };
  const objects = labelNumbers(fields.objectLabels);
  const background = labelNumbers(fields.backgroundLabels);
  if (objects) entry.fg_ids = objects;
  if (background) entry.bg_ids = background;
  if (fields.separateObjects) entry.connected_components = true;
  return entry;
}

const count = (n) => Number(n || 0).toLocaleString();
const crops = (n) => `${n} crop${n === 1 ? "" : "s"}`;

// What an import came to, from the route's answer: `said`, the sentence of
// what was imported (or that nothing was), and `problems`, a line for each
// crop that was not imported and for anything about the ones that were that
// training will suffer from (no object voxels in a crop, no background).
export function importSummary(answer) {
  const problems = (answer.errors || []).map((error) => error.error);
  if (!answer.success) {
    return { said: answer.error || "Nothing was imported.", problems };
  }
  for (const crop of answer.crops || []) {
    if (!crop.n_fg_voxels) {
      problems.push(`${crop.path} brought background only, no object voxels. If it holds the structure, its object labels are not the numbers the crop uses: correct them and import it again.`);
    }
  }
  if (!answer.bg_voxels_written) {
    problems.push("No background was imported. The model needs to see what is not the structure too: paint some background, or import again with the background labels filled in.");
  }
  const failed = (answer.errors || []).length;
  return {
    said: `Imported ${crops(answer.n_crops_imported)}: ${count(answer.fg_voxels_written)} object voxels and ` +
      `${count(answer.bg_voxels_written)} background voxels, now in the paint layer.` +
      (failed ? ` ${crops(failed)} could not be imported.` : ""),
    problems,
  };
}

// An import's progress, as the status line shows it.
function describeProgress(p) {
  if (p.phase === "starting" || p.phase === "setup") {
    return p.message || "Starting...";
  } else if (p.phase === "crop_start") {
    return `Crop ${p.crop_index + 1}/${p.n_crops}: opening ${p.current_path}`;
  } else if (p.phase === "tile") {
    const pct = p.tile_total ? ((p.tile_done / p.tile_total) * 100).toFixed(0) : 0;
    return `Crop ${p.crop_index + 1}/${p.n_crops}: writing slab ${p.tile_done}/${p.tile_total} (${pct}%) — ${p.current_path}`;
  } else if (p.phase === "done") {
    return `Finishing... ${crops(p.n_crops_imported || 0)} imported`;
  }
  return p.message || JSON.stringify(p);
}

// log: the panel's log; picker: the model picker; brushes: the brush strip
// (brush.js), started on the layer the crops went into; volumeReady: tells
// crops.js which volume is the session's.
export function initCropImport({ log, picker, brushes, volumeReady }) {
  const outputPathInput = document.getElementById("outputPath");
  const rows = document.getElementById("loadCropsRows");
  const rowTemplate = document.getElementById("loadCropsRowTemplate");
  const yamlSection = document.getElementById("loadCropsYamlSection");
  const yamlPath = document.getElementById("loadCropsYamlPath");
  const yamlText = document.getElementById("loadCropsYaml");
  const status = document.getElementById("loadCropsStatus");
  const problems = document.getElementById("loadCropsProblems");
  const submitBtn = document.getElementById("loadCropsSubmitBtn");
  const closeBtn = document.getElementById("loadCropsCloseBtn");
  let modal = null;

  // The status line, and under it the list of what went wrong (none: hidden).
  function say(text, lines = []) {
    status.textContent = text;
    problems.replaceChildren(...lines.map((line) => h("li", {}, line)));
    problems.hidden = !lines.length;
  }

  // The rows are numbered as the route's answers name them ("Crop 2"); the
  // only row cannot be removed.
  function renumber() {
    const all = [...rows.children];
    all.forEach((row, i) => {
      row.querySelector(".crop-row-title").textContent = `Crop ${i + 1}`;
      row.querySelector(".crop-row-remove").hidden = all.length === 1;
    });
  }

  function addRow() {
    const row = rowTemplate.content.firstElementChild.cloneNode(true);
    row.querySelector(".crop-row-remove").addEventListener("click", () => {
      row.remove();
      renumber();
    });
    rows.append(row);
    renumber();
    return row;
  }

  const rowFields = (row) => ({
    path: row.querySelector(".crop-path").value,
    objectLabels: row.querySelector(".crop-fg").value,
    backgroundLabels: row.querySelector(".crop-bg").value,
    mode: row.querySelector(".crop-mode").value,
    separateObjects: row.querySelector(".crop-cc").checked,
  });

  // What Import sends: the YAML while its section is open, else the form's
  // rows. Throws, naming the crop, for a row that cannot be sent.
  function listed() {
    if (yamlSection.open) {
      const yaml = yamlText.value.trim() || yamlPath.value.trim();
      if (!yaml) throw new Error("Paste the YAML or name its file first, or close that section to use the form.");
      if (yamlPath.value.trim()) writeText("loadCropsYamlPath", yamlPath.value.trim());
      return { yaml };
    }
    return {
      crops: [...rows.children].map((row, i) => {
        try {
          return cropEntry(rowFields(row));
        } catch (err) {
          throw new Error(`Crop ${i + 1}: ${err.message}.`);
        }
      }),
    };
  }

  function open(event) {
    if (event) event.preventDefault();
    if (!modal) modal = new bootstrap.Modal(document.getElementById("loadCropsModal"));
    if (!rows.children.length) addRow();
    // The YAML path used last, so it is not typed again.
    if (!yamlPath.value) yamlPath.value = readText("loadCropsYamlPath", "");
    say("");
    closeBtn.textContent = "Cancel";
    modal.show();
  }
  // Manage paint's button, and the link under Start painting.
  document.getElementById("openLoadCropsBtn").addEventListener("click", open);
  document.getElementById("useAnnotationsLink").addEventListener("click", open);
  document.getElementById("loadCropsAddRowBtn").addEventListener("click", () => {
    addRow().querySelector(".crop-path").focus();
  });

  // "Load File" reads the file server-side and fills the textarea so the user
  // can preview/edit before submitting.
  document.getElementById("loadCropsYamlReadBtn").addEventListener("click", async function() {
    const path = yamlPath.value.trim();
    if (!path) {
      say("Enter the YAML file's path first.");
      return;
    }
    say("Reading...");
    try {
      const data = await getAnswer(`/api/finetune/read-yaml?path=${encodeURIComponent(path)}`);
      if (data.success) {
        yamlText.value = data.text;
        say(`Read ${path}. Import brings its crops in.`);
        writeText("loadCropsYamlPath", path);
      } else {
        say(data.error);
      }
    } catch (err) {
      say(`The file could not be read: ${err}`);
    }
  });

  // The model picked, if any, is sent too: the route needs one only to lay a
  // new volume on its grid when the session has none (with none picked, it
  // makes the volume painted before any model, as Start painting does).
  submitBtn.addEventListener("click", function() {
    let list;
    try {
      list = listed();
    } catch (err) {
      say(err.message);
      return;
    }
    const selectedModel = picker.selected();
    say("Starting...");
    setBusy(submitBtn, true, "Importing...");
    const progress = watchProgress("/api/finetune/load-crops-progress", (p) => say(describeProgress(p)));

    postAnswer("/api/finetune/load-crops", {
      ...(selectedModel ? { model_name: selectedModel.name } : {}),
      output_path: outputPathInput.value.trim(),
      ...list,
      load_id: progress.loadId,
    })
      .then(data => {
        // The dialog stays open on what the import came to, an import of
        // nothing included: the log, where it is said too, is out of sight.
        const { said, problems: lines } = importSummary(data);
        say(said, lines);
        log.add(`${data.success ? "✓" : "✗"} ${said}`);
        for (const line of lines) log.add(`  ${line}`);
        if (!data.success) return;
        closeBtn.textContent = "Close";
        // The crops are in the session's volume, whose layer the server
        // added: the brush strip shows, ready to fix them.
        volumeReady(data.volume_id);
        brushes.start(data.layer_name);
      })
      .catch(err => {
        say(`The import did not finish: ${err}`);
        log.add(`✗ Use existing annotations: ${err}`);
      })
      .finally(() => {
        progress.stop();
        setBusy(submitBtn, false);
      });
  });
}
