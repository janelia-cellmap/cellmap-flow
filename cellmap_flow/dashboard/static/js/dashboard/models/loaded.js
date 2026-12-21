// Loaded models: every model running or starting, wherever on this tab (or
// in the YAML, or by a finetune) it was picked, under the name every model
// list shows it by (shared/model-list.js displayName: the name it runs as,
// its layer's, a zoo model's after its title), with where it came from. GET
// /api/models/loaded lists them (services/launch.loaded_models; in the
// browser web/src/backend/routes/models.ts). Each ✕ stops that one model
// (POST /api/models/remove) and unticks its rows on the tab, so a Submit
// does not start it again; nothing else is sent, so the other models, and
// whatever is ticked or unticked below and not submitted, stay as they are.
// A model whose layer is deleted in the viewer is stopped by the backend as
// its ✕ would stop it, and the list's answer says so (deleted_in_viewer):
// its rows are unticked here too.
import { ApiError, getJSON, postJSON } from "../../lib/api.js";
import { h } from "../../lib/dom.js";
import { announce, listen, MODELS_CHANGED_EVENT } from "../../lib/events.js";
import { displayName, tag } from "../../shared/model-list.js";

// The sources services/launch.SOURCES names, as the list labels them.
const SOURCE_LABELS = {
  catalog: "catalog",
  huggingface: "Hugging Face",
  bioimage: "zoo",
  cellpose: "Cellpose",
  added: "added",
  finetuned: "finetuned",
};
const SOURCE_TITLES = {
  catalog: "From the Local Catalog",
  huggingface: "From the Hugging Face list",
  bioimage: "From the BioImage Model Zoo list",
  cellpose: "From the Cellpose list",
  added: "Added by reference (Add a model), or by the YAML the dashboard was started with",
  finetuned: "Made by a finetune on the Finetune tab",
};

// The statuses the heading counts, in its order, and how it says each.
// "running" is a model serving its layer; "starting" one whose server (in
// the browser, its first block) is not up yet. "switching" and "not on this
// volume" are a server moving to the volume just opened, or one that could
// not (services/datasets.py), and "ended" a finetune job's model whose job
// has: only the server dashboard has these. "waiting" (no volume open to
// run on) and "failed" (its last pass failed) only the browser has.
const COUNTED_STATUSES = [
  ["running", "running"],
  ["starting", "starting"],
  ["switching", "switching to this volume"],
  ["not on this volume", "not on this volume"],
  ["waiting", "waiting for a volume"],
  ["failed", "failed"],
  ["ended", "ended"],
];

// How often the list is asked again while a server is switching datasets.
const SWITCHING_POLL_MS = 2000;

// The heading's "(2 running, 1 starting)": the models counted by their
// status, so only those running count as running, in both modes; empty for
// none.
export function countLine(models) {
  const counts = COUNTED_STATUSES
    .map(([status, words]) => [models.filter((m) => m.status === status).length, words])
    .filter(([count]) => count)
    .map(([count, words]) => count + " " + words);
  return counts.length ? "(" + counts.join(", ") + ")" : "";
}

// ``untick(model)`` unticks the model's rows wherever they are on the tab;
// ``log(line)`` writes to the tab's submission log. Returns ``refresh()``,
// which asks for the list again.
export function init({ untick, log }) {
  const list = document.getElementById("loadedModelsList");
  // Bumped by each refresh and each remove: an answer to an older refresh
  // (the poll's, in flight while a ✕ was answered) is not drawn over a
  // newer list.
  let seq = 0;
  // The list as last drawn: a poll's answer like it leaves the rows alone,
  // so one being pointed at keeps its tooltip.
  let drawn = null;
  // The number of the latest deletion in the viewer the answers have
  // listed; null until the first answer.
  let deletionsSeen = null;
  // The next look at a list with a server still switching datasets.
  let switchingTimer = null;

  function row(model) {
    // A name has few spaces: a line may break after each _, - or ., so a
    // long one wraps between its words.
    const shown = displayName(model);
    const name = h("span", { class: "loaded-model-name", title: shown },
      shown.split(/(?<=[_.-])/).flatMap((part, i) => (i ? [h("wbr"), part] : [part])));
    // The tag beside its name: what the browser mode says the model is
    // doing ("loading", "computing on CPU": its `activity`), or else its
    // status but "running". The browser mode's "waiting": no volume is
    // open to run it on yet, said as what to do.
    const status = model.activity ? tag(model.activity)
      : model.status === "waiting" ? tag("needs a volume", "It runs on the volume you open in the viewer.")
        : model.status && model.status !== "running" ? tag(model.status) : null;
    if (status) status.classList.add("loaded-model-status");
    const remove = h("button", {
      type: "button", class: "loaded-model-remove", "aria-label": "Remove " + model.name, disabled: !model.removable,
    }, "✕");
    remove.addEventListener("click", () => removeLoaded(model, remove));
    return h("li", { class: "loaded-model-item", dataset: { name: model.name } },
      h("div", { class: "loaded-model-text" },
        h("div", { class: "loaded-model-head" },
          name, tag(SOURCE_LABELS[model.source] || model.source, SOURCE_TITLES[model.source]), status),
        model.detail ? h("div", { class: "loaded-model-detail", title: model.detail }, model.detail) : null,
        model.note ? h("div", { class: "loaded-model-note" }, model.note) : null),
      // The title is on the span around the button: a disabled button gets
      // no mouse events, so its own would never show. A finetuned model's
      // note says what its ✕ does, which the general line gets wrong.
      h("span", {
        class: "loaded-model-remove-wrap",
        title: model.note || (model.removable
          ? "Stop " + model.name + " and remove its layer; the other models stay as they are. "
            + "Tick it again and Submit to bring it back."
          : "This model cannot be removed here."),
      }, remove));
  }

  function render(models) {
    const key = JSON.stringify(models);
    if (key === drawn) return;
    drawn = key;
    list.replaceChildren(...models.map(row));
    document.getElementById("loadedModelsEmpty").hidden = models.length > 0;
    document.getElementById("loadedModelsCount").textContent = countLine(models);
    // The Cellpose panel's "N running", after a remove or a Submit as on load.
    const cellposeRunning = models.filter((m) => m.source === "cellpose").length;
    document.getElementById("cellposeRunningCount").textContent = cellposeRunning ? cellposeRunning + " running" : "";
  }

  // The models the backend stopped because their layer was deleted in the
  // viewer (services/launch._layers_deleted; in the browser
  // web/src/backend/index.ts layerDeleted), numbered as they went: those
  // newer than this page has seen have their rows unticked and the removal
  // said, as a ✕'s is, and the rest of the page is told. The first answer's
  // went before this page was drawn, its rows without them.
  function untickDeleted(deleted) {
    const fresh = deletionsSeen === null ? [] : deleted.filter((model) => model.number > deletionsSeen);
    deletionsSeen = Math.max(deletionsSeen ?? 0, ...deleted.map((model) => model.number));
    fresh.forEach((model) => {
      untick(model);
      log(`Removed ${model.name}: its layer was deleted in the viewer`);
    });
    if (fresh.length) announce(MODELS_CHANGED_EVENT);
  }

  // Quietly: a failed refresh leaves the list as it was.
  function refresh() {
    const mine = ++seq;
    return getJSON("/api/models/loaded")
      .then((data) => {
        if (mine !== seq) return;
        render(data.models || []);
        untickDeleted(data.deleted_in_viewer || []);
        // A switch ends in the backend, which cannot say so here: the list
        // is asked again until none is under way, so its row does not stay
        // at "switching" once its layer is shown.
        clearTimeout(switchingTimer);
        if ((data.models || []).some((m) => m.status === "switching")) {
          switchingTimer = setTimeout(refresh, SWITCHING_POLL_MS);
        }
      })
      .catch((err) => console.warn("Could not list the loaded models:", err));
  }

  function removeLoaded(model, button) {
    // When ✕ does more than stop the model (a finetune job's, which it
    // cancels), the entry says what, to be asked first.
    if (model.confirm && !confirm(model.confirm)) return;
    button.disabled = true;
    postJSON("/api/models/remove", { name: model.name })
      .then((data) => {
        untick(model);
        // A finetune's model whose job has ended had no server left to stop.
        log(`Removed ${model.name}: ${model.status === "ended" ? "its" : "stopped, and its"} layer taken away`);
        seq += 1;
        render(data.models || []);
        announce(MODELS_CHANGED_EVENT);
      })
      .catch((err) => {
        const message = err instanceof ApiError ? err.message : String(err);
        // Gone already (stopped elsewhere, or the list was old): show the list as it is.
        if (err instanceof ApiError && err.status === 404) {
          refresh();
          return;
        }
        button.disabled = !model.removable;
        log(`Not removed: ${message}`);
        alert("Could not remove " + model.name + ": " + message);
      });
  }

  // When the models served may have changed (this tab's Submit, Run and ✕
  // say so too, rather than ask themselves); and each time the tab is opened.
  listen(MODELS_CHANGED_EVENT, () => refresh());
  const modelTabButton = document.getElementById("model-tab");
  if (modelTabButton) modelTabButton.addEventListener("shown.bs.tab", refresh);
  refresh();
  return { refresh };
}
