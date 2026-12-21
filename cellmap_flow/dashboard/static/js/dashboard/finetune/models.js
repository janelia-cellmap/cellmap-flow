// The model picker at the top of the Finetune tab: the served
// models that can be finetuned (/api/finetune/models), and the one picked.
import { esc, setHint } from "../../lib/dom.js";
import { listen, MODELS_CHANGED_EVENT } from "../../lib/events.js";
import { isBrowserMode } from "../../lib/page-data.js";
import { poll } from "../../lib/poll.js";
import { getAnswer } from "./requests.js";
import { applyModelDefaults, setBrowserTraining, setChannelChoice, setLossModel } from "./training-form.js";

// Models only appear in g.models_config once a pipeline has been submitted
// on the main tab. The finetune tab is usually opened first, so a single
// load on page load almost always finds nothing: the list is polled quietly
// in the background instead. A model is listed before its sizes are known,
// with a `status` in their place ("waiting for its server", or "not running"
// once stopped on the Models tab), so polling stops once models are listed
// and none of them has a status.
const MODEL_POLL_INTERVAL_MS = 2000;
const MODEL_POLL_MAX_ATTEMPTS = 150;  // ~5 minutes, enough for a queued job

// pickModel's way into the picker, once initModelPicker has made it.
let pickWhenListed = null;

// Picks `name` in the picker as choosing it would (its info, the defaults of
// its kind, the pick saved with the form), once the list has it: the list is
// loaded again first, as the model may only now be served. For rank.js's
// Use this model, which keeps the model's Channel first (training-form.js
// pickChannel), for the form to show once the model is picked.
export function pickModel(name) {
  if (pickWhenListed) pickWhenListed(name);
}

// Start painting lays the volume on the picked model's grid. While the model
// has a status instead of sizes there is no server to ask for that grid, and
// the route (resolve_model_geometry) would build the model in the dashboard
// itself, so the button waits, saying why, until the sizes are listed. With
// no model picked it is the paint-first volume's, and free.
function holdNewVolume(model) {
  const button = document.getElementById("createVolumeBtn");
  const waiting = Boolean(model && model.status);
  button.disabled = waiting;
  button.title = waiting ? `${model.name}: ${model.status}` : "";
}

// The picked model's info, and the training form's fields that depend on
// it: the Channel (a model of several channels that trains one at a time),
// and the browser's Training field or the server's LoRA ranks. With no
// model (the last one removed, by its layer's trash button say) the info is
// hidden: left up, it named a model that was gone beside Start painting's "No
// model is loaded".
function displayModelInfo(model) {
  holdNewVolume(model);
  setChannelChoice(model);
  setLossModel(model);
  if (!model) {
    document.getElementById("modelInfo").style.display = "none";
    document.getElementById("modelInfoContent").replaceChildren();
    return;
  }

  if (model.status) {
    document.getElementById("modelInfoContent").innerHTML = `
      <small>
        <strong>Name:</strong> ${esc(model.name)}<br>
        <strong>Status:</strong> ${esc(model.status)}
      </small>
    `;
  } else {
    const voxelShape = model.write_shape.map((s, i) =>
      Math.round(s / model.output_voxel_size[i])
    );
    document.getElementById("modelInfoContent").innerHTML = `
      <small>
        <strong>Name:</strong> ${esc(model.name)}<br>
        <strong>Output Size (nm):</strong> [${esc(model.write_shape.join(', '))}]<br>
        <strong>Voxel Size (nm):</strong> [${esc(model.output_voxel_size.join(', '))}]<br>
        <strong>Crop Shape (voxels):</strong> [${esc(voxelShape.join(', '))}]<br>
        <strong>Channels:</strong> ${esc(model.output_channels)}${model.channels ? ` (${esc(model.channels.join(", "))})` : ""}
      </small>
    `;
  }
  document.getElementById("modelInfo").style.display = "block";
  if (isBrowserMode()) setBrowserTraining(model);
  else applyFinetuneModes(model.finetune_modes, model.finetune_refusal);
}

// Offer only the LoRA ranks the model can take: a compiled (TorchScript)
// network trains in full only, and some models not at all. null (the
// dashboard could not ask) offers them all; the trainer refuses what the
// model cannot do anyway.
// The browser mode's modes ("head", the last layer, and "full", a 2D
// model's whole network, as its manifest declares them) are the Training
// field's instead (training-form.js setBrowserTraining): there is no rank to
// pick there, and its group is server-only.
// refusal: why the model cannot be finetuned at all, when its server says.
function applyFinetuneModes(modes, refusal) {
  const rank = document.getElementById("loraRank");
  const note = document.getElementById("loraRankNote");
  const lora = !modes || modes.includes("lora");
  const full = !modes || modes.includes("full");
  Array.from(rank.options).forEach((option) => {
    option.disabled = option.value === "0" ? !full : !lora;
  });
  // The user's choice while the model offers it; else the recommended rank,
  // else the first it can take. A rank the form had to fall back to (0, for
  // a compiled network) is not a choice: it stayed for the next model, and
  // was saved with the form, so every later run trained the whole network.
  const offered = Array.from(rank.options).filter((option) => !option.disabled).map((option) => option.value);
  const picked = rank.dataset.picked;
  // The recommended rank is the template's selected option.
  const preset = Array.from(rank.options).find((option) => option.defaultSelected)?.value;
  if (offered.length) rank.value = offered.includes(picked) ? picked : offered.includes(preset) ? preset : offered[0];
  // The line under Train follows the form's input events (train-review.js):
  // without one it kept the rank of the model picked before ("LoRA 64" for
  // a model that trains in full only). Not a change event, which is the
  // user's pick (training-form.js pickRank).
  rank.dispatchEvent(new Event("input", { bubbles: true }));
  rank.disabled = !lora && !full;
  if (!lora && !full) {
    setHint(note, "This model cannot be finetuned.", refusal || "Its weights are in a format that cannot be trained.");
  } else if (!lora) {
    setHint(note, "Full finetune only: rank 0.", "This model's network is compiled (TorchScript), so LoRA adapters cannot be attached.");
  } else {
    note.textContent = "Higher = more capacity. 0 = full finetune: every weight, no adapter.";
  }
}

// log: the Finetune tab's log. savedModelName: the pick saved with
// the form, preferred on the first load.
// Returns { selected() }: the picked model's entry, or null if none.
export function initModelPicker({ log, savedModelName }) {
  const modelSelect = document.getElementById("modelSelect");
  const modelSelectionDiv = document.getElementById("modelSelectionDiv");
  let models = [];
  let selectedModel = null;
  let wanted = null;  // a model to pick once the list has it (pickModel)

  let loggedNoModels = false;
  let lastLoadedCount = null;

  // One load of the list. The first load, and a Refresh, say what they
  // found; the others are quiet unless the number of models changes.
  // Resolves to false, which stops the poll, once models are listed with
  // their sizes.
  function loadModels({ tick, stale }) {
    const quiet = tick > 1 || lastLoadedCount !== null;
    return getAnswer("/api/finetune/models")
      .then(data => {
        if (stale()) return;
        if (data.error) {
          if (!quiet) log.add(`Error: ${data.error}`);
          return;
        }

        models = data.models;

        if (models.length === 0) {
          if (!loggedNoModels) {
            loggedNoModels = true;
            log.add("No models available for finetuning yet");
            log.add("  → Submit a model from the main tab; this list updates automatically");
          }
          modelSelect.innerHTML = "";
          selectedModel = null;
          displayModelInfo(null);
          lastLoadedCount = 0;
          return;
        }
        // Rebuild the options from this response alone.
        const previousName = modelSelect.value;
        modelSelect.innerHTML = "";
        models.forEach(model => {
          const option = document.createElement("option");
          option.value = model.name;
          option.textContent = model.name;
          modelSelect.appendChild(option);
        });

        // Keep the current pick when the list is reloaded (Refresh); on the
        // first load prefer the saved state, then the server's choice.
        const has = (name) => name && models.some(m => m.name === name);
        if (has(previousName)) {
          modelSelect.value = previousName;
        } else if (has(savedModelName)) {
          modelSelect.value = savedModelName;
        } else if (has(data.selected_model)) {
          modelSelect.value = data.selected_model;
        }

        // Only one model: nothing to choose, so hide the picker. Show it
        // again when a later load finds more.
        modelSelectionDiv.style.display = models.length === 1 ? "none" : "";
        selectedModel = models.find(m => m.name === modelSelect.value) || models[0];
        displayModelInfo(selectedModel);
        // A new pick, as choosing it would: the defaults of its kind.
        if (modelSelect.value !== previousName) applyModelDefaults(modelSelect.value);

        loggedNoModels = false;
        if (!quiet || models.length !== lastLoadedCount) {
          log.add(`Loaded ${models.length} model(s)`);
        }
        lastLoadedCount = models.length;
        if (has(wanted)) {
          modelSelect.value = wanted;
          wanted = null;
          modelSelect.dispatchEvent(new Event("change"));
        }
        // A model to pick that is not listed yet keeps the poll going, and
        // so does one whose sizes are not known yet.
        return wanted || models.some((m) => m.status) ? undefined : false;
      })
      .catch(err => {
        if (!quiet) log.add(`Error loading models: ${err}`);
        console.error(err);
      });
  }

  // Bound once, here: loadModels runs on every refresh and poll.
  modelSelect.addEventListener("change", function() {
    selectedModel = models.find(m => m.name === this.value);
    displayModelInfo(selectedModel);
  });

  // The first load, then the polls: MODEL_POLL_MAX_ATTEMPTS after it. They
  // wait while the page is hidden, and one runs as soon as it is shown.
  const modelPoll = poll(loadModels, {
    intervalMs: MODEL_POLL_INTERVAL_MS,
    maxTicks: 1 + MODEL_POLL_MAX_ATTEMPTS,
    pauseWhenHidden: true,
  });

  document.getElementById("refreshModelsBtn").addEventListener("click", function() {
    log.add("Refreshing model list...");
    // The options are left in place so loadModels can keep the current
    // pick; it rebuilds them from the response.
    models = [];
    selectedModel = null;
    lastLoadedCount = null;
    modelPoll.restart();
  });

  // Unlike Refresh, which is for models the page is not told of, this keeps
  // the pick while asking: it comes without a click.
  listen(MODELS_CHANGED_EVENT, () => modelPoll.restart());

  pickWhenListed = (name) => {
    wanted = name;
    modelPoll.restart();
  };

  return { selected: () => selectedModel };
}
