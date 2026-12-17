// The dashboard's Finetune tab (templates/_finetune_tab.html): annotation
// volumes and crops for a served model, then a training job on them.
//
// Each module drives one part of the tab; this one wires them together:
// - training-form.js: the form, kept across reloads, and the GPU queue picker;
// - models.js: the model picker;
// - crops.js: Start painting (a new annotation volume), annotated regions,
//   Save;
// - crop-import.js: Use existing annotations, label volumes made elsewhere
//   copied into the paint, from its form or a YAML (server only);
// - brush.js: Object, Background and New object, which set what the brush
//   paints and arm it in the viewer (lib/viewer-bridge.js);
// - volume-grid.js: Start painting's voxel size when no model is loaded, for a
//   volume painted on the raw's grid before any model;
// - sessions.js: Resume Existing Volume;
// - label-it.js: Seed from Prediction, All Background, Split Objects and
//   Undo, over the patch on screen;
// - good-region-marks.js: Mark as Good, the count, clear, the rehearsal hint;
// - ai-annotate.js: AI-assisted annotation, a hosted model's labels for the
//   plane on screen, reviewed and then accepted (undone by Label it's Undo)
//   or rejected;
// - job-monitor.js: submit, the status poll, Restart (and Shift+R, which
//   restarts from the viewer), Stop Early, Cancel, and the job restored
//   after a reload, with job-card.js (the Training Status card),
//   log-stream.js (the Training log text), loss-plot.js (the loss plot)
//   and publish.js (Publish to Hugging Face);
// - rank.js: Rank models, the models ranked by how well each
//   one already matches the paint.
// They start in this order, which is the order of the tab's first requests:
// the saved output path, the models, the seed sources, the good-region
// count, the AI annotation's configuration, and the job to restore. (The GPU
// queue picker joins the Models tab's poller.)
//
// The same tab serves the browser mode (web/), where an in-page backend
// answers the requests and the finetune trains the model's last layer in the
// page: the template hides what needs a server (server-only), and each module
// asks lib/page-data's isBrowserMode where it must behave differently (no
// output path to insist on, the paint's download and delete, the finetuned
// model's download, the AI annotation's credentials, the head's batch). The
// patch tools, Label it, AI-assisted annotation and Good regions, all run
// there, their routes answered in the page (web/src/backend/routes/
// view-labels.ts, ai-annotate.ts, good-regions.ts and rank.ts).
import { readJSON, writeJSON } from "../../lib/stored.js";
import { initAiAnnotate } from "./ai-annotate.js";
import { initBrush } from "./brush.js";
import { initCropImport } from "./crop-import.js";
import { initCrops } from "./crops.js";
import { initGoodRegionMarks } from "./good-region-marks.js";
import { initJobMonitor } from "./job-monitor.js";
import { initLabelIt } from "./label-it.js";
import { initModelPicker } from "./models.js";
import { initRank } from "./rank.js";
import { VOLUME_CREATED } from "./requests.js";
import { initSessions } from "./sessions.js";
import { initTrainingForm } from "./training-form.js";
import { initVolumeGrid } from "./volume-grid.js";

export function initFinetuneTab() {
  const logArea = document.getElementById("finetuneLog");
  // The tab's log, which every part but the job writes
  // to, and Shift+R's restart of the job.
  const log = {
    add(line) {
      logArea.value += line + "\n";
    },
    showEnd() {
      logArea.scrollTop = logArea.scrollHeight;
    },
  };

  const form = initTrainingForm();
  const picker = initModelPicker({ log, savedModelName: form.saved && form.saved.selectedModelName });
  const brushes = initBrush({ log });
  const crops = initCrops({ log, picker, form, grid: initVolumeGrid(), brushes });
  initCropImport({ log, picker, brushes, volumeReady: crops.volumeReady });
  initSessions({ log, addToViewer: crops.addToViewer, volumeReady: crops.volumeReady });
  initLabelIt({ log });
  initGoodRegionMarks({ log });
  initAiAnnotate({ log });
  initJobMonitor({ picker, form, log });
  initRank({ form });
  rememberOpenSections();
  followStages();
}

// What the pane shows goes by the moment (dark.css: stage-start, stage-paint,
// stage-job, stage-not-start, stage-idle): data-painting once the brush strip shows
// (brush.js shows it when the viewer has a layer to paint in), data-job once
// the Training card does (job-card.js). Both are read off those elements, so
// nothing that shows them needs to know.
function followStages() {
  const pane = document.getElementById("finetuneTabContent");
  const strip = document.getElementById("brushRow");
  const card = document.getElementById("trainingStatusCard");
  const follow = () => {
    pane.toggleAttribute("data-painting", !strip.hidden);
    const job = card.style.display !== "none";
    // Train starts folded; a job's card is inside it, so a job opens it.
    if (job && !pane.hasAttribute("data-job")) document.getElementById("trainStepSection").open = true;
    pane.toggleAttribute("data-job", job);
  };
  new MutationObserver(follow).observe(strip, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(follow).observe(card, { attributes: true, attributeFilter: ["style"] });
  follow();
  // Start painting is gone once there is paint; More keeps a way to another
  // layer, and the link under Start painting one to the paint of before.
  const click = (from, to) => document.getElementById(from).addEventListener("click", (event) => {
    event.preventDefault();
    document.getElementById(to).click();
  });
  click("resumePaintLink", "loadExistingVolumeBtn");
  // New empty paint layer is Start painting's click. That button and the
  // line that says why it made nothing are hidden once there is paint, so
  // why this click made nothing is said under it: Start painting disabled
  // (its title says why: the model picked is still starting), or refused.
  const start = document.getElementById("createVolumeBtn");
  const why = document.getElementById("newPaintLayerError");
  const say = (text) => {
    why.textContent = text;
    why.hidden = !text;
  };
  document.getElementById("newPaintLayerBtn").addEventListener("click", () => {
    say(start.disabled ? `No layer was made: ${start.title || "one is being made already"}.` : "");
    if (start.disabled) return;
    document.addEventListener(VOLUME_CREATED, (event) => {
      const refusal = document.getElementById("paintError");
      if (!event.detail.ok && !refusal.hidden) say(refusal.textContent);
    }, { once: true });
    start.click();
  });
}

// The patch tools' groups (Label it, AI-assisted annotation, Good regions)
// open and close from their headings, all three closed at first, so the card
// is three lines until one is wanted; so do More tools and the Training
// settings (remember-open). Each stays as the user left it across reloads.
const OPEN_SECTIONS_KEY = "finetunePatchToolsOpen";

function rememberOpenSections() {
  const saved = readJSON(OPEN_SECTIONS_KEY, {});
  for (const section of document.querySelectorAll(".patch-tools-section[id], .remember-open[id]")) {
    if (typeof saved[section.id] === "boolean") section.open = saved[section.id];
    section.addEventListener("toggle", () => {
      saved[section.id] = section.open;
      writeJSON(OPEN_SECTIONS_KEY, saved);
    });
  }
  // The Train settings' Advanced switch: the rarely changed fields
  // (class "rare") show with it, kept the same way.
  const all = document.getElementById("trainRareToggle");
  const settings = document.getElementById("trainSettings");
  const showRare = () => settings.classList.toggle("show-rare", all.checked);
  all.checked = saved.trainRare === true;
  showRare();
  all.addEventListener("change", () => {
    showRare();
    saved.trainRare = all.checked;
    writeJSON(OPEN_SECTIONS_KEY, saved);
  });
}
