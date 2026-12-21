// The Train settings as a dialog (the tab's #trainSettingsModal), and the
// line under Train that says what it will train with.
//
// The dialog opens two ways: from the gear under Train, and by itself on the
// first Train of a model, as the question "train with these?", its own Train
// button the answer. After that Train, Train again and Shift+R start at once
// with the settings as they are: the loop is paint, train, look, paint, and a
// dialog each round would be a click on its commonest step. Picking another
// model asks once more; "Don't show this before training" stops it asking.
import { readJSON, writeJSON } from "../../lib/stored.js";

/** The model a Train was last approved for, kept for the tab's session. */
const REVIEWED_KEY = "finetuneTrainReviewedFor";
/** Whether the dialog is skipped before training, kept for the browser. */
const SKIP_KEY = "finetuneSkipTrainReview";

/** The settings in a line: "20 epochs · rate 0.0001 · LoRA 64 · margin". */
export function summaryOf(doc = document) {
  const value = (id) => {
    const field = doc.getElementById(id);
    return field ? field.value : "";
  };
  const training = doc.getElementById("training");
  // The browser trains the last layer or the whole network (data-training);
  // the server a LoRA of the rank picked, or with rank 0 every weight.
  const mode = training && training.dataset.training;
  const whole = mode === "full" || (!mode && value("loraRank") === "0");
  const what = mode === "head" ? "last layer" : whole ? "whole network" : `LoRA ${value("loraRank")}`;
  const rate = mode === "full" ? value("learningRateFull") : value("learningRate");
  // The loss Auto stands for (training-form.js keeps it on the field).
  const lossField = doc.getElementById("lossType");
  const loss = (lossField && lossField.dataset.loss) || value("lossType");
  return [`${value("numEpochs")} epochs`, `rate ${rate}`, what, `${loss} loss`].join(" · ");
}

// picker: the model picker (the model Train is for). train(): start
// training, as a click on Train does once the settings are approved.
// Returns { needed(), open() }: needed(), whether Train should open the
// dialog first (it has opened by the time this returns true); open(), the
// dialog opened, as the gear opens it, for Train to show a setting it needs
// (job-monitor.js: the Channel, when none is picked).
export function initTrainReview({ picker, train }) {
  const element = document.getElementById("trainSettingsModal");
  const confirmBtn = document.getElementById("trainConfirmBtn");
  const skip = document.getElementById("trainSkipReview");
  const summary = document.getElementById("trainSummaryText");
  const trainBtn = document.getElementById("startFinetuningBtn");
  let modal = null;

  const modelName = () => {
    const model = picker.selected();
    return model ? model.name : "";
  };
  const showSummary = () => {
    summary.textContent = summaryOf();
  };
  // Whether the dialog is closing now. Its own Train closes it and starts
  // training, which can ask for it again (a Channel to pick) before it has
  // finished closing, and Bootstrap ignores a show then: it opens once closed.
  let closing = false;
  element.addEventListener("hide.bs.modal", () => { closing = true; });
  element.addEventListener("hidden.bs.modal", () => { closing = false; });
  function open() {
    if (closing) {
      element.addEventListener("hidden.bs.modal", open, { once: true });
      return;
    }
    if (!modal) modal = new bootstrap.Modal(element);
    // The dialog's button does what Train would: Train, or Train again.
    confirmBtn.textContent = trainBtn.disabled ? "Train" : trainBtn.textContent.trim();
    modal.show();
  }

  skip.checked = readJSON(SKIP_KEY, false) === true;
  skip.addEventListener("change", () => writeJSON(SKIP_KEY, skip.checked));
  document.getElementById("trainSettingsBtn").addEventListener("click", open);
  // The model the settings were last approved for, kept for the tab's session.
  let reviewedFor = readJSON(REVIEWED_KEY, null, "session");
  confirmBtn.addEventListener("click", () => {
    reviewedFor = modelName();
    writeJSON(REVIEWED_KEY, reviewedFor, "session");
    modal.hide();
    train();
  });

  // The line follows the fields, whoever sets them: the user, the saved
  // state restored as the tab starts, the model picked.
  const training = document.getElementById("training");
  training.addEventListener("input", showSummary);
  training.addEventListener("change", showSummary);
  element.addEventListener("hidden.bs.modal", showSummary);
  document.getElementById("modelSelect").addEventListener("change", () => setTimeout(showSummary, 0));
  setTimeout(showSummary, 0);
  setTimeout(showSummary, 2000);

  return {
    needed() {
      if (skip.checked || reviewedFor === modelName()) return false;
      open();
      return true;
    },
    open,
  };
}
