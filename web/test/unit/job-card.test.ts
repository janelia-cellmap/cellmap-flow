// The Training Status card (cellmap_flow/dashboard/static/js/dashboard/
// finetune/job-card.js), which both modes run: whether the Train button
// restarts the job that waits. It does for the job's own model, and for the
// model the job made; with another model picked it must not, or Train would
// train a model the settings do not show.
import { afterEach, expect, it, vi } from "vitest";

// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { createJobCard } from "../../../cellmap_flow/dashboard/static/js/dashboard/finetune/job-card.js";

afterEach(() => vi.unstubAllGlobals());

it("offers Train again for the waiting job's own model and the model it made, not for another one picked", () => {
  // The few properties the card sets, on plain objects: the unit tests run in node.
  const elements: Record<string, { textContent: string; style: Record<string, string> }> = {};
  vi.stubGlobal("document", { getElementById: (id: string) => (elements[id] ??= { textContent: "", style: {} }) });
  let picked = "mito";
  const card = createJobCard({ reset() {}, add() {} }, () => picked);
  card.restored({ job_id: "j1", model_name: "mito", status: "WAITING_FOR_RESTART", inference_server_ready: true, finetuned_model_name: "mito_finetuned_1" });
  const label = () => {
    card.trainLabel();
    return [card.offersRestart(), card.ownModel(), elements.startFinetuningBtn.textContent];
  };

  expect(label()).toEqual([true, true, "Train again"]);
  picked = "mito_finetuned_1";
  expect(label()).toEqual([true, true, "Train again"]);
  picked = "nucleus";
  expect(label()).toEqual([true, false, "Train"]);
  expect(card.modelName()).toBe("mito");
});
