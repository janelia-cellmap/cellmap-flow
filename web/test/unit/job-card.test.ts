// The Training Status card (cellmap_flow/dashboard/static/js/dashboard/
// finetune/job-card.js), which both modes run: whether the Train button
// restarts the job that waits. It does for the job's own model, and for the
// model the job made; with another model picked it must not, or Train would
// train a model the settings do not show. And its before and after on the
// paint (paint-score.js): which answers make a line, when it says a share
// went down, and that a failed or restarted job shows none.
import { afterEach, expect, it, vi } from "vitest";

// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { createJobCard } from "../../../cellmap_flow/dashboard/static/js/dashboard/finetune/job-card.js";
// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { FAILURE_CAUSES } from "../../../cellmap_flow/dashboard/static/js/dashboard/finetune/failure-causes.js";
// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { paintScoreLine, scoreOnPaint } from "../../../cellmap_flow/dashboard/static/js/dashboard/finetune/paint-score.js";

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

it("says a failure whose cause it knows in that cause's sentence, and shows any other line as it is", () => {
  const elements: Record<string, { textContent: string; title?: string; hidden?: boolean; style: Record<string, string> }> = {};
  vi.stubGlobal("document", { getElementById: (id: string) => (elements[id] ??= { textContent: "", style: {} }) });
  const card = createJobCard({ reset() {}, add() {} }, () => "mito");
  const sentence = (cause: string) => FAILURE_CAUSES.find((known: { cause: string }) => known.cause === cause).sentence;
  // The card's reason once the job has logged `lines` and failed.
  const failedAfter = (...lines: string[]) => {
    card.submitted("j1", "mito", "binary");
    for (const line of lines) card.logLine(line);
    card.polled({ status: "FAILED" });
    return [elements.jobFailure.hidden, elements.jobFailure.textContent];
  };

  // The trainer's last word, after the error it is the cause of.
  const error = "ValueError: Volume zarr at /s/v.zarr has populated chunks but no annotated voxels.";
  expect(failedAfter(error, "FAILURE_CAUSE: nothing_painted")).toEqual([false, sentence("nothing_painted")]);
  expect(elements.jobFailure.title).toBe("FAILURE_CAUSE: nothing_painted");
  expect(failedAfter("ERROR: The first training iteration diverged", "FAILURE_CAUSE: out_of_gpu_memory")).toEqual([false, sentence("out_of_gpu_memory")]);
  expect(failedAfter("FAILURE_CAUSE: loss_not_finite")).toEqual([false, sentence("loss_not_finite")]);

  // A job that ends while it serves, with nothing wrong since: also after a
  // restart, which begins a new run on the same server.
  const address = "2026-12-07 17:26:57 ERROR cellmap_flow.serving.chunkmirage_server: CELLMAP_FLOW_SERVER_IP(http://10.0.0.1:20093)CELLMAP_FLOW_SERVER_IP";
  expect(failedAfter("RuntimeError: an earlier try", address)).toEqual([false, sentence("ended_while_serving")]);
  expect(failedAfter(address, "RESTARTING_TRAINING")).toEqual([false, sentence("ended_while_serving")]);

  // Unknown to the table: the line itself, as before, and so are the
  // browser trainer's own words and torch's out-of-memory line, which an
  // epoch that is retried prints too.
  for (const line of [
    "RuntimeError: Serialized version ['1', '2'] does not match our current schema version (8, 14).",
    "Training failed: no painted voxels: paint background (1) and objects (2 and up) on the annotation layer first, then train",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.30 GiB.",
    "RESTART_FAILED: no populated chunks",
  ]) {
    expect(failedAfter(address, line)).toEqual([false, line]);
    expect(elements.jobFailure.title).toBe("");
  }
  expect(failedAfter("Epoch 1/10 - Loss: 0.5")).toEqual([true, ""]);
});

/** A score answer as POST /api/finetune/rank/score gives it, of 64 object and 64 background voxels unless `more` says otherwise. */
const scoreAnswer = (found: number | null, alone: number | null, more = {}) =>
  ({ success: true, objects_found: found, background_right: alone, object_voxels: 64, background_voxels: 64, channel_index: 1, ...more });

it("makes a before and after line only of two scores of the same paint, and says when a share went down", () => {
  expect(paintScoreLine(scoreAnswer(0.62, 0.97), scoreAnswer(0.91, 0.98))).toMatchObject({ worse: false });
  expect(paintScoreLine(scoreAnswer(0.62, 0.97), scoreAnswer(0.91, 0.95))).toMatchObject({ worse: true });
  // Only objects painted: a line of that class alone.
  expect(paintScoreLine(scoreAnswer(0.5, null), scoreAnswer(0.4, null))).toMatchObject({ worse: true });
  // No score of one of them, or a stroke made between the two: no line, and why.
  for (const [before, after] of [
    [scoreAnswer(0.62, 0.97), { success: false, error: "mito_finetuned_1 is not running" }],
    [{ success: false, error: "mito is not running" }, null],
    [scoreAnswer(0.62, 0.97), scoreAnswer(0.91, 0.95, { object_voxels: 80 })],
  ]) {
    const none = paintScoreLine(before, after);
    expect(none.text).toBeUndefined();
    expect(none.reason).toBeTruthy();
  }
});

it("scores the model a job started from and the one it made as served, on the channel it trained or the first one's best", async () => {
  const asked: any[] = [];
  vi.stubGlobal("fetch", async (url: string, init: { body: string }) => {
    asked.push([url, JSON.parse(init.body)]);
    return { json: async () => scoreAnswer(0.5, 0.9) };
  });
  await scoreOnPaint({ base: "mito", finetuned: "mito_finetuned_1", channel: 3 });
  await scoreOnPaint({ base: "mito", finetuned: "mito_finetuned_1", channel: undefined });
  expect(asked.every(([url]) => url === "/api/finetune/rank/score")).toBe(true);
  expect(asked.map(([, body]) => body)).toEqual([
    { name: "mito", as_served: true, select_channel: 3 },
    { name: "mito_finetuned_1", as_served: true, select_channel: 3 },
    { name: "mito", as_served: true },
    { name: "mito_finetuned_1", as_served: true, select_channel: 1 },
  ]);
});

it("shows no before and after for a job that failed or was cancelled, nor for a run that has just begun again", () => {
  const elements: Record<string, { textContent: string; hidden?: boolean; className?: string; style: Record<string, string> }> = {};
  vi.stubGlobal("document", { getElementById: (id: string) => (elements[id] ??= { textContent: "", style: {} }) });
  const card = createJobCard({ reset() {}, add() {} }, () => "mito");
  const line = { text: "the line", worse: false };
  const shown = () => [elements.jobPaintScore.hidden, elements.jobPaintScoreNote.hidden];

  card.submitted("j1", "mito", "binary");
  card.polled({ status: "WAITING_FOR_RESTART", inference_server_ready: true, finetuned_model_name: "mito_finetuned_1" });
  card.showPaintScore(line);
  expect(shown()).toEqual([false, false]);
  // A reason in the line's place has no note under it.
  card.showPaintScore({ reason: "why not" });
  expect(shown()).toEqual([false, true]);
  card.showPaintScore(line);
  card.restarted();
  expect(shown()).toEqual([true, true]);
  // A score that arrives after the job was cancelled is not shown.
  card.polled({ status: "CANCELLED" });
  card.showPaintScore(line);
  expect(shown()).toEqual([true, true]);
});
