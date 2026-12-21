// The Training Status card's before and after: once a job's finetuned model
// is served, how much of the paint the model it started from got right and
// how much the finetuned one does, by the score the ranking gives a model
// (cellmap_flow/portable/rank.py, the Python both modes run): the share of
// the painted objects it finds and the share of the painted background it
// leaves alone, each model at the cut-off that fits the paint best.
//
// Both are asked for here, one after the other, when training ends (POST
// /api/finetune/rank/score with as_served: dashboard/routes/finetune/
// rank_routes.py on a server, web/src/backend/routes/rank.ts in the
// browser), so both are of the paint as it is then: a score from an earlier
// ranking is never reused, as the paint may have changed since. Each model
// is read as it is served, through the session's input normalization, and
// on the same channel: the one the job trained (its select_channel), else
// the one the model it started from matches best. They count as scored on
// the same paint when both counted the same number of object and of
// background voxels; when they did not (a stroke made between the two),
// there is no line, and the card says why.
//
// The paint is what the model was just trained on, so the line says whether
// training took, not whether the model is right anywhere else; the card
// says so under it.
import { postAnswer } from "./requests.js";

function percent(share) {
  return Math.round(share * 100);
}

// One class's part of the line, from its share before and now; "" for a
// class that is not painted. A share that went down says so.
function part(before, after, words, worseWords) {
  if (!Number.isFinite(before) || !Number.isFinite(after)) return { text: "", worse: false };
  const worse = percent(after) < percent(before);
  return { text: `${words(percent(before), percent(after))}${worse ? `, ${worseWords}` : ""}`, worse };
}

// What the card shows for two score answers, `before` the model the job
// started from and `after` the one it made: { text, worse }, the line and
// whether either share went down; or { reason }, why there is no line: an
// answer without a score, or two that did not count the same paint.
export function paintScoreLine(before, after) {
  for (const answer of [before, after]) {
    if (!answer || !answer.success) return { reason: `No before and after score: ${(answer && answer.error) || "no score in the answer"}.` };
  }
  if (before.object_voxels !== after.object_voxels || before.background_voxels !== after.background_voxels) {
    return { reason: "No before and after score: your paint changed while it was being scored." };
  }
  const parts = [
    part(before.objects_found, after.objects_found,
      (b, a) => `found ${b}% of what you painted as object before training, ${a}% now`, "fewer than before"),
    part(before.background_right, after.background_right,
      (b, a) => `left ${b}% of what you painted as background alone before, ${a}% now`, "less than before"),
  ].filter((p) => p.text);
  if (!parts.length) return { reason: "No before and after score: no score in the answer." };
  return { text: `On your paint: ${parts.map((p) => p.text).join("; ")}.`, worse: parts.some((p) => p.worse) };
}

// The before and after of a job whose finetuned model is served, as
// paintScoreLine gives it: `base` the model it started from, `finetuned` the
// one it made, `channel` the channel it trained (null for a model trained
// whole). The finetuned model is scored on the channel the first was.
export async function scoreOnPaint({ base, finetuned, channel }) {
  const score = (name, only) => postAnswer("/api/finetune/rank/score", {
    name, as_served: true, ...(Number.isInteger(only) ? { select_channel: only } : {}),
  }).catch((error) => ({ success: false, error: error.message || String(error) }));
  // The two are different models' servers, so they are asked at once when the
  // channel is known; a model trained whole is scored on the channel the first
  // answer names, so its second request waits for it.
  if (Number.isInteger(channel)) {
    const [before, after] = await Promise.all([score(base, channel), score(finetuned, channel)]);
    return paintScoreLine(before, before.success ? after : null);
  }
  const before = await score(base, channel);
  if (!before.success) return paintScoreLine(before, null);
  return paintScoreLine(before, await score(finetuned, before.channel_index));
}
