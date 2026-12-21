// Why a training job failed, in words: the causes the Training Status card
// (job-card.js) can tell from a line of the job's log, and for each one
// sentence saying what happened and what to do next. Both modes run the
// card, so this is the one table for both.
//
// A cause is told from a line the trainer prints on purpose where it can
// be: "FAILURE_CAUSE: <cause>", the job's last word (finetune/markers.py,
// whose FAILURE_CAUSES each have an entry here). A line that matches no
// entry is shown as it is, so a failure this table does not know looks as
// it always has. The browser's trainer already words its failures for the
// person reading them ("Training failed: no painted voxels: paint ...",
// "the GPU ran out of memory training ... on a block of 96³: try 64"), with
// details no sentence here has, so no pattern here matches its lines.

// The server gave its address: the job trained a model, saved it and serves
// it. Not a failure, but it is the last line the card picks out of a job
// that ended with nothing wrong in its log (older servers logged it as an
// error, too); and a job that is serving ends on its own in one way, its
// time limit.
export const ENDED_WHILE_SERVING = "ended_while_serving";

export const FAILURE_CAUSES = [
  {
    cause: "nothing_painted",
    // The marker, or the sampler's own words from a trainer started before
    // the marker existed.
    pattern: /FAILURE_CAUSE:\s*nothing_painted\b|Volume zarr at .* has (no populated chunks|populated chunks but no annotated voxels)/,
    sentence: "Nothing was painted in this volume, so there was nothing to learn from. " +
      "Paint some Object and some Background strokes, then press Train.",
  },
  {
    cause: "out_of_gpu_memory",
    // Only the marker: torch's "CUDA out of memory" line is also what an
    // epoch the trainer then retries on half the batch prints, and what the
    // job's server prints when a prediction does not fit.
    pattern: /FAILURE_CAUSE:\s*out_of_gpu_memory\b/,
    sentence: "The GPU ran out of memory while training, and nothing was saved. " +
      "Try a smaller Adapter size in Train settings, then press Train.",
  },
  {
    cause: "loss_not_finite",
    pattern: /FAILURE_CAUSE:\s*loss_not_finite\b/,
    sentence: "Training went wrong: the loss stopped being a number, so nothing was saved. " +
      "Lower the Learning Rate, then press Train.",
  },
  {
    cause: ENDED_WHILE_SERVING,
    pattern: /CELLMAP_FLOW_SERVER_IP\(/,
    sentence: "The job ended with no error in its log after its model was trained and served: " +
      "most likely it reached its time limit. The model it served had been saved. " +
      "Press Train to start a new job.",
  },
];

// The entry of the cause `line` tells, or null when it tells none.
export function failureCause(line) {
  return FAILURE_CAUSES.find((known) => known.pattern.test(line)) || null;
}
