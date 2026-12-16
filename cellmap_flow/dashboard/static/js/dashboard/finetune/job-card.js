// The Training Status card: which job, its status and progress, and its
// model's inference server; and the state of its Restart and Stop Early
// buttons. What the card shows comes from three places: a job just
// submitted, the job's status (polled, or its entry in the job list after a
// reload), and the lines of its log; and, once its model is served, the
// before and after of the model on the paint (paint-score.js), which
// job-monitor.js asks for.
import { ENDED_WHILE_SERVING, failureCause } from "./failure-causes.js";
import { EPOCH_LOSS } from "./loss-plot.js";

// The status badge's color, by the job manager's JobStatus. SUBMITTED is the
// card's own, until the first status answer.
const STATUS_COLORS = {
  SUBMITTED: "warning",
  PENDING: "warning",
  RUNNING: "primary",
  COMPLETED: "success",
  FAILED: "danger",
  CANCELLED: "secondary",
  WAITING_FOR_RESTART: "info",
};

// The job manager's final statuses (its TERMINAL_STATUSES): once a job has
// one, nothing changes it again.
export const TERMINAL = ["FAILED", "CANCELLED", "COMPLETED"];

// Whether the job can take a restart: the job manager's state.can_restart,
// which refuses any other. A trainer waits for one once an iteration has
// finished or diverged; a RUNNING job whose server is up is a trainer from
// before the WAITING_FOR_RESTART marker. A finished job has exited, even if
// its last status said its server was ready.
function restartable(job) {
  return job.status === "WAITING_FOR_RESTART" ||
    (job.status === "RUNNING" && Boolean(job.inference_server_ready));
}

// lossPlot: the Training Logs card's plot, which a new run empties and each
// epoch's loss goes into. picked(): the name of the model picked under
// "Model to train", "" with none.
export function createJobCard(lossPlot, picked) {
  const $ = (id) => document.getElementById(id);
  const progressText = $("jobProgress");
  const progressBar = $("trainingProgressBar");
  const serverStatus = $("inferenceServerStatus");
  const restartBtn = $("restartJobBtn");
  const stopEarlyBtn = $("stopEarlyBtn");
  const cancelBtn = $("cancelJobBtn");
  const pace = $("jobPace");

  // The epoch comes both from the log and from the status, which can
  // disagree for a moment. The bar keeps the latest epoch of the run it
  // shows, so a late report of an earlier one is ignored; once the model is
  // served the bar says so, until a restart begins a new run.
  let liveEpochState = null;  // { current, total } the bar shows
  let restartEpochResetPending = false;  // a restart began; its epochs start over
  let isServingReady = false;
  let stopRequested = false;
  // The status the badge shows, and whether Restart is offered: what
  // Shift+R (job-monitor.js) goes by, so that the key restarts exactly when
  // the button is there to click.
  let shownStatus = null;
  let offersRestart = false;

  function shouldAcceptEpochProgress(current, total) {
    if (isServingReady && !restartEpochResetPending) {
      return false;
    }
    if (!liveEpochState) {
      return true;
    }
    if (restartEpochResetPending) {
      return true;
    }
    if (total !== liveEpochState.total) {
      return true;
    }
    if (current < liveEpochState.current) {
      return false;
    }
    return true;
  }

  function renderEpochProgress(current, total) {
    const safeTotal = total > 0 ? total : 1;
    const progressPercent = Math.max(0, Math.min(100, (current / safeTotal) * 100));
    progressBar.style.width = progressPercent + "%";
    progressBar.className = "progress-bar progress-bar-striped progress-bar-animated";
    progressBar.textContent = `${current}/${safeTotal} epochs`;
    liveEpochState = { current, total: safeTotal };
    if (current > 0 || restartEpochResetPending) {
      restartEpochResetPending = false;
    }
  }

  function renderServingReadyProgress() {
    progressBar.style.width = "100%";
    progressBar.className = "progress-bar bg-success";
    progressBar.textContent = "Serving - Ready for inference";
    isServingReady = true;
    restartEpochResetPending = false;
  }

  // The job has ended while its model was served, by the card or by the
  // job's last status: it is not any more, as its server went with the job.
  function servingEnded(job) {
    if (!(isServingReady || job.inference_server_ready)) return;
    isServingReady = false;
    serverStatus.style.display = "none";
    progressBar.className = "progress-bar bg-secondary";
    progressBar.textContent = `Not serving: the job is ${job.status}`;
  }

  // Whether the model picked is the job's: the one it trains from, or the
  // one it made, which a restart trains again all the same. With none picked
  // there is no other model to mean.
  function ownModel() {
    const name = picked();
    return !name || name === $("jobModelName").textContent || name === $("neuroglancerLayer").textContent;
  }

  // The Train button under "2 Train" does what the card offers: while the
  // job waits for a restart it reads Train again and restarts it
  // (job-monitor.js), otherwise it starts a job. With another model picked
  // it reads Train, and says the job has to be cancelled first. Its label is
  // left alone while it is busy (setBusy puts back the label it had), and
  // set again when that ends (trainLabel).
  const trainBtn = $("startFinetuningBtn");
  function trainLabel() {
    if (!trainBtn.disabled) trainBtn.textContent = offersRestart && ownModel() ? "Train again" : "Train";
  }

  function showRestart(job) {
    offersRestart = restartable(job);
    restartBtn.style.display = offersRestart ? "inline-block" : "none";
    trainLabel();
  }

  function hideRestart() {
    offersRestart = false;
    restartBtn.style.display = "none";
    trainLabel();
  }

  // How long the run takes, under the bar: an epoch of a whole network can
  // take minutes, and until its first one ends the bar and the plot say
  // nothing, which reads as a stall. The browser's trainer times its second
  // step ("A step takes 8200 ms on this GPU: about 1.6 min an epoch of 12
  // steps", full/run-full.ts), and the server's logs the same line when an
  // epoch will take 20 s or more (trainer/loop.py); it is in the Training
  // log too.
  const STEP_TIME = /A step takes (\d+) ms\b.*\ban epoch of (\d+) steps?/;
  function duration(s) {
    if (s < 90) return `${Math.round(s)} s`;
    return s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
  }
  function showPace(text) {
    pace.textContent = text;
    pace.hidden = !text;
  }
  function showStepTime(stepMs, steps) {
    const epoch = (stepMs * steps) / 1000;
    const epochs = liveEpochState ? liveEpochState.total : 0;
    const run = epochs ? `, about ${duration(epoch * epochs)} for all ${epochs}` : "";
    showPace(`${steps} step${steps === 1 ? "" : "s"} an epoch at ${(stepMs / 1000).toFixed(1)} s each: ` +
             `about ${duration(epoch)} an epoch${run}. The bar moves when an epoch ends.`);
  }

  function resetProgressBarToWaiting() {
    showPace("");
    progressBar.style.width = "0%";
    progressBar.className = "progress-bar progress-bar-striped progress-bar-animated";
    progressBar.textContent = "0%";
  }

  function showJob(jobId, modelName) {
    $("trainingStatusCard").style.display = "block";
    $("jobId").textContent = jobId;
    $("jobModelName").textContent = modelName;
  }

  function showOutputType(outputType) {
    const badge = $("jobOutputType");
    badge.textContent = outputType;
    badge.className = "badge " + (outputType === "affinities" ? "bg-warning" : "bg-info");
  }

  // What the job trains with, from its own parameters: submit may have
  // replaced the form's (a distance model on scribbles trains on the
  // interval loss).
  function showTraining(params) {
    if (!params || !params.loss_type) return;
    const interval = params.loss_type === "interval";
    const parts = [interval ? "distance bounds from the paint" : `${params.loss_type} loss`];
    // The browser's whole network (finetune_mode "full"): its tiles, or a
    // 3D model's blocks, and batch.
    if (params.finetune_mode === "full") {
      parts.unshift("whole network");
      if (params.tile_size != null) parts.push(`${params.tile_size}² tiles`);
      if (params.block_size != null) parts.push(`${params.block_size}³ blocks`);
      if (params.batch_size != null) parts.push(`batch ${params.batch_size}`);
    }
    if (params.loss_type === "margin" && params.margin != null) parts.push(`margin ${params.margin}`);
    if (params.distillation_lambda != null) parts.push(`anchor ${params.distillation_lambda}`);
    if (params.augment === true) parts.push("augmented");
    const line = $("jobTraining");
    line.textContent = parts.join(", ");
    line.title = interval
      ? "Interval loss: each painted voxel is held between bounds on its distance to the " +
        "boundary (exact where the paint is dense), with the slope limited to a distance field's."
      : "";
  }

  // Why the job failed, on the card itself: the last line of its log that
  // says so, shown while the status is FAILED. The log is under the card,
  // but a failure should not need looking for. Kept until a new run begins:
  // the line arrives while the job is still RUNNING, polls before FAILED.
  //
  // A line whose cause is known (failure-causes.js) is shown as that
  // cause's sentence -- what happened and what to do -- with the line itself
  // as the tooltip; any other line is shown as it is.
  //
  // `served` is the line in which the job's server gave its address. With
  // no problem since, that is why the job ended: while serving (most often
  // at its time limit). It outlives a restart, as the server does, where
  // `problem` is the run's own.
  const failure = $("jobFailure");
  let problem = "";
  let served = "";
  function showFailure() {
    const line = problem || served;
    const known = failureCause(line);
    failure.hidden = shownStatus !== "FAILED" || !line;
    failure.textContent = known ? known.sentence : line;
    failure.title = known ? line : "";
  }

  // After training, how much of the paint the model found before and how
  // much it finds now (paint-score.js's answer): { pending } while it is
  // scored, { text, worse } the line, in the warning colour when a share
  // went down, with the note under it of what the line does not say; or
  // { reason }, why there is none. null for no line: a new run, which has
  // no model yet, and a job that failed or was cancelled, which shows none
  // even if a score arrives after.
  const paintScore = $("jobPaintScore");
  const paintScoreNote = $("jobPaintScoreNote");
  const NO_LINE = ["FAILED", "CANCELLED"];
  function showPaintScore(result) {
    const shown = NO_LINE.includes(shownStatus) ? null : result;
    const line = shown && shown.text;
    paintScore.hidden = !shown;
    paintScore.textContent = !shown ? "" : shown.pending ? "Scoring it on your paint, before and after training..." : line || shown.reason;
    paintScore.className = `mb-1 ${line ? (shown.worse ? "text-warning" : "") : "text-muted small"}`;
    paintScoreNote.hidden = !line;
  }

  function showStatus(status) {
    shownStatus = status;
    const badge = $("jobStatus");
    badge.textContent = status;
    badge.className = "badge bg-" + (STATUS_COLORS[status] || "secondary");
    // A job that is over has nothing left to cancel: the button stayed
    // clickable, and a second click was answered "already finished".
    const over = TERMINAL.includes(status);
    cancelBtn.disabled = over;
    if (over) showPace("");
    if (NO_LINE.includes(status)) showPaintScore(null);
    showFailure();
  }

  // The epoch a job's status reports, if the bar takes it; says whether it did.
  function showReportedEpoch(job) {
    if (!(job.current_epoch && job.total_epochs &&
          shouldAcceptEpochProgress(job.current_epoch, job.total_epochs))) {
      return false;
    }
    renderEpochProgress(job.current_epoch, job.total_epochs);
    // The loss is the last finished epoch's, one behind while the next runs.
    let loss = "";
    if (job.loss && job.loss_epoch === job.current_epoch) {
      loss = ` - Loss: ${job.loss.toFixed(4)}`;
    } else if (job.loss && job.loss_epoch) {
      loss = ` - epoch ${job.loss_epoch}'s loss: ${job.loss.toFixed(4)}`;
    }
    progressText.textContent = `Epoch ${job.current_epoch}/${job.total_epochs}${loss}`;
    return true;
  }

  function showServer(modelName) {
    serverStatus.style.display = "block";
    $("neuroglancerLayer").textContent = modelName;
  }

  // Stop Early, back to its label and disabled; the status poll enables it
  // while a training loop actually runs.
  function resetStopEarly() {
    stopRequested = false;
    stopEarlyBtn.textContent = "⏸ Stop Early";
    stopEarlyBtn.disabled = true;
  }

  // A new run is about to begin: nothing of the last one stays.
  function restarting() {
    restartEpochResetPending = true;
    isServingReady = false;
    liveEpochState = null;
    problem = "";
    showPaintScore(null);
    serverStatus.style.display = "none";
    progressText.textContent = "Restarting training...";
    resetProgressBarToWaiting();
    lossPlot.reset();
  }

  return {
    // The job's id as the card shows it, or "-" when it shows none.
    jobId: () => $("jobId").textContent,
    // The status the card shows (SUBMITTED until the first answer), and
    // whether it offers Restart (the job can take one: restartable).
    status: () => shownStatus,
    offersRestart: () => offersRestart,
    // The model the job trains, and whether it is the one picked (ownModel).
    modelName: () => $("jobModelName").textContent,
    ownModel,
    trainLabel,
    showPaintScore,
    // The dashboard does not know the job any more (it was restarted since
    // the page loaded), so there is nothing to restart: Train starts a job.
    forgotten: hideRestart,

    // A job just submitted, before its first status answer.
    submitted(jobId, modelName, outputType) {
      showJob(jobId, modelName);
      showOutputType(outputType);
      $("jobTraining").textContent = "-";
      problem = "";
      served = "";
      showStatus("SUBMITTED");
      showPaintScore(null);
      liveEpochState = null;
      restartEpochResetPending = false;
      isServingReady = false;
      resetProgressBarToWaiting();
      lossPlot.reset();
      serverStatus.style.display = "none";
      hideRestart();
    },

    // A job found again after a page reload, from its entry in the job
    // list. Its loss plot comes from its log instead, and what only the
    // poll shows (the waiting text, Stop Early) waits for the first poll.
    restored(job) {
      showJob(job.job_id, job.model_name);
      showOutputType((job.params && job.params.output_type) || "binary");
      showTraining(job.params);
      showStatus(job.status);
      showReportedEpoch(job);
      showRestart(job);
      if (job.inference_server_ready && !TERMINAL.includes(job.status)) {
        renderServingReadyProgress();
        if (job.finetuned_model_name) showServer(job.finetuned_model_name);
      }
    },

    // A status answer (/api/finetune/job/<id>/status).
    polled(data) {
      if (data.params && data.params.output_type) {
        showOutputType(data.params.output_type);
      }
      showTraining(data.params);
      showStatus(data.status);

      // Surface status transitions even if log stream is temporarily delayed
      if (data.status === "PENDING") {
        progressText.textContent = "Queued and waiting for worker";
        isServingReady = false;
      } else if (data.status === "RUNNING" && !(data.current_epoch && data.total_epochs) && !liveEpochState) {
        progressText.textContent = "Worker started; waiting for first epoch log...";
        isServingReady = false;
      }

      // At the epoch it is the loss of, not the one now running.
      if (showReportedEpoch(data) && Number.isFinite(data.loss) && data.loss_epoch) {
        lossPlot.add(data.loss_epoch, data.loss);
      }

      // Restart: only while the job can take one (restartable).
      showRestart(data);

      // Stop Early only means something while a training loop is running,
      // so it is enabled then, and only then; unless a stop has been
      // requested, which keeps it disabled with its own label.
      if (!stopRequested) {
        stopEarlyBtn.disabled = !(data.status === "RUNNING" && !data.inference_server_ready);
      }

      // The model is served (the training iteration is complete): the loop
      // has exited, naturally or by Stop Early. Not once the job is over:
      // the last status of a job that ended while serving still says its
      // server is ready.
      if (TERMINAL.includes(data.status)) {
        servingEnded(data);
        resetStopEarly();
      } else if (data.inference_server_ready && data.finetuned_model_name) {
        showServer(data.finetuned_model_name);
        renderServingReadyProgress();
        resetStopEarly();
      }
    },

    // A line of the job's log: restarts, their progress, and the epochs.
    logLine(line) {
      if (!line) return;
      // A word's end alone: Python's own line is "RuntimeError: ...", and
      // the trainer's markers are RESTART_FAILED: and the like. Not the
      // "Traceback (most recent call last):" above it, which says nothing.
      // Nor only such lines: the trainer's FAILURE_CAUSE: says neither word.
      const known = failureCause(line);
      if (known && known.cause === ENDED_WHILE_SERVING) {
        // The server is up, so whatever went wrong before is over.
        served = line.trim().slice(0, 400);
        problem = "";
        showFailure();
      } else if (known || /(failed|error|exception)\b/i.test(line)) {
        problem = line.trim().slice(0, 400);
        showFailure();
      }

      if (line.includes("RESTARTING_TRAINING")) {
        restarting();
        return;
      }

      // Show restart sub-status updates (e.g. "Loading corrections...", "Preparing trainer...")
      const restartStatusMatch = line.match(/RESTART_STATUS:\s*(.+)/);
      if (restartStatusMatch) {
        progressText.textContent = restartStatusMatch[1].trim();
        return;
      }

      const stepTime = line.match(STEP_TIME);
      if (stepTime) {
        showStepTime(parseInt(stepTime[1], 10), parseInt(stepTime[2], 10));
        return;
      }

      // Parse "Epoch X/Y" anywhere in the line.
      const epochMatch = line.match(/Epoch\s+(\d+)\/(\d+)/i);
      if (epochMatch) {
        const current = parseInt(epochMatch[1], 10);
        const total = parseInt(epochMatch[2], 10);
        if (!Number.isNaN(current) && !Number.isNaN(total) && total > 0 && shouldAcceptEpochProgress(current, total)) {
          renderEpochProgress(current, total);
          progressText.textContent = `Epoch ${current}/${total}`;
        }
      }

      // Only update progress text and plot from epoch-level summary lines
      // (e.g. "Epoch 18/20 - Loss: 0.011371"), not per-batch lines.
      const epochLossMatch = line.match(EPOCH_LOSS);
      if (epochLossMatch) {
        const epochVal = parseInt(epochLossMatch[1], 10);
        const totalVal = parseInt(epochLossMatch[2], 10);
        const lossVal = parseFloat(epochLossMatch[3]);
        if (!Number.isNaN(epochVal) && !Number.isNaN(lossVal)) {
          progressText.textContent = `Epoch ${epochVal}/${totalVal} - Loss: ${lossVal.toFixed(4)}`;
          lossPlot.add(epochVal, lossVal);
        }
      }
    },

    // A restart the job has accepted. Accepting it made the job RUNNING
    // (state.start_iteration, and the browser's FinetuneJob.startIteration),
    // which the badge says at once rather than at the next poll: until
    // then it said the job still waited, which Shift+R would have repeated.
    restarted() {
      restarting();
      resetStopEarly();
      showStatus("RUNNING");
      hideRestart();
    },

    // Stop Early clicked: disabled, saying so, until the stop is refused or
    // the loop has exited.
    stopRequested() {
      stopRequested = true;
      stopEarlyBtn.disabled = true;
      stopEarlyBtn.textContent = "⏸ Stop requested...";
    },
    resetStopEarly,
  };
}
