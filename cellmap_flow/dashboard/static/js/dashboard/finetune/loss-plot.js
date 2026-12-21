// The Training Logs card's plot of the loss at each epoch (a <canvas>), and
// the summary line above it.

// An epoch's summary line in a training log, e.g. "Epoch 18/20 - Loss:
// 0.011371", as [line, epoch, total, loss]. Per-batch lines don't match.
export const EPOCH_LOSS = /Epoch\s+(\d+)\/(\d+)\s*-\s*Loss:\s*([0-9]*\.?[0-9]+)/i;

// The largest loss over the smallest from which the plot's axis is logarithmic.
const LOG_FROM = 3;

export function createLossPlot(canvas, summary) {
  const lossByEpoch = new Map();

  function render() {
    // The canvas's own width: drawn wider than it is shown, the browser
    // squeezed it, text and all (a narrow panel is under 300 px).
    const width = Math.max(160, Math.floor(canvas.clientWidth || 300));
    const height = 180;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    // Read CSS design tokens for chart colors
    const styles = getComputedStyle(document.documentElement);
    const colorMuted = styles.getPropertyValue("--text-muted").trim() || "#8896a6";
    const colorBorder = styles.getPropertyValue("--border").trim() || "#1e293b";
    const colorBorderHover = styles.getPropertyValue("--border-hover").trim() || "#334155";
    const colorAccent = styles.getPropertyValue("--accent").trim() || "#10b981";

    const points = Array.from(lossByEpoch.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([epoch, loss]) => ({ epoch, loss }));

    if (points.length === 0) {
      summary.textContent = "No loss data yet";
      ctx.fillStyle = colorMuted;
      ctx.font = "12px monospace";
      ctx.fillText("Waiting for epoch loss...", 10, 20);
      return;
    }

    const minLoss = Math.min(...points.map(p => p.loss));
    const maxLoss = Math.max(...points.map(p => p.loss));
    // A loss that drops fast at first, or one that swings (an anchor term of
    // 1 to 6 over a supervised 0.4), flattens everything small into one line
    // on a linear axis. Past a factor of LOG_FROM between the largest and
    // the smallest the axis is logarithmic, so every epoch is on it. It
    // used to fit the later epochs and let the first run off the top.
    const logScale = minLoss > 0 && maxLoss / minLoss > LOG_FROM;
    const scaled = logScale ? Math.log10 : (loss) => loss;
    const unscaled = logScale ? (value) => 10 ** value : (value) => value;
    // The axis spans the losses, or 10% around one alone: a span of nothing
    // labelled every tick with the same number.
    // (Never logarithmic: its largest and smallest are the same.)
    const flat = maxLoss - minLoss < 1e-9;
    const half = Math.max(Math.abs(maxLoss) * 0.05, 1e-6);
    const axisMin = scaled(minLoss) - (flat ? half : 0);
    const axisMax = scaled(maxLoss) + (flat ? half : 0);
    const minEpoch = points[0].epoch;
    const maxEpoch = points[points.length - 1].epoch;
    const pad = 48;
    // Labels are on the left and below alone, so the right and top are slim.
    const padRight = 14;
    const padTop = 22;
    const padBottom = 24;
    const chartW = Math.max(1, width - pad - padRight);
    const chartH = Math.max(1, height - padBottom - padTop);
    const lossSpan = axisMax - axisMin;
    const epochSpan = Math.max(1, maxEpoch - minEpoch);

    const xFor = (e) => pad + ((e - minEpoch) / epochSpan) * chartW;
    const yFor = (l) => padTop + (1 - ((scaled(l) - axisMin) / lossSpan)) * chartH;

    // Axes
    ctx.strokeStyle = colorBorder;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, padTop);
    ctx.lineTo(pad, height - padBottom);
    ctx.lineTo(width - padRight, height - padBottom);
    ctx.stroke();

    // Tick marks + labels
    ctx.fillStyle = colorMuted;
    ctx.font = "10px monospace";
    ctx.lineWidth = 1;
    ctx.strokeStyle = colorBorderHover;

    // One tick per epoch up to 6: a lone epoch 1 was labelled 1 and 2.
    const xTickCount = Math.min(6, points.length);
    for (let i = 0; i < xTickCount; i++) {
      const t = xTickCount === 1 ? 0 : i / (xTickCount - 1);
      const epochTick = Math.round(minEpoch + t * epochSpan);
      const x = xFor(epochTick);
      ctx.beginPath();
      ctx.moveTo(x, height - padBottom);
      ctx.lineTo(x, height - padBottom + 4);
      ctx.stroke();
      ctx.fillText(String(epochTick), x - 8, height - padBottom + 14);
    }

    const yTickCount = 5;
    for (let i = 0; i < yTickCount; i++) {
      const t = yTickCount === 1 ? 0 : i / (yTickCount - 1);
      const y = padTop + t * chartH;
      const lossTick = unscaled(axisMax - t * lossSpan);
      ctx.beginPath();
      ctx.moveTo(pad - 4, y);
      ctx.lineTo(pad, y);
      ctx.stroke();
      // A logarithmic axis's ticks span decades: three figures each, where
      // four decimals would label 0.00003 as 0.0000.
      const label = logScale ? lossTick.toPrecision(3) : lossTick.toFixed(4);
      const labelW = ctx.measureText(label).width;
      ctx.fillText(label, pad - 6 - labelW, y + 3);
    }

    // Line, within the chart.
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad, padTop - 2, chartW + 6, chartH + 6);
    ctx.clip();
    ctx.strokeStyle = colorAccent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = xFor(p.epoch);
      const y = yFor(p.loss);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Last point marker
    const last = points[points.length - 1];
    const lx = xFor(last.epoch);
    const ly = yFor(last.loss);
    ctx.fillStyle = colorAccent;
    ctx.beginPath();
    ctx.arc(lx, ly, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    if (logScale) {
      ctx.fillStyle = colorMuted;
      ctx.fillText("log scale", pad + 6, padTop - 6);
    }

    summary.textContent = `Epoch ${last.epoch}: ${last.loss.toFixed(6)} (min ${minLoss.toFixed(6)})`;
  }

  return {
    render,
    // Forget every point: a new job, or a restarted run.
    reset() {
      lossByEpoch.clear();
      render();
    },
    // One epoch's loss; a later report for the same epoch replaces it.
    add(epoch, loss) {
      if (!Number.isFinite(epoch) || epoch <= 0 || !Number.isFinite(loss)) {
        return;
      }
      lossByEpoch.set(epoch, loss);
      render();
    },
    // Every epoch summary line of a log, drawn at once (a restored job).
    // The log of a job trained again goes on in the same file, so an epoch
    // earlier than the line before's starts a new run, and the run before
    // is forgotten: kept, the plot showed the new run's first epochs
    // followed by the old run's last ("Epoch 20" while epoch 14 trained).
    addLog(text) {
      let lastEpoch = 0;
      for (const line of text.split("\n")) {
        const match = line.match(EPOCH_LOSS);
        if (match) {
          const epoch = parseInt(match[1], 10);
          const loss = parseFloat(match[3]);
          if (Number.isFinite(epoch) && Number.isFinite(loss)) {
            if (epoch < lastEpoch) lossByEpoch.clear();
            lastEpoch = epoch;
            lossByEpoch.set(epoch, loss);
          }
        }
      }
      render();
    },
  };
}
