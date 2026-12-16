// What the Loaded models list says about a model served in the page: the
// tag beside its name and the line under it (routes/models.ts loadedModels;
// drawn by the dashboard's models/loaded.js, which shows any `status` but
// "running" as a tag and `note` as a line). On the server a model's job says
// how it is doing in Job Logs; here the model runs in the page, and without
// this an empty layer looks the same whether the model is loading, computing
// on a slow CPU, or has failed.
//
// It says what the inference knows of the model's forward passes
// (contracts.ts ModelRun) and nothing more: whether any is asked for, whether
// one has been done, where they run, and the last failure.
import type { ModelRun } from "../contracts";

/** What the browser offers this page, for the reason a model is on the CPU. */
export interface PageGpu {
  /** The page is at localhost or on https (a "secure context"): browsers
   * give WebGPU to no other page. */
  secure: boolean;
  /** The browser has WebGPU for this page (navigator.gpu). */
  webgpu: boolean;
}

/** This page's (PageGpu). Outside a browser (the tests), neither is known
 * to be missing. */
export function pageGpu(): PageGpu {
  return {
    secure: globalThis.isSecureContext !== false,
    webgpu: typeof navigator === "undefined" || "gpu" in navigator,
  };
}

/** The Loaded models list's `status` of a served model. "running" draws no
 * tag: the model is on the GPU, or has not been asked for a block yet, and
 * nothing needs saying beside its name. */
export type ServedStatus = "running" | "loading" | "computing" | "on CPU" | "loading on CPU" | "computing on CPU" | "failed";

/** Why the model is on the CPU and what to do about it, most likely first. */
function cpuAdvice(page: PageGpu): string {
  const slow = "It runs on this computer's CPU, roughly 50 times slower than on a GPU, so a block can take minutes.";
  if (!page.secure) return `${slow} A browser gives a page its GPU only at http://localhost or over https: open this page at one of those.`;
  if (!page.webgpu) return `${slow} This browser has no WebGPU: open this page in a recent Chrome or Edge.`;
  return `${slow} The browser offered no GPU that could run it: a recent Chrome or Edge on a computer with a GPU is what it needs.`;
}

/** The tag and the line for a served model whose passes go as `run` says.
 * A failure comes first, since the passes asked for after it may well fail
 * too; then whether it is loading (asked for its first block, which waits
 * for the model's file and its session), computing, or idle; and where it
 * runs, with what to do when that is the CPU. */
export function servedStatus(run: ModelRun, page: PageGpu): { status: ServedStatus; note: string } {
  if (run.error) {
    return {
      status: "failed",
      note: `${run.blocks ? "It failed on its last block" : "It failed before computing a block"}: ${run.error}`,
    };
  }
  const cpu = run.provider === "wasm";
  const where = cpu ? cpuAdvice(page) : run.provider === "webgpu" ? "It runs on the GPU." : "";
  const busy = run.inflight > 0;
  const activity = !busy ? null : run.blocks ? "computing" : "loading";
  const doing = activity === "loading"
    ? "Loading the model and computing its first block, which takes longer than the rest; its layer is empty until then."
    : activity === "computing"
      ? "Computing: its layer fills in block by block."
      : "Not computing now: it computes what the viewer shows of its layer.";
  const status: ServedStatus = cpu ? (activity ? `${activity} on CPU` : "on CPU") : (activity ?? "running");
  return { status, note: where ? `${doing} ${where}` : doing };
}

/** The line for a model the list shows as "starting": not served yet. */
export const STARTING_NOTE = "Getting the model ready: its file is downloaded the first time, then kept in this browser.";
