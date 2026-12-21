// What the Loaded models list says of a model served in the page
// (src/backend/model-status.ts): an empty layer must not look the same
// whether its model is on the GPU, on the slow CPU, or has failed.
import { describe, expect, it } from "vitest";

// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { countLine } from "../../../cellmap_flow/dashboard/static/js/dashboard/models/loaded.js";
import { servedStatus } from "../../src/backend/model-status";
import type { ModelRun } from "../../src/contracts";

const PAGE = { secure: true, webgpu: true };
const idle: ModelRun = { provider: "webgpu", inflight: 0, blocks: 3, error: null };

describe("a served model's status", () => {
  it("is tagged when it runs on the CPU, with a reason that depends on the page, and not on the GPU", () => {
    expect(servedStatus(idle, PAGE)).toMatchObject({ status: "running", activity: null });  // no tag
    const cpu = servedStatus({ ...idle, provider: "wasm" }, PAGE);
    expect(cpu.status).toBe("running");
    expect(cpu.activity).not.toBeNull();
    // Before any session is built too: computing its first block on the CPU is the long wait.
    expect(servedStatus({ provider: "wasm", inflight: 1, blocks: 0, error: null }, PAGE).activity).not.toBeNull();
    // A page that is not at localhost or on https is told another thing to do than a browser without WebGPU.
    const insecure = servedStatus({ ...idle, provider: "wasm" }, { secure: false, webgpu: false });
    expect(insecure.note).not.toBe(servedStatus({ ...idle, provider: "wasm" }, { secure: true, webgpu: false }).note);
    expect(insecure.note).not.toBe(cpu.note);
  });

  it("tells loading from computing, and a failure comes before either, with what failed", () => {
    const loading = servedStatus({ ...idle, inflight: 1, blocks: 0 }, PAGE);
    const computing = servedStatus({ ...idle, inflight: 2 }, PAGE);
    expect(new Set([loading.activity, computing.activity, null]).size).toBe(3);
    const failed = servedStatus({ ...idle, inflight: 2, error: "the session could not be built" }, PAGE);
    expect(failed.status).toBe("failed");
    expect(failed.note).toContain("the session could not be built");
  });

  it("counts as running in the list's heading only once it has computed a block and while none fails", () => {
    // The heading counts both modes' rows by status (models/loaded.js): a
    // browser model loading or failed is not running, nor is a server's
    // model starting, switching, off this volume or whose finetune job ended.
    const statuses = [
      servedStatus({ ...idle, inflight: 2 }, PAGE).status,
      servedStatus({ ...idle, inflight: 1, blocks: 0 }, PAGE).status,
      servedStatus({ ...idle, provider: "wasm", inflight: 1, blocks: 0 }, PAGE).status,
      servedStatus({ ...idle, error: "out of memory" }, PAGE).status,
      "starting", "switching", "not on this volume", "ended",
    ];
    const line: string = countLine(statuses.map((status) => ({ status })));
    expect(line).toMatch(/^\(1 running\b/);
    // and every row is counted under one status or another
    expect((line.match(/\d+/g) ?? []).map(Number).reduce((a, b) => a + b, 0)).toBe(statuses.length);
  });
});
