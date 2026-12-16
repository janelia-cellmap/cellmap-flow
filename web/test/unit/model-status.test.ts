// What the Loaded models list says of a model served in the page
// (src/backend/model-status.ts): an empty layer must not look the same
// whether its model is on the GPU, on the slow CPU, or has failed.
import { describe, expect, it } from "vitest";

import { servedStatus } from "../../src/backend/model-status";
import type { ModelRun } from "../../src/contracts";

const PAGE = { secure: true, webgpu: true };
const idle: ModelRun = { provider: "webgpu", inflight: 0, blocks: 3, error: null };

describe("a served model's status", () => {
  it("is tagged when it runs on the CPU, with a reason that depends on the page, and not on the GPU", () => {
    expect(servedStatus(idle, PAGE).status).toBe("running");  // no tag
    const cpu = servedStatus({ ...idle, provider: "wasm" }, PAGE);
    expect(cpu.status).not.toBe("running");
    // Before any session is built too: computing its first block on the CPU is the long wait.
    expect(servedStatus({ provider: "wasm", inflight: 1, blocks: 0, error: null }, PAGE).status).not.toBe("running");
    // A page that is not at localhost or on https is told another thing to do than a browser without WebGPU.
    const insecure = servedStatus({ ...idle, provider: "wasm" }, { secure: false, webgpu: false });
    expect(insecure.note).not.toBe(servedStatus({ ...idle, provider: "wasm" }, { secure: true, webgpu: false }).note);
    expect(insecure.note).not.toBe(cpu.note);
  });

  it("tells loading from computing, and a failure comes before either, with what failed", () => {
    const loading = servedStatus({ ...idle, inflight: 1, blocks: 0 }, PAGE);
    const computing = servedStatus({ ...idle, inflight: 2 }, PAGE);
    expect(new Set([loading.status, computing.status, "running"]).size).toBe(3);
    const failed = servedStatus({ ...idle, inflight: 2, error: "the session could not be built" }, PAGE);
    expect(failed.status).toBe("failed");
    expect(failed.note).toContain("the session could not be built");
  });
});
