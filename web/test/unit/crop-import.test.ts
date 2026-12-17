// Use existing annotations' form (cellmap_flow/dashboard/static/js/dashboard/
// finetune/crop-import.js): a row becomes the entry a crops YAML writes, which
// the server reads with the YAML's own parser, and the route's answer becomes
// what the dialog says. Server only, so the browser's backend has no route
// for it (backend-routes.test.ts).
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

const MODULE = fileURLToPath(new URL("../../../cellmap_flow/dashboard/static/js/dashboard/finetune/crop-import.js", import.meta.url));
type Fields = { path: string; objectLabels: string; backgroundLabels: string; mode: string; separateObjects: boolean };
type Summary = { said: string; problems: string[] };
const load = async () => (await import(MODULE)) as {
  cropEntry: (fields: Fields) => Record<string, unknown>;
  importSummary: (answer: object) => Summary;
};

it("sends a row as the entry a crops YAML would list, blanks left to the schema's defaults", async () => {
  const { cropEntry } = await load();
  const row = { path: " /data/crop.zarr/labels ", objectLabels: "3, 4", backgroundLabels: "1 2", mode: "sparse", separateObjects: true };
  expect(cropEntry(row)).toEqual({ path: "/data/crop.zarr/labels", fg_ids: [3, 4], bg_ids: [1, 2], mode: "sparse", connected_components: true });
  expect(cropEntry({ ...row, objectLabels: "", backgroundLabels: "", mode: "dense", separateObjects: false })).toEqual({ path: "/data/crop.zarr/labels", mode: "dense" });
  // Refused in the page, where the row is: a label that is no whole number, a row without a path.
  expect(() => cropEntry({ ...row, objectLabels: "mito" })).toThrow();
  expect(() => cropEntry({ ...row, path: "  " })).toThrow();
});

it("never passes an import of nothing, or of one class, off as done", async () => {
  const { importSummary } = await load();
  const imported = { success: true, n_crops_imported: 1, fg_voxels_written: 27, bg_voxels_written: 189, crops: [{ path: "/a", n_fg_voxels: 27, n_bg_voxels: 189 }], errors: [] };
  expect(importSummary(imported).problems).toEqual([]);
  // Objects only, a crop whose object labels matched nothing, and a crop that failed: each is said.
  expect(importSummary({ ...imported, bg_voxels_written: 0 }).problems).toHaveLength(1);
  expect(importSummary({ ...imported, crops: [{ path: "/a", n_fg_voxels: 0, n_bg_voxels: 216 }] }).problems).toHaveLength(1);
  const failed = importSummary({ success: false, error: "Nothing was imported.", errors: [{ path: "/a", error: "There is nothing at /a." }] });
  expect(failed).toEqual({ said: "Nothing was imported.", problems: ["There is nothing at /a."] });
});
