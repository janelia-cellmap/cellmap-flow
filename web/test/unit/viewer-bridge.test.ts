// The dashboard's hand in the viewer (cellmap_flow/dashboard/static/js/lib/
// viewer-bridge.js): what a brush command does to a Neuroglancer whose paint
// layer is writable, and what it answers when there is none. Both modes run
// this script: the browser's page calls it, the server's viewer page carries
// a copy. The viewer here has only what the bridge reaches for; brush.spec.ts
// (e2e) runs it against the real one.
import { expect, it } from "vitest";

// @ts-expect-error: the dashboard's scripts are plain JavaScript
import { brush } from "../../../cellmap_flow/dashboard/static/js/lib/viewer-bridge.js";

function paintLayer(writable = true) {
  const context = { hasUserConfirmedWriting: false, undone: 0, async undo() { this.undone += 1; }, async redo() { this.undone -= 1; } };
  const layer = {
    hasSubsourcesWithWritingEnabled: { value: writable },
    editingContexts: new Map([["source", context]]),
    paintValue: { value: 1n },
    brushRadius: { value: 3 },
    brushShape: { value: 0 },
    floodFillMaxVoxels: { value: 10000 },
    setPaintValue(value: number) { this.paintValue.value = BigInt(value); },
  };
  return { layer, context };
}

function viewerWith(layers: Record<string, ReturnType<typeof paintLayer>["layer"]>, selected?: string) {
  const managed = Object.entries(layers).map(([name, layer]) => ({ name, layer }));
  const brushTool = {};
  const viewer = {
    layerManager: { managedLayers: managed, getLayerByName: (name: string) => managed.find((m) => m.name === name) },
    selectedLayer: { layer: managed.find((m) => m.name === selected) },
    globalToolBinder: { activeTool_: undefined as { tool: object } | undefined, get: (key: string) => (key === "A" ? brushTool : undefined) },
    activations: 0,
    // Neuroglancer's own: it toggles, turning an active tool off again.
    activateTool(key: string) {
      this.activations += 1;
      const tool = this.globalToolBinder.get(key);
      this.globalToolBinder.activeTool_ = this.globalToolBinder.activeTool_?.tool === tool ? undefined : { tool: tool! };
    },
  };
  return viewer;
}

it("sets the value, answers the write question and arms the brush, and a second command leaves it armed", async () => {
  const { layer, context } = paintLayer();
  const viewer = viewerWith({ annotation_v: layer });

  expect(await brush(() => viewer, { layer: "annotation_v", value: 2, arm: "A", confirm: ["annotation_v"] })).toEqual({ ok: true, value: "2", radius: 3, shape: "disk", maxFill: 10000, armed: "A", fresh: true });
  expect(context.hasUserConfirmedWriting).toBe(true);
  expect(viewer.globalToolBinder.activeTool_).toBeDefined();

  expect(await brush(() => viewer, { value: 1, arm: "A", confirm: ["annotation_v"] })).toEqual({ ok: true, value: "1", radius: 3, shape: "disk", maxFill: 10000, armed: "A", fresh: false });
  expect(viewer.globalToolBinder.activeTool_).toBeDefined();  // not toggled off
  expect(viewer.activations).toBe(1);
});

it("with no layer named, acts on the layer the brush's key is bound for, else the selected paint layer, else the newest writable one", async () => {
  const [older, newer, readOnly] = [paintLayer().layer, paintLayer().layer, paintLayer(false).layer];
  const layers = { annotation_old: older, annotation_new: newer, predictions: readOnly };

  await brush(() => viewerWith(layers, "annotation_old"), { value: 5 });
  expect([older.paintValue.value, newer.paintValue.value]).toEqual([5n, 1n]);

  await brush(() => viewerWith(layers, "predictions"), { value: 7 });
  expect([older.paintValue.value, newer.paintValue.value, readOnly.paintValue.value]).toEqual([5n, 7n, 1n]);

  // The brush's key is the newer layer's (Neuroglancer binds a key once), so
  // that is where an armed brush paints: its value is the one set, not the
  // selected layer's.
  const viewer = viewerWith(layers, "annotation_old");
  Object.assign(viewer.globalToolBinder.get("A")!, { layer: newer });
  await brush(() => viewer, { value: 9, arm: "A" });
  expect([older.paintValue.value, newer.paintValue.value]).toEqual([5n, 9n]);
});

it("answers why not, without throwing: no writable layer, and a key no tool is bound to", async () => {
  const none = viewerWith({ predictions: paintLayer(false).layer });
  expect(await brush(() => none, { wait: 0 })).toEqual({ ok: false, error: "the viewer has no layer to paint in" });
  expect(await brush(() => undefined, { layer: "annotation_v", wait: 0 })).toEqual({ ok: false, error: "the viewer has no writable layer annotation_v" });

  const viewer = viewerWith({ annotation_v: paintLayer().layer });
  expect(await brush(() => viewer, { arm: "Q" })).toEqual({ ok: false, error: "no tool is bound to Q" });
});

it("sets the brush's size and shape and takes the last edit back, arming nothing", async () => {
  const { layer, context } = paintLayer();
  const viewer = viewerWith({ annotation_v: layer });

  expect(await brush(() => viewer, { radius: 7.4, shape: "sphere", maxFill: 50000, wait: 0 })).toEqual({ ok: true, value: "1", radius: 7, shape: "sphere", maxFill: 50000, armed: null, fresh: true });
  await brush(() => viewer, { action: "undo", wait: 0 });
  expect([context.undone, viewer.activations, context.hasUserConfirmedWriting]).toEqual([1, 0, false]);
});

it("picks on the next press in the viewer, then arms the brush again", async () => {
  const { layer } = paintLayer();
  const viewer = viewerWith({ annotation_v: layer });
  const pickTool = {};
  const get = viewer.globalToolBinder.get;
  viewer.globalToolBinder.get = (key: string) => (key === "P" ? pickTool : get(key));
  const listeners: Record<string, () => void> = {};
  const display = { container: { addEventListener: (type: string, fn: () => void) => { listeners[type] = fn; }, removeEventListener: (type: string) => { delete listeners[type]; } } };
  Object.assign(viewer, { display });
  await brush(() => viewer, { arm: "A" });
  const picked: (object | undefined)[] = [];
  const activate = viewer.activateTool.bind(viewer);
  viewer.activateTool = (key: string) => { activate(key); picked.push(viewer.globalToolBinder.activeTool_?.tool); };

  expect((await brush(() => viewer, { pick: "P", wait: 0 })).ok).toBe(true);
  expect(picked).toEqual([]);  // nothing until the press: the picker acts where the pointer is
  listeners.pointerdown();
  await new Promise((resolve) => setTimeout(resolve, 700));
  expect(picked).toEqual([pickTool, viewer.globalToolBinder.get("A")]);
  expect(listeners.pointerdown).toBeUndefined();
});
