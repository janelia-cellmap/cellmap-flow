// The dashboard's hand inside the Neuroglancer page: what it does to the
// paint layer there that the viewer's state cannot carry.
//
// Setting a layer's paint value through the state would do: it is
// `voxelEditing.paintValue`. But a state pushed from the server makes
// Neuroglancer build its layers again, which drops the brush and asks "Are
// you sure you want to write to ...?" once more, with the next stroke lost to
// the question. And which tool is active is in no state at all: the brush
// is armed by its key (Shift+A). So the Finetune tab's Start painting and its
// Object / Background buttons act on the viewer's own objects instead, here.
//
// Two ways in, one implementation:
// - the browser mode's viewer is a frame of the page's own origin, so
//   finetune/brush.js calls `brush` on its `window.viewer`;
// - the server's viewer is another origin (neuroglancer's Python server), so
//   cellmap_flow/viewer/bridge.py puts this file into that page as a plain
//   script, with `listen()` called, and brush.js posts the command to it.
// For that second way this file must stay free of imports, and `export` may
// only start a declaration: bridge.py takes the word off to make the script.
//
// What it touches in Neuroglancer (src/layer/voxel_editing/index.ts, at the
// commit web/neuroglancer.lock pins): the layer's `setPaintValue`,
// `paintValue` and `hasSubsourcesWithWritingEnabled`, its editing contexts'
// `hasUserConfirmedWriting`, `undo` and `redo`, its `brushRadius` and
// `brushShape`, and the viewer's `activateTool` and
// `globalToolBinder` (`get`, `activeTool_`, a tool's `layer`). A build without
// one of them fails soft: the command answers `ok: false` with the reason,
// and painting works as Neuroglancer has it, by its key and its question.
// web/test/e2e/brush.spec.ts paints through this, so a bump of the pin that
// breaks it fails there.

/** How long a command waits for the viewer and for the layer's volume to
 * load (the layer is added just before Start painting sends its command). */
export const BRIDGE_WAIT_MS = 20000;

/** Neuroglancer's BrushShape enum, by value (src/voxel_editing/base.ts). */
const BRUSH_SHAPES = ["disk", "sphere"];

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** A layer's object if its volume has loaded writable, else undefined. */
function writable(managed) {
  const layer = managed && managed.layer;
  const flag = layer && layer.hasSubsourcesWithWritingEnabled;
  return flag && flag.value ? layer : undefined;
}

/** The paint layer to act on, once its volume has loaded writable: the one
 * called `name`, or with no name the one whose brush has its key, else the
 * selected layer if it is one, else the last writable layer listed (the
 * newest annotation volume). Neuroglancer gives a key to one tool, so of two
 * paint layers only the one added last has the brush's: that is the layer a
 * brush armed by the key paints in, whichever is selected, and so the one
 * whose value is set and shown. */
function paintLayer(viewer, name) {
  const manager = viewer && viewer.layerManager;
  if (!manager) return undefined;
  if (name) return writable(manager.getLayerByName(name));
  const bound = viewer.globalToolBinder && viewer.globalToolBinder.get("A");
  const selected = viewer.selectedLayer && viewer.selectedLayer.layer;
  return writable(bound) || writable(selected) || [...manager.managedLayers].reverse().map(writable).find(Boolean);
}

/** Whether `confirm` (see `brush`) answers the write question for `layer`. */
function confirmed(viewer, layer, confirm) {
  if (!Array.isArray(confirm)) return false;
  const managed = [...viewer.layerManager.managedLayers].find((each) => each.layer === layer);
  return Boolean(managed) && confirm.includes(managed.name);
}

/** Make the tool bound to `key` the active one. Neuroglancer's own
 * activation toggles: asked for the tool that is active already, it turns
 * it off, and for a key nothing is bound to, it turns the active one off.
 * So this activates only a bound tool that is not active yet. */
function armTool(viewer, key) {
  const binder = viewer.globalToolBinder;
  const tool = binder.get(key);
  if (tool === undefined) throw new Error(`no tool is bound to ${key}`);
  if (!binder.activeTool_ || binder.activeTool_.tool !== tool) viewer.activateTool(key);
}

/** The key of the tool that is active, among `keys`; undefined when none of
 * them is (the brush is dropped when Neuroglancer rebuilds its layers). */
function armedKey(viewer, keys) {
  const binder = viewer.globalToolBinder;
  const active = binder.activeTool_ && binder.activeTool_.tool;
  return active ? keys.find((key) => binder.get(key) === active) : undefined;
}

/** How long a pick waits for its press in the viewer. */
const PICK_WAIT_MS = 30000;

/** Ends the pick that is waiting for its press, if one is. */
let cancelPick = null;

/** Have the next press in the viewer pick the paint value of the voxel under
 * the pointer, with Neuroglancer's Value Picker, the tool bound to `key`.
 * That tool acts where the pointer is at the moment it is started, so it
 * cannot be started from a button outside the viewer: it is started here,
 * on the press. The paint tool that was armed (`rearm`, its key) is armed
 * again after it, since the picker takes its place as the active tool.
 * Given up on after PICK_WAIT_MS, or when another pick is asked for. */
function pickOnNextPress(viewer, key, rearm) {
  if (viewer.globalToolBinder.get(key) === undefined) throw new Error(`no tool is bound to ${key}`);
  const target = viewer.display.container;
  if (cancelPick) cancelPick();
  const end = () => {
    target.removeEventListener("pointerdown", onPress, true);
    clearTimeout(timer);
    cancelPick = null;
  };
  const onPress = () => {
    end();
    // After the press itself, so the pointer's voxel is the one pressed on.
    setTimeout(() => {
      try {
        armTool(viewer, key);
        // The pick reads the voxel on its own time; then the picker is put away.
        setTimeout(() => {
          try {
            if (rearm) armTool(viewer, rearm);
            else if (armedKey(viewer, [key])) viewer.activateTool(key);
          } catch (_) { /* the viewer went: nothing to put back */ }
        }, 500);
      } catch (_) { /* as above */ }
    }, 0);
  };
  const timer = setTimeout(end, PICK_WAIT_MS);
  cancelPick = end;
  target.addEventListener("pointerdown", onPress, true);
}

/**
 * Make a paint layer ready to paint, as asked:
 * - `layer`: its name; left out, the one the brush's key is bound for, else
 *   the selected or newest one (paintLayer);
 * - `value`: the paint value to set (a number or a decimal string), if any;
 * - `arm`: the key the brush is bound to ("A"), to make it the active tool;
 * - `confirm`: answer Neuroglancer's "write to this source?" for this layer,
 *   so that the first stroke paints: the names of the layers the dashboard
 *   itself made for painting, and the layer is answered for only if it is
 *   one of them (a layer made writable by hand, or one of a pasted state,
 *   keeps Neuroglancer's question);
 * - `radius`: the brush's radius, in voxels;
 * - `shape`: the brush's shape, "disk" (in the slice on screen) or "sphere";
 * - `maxFill`: the most voxels one flood fill may fill;
 * - `action`: "undo" or "redo", the layer's last edit taken back or put back;
 * - `pick`: the key the Value Picker is bound to ("P"): the next press in
 *   the viewer makes the value of the voxel under the pointer the paint
 *   value (pickOnNextPress); a later command's answer gives it as `value`;
 * - `wait`: how long to wait for the viewer and the layer, in ms
 *   (BRIDGE_WAIT_MS if left out; 0 to ask only whether one is there now).
 * `getViewer()` gives the page's viewer, or undefined while it is loading.
 * Resolves to `{ok: true, value, radius, shape, maxFill, armed, fresh}` (the layer's
 * paint value now, as a string, its brush and fill limit, the key of the paint tool that is
 * active, null when none is, and whether this is the first command the layer
 * answers: Neuroglancer builds its layers again when a state is pushed, a
 * model picked or served, and the new one has its own brush, size 3) or
 * `{ok: false, error}`.
 */
const answered = new WeakSet();

export async function brush(getViewer, { layer: name, value, arm, confirm, radius, shape, maxFill, action, pick, wait = BRIDGE_WAIT_MS }) {
  const deadline = Date.now() + wait;
  let layer;
  while (!(layer = paintLayer(getViewer(), name))) {
    if (Date.now() >= deadline) return { ok: false, error: name ? `the viewer has no writable layer ${name}` : "the viewer has no layer to paint in" };
    await pause(100);
  }
  const fresh = !answered.has(layer);
  answered.add(layer);
  try {
    if (confirmed(getViewer(), layer, confirm)) for (const context of layer.editingContexts.values()) context.hasUserConfirmedWriting = true;
    if (value !== undefined && value !== null) layer.setPaintValue(value);
    if (radius !== undefined && radius !== null) layer.brushRadius.value = Math.max(1, Math.round(Number(radius)));
    if (shape) layer.brushShape.value = BRUSH_SHAPES.indexOf(shape) === -1 ? layer.brushShape.value : BRUSH_SHAPES.indexOf(shape);
    if (maxFill !== undefined && maxFill !== null && Number(maxFill) >= 1) layer.floodFillMaxVoxels.value = Math.round(Number(maxFill));
    if (arm) armTool(getViewer(), arm);
    if (pick) pickOnNextPress(getViewer(), pick, armedKey(getViewer(), ["A", "F"]));
    if (action === "undo" || action === "redo") {
      // The layer's own Undo and Redo act on its first editing context.
      await layer.editingContexts.values().next().value[action]();
    }
    return {
      ok: true,
      value: String(layer.paintValue.value),
      radius: layer.brushRadius.value,
      shape: BRUSH_SHAPES[layer.brushShape.value],
      maxFill: layer.floodFillMaxVoxels.value,
      armed: armedKey(getViewer(), ["A", "F"]) ?? null,
      fresh,
    };
  } catch (e) {
    return { ok: false, error: String((e && e.message) || e) };
  }
}

/** The message a command arrives as, and its answer. */
export const BRIDGE_COMMAND = "cellmap-flow:brush";
export const BRIDGE_ANSWER = "cellmap-flow:brush-answer";

/** In the viewer's page: answer the brush commands its parent posts. */
export function listen() {
  window.addEventListener("message", async (event) => {
    const message = event.data;
    if (event.source !== window.parent || !message || message.type !== BRIDGE_COMMAND) return;
    const answer = await brush(() => window.viewer, message.command);
    event.source.postMessage({ type: BRIDGE_ANSWER, id: message.id, answer }, event.origin);
  });
}
