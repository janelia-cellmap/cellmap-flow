// What the brush paints, chosen in the dashboard: Object (the last id of 2
// or more in the Paint value field), Background, Erase; or any value typed
// in that field, 1 and 0 being Background and Erase. Each button sets the paint layer's
// value and arms the brush in the viewer, so painting is a click here and a Ctrl+drag there, with no paint
// value to remember, no key, and no "write to this source?" to answer.
//
// The viewer is told through lib/viewer-bridge.js, not through its state (a
// state pushed to it rebuilds its layers, which drops the brush; see that
// file): called directly where the viewer's frame is of this page's origin
// (the browser mode), posted to the copy of the bridge in the viewer's page
// where it is not (the server's viewer; cellmap_flow/viewer/bridge.py).
import { BRIDGE_ANSWER, BRIDGE_COMMAND, BRIDGE_WAIT_MS, brush } from "../../lib/viewer-bridge.js";

/** The keys add_annotation_layer binds the brush and the flood fill to
 * (overlay.py's ANNOTATION_TOOL_BINDINGS, viewer/layers.ts's
 * PAINT_TOOL_BINDINGS). The buttons arm Neuroglancer's own tools by them,
 * as Shift+A and Shift+F do; nothing is bound twice. */
const TOOL_KEYS = { brush: "A", fill: "F" };
/** The key the Value Picker is bound to on a paint layer (the same lists). */
const PICK_KEY = "P";
/** The label scheme: 0 is unpainted (painting it erases), 1 is background,
 * 2 and up are objects, an id each. */
const ERASE = 0;
const BACKGROUND = 1;
const OBJECT = 2;

function viewerFrame() {
  return document.querySelector("#my_iframe");
}

/** The frame's viewer if the frame is of this page's origin, undefined while
 * it loads; throws nothing for a frame of another origin, which has none. */
function ownViewer(frame) {
  try {
    return frame.contentWindow.viewer;
  } catch (_) {
    return undefined;
  }
}

function sameOrigin(frame) {
  try {
    return Boolean(frame.contentWindow.location.href);
  } catch (_) {
    return false;
  }
}

let posted = 0;

/** The command posted to the bridge in the viewer's page; its answer, or a
 * failed one if none comes (a viewer still loading, or one without the
 * bridge, hears nothing). */
function post(frame, command) {
  return new Promise((resolve) => {
    const id = ++posted;
    const done = (answer) => {
      clearTimeout(timer);
      window.removeEventListener("message", onMessage);
      resolve(answer);
    };
    const onMessage = (event) => {
      const message = event.data;
      if (event.source === frame.contentWindow && message && message.type === BRIDGE_ANSWER && message.id === id) done(message.answer);
    };
    const timer = setTimeout(done, (command.wait ?? BRIDGE_WAIT_MS) + 2000, { ok: false, error: "the viewer did not answer" });
    window.addEventListener("message", onMessage);
    frame.contentWindow.postMessage({ type: BRIDGE_COMMAND, id, command }, new URL(frame.src, location.href).origin);
  });
}

/** Run a bridge command (viewer-bridge.js `brush`) in the viewer; its answer. */
export function sendBrush(command) {
  const frame = viewerFrame();
  if (!frame || !frame.contentWindow) return Promise.resolve({ ok: false, error: "there is no viewer" });
  if (sameOrigin(frame)) return brush(() => ownViewer(frame), command);
  return post(frame, command);
}

// log: the panel's log. Returns { start() }: show the buttons and make the
// newest paint layer ready to paint objects, for Start painting and a
// resumed volume, once their layer is in the viewer.
export function initBrush({ log }) {
  const row = document.getElementById("brushRow");
  const status = document.getElementById("brushStatus");
  const buttons = {
    object: document.getElementById("brushObjectBtn"),
    background: document.getElementById("brushBackgroundBtn"),
    erase: document.getElementById("brushEraseBtn"),
  };
  // Tool: "disk" or "sphere" (the brush, in that shape) or "fill".
  const toolSelect = document.getElementById("brushTool");
  // The object the Object button paints: the last one the Paint value field held.
  let objectId = OBJECT;
  // What the buttons set last: the tool they arm, and what it paints.
  let tool = "brush";
  
  const size = document.getElementById("brushSize");
  const sizeValue = document.getElementById("brushSizeValue");
  const id = document.getElementById("brushValue");
  const maxFill = document.getElementById("brushMaxFill");
  // The brush has a size; a fill has the most voxels it may fill.
  const showToolFields = () => {
    document.getElementById("brushSizeField").hidden = tool === "fill";
    document.getElementById("brushMaxFillField").hidden = tool !== "fill";
  };

  // The brush as the viewer has it now, which may have been set there. A
  // layer the viewer built again (a model picked or served rebuilds them)
  // has Neuroglancer's own brush, size 3, not one set there: it is given
  // the size and fill limit shown here, once this has shown a brush.
  let shown = false;
  function showBrush(answer) {
    if (answer.fresh && shown) {
      sendBrush({ radius: Number(size.value), maxFill: Number(maxFill.value), wait: 0 });
      return;
    }
    shown = true;
    if (Number.isFinite(answer.radius)) {
      size.value = String(answer.radius);
      sizeValue.textContent = String(answer.radius);
    }
    if (answer.shape && tool === "brush") toolSelect.value = answer.shape;
    if (Number.isFinite(answer.maxFill)) maxFill.value = String(answer.maxFill);
  }

  // The paint value the strip shows, null before the viewer has said one.
  let shownValue = null;
  function show(value, armed) {
    row.hidden = false;
    shownValue = value;
    const kind = value === ERASE ? "erase" : value === BACKGROUND ? "background" : "object";
    for (const [name, button] of Object.entries(buttons)) {
      const on = armed && name === kind;
      // A button lit from elsewhere (a value typed or picked, a tool armed
      // in the viewer) flashes, so the switch is seen.
      if (on && !button.classList.contains("active") && document.activeElement !== button) {
        button.classList.remove("brush-switched");
        void button.offsetWidth;
        button.classList.add("brush-switched");
      }
      button.classList.toggle("active", on);
    }
    if (value >= OBJECT) objectId = value;
    // What the brush paints now: 1 under Background, 0 under Erase.
    id.value = String(value);
    const what = value === BACKGROUND ? "background" : value === OBJECT ? "object" : `object ${value}`;
    if (!armed) status.textContent = "Click Object or Background, then Ctrl+drag in the viewer.";
    else if (value === ERASE) status.textContent = tool === "fill" ? "Ctrl+click clears the region." : "The brush erases.";
    else status.textContent = tool === "fill" ? `Ctrl+click fills with ${what}.` : `The brush paints ${what}.`;
  }

  // kind: "object", "background", "erase", "same" (what it
  // paints now, for a change of tool alone), or an id typed.
  // Whether a button is lit as painting, which the viewer is asked about below.
  let lit = false;
  // The layers this page made for painting (start), kept for the tab so a
  // reload knows them still: Neuroglancer's "write to this source?" is
  // answered for these alone, never for a layer made writable some other way.
  const MADE_KEY = "cellmap-flow.paint-layers-made";
  let made;
  try {
    made = new Set(JSON.parse(sessionStorage.getItem(MADE_KEY) || "[]"));
  } catch {
    made = new Set();
  }
  // layer: the layer to paint in, for start: its command may reach the
  // viewer before the layer does, and would act on an older paint layer.
  async function paint(kind, layer) {
    const value = kind === "erase" ? ERASE : kind === "background" ? BACKGROUND : kind === "object" ? objectId : kind === "same" ? undefined : kind;
    const shape = tool === "brush" ? toolSelect.value : undefined;
    // A layer just started (another paint layer, or paint from before
    // carried on with) has Neuroglancer's own brush, size 3: it takes the
    // size and fill limit set here, so they stay as they were left.
    const kept = layer ? { radius: Number(size.value), maxFill: Number(maxFill.value) } : {};
    const answer = await sendBrush({ layer, value, arm: TOOL_KEYS[tool], shape, ...kept, confirm: [...made] });
    lit = answer.ok;
    if (answer.ok) {
      show(Number(answer.value), true);
      showBrush(answer);
    } else {
      row.hidden = false;
      status.textContent = `The brush was not set: ${answer.error}. In the viewer, Shift+A arms the brush, Shift+F the fill, and the layer's Draw tab has the paint value.`;
      log.add(`Brush: ${answer.error}`);
    }
    return answer;
  }

  for (const [kind, button] of Object.entries(buttons)) button.addEventListener("click", () => paint(kind));
  toolSelect.addEventListener("change", () => {
    tool = toolSelect.value === "fill" ? "fill" : "brush";
    showToolFields();
    paint("same");
  });

  // Size, Undo and Redo: sent as they are, without arming anything.
  async function tell(command) {
    const answer = await sendBrush({ ...command, wait: 0 });
    if (answer.ok) showBrush(answer);
    else log.add(`Brush: ${answer.error}`);
  }
  id.addEventListener("change", () => {
    const typed = Number(id.value);
    // 1 and 0 too, as the Background and Erase buttons set them: typed
    // here, there is no going back and forth between the field and a button.
    if (id.value.trim() !== "" && Number.isInteger(typed) && typed >= ERASE) paint(typed);
    else id.value = String(shownValue ?? objectId);
  });
  size.addEventListener("input", () => {
    sizeValue.textContent = size.value;
  });
  size.addEventListener("change", () => tell({ radius: Number(size.value) }));
  maxFill.addEventListener("change", () => tell({ maxFill: Number(maxFill.value) }));
  // Pick: the next click in the viewer takes its voxel's value, which the
  // strip then shows as the viewer reports it (the interval below).
  document.getElementById("brushPickBtn").addEventListener("click", async () => {
    const answer = await sendBrush({ pick: PICK_KEY, wait: 0 });
    if (answer.ok) status.textContent = "Click a painted voxel in the viewer: the brush will paint its value.";
    else {
      status.textContent = `Nothing to pick from: ${answer.error}.`;
      log.add(`Brush: ${answer.error}`);
    }
  });
  document.getElementById("brushUndoBtn").addEventListener("click", () => tell({ action: "undo" }));
  document.getElementById("brushRedoBtn").addEventListener("click", () => tell({ action: "redo" }));

  // The strip follows the viewer, asked every few seconds while the tab
  // shows. A volume from before this page loaded (a reload, a restored
  // session): the strip shows once the viewer has its layer, whatever it
  // paints. And a brush the viewer dropped (it does when its layers are
  // rebuilt: a layer added, a model served) stops showing as armed, so the
  // lit button never says "painting" when a Ctrl+drag would not paint.
  // And a value picked in the viewer (Shift+P on a painted voxel, the
  // layer's Value Picker) shows here as what the brush paints. And a paint
  // layer that is gone (deleted in the viewer, or with its volume) takes the
  // strip with it, so the pane offers Start painting again: on the second
  // miss in a row, as a layer the viewer is rebuilding is not writable for a
  // moment, and only after the viewer has answered for one, so a viewer
  // that never answers (one without the bridge) keeps the strip and its
  // word on painting by Neuroglancer's keys.
  let seen = false;
  let misses = 0;
  setInterval(async () => {
    if (document.hidden) return;
    const answer = await sendBrush({ wait: 0 });
    if (!answer.ok) {
      if (seen && ++misses >= 2) {
        row.hidden = true;
        lit = false;
        seen = false;
      }
      return;
    }
    seen = true;
    misses = 0;
    const value = Number(answer.value);
    // Whether a paint tool is active, as the viewer says: null is none (the
    // brush dropped), a key is one (armed there with Shift+A, or again after
    // a pick). A bridge from before `armed` says nothing, and changes nothing.
    const armed = answer.armed === undefined ? lit : answer.armed !== null;
    if (row.hidden || armed !== lit || (shownValue !== null && value !== shownValue)) {
      lit = row.hidden ? false : armed;
      show(value, lit);
      showBrush(answer);
    } else if (answer.fresh) showBrush(answer);
  }, 1500);

  return {
    start: (layerName) => {
      if (layerName) {
        made.add(layerName);
        try {
          sessionStorage.setItem(MADE_KEY, JSON.stringify([...made]));
        } catch {
          // Kept for this page alone.
        }
      }
      tool = "brush";
      if (toolSelect.value === "fill") toolSelect.value = "disk";
      showToolFields();
      objectId = OBJECT;
      return paint("object", layerName);
    },
  };
}
