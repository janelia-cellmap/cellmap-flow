// What the brush paints, chosen in the dashboard: Object, Background, New
// object. Each button sets the paint layer's value and arms the brush in the
// viewer, so painting is a click here and a Ctrl+drag there, with no paint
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
/** The label scheme: 1 is background, 2 and up are objects, an id each. */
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
    new: document.getElementById("brushNewObjectBtn"),
  };
  const tools = { brush: document.getElementById("brushToolBtn"), fill: document.getElementById("fillToolBtn") };
  // The id New object gives next: one past the largest this page has set.
  let nextObject = OBJECT + 1;
  // What the buttons set last: the tool they arm, and what it paints.
  let tool = "brush";
  
  const size = document.getElementById("brushSize");
  const sizeValue = document.getElementById("brushSizeValue");
  const shape = document.getElementById("brushShape");
  const id = document.getElementById("brushValue");

  // The brush as the viewer has it now, which may have been set there.
  function showBrush(answer) {
    if (Number.isFinite(answer.radius)) {
      size.value = String(answer.radius);
      sizeValue.textContent = String(answer.radius);
    }
    if (answer.shape) shape.value = answer.shape;
  }

  function show(value, armed) {
    row.hidden = false;
    const kind = value === BACKGROUND ? "background" : value === OBJECT ? "object" : "new";
    for (const [name, button] of Object.entries(buttons)) button.classList.toggle("active", armed && name === kind);
    for (const [name, button] of Object.entries(tools)) button.classList.toggle("active", armed && name === tool);
    if (value >= nextObject) nextObject = value + 1;
    id.value = String(value);
    const what = value === BACKGROUND ? "background" : value === OBJECT ? "object" : value === 0 ? "nothing (0 erases)" : `object ${value}`;
    status.textContent = armed
      ? (tool === "fill" ? `Ctrl+click fills with ${what}.` : `The brush paints ${what}.`)
      : `Paint value: ${what}. Click a button to paint.`;
  }

  // kind: "object", "background", "new" (the next id), "same" (what it
  // paints now, for a change of tool alone), or an id typed.
  async function paint(kind) {
    const value = kind === "background" ? BACKGROUND : kind === "object" ? OBJECT : kind === "new" ? nextObject : kind === "same" ? undefined : kind;
    const answer = await sendBrush({ value, arm: TOOL_KEYS[tool], confirm: true });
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
  for (const [name, button] of Object.entries(tools)) {
    button.addEventListener("click", () => {
      tool = name;
      paint("same");
    });
  }

  // Size, shape, Undo and Redo: sent as they are, without arming anything.
  async function tell(command) {
    const answer = await sendBrush({ ...command, wait: 0 });
    if (answer.ok) showBrush(answer);
    else log.add(`Brush: ${answer.error}`);
  }
  id.addEventListener("change", () => {
    const typed = Number(id.value);
    if (Number.isInteger(typed) && typed >= 0) paint(typed);
  });
  size.addEventListener("input", () => {
    sizeValue.textContent = size.value;
  });
  size.addEventListener("change", () => tell({ radius: Number(size.value) }));
  shape.addEventListener("change", () => tell({ shape: shape.value }));
  document.getElementById("brushUndoBtn").addEventListener("click", () => tell({ action: "undo" }));
  document.getElementById("brushRedoBtn").addEventListener("click", () => tell({ action: "redo" }));

  // A volume from before this page loaded (a reload, a restored session):
  // the buttons show once the viewer has its layer, whatever it paints now.
  // The viewer may still be loading, so ask a few times.
  (async () => {
    for (let attempt = 0; attempt < 5 && row.hidden; attempt++) {
      const answer = await sendBrush({ wait: 0 });
      if (answer.ok && row.hidden) {
        show(Number(answer.value), false);
        showBrush(answer);
      }
      else await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  })();

  return {
    start: () => {
      tool = "brush";
      return paint("object");
    },
  };
}
