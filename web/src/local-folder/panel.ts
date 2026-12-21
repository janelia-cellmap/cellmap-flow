// The connect panel's DOM for a folder on this machine (src/local-folder/index.ts
// has the flows): the panel and its parts by the ids the dashboard's
// template gives them (templates/index.html; the Browse button and the drop
// hint are in its browser-only block), the one-click permission prompt put
// on the panel after a reload, and the panel as a drop target for a folder
// from the file manager. Behind the LocalPanel interface so the flows run on
// a fake in the tests; nothing here is tested without a browser.
//
// The dashboard's own connect.js owns the Connect button and the status line
// and is not changed: this fills the dataset field and clicks Connect, and
// writes the status line the way connect.js does (its colours too).
import { setHint } from "../shared/hint";
import { message } from "../shared/message";
import { forgetState, withHash } from "../viewer/share";
import type { PickedDirectory, VolumeFolder } from "./index";

/** The panel's ids in templates/index.html: the dashboard's own (connect.js
 * looks them up) and the browser-only block's. */
const PANEL_ID = "noNeuroglancerPanel";
const INPUT_ID = "datasetPathInput";
const CONNECT_ID = "setDataBtn";
const STATUS_ID = "setDataStatus";
const BROWSE_ID = "browseLocalBtn";
const HINT_ID = "localFolderHint";
/** What to pick, under the button: said only where there is a picker. */
const PICK_HELP_ID = "localPickHelp";
/** What a prompt put on the panel stands in place of while the user answers
 * it (askAgain, chooseImage): the panel's description, URL field, Browse
 * button and the help under it. */
const PROMPT_REPLACES = ".no-data-desc, .no-data-input-group, #localFolderGroup, #localFolderHelp";
/** On a drop target while a folder from the file manager is over it (browser.css). */
const DROP_CLASS = "local-drop-target";

/** The colours connect.js gives the status line, and the panel's own muted one. */
const STATUS_COLOR = { info: "var(--text-muted)", error: "#f87171" };

export interface LocalPanel {
  /** Show the connect panel: index.html's inline script hides it before the
   * first paint when the session has a dataset, for the viewer to take its
   * place, and a prompt or a message on it must be seen. */
  show(): void;
  /** The panel's status line (#setDataStatus, connect.js's). */
  status(message: string, tone: "info" | "error"): void;
  /** The one-click prompt for a folder's read permission: resolves true when
   * the user clicks Allow (the caller then asks Chrome, in that click), false
   * when they choose to open something else. `refused` words it for a
   * permission Chrome did not grant the last time it was asked. */
  askAgain(folderName: string, refused: boolean): Promise<boolean>;
  /** The folder `folderName` holds several images (their paths within it,
   * find-image.ts's): resolves with the one the user picks, or null when
   * they pick none. `more`: the search stopped before it had looked
   * everywhere, so there may be others. */
  chooseImage(folderName: string, paths: readonly string[], more: boolean): Promise<string | null>;
  /** Drop the viewer state the tab keeps and any the page's URL carries (a
   * link's), so the viewer does not restore the forgotten folder from it. */
  forgetPageState(): void;
  /** Put `url` in the dataset field and press Connect; connect.js takes it from there. */
  connect(url: string): void;
  /** Hide the Browse button, with `note` in the hint's place (no picker here). */
  hideLocalControls(note: string): void;
  /** The Browse button's click. */
  onBrowse(handler: () => void): void;
  /** A folder dropped on the panel, as its handle. Anything else dropped (a
   * file, several things, a browser without handles for drops) is answered
   * on the status line. */
  onDropDirectory(handler: (handle: VolumeFolder) => void): void;
}

function byId<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

function button(className: string, label: string): HTMLButtonElement {
  const el = document.createElement("button");
  el.type = "button";
  el.className = className;
  el.textContent = label;
  return el;
}

/** Whether a drag carries files (a folder is one to the drag data). */
function carriesFiles(transfer: DataTransfer | null): transfer is DataTransfer {
  return !!transfer && Array.from(transfer.types).includes("Files");
}

/** The drop's handle method as Chromium has it (not in lib.dom). */
type HandleItem = DataTransferItem & { getAsFileSystemHandle?: () => Promise<FileSystemHandle | null> };

/** What dropDirectory says of a drop it cannot take; `notFolder` gets null
 * when the browser gave no handle for it. */
export interface DropWording {
  notOne: string;
  noHandle: string;
  notFolder(name: string | null): string;
  failed(reason: string): string;
}

/** `zone` as the drop target for one folder from the file manager. */
export function dropDirectory<T extends PickedDirectory = PickedDirectory>(zone: HTMLElement, onHandle: (handle: T) => void, status: (text: string) => void, wording: DropWording): void {
  zone.addEventListener("dragover", (event) => {
    if (!carriesFiles(event.dataTransfer)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "link";
    zone.classList.add(DROP_CLASS);
  });
  zone.addEventListener("dragleave", (event) => {
    // Leaving for one of the zone's own children is not leaving.
    if (!zone.contains(event.relatedTarget as Node | null)) zone.classList.remove(DROP_CLASS);
  });
  zone.addEventListener("drop", (event) => {
    zone.classList.remove(DROP_CLASS);
    if (!carriesFiles(event.dataTransfer)) return;
    event.preventDefault();
    const items = Array.from(event.dataTransfer.items).filter((item) => item.kind === "file") as HandleItem[];
    if (items.length !== 1) return status(wording.notOne);
    const item = items[0];
    if (!item.getAsFileSystemHandle) return status(wording.noHandle);
    // Asked for now, in the event: the drag's items are gone once it ends.
    item.getAsFileSystemHandle().then(
      (handle) => {
        if (!handle || handle.kind !== "directory") return status(wording.notFolder(handle ? handle.name : null));
        onHandle(handle as unknown as T);
      },
      (e: unknown) => status(wording.failed(message(e))),
    );
  });
}

const VOLUME_DROP: DropWording = {
  notOne: "Drop one folder: the image's .zarr or .n5 folder, or a folder that holds it.",
  noHandle: "This browser cannot open a dropped folder; use Chrome or Edge.",
  notFolder: (name) => (name === null ? "Nothing that can be opened was dropped." : `${name} is a file. A zarr or N5 image is a folder: drop the folder whose name ends in .zarr or .n5.`),
  failed: (reason) => `Could not read what was dropped: ${reason}`,
};

/** A question put on the connect panel: `text`, then a button per answer;
 * resolves with the answer of the one clicked. In place of the panel's
 * description, URL field and Browse button while the user chooses: the
 * description is for a page with nothing open, and after a reload the
 * dashboard's script, which listens on Connect, loads only once boot has
 * the answer. Hidden through style: the `hidden` attribute loses to the
 * dashboard's display rules. */
function ask<T>(text: HTMLElement, answers: readonly (readonly [HTMLButtonElement, T])[]): Promise<T> {
  return new Promise<T>((resolve) => {
    const panel = byId(PANEL_ID);
    const box = document.createElement("div");
    box.className = "local-permission";
    const actions = document.createElement("div");
    actions.className = "local-permission-actions";
    actions.append(...answers.map(([el]) => el));
    box.append(text, actions);
    const replaced = panel ? Array.from(panel.querySelectorAll<HTMLElement>(PROMPT_REPLACES)) : [];
    const displays = replaced.map((el) => el.style.display);
    for (const el of replaced) el.style.display = "none";
    if (replaced.length) replaced[0].before(box);
    else (panel ?? document.body).prepend(box);
    for (const [el, answer] of answers) {
      el.addEventListener("click", () => {
        box.remove();
        replaced.forEach((was, i) => (was.style.display = displays[i]));
        resolve(answer);
      });
    }
    answers[0]?.[0].focus();
  });
}

export function connectPanel(): LocalPanel {
  const status: LocalPanel["status"] = (text, tone) => {
    const el = byId(STATUS_ID);
    if (!el) return;
    el.style.color = STATUS_COLOR[tone];
    el.textContent = text;
  };

  return {
    show() {
      delete document.documentElement.dataset.viewer;
    },

    status,

    askAgain(folderName, refused) {
      const text = document.createElement("div");
      text.className = "local-permission-text";
      if (refused) {
        setHint(text, `Chrome did not grant access to ${folderName}. Try again, or open another volume.`,
          "If it does not ask, allow file access for this site in the site settings behind the icon left of the address bar.");
      } else {
        setHint(text, `The browser needs your permission to read ${folderName} again.`,
          `The open volume is the folder ${folderName} on this computer. The page only reads it; nothing is uploaded.`);
      }
      const allow = button("btn btn-primary", `Allow access to ${folderName}`);
      const other = button("btn btn-outline-secondary", "Open another volume");
      return ask<boolean>(text, [[allow, true], [other, false]]);
    },

    chooseImage(folderName, paths, more) {
      const text = document.createElement("div");
      text.className = "local-permission-text";
      setHint(text, `${folderName} holds ${paths.length} images. Which one do you want to open?`,
        "Each is a folder inside the one you picked. The models run on the image you open, so pick the microscope image, not a segmentation of it."
        + (more ? " The folder holds more than this page looks through: if the image is not listed, pick a folder closer to it." : ""));
      const choices = paths.map((path): [HTMLButtonElement, string | null] => [button("btn btn-outline-secondary btn-sm", path), path]);
      return ask<string | null>(text, [...choices, [button("btn btn-link btn-sm", "Cancel"), null]]);
    },

    forgetPageState() {
      forgetState();
      if (location.hash) history.replaceState(null, "", withHash(location.href, ""));
    },

    connect(url) {
      const input = byId<HTMLInputElement>(INPUT_ID);
      const connect = byId<HTMLButtonElement>(CONNECT_ID);
      if (!input || !connect) return;
      input.value = url;
      connect.click();
    },

    hideLocalControls(note) {
      // Through style, not the `hidden` attribute, which Bootstrap's
      // display: inline-block on .btn would override.
      const browse = byId(BROWSE_ID);
      if (browse) browse.style.display = "none";
      const hint = byId(HINT_ID);
      if (hint) hint.textContent = note;
      const pickHelp = byId(PICK_HELP_ID);
      if (pickHelp) pickHelp.style.display = "none";
    },

    onBrowse(handler) {
      byId(BROWSE_ID)?.addEventListener("click", handler);
    },

    onDropDirectory(handler) {
      const panel = byId(PANEL_ID);
      if (!panel) return;
      // A folder dropped beside the panel would otherwise be navigated to,
      // and the page lost with it; the dashboard's own drags (the chain's
      // rows) carry no files and are left alone.
      for (const type of ["dragover", "drop"] as const) {
        document.addEventListener(type, (event) => {
          if (carriesFiles(event.dataTransfer)) event.preventDefault();
        });
      }
      dropDirectory(panel, handler, (text) => status(text, "error"), VOLUME_DROP);
    },
  };
}
