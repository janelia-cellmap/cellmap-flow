// A folder on this machine (src/local-folder/index.ts): the local URL and its key,
// the pick flow with the image found in the folder picked (find-image.ts),
// and the boot-time permission check, on a fake connect panel, fake
// directory handles and the in-memory session. The DOM (panel.ts) is not
// run here.
import { describe, expect, it } from "vitest";

import type { SessionStore } from "../../src/contracts";
import { type HandleStore, localKeyFor, localKeyOf, localUrl, openLocalFolder, type PickedDirectory, restoreLocalFolder, type VolumeFolder } from "../../src/local-folder";
import { type BrowsableDirectory, findImages } from "../../src/local-folder/find-image";
import type { LocalPanel } from "../../src/local-folder/panel";
import { memorySession } from "../../src/state";
import { rawSource } from "../../src/viewer/layers";

const PAGE = "https://janelia-cellmap.github.io/cellmap-flow/app/index.html#!%7B%22layers%22%3A%5B%5D%7D";
const ROOT_PAGE = "http://localhost:5173/";

/** A folder's content: a file's text, or a folder's own content, by name. */
type Tree = { [name: string]: string | Tree };

/** `tree` as a directory handle named `name`, as far as the search for an
 * image reads one. */
function fakeDirectory(name: string, tree: Tree): BrowsableDirectory {
  const missing = () => Object.assign(new Error("not found"), { name: "NotFoundError" });
  return {
    name,
    async getFileHandle(file) {
      const text = tree[file];
      if (typeof text !== "string") throw missing();
      return { getFile: async () => ({ text: async () => text }) };
    },
    async getDirectoryHandle(folder) {
      const inner = tree[folder];
      if (inner === undefined || typeof inner === "string") throw missing();
      return fakeDirectory(folder, inner);
    },
    async *values() {
      for (const [entry, content] of Object.entries(tree)) yield { kind: typeof content === "string" ? ("file" as const) : ("directory" as const), name: entry };
    },
  };
}

/** An OME-Zarr image (zarr v2): its list of levels, and one level. */
const IMAGE: Tree = { ".zgroup": "{}", ".zattrs": JSON.stringify({ multiscales: [{ datasets: [{ path: "s0" }] }] }), s0: { ".zarray": "{}", "0": {} } };
/** An N5 image that names no levels: s0 with its attributes. */
const N5_IMAGE: Tree = { "attributes.json": "{}", s0: { "attributes.json": JSON.stringify({ dimensions: [8, 8, 8] }) } };

/** A handle whose permission starts as `permission` and becomes each of
 * `grants` in turn when asked; its content is `tree` (an image, when not given). */
function fakeHandle(name: string, permission: PermissionState, grants: PermissionState[] = [], tree: Tree = IMAGE) {
  const handle = {
    ...fakeDirectory(name, tree),
    asked: 0,
    async queryPermission() {
      return permission;
    },
    async requestPermission() {
      handle.asked++;
      permission = grants.shift() ?? permission;
      return permission;
    },
  };
  return handle;
}

function fakeHandles(entries: Record<string, PickedDirectory> = {}): HandleStore & { stored: Map<string, PickedDirectory> } {
  const stored = new Map(Object.entries(entries));
  return {
    stored,
    async get(key) {
      return stored.get(key);
    },
    async put(key, handle) {
      stored.set(key, handle);
    },
  };
}

/** A panel that records what is done to it and answers each askAgain from `answers`. */
function fakePanel(answers: boolean[] = []) {
  const panel = {
    shown: 0,
    statuses: [] as { message: string; tone: string }[],
    asked: [] as { name: string; refused: boolean }[],
    offered: [] as string[][],
    forgotten: 0,
    connected: [] as string[],
    hidden: null as string | null,
    browse: null as (() => void) | null,
    drop: null as ((handle: VolumeFolder) => void) | null,
    show() {
      panel.shown++;
    },
    status(message: string, tone: "info" | "error") {
      panel.statuses.push({ message, tone });
    },
    async askAgain(name: string, refused: boolean) {
      panel.asked.push({ name, refused });
      const answer = answers.shift();
      if (answer === undefined) throw new Error("asked once more than the test allows");
      return answer;
    },
    /** Picks the last image offered. */
    async chooseImage(_name: string, paths: readonly string[]) {
      panel.offered.push([...paths]);
      return paths[paths.length - 1];
    },
    forgetPageState() {
      panel.forgotten++;
    },
    connect(url: string) {
      panel.connected.push(url);
    },
    hideLocalControls(note: string) {
      panel.hidden = note;
    },
    onBrowse(handler: () => void) {
      panel.browse = handler;
    },
    onDropDirectory(handler: (handle: VolumeFolder) => void) {
      panel.drop = handler;
    },
  } satisfies LocalPanel & Record<string, unknown>;
  return panel;
}

function session(datasetUrl: string | null): SessionStore {
  return memorySession({ datasetUrl });
}

describe("the local URL", () => {
  it("ends the local URL as the folder does, so the viewer's raw layer names an N5's or a zarr's format", () => {
    expect(rawSource(localUrl(localKeyFor("volume.n5", "fixed0"), ROOT_PAGE))).toBe("n5://http://localhost:5173/local/fixed0-volume.n5/");
    expect(rawSource(localUrl(localKeyFor("volume.zarr", "fixed0"), ROOT_PAGE))).toBe("zarr://http://localhost:5173/local/fixed0-volume.zarr/");
    expect(rawSource(localUrl(localKeyFor("volume", "fixed0"), ROOT_PAGE))).toBe("http://localhost:5173/local/fixed0-volume/");
  });
});

describe("restoreLocalFolder", () => {
  const KEY = "ab12cd-jrc_hela-2.zarr";
  const LOCAL = localUrl(KEY, PAGE);

  it("shows the panel and waits for the click when the permission is to be asked for, then asks and goes on", async () => {
    const handle = fakeHandle("jrc_hela-2.zarr", "prompt", ["granted"]);
    const panel = fakePanel([true]);
    const store = session(LOCAL);
    let done = false;
    const restoring = restoreLocalFolder({ session: store, log: () => {}, panel, handles: fakeHandles({ [KEY]: handle }), base: PAGE }).then(() => {
      done = true;
    });
    await Promise.resolve();
    await Promise.resolve();
    expect(done).toBe(false); // waiting on the user
    await restoring;
    expect(panel.shown).toBe(1);
    expect(panel.asked).toEqual([{ name: "jrc_hela-2.zarr", refused: false }]);
    expect(handle.asked).toBe(1);
    expect(store.state.datasetUrl).toBe(LOCAL);
    expect(panel.forgotten).toBe(0);
  });

  it("forgets a folder whose handle is gone, and says which on the panel", async () => {
    const panel = fakePanel();
    const store = session(LOCAL);
    await restoreLocalFolder({ session: store, log: () => {}, panel, handles: fakeHandles(), base: PAGE });
    expect(store.state.datasetUrl).toBeNull();
    expect(panel.forgotten).toBe(1);
    expect(panel.shown).toBe(1);
    expect(panel.asked).toEqual([]);
    expect(panel.statuses).toHaveLength(1);
    expect(panel.statuses[0].tone).toBe("error");
    expect(panel.statuses[0].message).toContain("jrc_hela-2.zarr");
  });
});

describe("openLocalFolder", () => {
  it("stores the handle under a fresh key and presses Connect with its local URL", async () => {
    const handle = fakeHandle("volume.zarr", "granted");
    const panel = fakePanel();
    const handles = fakeHandles();
    await openLocalFolder(handle, { log: () => {}, panel, handles, base: ROOT_PAGE });
    expect(handles.stored.size).toBe(1);
    const [key, stored] = [...handles.stored.entries()][0];
    expect(stored).toBe(handle);
    expect(handle.asked).toBe(0);
    expect(key).toMatch(/^[a-z0-9]{6}-volume\.zarr$/);
    expect(panel.connected).toEqual([`http://localhost:5173/local/${key}/`]);
    expect(localKeyOf(panel.connected[0], ROOT_PAGE)).toBe(key);
    expect(panel.statuses.filter((s) => s.tone === "error")).toEqual([]);
  });

  it("opens the one image in a folder picked above it, at its path under the folder's URL", async () => {
    const handle = fakeHandle("my data", "granted", [], { "notes.txt": "", "sample 1.zarr": { ".zgroup": "{}", "recon-1": { ".zgroup": "{}", em: { ".zgroup": "{}", "fibsem-uint8": IMAGE } } } });
    const panel = fakePanel();
    const handles = fakeHandles();
    await openLocalFolder(handle, { log: () => {}, panel, handles, base: ROOT_PAGE });
    const [key] = [...handles.stored.keys()];
    expect(panel.connected).toEqual([`http://localhost:5173/local/${key}/sample%201.zarr/recon-1/em/fibsem-uint8/`]);
    expect(localKeyOf(panel.connected[0], ROOT_PAGE)).toBe(key);
    expect(panel.offered).toEqual([]);
    // The viewer names the format from the .zarr on the way to the image.
    expect(rawSource(panel.connected[0])).toMatch(/^zarr:\/\//);
  });

  it("asks which image when the folder holds several, and opens the one picked", async () => {
    const handle = fakeHandle("volume.zarr", "granted", [], { ".zgroup": "{}", em: IMAGE, labels: { ".zgroup": "{}", mito: IMAGE, nucleus: N5_IMAGE } });
    const panel = fakePanel();
    await openLocalFolder(handle, { log: () => {}, panel, handles: fakeHandles(), base: ROOT_PAGE });
    expect(panel.offered).toEqual([["em", "labels/mito", "labels/nucleus"]]);
    expect(panel.connected).toHaveLength(1);
    expect(panel.connected[0].endsWith("/labels/nucleus/")).toBe(true);
  });

  it("opens nothing, and says so, for a folder with no image in it", async () => {
    const handle = fakeHandle("Documents", "granted", [], { "stack.tif": "", scans: { "0001.tif": "" } });
    const panel = fakePanel();
    const handles = fakeHandles();
    await openLocalFolder(handle, { log: () => {}, panel, handles, base: ROOT_PAGE });
    expect(panel.connected).toEqual([]);
    expect(handles.stored.size).toBe(0);
    expect(panel.statuses[panel.statuses.length - 1].tone).toBe("error");
  });
});

describe("findImages", () => {
  it("takes a picked image, or a single resolution level, as it is, without looking inside", async () => {
    expect(await findImages(fakeDirectory("fibsem-uint8", IMAGE))).toEqual({ paths: [""], stopped: false });
    expect(await findImages(fakeDirectory("s0", { ".zarray": "{}" }))).toEqual({ paths: [""], stopped: false });
    expect(await findImages(fakeDirectory("em", { "zarr.json": JSON.stringify({ node_type: "group", attributes: { ome: { multiscales: [{ datasets: [] }] } } }) }))).toEqual({ paths: [""], stopped: false });
    expect(await findImages(fakeDirectory("x.n5", N5_IMAGE))).toEqual({ paths: [""], stopped: false });
  });

  it("stops at its bounds and says it did", async () => {
    const deep: Tree = { a: { b: { c: IMAGE } } };
    expect(await findImages(fakeDirectory("top", deep), { depth: 2 })).toEqual({ paths: [], stopped: true });
    expect(await findImages(fakeDirectory("top", deep), { depth: 3 })).toEqual({ paths: ["a/b/c"], stopped: false });
    expect(await findImages(fakeDirectory("top", deep), { entries: 1 })).toEqual({ paths: [], stopped: true });
  });
});
