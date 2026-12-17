// Which image a picked folder means. A person with a zarr or N5 on their
// disk picks "the folder", and which level of it is the image is not
// something they should have to know: the .zarr that holds it, a folder of
// several .zarr, the image's own folder, or one resolution level inside it.
// The engine opens exactly two of those (the image's own folder, and a
// single array), so the rest are resolved here, from the folder's handle,
// before anything is opened:
//
// - the folder is an image, or a single array: opened as it is;
// - it is neither: the folders under it are looked through, and the images
//   found are what the person meant. One is opened; of several, the connect
//   panel asks which (index.ts openLocalFolder).
//
// Only the small files that describe a folder are read (.zattrs, .zarray,
// zarr.json, attributes.json), never a chunk; what makes a folder an image
// is asked of the engine's own reading of those files (chunkmirage's
// multiscalesOf), so the two agree on what a list of resolution levels is.
// The search is bounded (MAX_DEPTH folders down, MAX_ENTRIES entries looked
// at), so a home folder picked by mistake answers in a moment, not after a
// walk of the disk.
import { multiscalesOf } from "../../chunkmirage/web/engine/src/placement";

/** What the search needs of a directory handle (a FileSystemDirectoryHandle
 * has it; a type, so the tests hand in a fake). */
export interface BrowsableDirectory {
  readonly name: string;
  getFileHandle(name: string): Promise<{ getFile(): Promise<{ text(): Promise<string> }> }>;
  getDirectoryHandle(name: string): Promise<BrowsableDirectory>;
  values(): AsyncIterable<{ readonly kind: "file" | "directory"; readonly name: string }>;
}

/** How many folders below the picked one are looked through. An
 * OpenOrganelle volume's image is three below its .zarr
 * (recon-1/em/fibsem-uint8), and the .zarr may itself be in the folder
 * picked. */
export const MAX_DEPTH = 5;
/** How many entries (files and folders) are looked at in all before the
 * search stops: enough for a volume with a few hundred images, and a second
 * or two on a folder that is not one. */
const MAX_ENTRIES = 4000;
/** What looking into one folder to see what it is costs of that count: the
 * four files that could describe it are asked for. */
const CHECK_COST = 4;
/** How many images are listed before the search stops. A volume with its
 * training crops holds thousands (one per crop and class); the chooser shows
 * the shallowest, and says there are more. */
const MAX_IMAGES = 20;

/** What a folder is: an "image" (it lists its resolution levels), a single
 * "array" (one resolution level, or an image saved without levels), or
 * neither. */
type FolderKind = "image" | "array" | null;

/** What was found under a picked folder: each image's path from it ("" for
 * the folder itself; an array counts when it is in no image), in the order
 * found, the shallowest first; and whether the search ended at its bounds
 * before it had looked everywhere. */
interface FoundImages {
  paths: string[];
  stopped: boolean;
}

/** The JSON file `name` of `dir`, or null when it is not there or is not JSON. */
async function readJson(dir: BrowsableDirectory, name: string): Promise<Record<string, unknown> | null> {
  try {
    const parsed: unknown = JSON.parse(await (await (await dir.getFileHandle(name)).getFile()).text());
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

/** What `dir` is, by the files that describe it: zarr v2's (.zattrs beside
 * .zgroup or .zarray), zarr v3's (zarr.json) and N5's (attributes.json). An
 * N5 group that names no levels but holds s0 is an image too, as the engine
 * reads it. */
async function folderKind(dir: BrowsableDirectory): Promise<FolderKind> {
  const [zattrs, zarray, v3, n5] = await Promise.all([".zattrs", ".zarray", "zarr.json", "attributes.json"].map((name) => readJson(dir, name)));
  if (zarray || v3?.node_type === "array" || n5?.dimensions) return "array";
  const attributes = [zattrs, v3?.attributes, n5].filter((a): a is Record<string, unknown> => !!a && typeof a === "object");
  if (attributes.some((a) => multiscalesOf(a).length > 0)) return "image";
  if (n5) {
    const s0 = await dir.getDirectoryHandle("s0").then((level) => readJson(level, "attributes.json"), () => null);
    if (s0?.dimensions) return "image";
  }
  return null;
}

/** The images in `picked`: itself when it is one, else those in the folders
 * under it, level by level (so the shallowest come first), not looking
 * inside an image or an array (its folders are levels and chunks) nor in
 * hidden folders. */
export async function findImages(picked: BrowsableDirectory, limits: { depth?: number; entries?: number; images?: number } = {}): Promise<FoundImages> {
  if (await folderKind(picked)) return { paths: [""], stopped: false };
  const maxDepth = limits.depth ?? MAX_DEPTH;
  let budget = limits.entries ?? MAX_ENTRIES;
  const maxImages = limits.images ?? MAX_IMAGES;
  const paths: string[] = [];
  let level: { dir: BrowsableDirectory; path: string }[] = [{ dir: picked, path: "" }];
  for (let depth = 1; level.length; depth++) {
    const next: typeof level = [];
    for (const { dir, path } of level) {
      const names: string[] = [];
      for await (const entry of dir.values()) {
        if (budget-- <= 0) return { paths, stopped: true };
        if (entry.kind === "directory" && !entry.name.startsWith(".")) names.push(entry.name);
      }
      // In name order, so the same folder lists its images the same way each time.
      for (const name of names.sort()) {
        if ((budget -= CHECK_COST) <= 0) return { paths, stopped: true };
        const child = await dir.getDirectoryHandle(name);
        const childPath = path ? `${path}/${name}` : name;
        if (!(await folderKind(child))) next.push({ dir: child, path: childPath });
        else if (paths.push(childPath) >= maxImages) return { paths, stopped: true };
      }
    }
    if (depth >= maxDepth) return { paths, stopped: next.length > 0 };
    level = next;
  }
  return { paths, stopped: false };
}
