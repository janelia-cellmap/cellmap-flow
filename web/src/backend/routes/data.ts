// POST /api/set-data (routes/index_page.py): open a dataset in the viewer.
//
// The body is {dataset_path}; in the browser that is a URL (https://, s3://
// or gs://, to an OME-Zarr group or array, or this page's own local/<key>/
// for a directory picked on this machine), since there is no file system to
// read a path from; one pasted from Neuroglancer, its format with it
// (zarr://https://..., gs://...|zarr2:), is read without the format
// (shared/pasted.ts). The answer is {success: true, neuroglancer_url}, after
// which connect.js reloads the page; the viewer's state for the volume is put
// in the page's URL now (viewer.prepareDataset) and shown by the reload
// (viewer.restore), not mounted before it, which showed the volume twice
// with the reload between. A body without a path is the 400 parse() gives;
// a URL that cannot be opened is a 500 {error}, as the Python route answers
// (connect.js shows either's error). A channel the session's chain picked on
// another volume that this one has not got is dropped from the chain, so the
// models read this one's first rather than fail.
//
// GET /api/raw/channels (routes/pipeline.py's get_raw_channels): the raw's
// channels, for the Processing tab's Channel, which the dashboard asks for
// once, on load, shows for a volume of more than one, and which sets the
// chain's ChannelSelector through PUT /api/pipeline. The answer is
// {success: true, channels, labels, selected}: how many (1 for a volume of
// one, and with no volume), what the metadata calls them (OME-Zarr's omero
// labels) or null, and the channel the session's chain reads (its
// ChannelSelector's, else 0). The page loads as the session's volume is
// opened again (backend restoreSession), so the answer waits for that open;
// a volume that cannot be opened is a 400 {success: false, error}.
import type { Router } from "../router";
import { badRequest, json, message, objectBody } from "../router";
import { selectedChannel, withoutChannelPick } from "../../infer/norms";
import { pastedPath } from "../../shared/pasted";
import { rawLayer } from "../../viewer/layers";

const DATASET_URL = /^(precomputed:\/\/)?(https?|s3|gs):\/\/\S+$/i;

/** The message of a fetch that got no answer at all, as each browser words
 * it: Chrome's "Failed to fetch", Firefox's "NetworkError when attempting to
 * fetch resource.", Safari's "Load failed". */
const NO_ANSWER = /Failed to fetch|NetworkError when attempting to fetch|Load failed/;

/** The engine's words for an address with no image at it: a folder that is
 * not a zarr or N5 image, or one above or beside the image (chunkmirage's
 * openSource says what its first try, OME-Zarr, found, whatever the tries
 * after it said). */
const NO_IMAGE = /no OME-Zarr multiscales metadata|[Nn]ode not found|neither OME-Zarr nor N5|not a precomputed volume/;
/** And for an image whose last three axes are not z, y, x: a 2D one. */
const NOT_3D = /must end in z, y, x|axes; three or more are read/;

/** What a person does about an image that is not there or not 3D, after the
 * engine's own words; null for any other error. A folder picked on this
 * computer rarely gets here: the page finds the image in it first
 * (local-folder/find-image.ts). */
function explainNoImage(why: string): string | null {
  if (NOT_3D.test(why)) return "The image is not 3D with axes z, y, x (a 2D image, for one): this page reads 3D volumes only.";
  if (!NO_IMAGE.test(why)) return null;
  return "No image this page can read was found there. Give the image's own folder inside its .zarr or .n5, the one that lists its resolution levels "
    + "(for example .../volume.zarr/recon-1/em/fibsem-uint8), not the .zarr itself or a folder above the image. "
    + "An N5 must be 3D and stored raw or gzip-compressed.";
}

/** Why `url` could not be opened, for the connect panel. An address with no
 * image at it, or a 2D one, is said in a person's words after the engine's
 * (explainNoImage). A fetch that got no
 * answer at all is explained, because the browser's own message says nothing
 * about why and there are three usual reasons from a page like this: the
 * host cannot be reached from here; its server does not allow this page to
 * read it (CORS); or, from the deployed site only, the host is on the user's
 * private network, which Chrome lets a public site use only with the user's
 * permission (Local Network Access): it fails, as "Failed to fetch", until
 * the user allows it. A page on localhost is not a public site, so the last
 * does not apply there. Any other error speaks for itself. `pageHost` is
 * the page's hostname (the browser's, when not given). */
export function explainOpenError(url: string, e: unknown, pageHost = typeof location === "undefined" ? "" : location.hostname): string {
  const why = message(e);
  if (!NO_ANSWER.test(why)) {
    const whatToDo = explainNoImage(why);
    return whatToDo ? `${whatToDo} (${why})` : why;
  }
  let host = url;
  try {
    host = new URL(url).host || url;
  } catch {
    // Not a URL the browser parses: the text itself names the place.
  }
  const reasons = [`it cannot be reached from here`, `its server does not allow this page to read it (CORS)`];
  if (pageHost !== "localhost" && pageHost !== "127.0.0.1") {
    reasons.push(`it is on a private network (an address like 10.x), which Chrome may let a public site such as this one use only with your permission: `
      + `if Chrome asked, allow it; otherwise allow "Local network access" for this site from the icon beside the address bar, and connect again`);
  }
  return `${why}: the browser got no answer from ${host}. Either ${reasons.slice(0, -1).join(", ")}, or ${reasons[reasons.length - 1]}.`;
}

export function dataRoutes(router: Router): void {
  router.get("/api/raw/channels", async (_req, _params, ctx) => {
    const url = ctx.session.state.datasetUrl;
    let dataset = ctx.infer.dataset();
    try {
      if (!dataset && url) dataset = await ctx.infer.openDataset(url);
    } catch (e) {
      return json(400, { success: false, error: `Could not read the raw's channels: ${message(e)}` });
    }
    return json(200, {
      success: true,
      channels: dataset?.channels ?? 1,
      labels: dataset?.channelLabels ?? null,
      selected: selectedChannel(ctx.session.state.chain.input_norm),
    });
  });

  router.post("/api/set-data", async (req, _params, ctx) => {
    const body = objectBody(req);
    if (!body) return badRequest("expected a JSON object");
    const url = typeof body.dataset_path === "string" ? pastedPath(body.dataset_path) : "";
    if (!url) return badRequest("dataset_path is required");
    if (!DATASET_URL.test(url)) {
      return json(400, {
        success: false,
        error: `${url} is not a web address. In the browser a volume is opened by its web address (https://..., s3://bucket/path or gs://bucket/path, readable without a login; a Neuroglancer precomputed volume may start precomputed://), or by picking its folder on this computer with Browse local folder. A path on a disk cannot be typed here.`,
      });
    }
    try {
      const info = await ctx.infer.openDataset(url);
      let { chain } = ctx.session.state;
      if (selectedChannel(chain.input_norm) >= info.channels) chain = { ...chain, input_norm: withoutChannelPick(chain.input_norm) };
      // The info too: the viewer takes its dimensions and starting position from the volume.
      const viewerUrl = ctx.viewer.prepareDataset(url, rawLayer(url, info, selectedChannel(chain.input_norm)), info);
      await ctx.session.update({ datasetUrl: url, chain });
      ctx.log(`Opened ${url} (${info.dtype}, ${info.levels.length} level${info.levels.length === 1 ? "" : "s"})`);
      return json(200, { success: true, neuroglancer_url: viewerUrl });
    } catch (e) {
      const error = explainOpenError(url, e);
      ctx.log(`Could not open ${url}: ${error}`);
      return json(500, { error });
    }
  });
}
