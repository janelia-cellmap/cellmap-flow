# cellmap-flow in the browser

This directory is cellmap-flow's browser mode: the dashboard as a static page,
with model inference done in the page itself. There is no server. The page
reads the raw volume straight from its URL (an OME-Zarr on https, S3 or GCS),
runs the model with [onnxruntime-web](https://onnxruntime.ai/) on the
machine's GPU through WebGPU (or on its CPU through WebAssembly when there is
none), and serves the predictions to Neuroglancer as a zarr array through a
service worker, chunk by chunk, as the viewer asks for them. The models are
ONNX exports of cellmap's networks, fetched from Hugging Face
([cellmap/onnx-web-models](https://huggingface.co/cellmap/onnx-web-models),
or any public repo laid out the same way, [below](#models-from-other-repos-and-from-a-file))
and cached in the browser. Anyone with a recent browser can open a volume,
tick a model and look at its predictions, with nothing to install and no
cluster account: it is live at **https://janelia-cellmap.github.io/cellmap-flow/app/**,
deployed from every push to `main` ([Deployment](#deployment)), and the first
place to try cellmap-flow and to test a change.

It is the same dashboard as the Flask app's. The templates
(`cellmap_flow/dashboard/templates`) and the dashboard's JavaScript and CSS
(`cellmap_flow/dashboard/static`) are used as they are; `build/render.py`
renders the templates once, at build time, and the TypeScript in `src/`
answers the dashboard's `fetch("/api/...")` requests in place of the Flask
routes, with the same request and response JSON. The controls only a server
can serve (LSF settings, Job Logs, the Local Catalog of cluster paths, the
Review tab, and the Finetune tab's crops import) are hidden;
everything else is the dashboard you know, finetuning, the patch tools and
AI-assisted annotation included ([below](#finetuning-in-the-browser)), with
one tab of the browser's own, *Run*, which saves the models' predictions over
a region to a folder ([below](#running-the-models-over-a-region)).
`ARCHITECTURE.md` describes how the parts fit together.

A volume of several channels (an OME-Zarr's `c` axis, as light microscopy
writes it, or a precomputed volume's channels) is read one channel at a time:
the Processing tab's *Channel* picks which, named by the volume's `omero`
labels when it has them, as the input chain's first step `ChannelSelector`,
the server's. The models, the raw layer, painting and training, AI annotation
and the ranking all read that channel.

## Running it locally

You need Node 22, and a Python with cellmap-flow's dependencies for the one
build step that renders the templates (the repository's pixi `default`
environment has them: `pixi install` at the repository's root).

```bash
cd web
npm install
npm run fetch:chunkmirage      # once, and again after bumping chunkmirage.lock
PYTHON=../.pixi/envs/default/bin/python npm run render   # again after a template change
npm run dev                    # then open http://localhost:5173/
```

`npm run render` writes `web/index.html` (it is not committed; the build
renders it), and `web/src/generated/python-data.json`, the constants and
catalogs the app reads from the Python (`build/export_data.py`, also
`npm run export:data`): that one is committed, so regenerate it with a change
to one of them, and `tests/web/test_python_data_fresh.py` says when it is stale. `npm run dev` serves the page, the dashboard's static files
under `./static/` and, in development, relays `./ng/` from
neuroglancer-demo.appspot.com: upstream Neuroglancer, which cannot paint.
`scripts/fetch-neuroglancer.sh` builds the Neuroglancer that paints
(google/neuroglancer, the commit `neuroglancer.lock` names, the same one
pixi.toml pins for the server mode) into `web/ng/`, and the dev server serves
that instead when it exists; it takes a few minutes and about 700 MB of npm
packages, once per commit. The deployed site always carries it.

On the first visit the page reloads once: the service worker has to take
control of the page before the viewer can ask it for chunks.

Checks: `npm run typecheck` (TypeScript, the page and the service worker
separately), `npm test` (vitest unit tests in `test/`), and from the
repository's root `python -m pytest tests/web` for the rendered page.
`npm run build` writes the deployable site to `web/dist/`.

## Models from other repos and from a file

The Models tab's *Add a model* takes a model of any public Hugging Face
model repo laid out as cellmap/onnx-web-models is: a folder holding a
`manifest.json` (that repo's format) and the `.onnx` files it names, such as
a model published from this app. Its ref is `<owner>/<repo>/<folder>`, or
`<owner>/<repo>` when the repo holds one model, with `hf:` before it or as a
huggingface.co URL (`/<owner>/<repo>/tree/main/<folder>`) if you like; the
server's *Add a model* takes `<owner>/<repo>/<folder>` and the URLs too
(`cellmap_flow/models/resolve.py`).
The catalog (`src/models/index.ts` `resolve`) reads the repo's file list and
manifests from the Hub, lists its models under Models to choose from (in an Added section) after
cellmap's, and remembers the repo (localStorage, each repo's listing cached
for a day like cellmap's), so the next visit lists it too; a repo the Hub
later answers 401 or 404 for (deleted, or made private) is forgotten. A repo
that does not exist or is private, a folder it does not have, and a repo of
several models named without its folder are refused, saying so; only the
`main` revision is read. A published model's manifest names it
(`published.name`); every name in the list is unique, the catalog's and the
finetuned models' kept and another repo's model whose name is taken
followed by `_2` (`withUniqueNames`).

*Open an .onnx file…* beside it (browser only, `src/model-file.ts`) takes a
model sent as a file: one this app downloaded (*Download finetuned model*
writes the model's manifest into the file's `metadata_props` under
`cellmap_flow.manifest`), or any `.onnx` picked together with its
`manifest.json`. Nothing is uploaded: the model is kept in this browser as a
finetuned model is (IndexedDB), named after its published name or its file,
so it survives a reload and is served, finetuned and published like one;
the same file opened twice is kept once. A link cannot name it until it has
been published.

## A link that opens a volume and runs models

The page's query can name what Connect and Submit would be used for:

```
https://janelia-cellmap.github.io/cellmap-flow/app/?dataset=<url>&model=<name>&model=<name>
```

`dataset` is the volume's URL; each `model` is a model as the Models tab
lists it (`setup_53`), its repository path
(`cellmap/onnx-web-models/setup_53`), or another repo's
`<owner>/<repo>/<folder>`, which the catalog looks up there and lists from
then on, repeated or comma-separated. At boot
(`src/main.ts`, `src/link.ts`) they go into the tab's session, the session's
restore opens the volume and serves the models, and the query is taken off
the address bar, so a later tab completed from the URL starts fresh. A link
may name models and no volume (`?model=<owner>/<repo>/<folder>`, the *Try it
in the browser* link of a published model): the models are served on the
first volume opened. A model the catalog does not know is logged and left
out. The README's example link opens an OpenOrganelle volume with
`setup_53` running.

**Share** in the header (`src/share-link.ts`) copies such a link to what the
tab has open, each model by its ref (a folder of cellmap/onnx-web-models
by its name, another repo's as `<owner>/<repo>/<folder>`), with the viewer's
`#!` state after it: the view (position, zoom, layout, each layer as shown
with its shader), whose model layers name
the chain they were drawn through; the recipient's page serves the models
through that chain and its Processing tab shows it (`main.js`'s
`showChain`, called by `src/main.ts` when the session's chain is not the
rendered default). The address bar never carries any of it: when the page's
URL mirrored the viewer's, Chrome's omnibox completed a typed address to the
last view and a new tab came back with it.

A model finetuned in the browser is kept in that browser alone, so its name
would mean nothing elsewhere. Once published to Hugging Face from the
Finetune tab (its record keeps where), the link names it there,
`<owner>/<repo>/<folder>`, as any other repo's model, whatever was trained.
Until then the link carries what rebuilds it instead.
A last-layer finetune changes only the model's last 1×1 convolution, so the
model is its base's file with other numbers in that layer, and its `model`
value is

```
<name>~<base>~<base file>~<out>x<in>~<weights>
```

for example `mito_aff_setup53_16nm-ft1~setup_53~setup_53_mito_affinities_16nm_in140_fp16.onnx~3x32~AAC…`,
the weight matrix then the biases as float32 little-endian in URL-safe
base64 (528 characters for a 3 × 32 head; `~` is never escaped in a URL, and
no plain ref has one, so links made before still read as they did). The base
is the Hugging Face model at the root of the model's lineage, or the first
model on the way there that was published, named by its ref (`setup_53`, or
`<owner>/<repo>/<folder>`), and the file the one its head was trained on.
Opening the link downloads that file
(the catalog's default when the manifest no longer lists it), writes the
numbers in (`src/finetune/onnx-head.ts` `withHead`), keeps the result as a
finetuned model whose record says it came from a link, and serves it in the
link's order. A model of that name already in this browser is never
replaced: one with exactly the link's numbers is served as it is (so opening
a link twice keeps one model), and otherwise the link's takes the next name
of its series (`-ft2`), its layer renamed in the view. A ref that cannot be
read or rebuilt (its base unknown, its download failed, its head another
shape than the base's) is logged and left out; the rest run. A model whose
whole network was trained (a 2D model's *Whole network*), or one
finetuned from such a model, has millions of numbers changed, not a head's
few dozen, and a model opened from a file may have too: unless published,
it is named by its folder, which opens only in this browser, and the notice
says so; publishing it, or the file *Download finetuned model* saves, is the
way to send it.

Paint does not travel: an annotation volume is its chunks in the browser's
paint store, too much for a link. Share still copies the link, and a notice
under the header names each paint volume in the view, says it stays in this
browser, and points to the Finetune tab's *Download paint (zarr)*, which
saves it as a `.zarr.zip`. The page that opens a link takes out of its view
the paint layers whose volume it does not hold (the sender opening their own
link in another tab keeps them) and the layers of models it does not serve,
and says which and why in the same notice, which also names each finetuned
model it rebuilt.

## Opening a folder on your machine

In Chrome or Edge the connect panel has a **Browse local folder…** button,
and takes a folder dropped on it from the file manager: an OME-Zarr, zarr or
N5 directory on your machine opens with no server and no https, at
`http://localhost` as well as on the deployed site. The browser asks you once
to allow reading the folder (the File System Access API); nothing is
uploaded. The page reads the files itself and serves them to the viewer and
the models under its own `local/<key>/` URL, through the service worker.

The folder picked need not be the image's own: `src/local-folder/find-image.ts`
reads the folder's metadata files (never a chunk) and, when it is neither an
image (a group listing its levels) nor a single array, looks through the
folders under it, five deep at most, for the images. One is opened, at
`local/<key>/<path to it>/`; of several, the panel asks which; with none, it
says what to pick.

The page reloads once when a volume opens, and after a reload (or the next
day) Chrome has dropped its permission to read the folder, so the panel
shows an **Allow access to <folder>** button first; click it, and the viewer
comes back. Choosing "Allow on every visit" in Chrome's prompt skips this.
Firefox and Safari have no directory picker, so the button is not shown
there, and a link to the page with a local folder open works only in the
browser that picked the folder.

## Running the models over a region

The **Export** tab (browser mode only, `src/run-region/`) runs the served models
over a region and saves their predictions as OME-Zarr in a folder on your
machine. The docs' [browser page](https://janelia-cellmap.github.io/cellmap-flow/browser.html#running-the-models-over-a-region)
says how to use it, and `ARCHITECTURE.md` ("Run on a region") how it works.

## Finetuning in the browser

The Finetune tab works as it does on the server, with the browser in the
server's and MinIO's places. *Start painting* plans an annotation volume over the
open dataset on the grid the model's predictions are served on
(`src/finetune/volume.ts`, the port of `finetune/session/volume.py`: one chunk
per model output block, labels 0 unpainted, 1 background, 2 and up objects)
and writes its zarr v2 metadata into the paint store, IndexedDB
(`src/state/paint-store.ts`). The service worker serves the volume at
`paint/<volume>/…` under the page as an S3-compatible endpoint (GET, HEAD,
PUT, DELETE; `src/state/paint-route.ts`), and the paint layer added to the
viewer is Neuroglancer's writable zarr source on
`s3+https://<host>/<page>/paint/<volume>/annotation`, which PUTs each chunk
you paint there, as it PUTs to MinIO in server mode. Chunks are uncompressed,
so nothing decodes anything.

*Train* trains the model's head (`src/finetune/`): the last 1×1
convolution of the ONNX graph, found by walking back from the output
(`onnx-head.ts`), is given its input tensor as a second output
(`onnx-proto.ts` splices the graph at protobuf field level, no dependency),
the model runs once per painted chunk on the block the model stage would feed
it (`samples.ts`, through the volume's normalizers) for its logits and
features (`features.ts`), and the head's weights are trained from the model's
own on the painted voxels' features with Adam on a masked, class-balanced
loss (`head-trainer.ts`; the targets are the server's own,
`cellmap_flow/portable/targets.py` run in the page's Python by
`target-call.ts`): BCE-with-logits
by default, or the server's MSE on probabilities or margin loss; Dice, a
whole patch's overlap, needs the server. *Voxels per Step* is the head's
batch (the server's *Batch Size* counts patches). *Distillation Weight* λ
adds λ × the mean squared distance of the head's logits from the starting
head's, `W₀x + b₀` on the same cached features (`distillation.ts`, the
server's `distillation_loss`): over the painted chunks' unpainted voxels or
all of them (*Distillation Scope*), sampled to 32,768 voxels a run, or, once
good regions are marked, over their unpainted voxels instead, as the
server's anchors; 0.01 by default, the server form's. The teacher is the head
the job started from, on a Restart too, as on the server. *Mark as Good*
records a region where the viewer looks (one output block), kept in the
volume as `good_regions.json`, drawn as the `good_regions` layer
(`src/backend/routes/good-regions.ts`, `src/finetune/good-regions.ts`); a
region's block is run through the model even when nothing in it is painted,
and paint inside a region wins over it. The trained
weights are written back into a copy of the model's initializers, and the
result is an ordinary model entry (`src/models/finetuned.ts`, repo
`finetuned`, kept in IndexedDB with its bytes): served beside the base
when *Auto-serve* is on, listed on the Models tab, downloadable as `.onnx`
and publishable to Hugging Face (below).

The download (`GET /api/finetune/model/:name/download`,
`downloadableOnnx` in `src/backend/routes/finetune.ts`) writes the entry's
manifest into the model's `metadata_props` under `cellmap_flow.manifest`
(`withMetadata` in `src/finetune/onnx-proto.ts`: one field 14 appended, every
other byte as it was), so that the server's `type: onnx`
(`cellmap_flow/models/configs/onnx.py`) serves the file on its own; the
bytes kept in IndexedDB stay the ones the run wrote. *Export Config*
(`GET /api/export-config`, `src/backend/routes/config.ts`) writes the YAML
the [docs' YAML page](https://janelia-cellmap.github.io/cellmap-flow/yaml_config.html#onnx)
describes under `type: onnx`.
The job routes answer as the server's do (`src/backend/routes/finetune.ts`,
`finetune-jobs.ts`), so the tab's own job card, loss plot and log stream
follow the run unchanged. The 2D models can also train their whole network
(`src/finetune/full/`): the docs' [browser page](https://janelia-cellmap.github.io/cellmap-flow/browser.html#training-the-whole-network)
says what the user sees, and `ARCHITECTURE.md` how it works.

AI-assisted annotation (`src/ai-annotate/`, the port of
`cellmap_flow/ai_annotate/`) is in the tab too. Shift+G or *Annotate at View
Centre* reads one plane of raw EM around the point from the open volume
(`geometry.ts`, `plane.ts`), sends it from the page to a Gemini image model
(`gemini.ts`: Vertex AI with a project and an access token, the default, or
Google's Gemini API with an API key; `fake.ts` paints in the page, for trying it and for the
tests), turns the colour it painted into a mask (`mask.ts`) and, on *Accept*,
writes it into the paint store as an object per connected piece (by the
server's own Python, `cellmap_flow/portable/ai_annotate.py` and `fill.py`),
which the patch tools' *Undo* takes back. The routes
(`src/backend/routes/ai-annotate.ts`, `src/backend/ai-annotate-job.ts`) answer
the Python routes' JSON, so the dashboard's `ai-annotate.js` drives both
modes; the credentials pasted into the panel (`credentials.ts`) are used as
they are typed, kept in the page's memory only (never in storage, where a key
would be unencrypted), and reach the provider alone. The daily cap of 200 calls (`usage.ts`) and the audit log
(`audit.ts`: `ai_annotate_log.jsonl` in the volume, so it is in the paint's
zip) are the server's. `docs/ai_annotate.md` ("In the browser") says what the
user sees, and why the Gemini API's free tier is offered with a caveat.

The patch tools' *Label it* row works as on the server too
(`src/backend/routes/view-labels.ts`, the routes of `view_labels.py`, which
the dashboard's `label-it.js` drives in both modes): *Seed from Prediction*
copies a served model's prediction into the unpainted voxels of the patch on
screen, an id per object, *All Background* labels them 1, *Split Objects*
gives each connected object an id of its own, and *Undo* takes back the last
of those or of an accepted AI annotation (one stack, 10 deep). A seed reads
the model's own output, through its normalizers and none of its
postprocessors (`Inference.readOutput`: the model stage served beside the
layer, so the chunks already computed for the viewer are reused), placed on
the volume's grid and segmented by threshold and connected components by the
server's own Python (`cellmap_flow/portable/label_it.py`, in the page's
Pyodide worker), or, for an affinity model, by the mutex watershed
(`src/label-it/segment.ts`, on the segmenter the postprocessors already use,
checked against the Python on fixtures it writes,
`test/fixtures/make_label_it_fixtures.py`). The server's
distance watershed and a model's own instances are not offered: no model the
browser runs outputs a distance or instance ids.

## Publishing a model to Hugging Face

*Publish to Hugging Face*, on the Training Status card beside *Download
finetuned model* (`static/js/dashboard/finetune/publish.js`), uploads a
model finetuned in the browser, its last layer or its whole network, to a
repository of the user's own Hugging Face account, from the page itself
(`src/publish/`, on `@huggingface/hub`, loaded when first needed). The user
signs in with Hugging Face in a popup, or pastes an access token; the
repository is `<user>/<model name>` unless another is typed (theirs or one of
their organizations'); a new repository is **public unless *Private* is
ticked**, and one that exists already gets the files as a new commit. One
commit uploads:

```
README.md                  the model card: what it predicts, at what voxel sizes, what it was finetuned
                           from and how, and how to open it (src/publish/model.ts modelCard)
<model>/manifest.json      the model's own manifest (the catalog entry's, its one variant as it is,
                           `source` and all: the Hugging Face file the bytes were made from, which a
                           finetune of the published model needs), with a
                           "published" block: its name, the ref it was finetuned from, head or full,
                           epochs, final loss, when it was trained and published, the app's version,
                           and the dataset's URL only when "Name the dataset's URL" is ticked
<model>/<model>.onnx       the bytes the browser serves for it
```

The answer gives the repository's page, the model's ref,
`<user>/<repo>/<model>` (which *Add a model* takes here and on the server, and
a link's `model=`), and two app links: *Try it in the browser*,
`<app>?model=<ref>`, which opens the app with the model chosen for any volume,
and *Open on this dataset*, `<app>?dataset=<raw>&model=<ref>`. The model card
always has the first, on the public app's address (`PUBLIC_APP`, never a
development server's), and the second only when the dataset's URL is named.
The record keeps where the model went (`FinetunedRecord.published`), so the
panel shows it after a reload.

The routes are `src/backend/routes/publish.ts`: `GET`/`POST
/api/huggingface/credentials` (who is signed in, a pasted token, sign out)
and `POST`/`GET /api/finetune/model/:name/publish` (start a publish, and
follow it: the upload is a job, polled, since tens of megabytes can outlast
the service worker's wait for an answer). They are in `cellmap_flow/schema.py`'s
table as the browser's, shaped so the server can answer them too.

The token lives in the page's memory only, as the AI panel's key does
(`src/ai-annotate/credentials.ts` says why): never in storage, a link, the
session or a log line, sent only to Hugging Face, and a reload asks again.
The service worker leaves requests with an `Authorization` header alone
(`src/sw.ts`), so its store, which keys by URL, never answers one token's
request with another's. Hugging Face's API (`huggingface.co`), its Xet
storage (`cas-server.xethub.hf.co`) and its S3 bucket answer the browser's
cross-origin preflights from `janelia-cellmap.github.io` (checked
2026-10-26 without a token; the upload itself needs one).

**An access token** (the fallback): at <https://huggingface.co/settings/tokens>,
*Create new token*, type *Write* (or *Fine-grained* with write access to
your repositories), copy the `hf_…` value and paste it into the panel's
*Access token* field.

**Sign in with Hugging Face** (`src/publish/oauth.ts`): OAuth with PKCE in a
popup, `oauth.html` beside the page (a build input in `vite.config.ts`), so
the app keeps its state. The popup goes to Hugging Face's authorize page
(`@huggingface/hub`'s `oauthLoginUrl`, its PKCE verifier and nonce kept in
the popup's sessionStorage, not the library's localStorage default), and on
the way back exchanges the code for the token itself (the library's
`oauthHandleRedirect` leaves out the client id, which a public client must
send), hands the token to the page over a `BroadcastChannel` named for that
tab, then closes. No OAuth app is registered on anyone's account: the client
id (`HF_OAUTH_CLIENT_ID`, `cellmap_flow/portable/publish.py`) is the URL of
the app's client metadata document,
`https://janelia-cellmap.github.io/cellmap-flow/app/.well-known/oauth-cimd`
([CIMD](https://huggingface.co/docs/hub/oauth#automated-oauth-app-creation)),
`web/.well-known/oauth-cimd`, which the Pages workflow publishes beside the
app; it names the app, says it has no secret and lists the redirect URLs:
`https://janelia-cellmap.github.io/cellmap-flow/app/oauth.html`,
`http://localhost/oauth.html` and `http://127.0.0.1/oauth.html`. Hugging
Face takes a loopback `http` redirect on any port with the path as listed,
which covers `npm run dev` and `vite preview` on any port; a page reached
any other way (a tunnel's host, a workstation's address) signs in with a
token instead. The scopes are `openid`, `profile` and `contribute-repos`
(`HF_OAUTH_SCOPES`): who the user is, and to make repositories and write to
those made through the app, no others (`write-repos` with `manage-repos`
would let the page publish into repositories made by hand too, and change or
delete any of the user's).

## Browser requirements

- **WebGPU.** Chrome or Edge (any current version), or Safari 26 and later.
  Firefox's WebGPU is behind a flag and not tested. Without WebGPU the page
  still works, on the CPU through WebAssembly: tens of seconds per chunk
  instead of well under one.
- **The URL must be `http://localhost:<port>/` or `https://`.** WebGPU is only
  available in a secure context, and onnxruntime-web does not fail without
  it: it silently falls back to WebAssembly, so the page runs about fifty
  times slower with no error to show for it. A VS Code tunnel host, a
  workstation's IP address or an `http://` hostname all lose WebGPU. When
  developing on a remote machine, forward the port and open `localhost`.
- **Memory.** The largest models' fp32 variants need about half a gigabyte of
  GPU memory for one chunk; the page picks a smaller variant (fp16, int8
  weights) when the adapter's limits call for it. A 2D model (one slice in,
  one out) runs at the block nearest 512 pixels a side rather than the
  largest that fits: the viewer shows nothing of a chunk until its whole
  block is done. Model files are 4–43 MB each and are kept in IndexedDB
  under their URL and ETag, because Hugging Face rate-limits anonymous
  downloads; a model re-exported under the same file name is noticed by its
  ETag and downloaded again, and when Hugging Face cannot be reached the
  cached copy is served.
- **Cross-origin data.** The raw volume is fetched by the page, so its server
  must allow it with CORS (`Access-Control-Allow-Origin`). Public S3 and GCS
  buckets and GitHub Pages do; a plain http server on your machine may need a
  flag.
- **Data on a private network.** To Chrome, a host with a private address
  (`10.x`, `192.168.x`, a `.local` name) is on the user's *local network*,
  which a public site such as the deployed one may fetch from only with the
  user's permission (Chrome's Local Network Access). Chrome can ask for it
  when the page itself makes a request to such a host, and refuses one made
  by a service worker outright unless the permission was given before. So
  the service worker (`src/sw.ts`) leaves a volume's metadata requests, the
  first of any volume, to the page, as Neuroglancer's site reads a volume;
  on the deployed site a cellmap-vm1 volume had failed with "Failed to
  fetch" while Neuroglancer read it. When a fetch still gets no answer, the
  connect panel's error says what to do (`src/backend/routes/data.ts`). The
  permission is per site: in the site-information panel beside the address
  bar, or at `chrome://settings/content/localNetworkAccess`. A page on
  `http://localhost` is not a public site, so there is no such check there.

## Deployment

The site is published to GitHub Pages beside the Sphinx docs: the docs at
`https://janelia-cellmap.github.io/cellmap-flow/`, the dashboard at `/app/`
and its Neuroglancer build at `/app/ng/`, from one `gh-pages` branch that one
workflow, `.github/workflows/pages.yml`, builds and pushes on every push to
`main` that touches `web/`, the package, the docs or the README. It runs the
same steps as above (`fetch:chunkmirage`, `fetch-neuroglancer.sh`, `render`,
`build`) and copies `web/dist/` to the site's `app/`. Neuroglancer has to be
served from the same origin as the page because a service worker only sees
requests from pages on its own origin; that is why the site carries its own
build of the viewer rather than embedding neuroglancer-demo.appspot.com.

`vite.config.ts` builds with `base: "./"`, so the same build works under
`/app/` on Pages and at the root of a local preview (`npm run preview`). The
service worker keeps the fixed name `sw.js`, beside the page, because
chunkmirage's engine registers it by that name with scope `./`.

## Testing

```
cd web
npm run typecheck && npm test            # TypeScript, and the unit and parity suites (vitest)
E2E=1 npm run e2e                        # the browser tests: a public volume, a model, one chunk; then a paint,
                                         # a finetune of the model's head and the finetuned layer's first chunk
```

The parity suites check the TypeScript ports of the normalizers, postprocessors,
the finetune's target transforms and the `__CFLOW_ARGS__` codec against
fixtures that `test/fixtures/make_fixtures.py` writes from the Python classes;
regenerate them with that script (the pixi python) when the Python changes,
and `tests/web` (pytest) fails while they are stale. The ONNX head editing
and the trainer run against `test/fixtures/head.onnx`, a small graph shaped
like the exports' tails that `test/fixtures/make_onnx_fixture.py` writes.

The end-to-end tests run headless Chromium through Playwright (`npx playwright
install chromium` once; `CHROME_PATH=/path/to/chrome` uses a Chromium of your
own). By default they run on the WASM provider, since headless Chromium on
Linux leaves WebGPU off: about half a minute for the smoke test's first chunk,
and some minutes for the finetune test (`test/e2e/finetune.spec.ts`), which
drives the Finetune tab's routes as the tab does: a volume, a chunk painted
through the worker's paint route, a training job, the finetuned model served
and downloaded. On a Linux machine with a GPU and its Vulkan driver,
`E2E_WEBGPU=1` launches Chromium with the flags that give the page the GPU
(`WEBGPU_ARGS` in `playwright.config.ts`); without a Vulkan driver the page
gets SwiftShader, a CPU emulation, and the tests run no faster.

## Credits

The browser mode is a port of
[Marwan Zouinkhi](https://github.com/mzouink)'s serverless prototype of
cellmap-flow: the inference loop (normalize, one `session.run` at a time on
WebGPU with a WebAssembly fallback, postprocess; now two stages of
chunkmirage's engine, `src/infer/stages.ts`), the ports of the normalizers
and postprocessors and the local-directory store all come from it, as do the
ONNX exports on Hugging Face and their benchmarks. His commits are on this
branch; the remaining files of the prototype are in `legacy/` and are deleted
as each is ported.

The on-demand chunk engine (the OME-Zarr reader, each chunk's input box with
its padding, the per-stage cache, the demand queue, the chunk cache, the
service worker relay and the page's route table) is
[chunkmirage](https://github.com/JaneliaSciComp/chunkmirage)'s browser
engine, which `scripts/fetch-chunkmirage.sh` clones at the commit
`chunkmirage.lock` names; `ARCHITECTURE.md` says what is the engine's and
what is this app's.
