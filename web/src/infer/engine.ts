// The Inference of contracts.ts on chunkmirage's browser Engine: the raw
// volume opened as the engine view "raw", and one staged view per model and
// chain (Engine.serveStages), its stages the model and the postprocessors
// (stages.ts), the model run by chunkmirage's Onnx (onnxruntime-web on
// WebGPU, one pass at a time per session, WASM when the browser has no GPU).
// The engine brings the reader, the input box of each chunk with its padding,
// the demand queue (finest level first, chunks the viewer gave up on dropped
// unrun), the per-stage cache and the 256 MB chunk cache, the zarr v3
// metadata and the service worker relay; this file describes each view's
// grid, builds its stages and keeps the stats.
//
// A model's own output (readOutput, for the Finetune tab's Seed from
// Prediction) is a second staged view beside the layer's, the model stage
// alone, served under `<view>~output` once first asked for. It is the same
// stage object, so its outputs are the ones kept under the stage's key: a
// chunk the viewer had computed is read from the engine's staged cache, not
// run again. Its chunks are read as any client reads a view, over its URL
// through the service worker (the engine answers a page's requests by the
// route it registers there and has no other door to a chunk); they are
// whole chunks of uncompressed little-endian float32, channels first, as the
// view's zarr.json declares them.
//
// The raw volume's channel a layer reads is its chain's (ChannelSelector,
// norms.ts selectedChannel; channel 0 without one), read as chunkmirage's
// reader reads channels (channels.ts): a precomputed volume of several comes
// with all of them in every block, and the model stage takes its own
// (stages.ts modelInput); a zarr image's channel axis is pinned where the
// source is opened, so each channel past the first is a view of its own over
// the same source, opened the first time a layer or a read wants it
// (rawView). readRaw reads one channel either way.
//
// A run on a region (materialize, for src/run-region) writes the layer's own
// view over a box into a folder on this machine, or into memory for a zip:
// chunkmirage's Engine.materialize walks the box's chunks through the same
// stages, caches and demand queue the viewer's requests go through, and
// writes the OME-Zarr. Nothing of the walk or the zarr is here; this file
// names the view's one level and the format.
import { PORTABLE_MODULES } from "../../build/portable";
import { Engine } from "../../chunkmirage/web/engine/src/engine";
import { Onnx, type OnnxModel } from "../../chunkmirage/web/engine/src/onnx";
import type { Stage } from "../../chunkmirage/web/engine/src/stages";
import type { ViewInfo } from "../../chunkmirage/web/engine/src/types";
import type { Chain, DatasetInfo, GpuLimits, Inference, InferenceStats, ModelEntry, ModelRun, OutputActivation, RegionPlan, RegionStore, RegionWrite, RegionWritten, ServedModel, SessionStore } from "../contracts";
import { servingName, viewModelName, viewName } from "../shared/args";
import { modelInfo, networkActivation } from "../shared/model-info";
import { type RawChannels, rawChannels } from "./channels";
import { chooseRawLevel, datasetInfoFrom, effectiveOutputVoxelSize, geometryOf, outputLevel, outputShape } from "./geometry";
import { missingChannel, selectedChannel, validateNormalizers } from "./norms";
import { boxFromChunks } from "./output";
import { buildPostprocessors, isSegmentation, outputChannels, outputDtype, validatePostprocessors } from "./post";
import { type ModelOutput, modelStage, modelStageKey, postprocessStage, postprocessStageKey } from "./stages";

/** What runs the models: chunkmirage's Onnx, or anything of its shape (a
 * test's fake): sessions built on first use and shared by the views using
 * them, one forward pass at a time per session. */
export type ModelRunner = Pick<Onnx, "run" | "retain" | "release" | "reset" | "limits" | "device" | "provider">;

/** The engine view the raw volume is opened as: what the model stages read. */
const RAW_VIEW = "raw";
/** Its chunk shape is metadata for a view we never serve (the viewer reads the
 * raw volume from its own URL); the Engine wants one all the same. */
const RAW_CHUNK = [64, 64, 64];

/** A model file's identity: the key its onnxruntime session is kept under,
 * one per file, shared by the layers using it. */
function sessionKey(entry: ModelEntry): string {
  return `${entry.id}/${entry.variant.file}`;
}

/** The suffix of the view a served model's own output is read from (readOutput). */
const OUTPUT_SUFFIX = "~output";

/** A served model's own output, as the view readOutput reads: its name,
 * its ViewInfo and chunk (the layer's, in float32 with the model's
 * channels), the model stage and the raw view it reads (rawView), the
 * level's shape, and whether the engine serves it yet. */
interface OutputView {
  name: string;
  info: ViewInfo;
  chunk: number[];
  stage: Stage;
  from: string;
  channels: number;
  hasChannel: boolean;
  levelShape: number[];
  registered: boolean;
}

export class InferenceEngine implements Inference {
  readonly stats: InferenceStats = { provider: null, device: null, blocks: 0, inflight: 0, lastMs: null, avgMs: null, status: "idle" };
  private listeners = new Set<(stats: InferenceStats) => void>();
  private engine: Engine | null = null;
  private info: DatasetInfo | null = null;
  /** How the reader reads the dataset's channels (channels.ts). */
  private channels: RawChannels | null = null;
  /** The raw view each channel is read from, by channel (rawView). */
  private channelViews = new Map<number, Promise<string>>();
  private servedList: ServedModel[] = [];
  /** How many times each view name has been served on this engine (servingName). */
  private servings = new Map<string, number>();
  /** The views of chains no layer shows any more (ServedModel.park), still
   * served while their model is, by their viewName, with what unserves each. */
  private parked = new Map<string, { served: ServedModel; unserve: () => void }>();
  /** The output view of each served model, by the served view's name. */
  private outputs = new Map<string, OutputView>();
  private runner: ModelRunner;
  private announcedFirst = false;
  private totalMs = 0;
  private lastFailure: string | null = null;
  /** The engine's failure last looked at (engineChanged): it makes a new
   * object for each chunk that fails. */
  private seenFailure: { view: string; message: string } | null = null;
  /** How each served model's passes are going, by ModelEntry.id (modelRun):
   * kept from its first pass until none of its views is shown. */
  private runs = new Map<string, Omit<ModelRun, "provider">>();

  /** `session` is the dashboard's session store: the engine keeps nothing in
   * it (what is served is re-served by the backend after a reload, through
   * serve()); it is here so the inference can read its settings later.
   * `runner` runs the models: chunkmirage's Onnx by default, what it says
   * about a session (built on WebGPU, or on WASM and why) in the log and on
   * the dashboard's status line. ORT's WebAssembly runtime comes from ./ort/
   * beside the page, where chunkmirage's Vite plugin puts it (vite.config.ts). */
  constructor(private opts: { session: SessionStore; log: (line: string) => void; runner?: ModelRunner }) {
    this.runner = opts.runner ?? new Onnx({ log: (line) => { opts.log(line); this.setStatus(line); } });
  }

  // ------------------------------------------------------------- the dataset

  /** The dataset opened last, or being opened: a second ask for it while it
   * opens (a route the dashboard asks as the session is restored) waits for
   * the one open rather than starting another engine. */
  private opening: { url: string; info: Promise<DatasetInfo> } | null = null;

  openDataset(url: string): Promise<DatasetInfo> {
    if (this.opening?.url !== url) {
      const info = this.open(url);
      this.opening = { url, info };
      info.catch(() => { if (this.opening?.info === info) this.opening = null; });
    }
    return this.opening.info;
  }

  private async open(url: string): Promise<DatasetInfo> {
    if (this.engine) {
      // Another URL: the served models were on the old dataset's grid, so
      // they go (the backend serves them again), and so does the engine, its
      // reader and its caches with it. A fresh one opens the new source and
      // serves under a new page id, so a viewer that cached chunks by URL
      // fetches afresh.
      this.opts.log(`the dataset changed to ${url}: starting a new engine for it`);
      for (const served of this.servedList.splice(0)) await served.dispose();
      this.engine.stop();
      this.engine = null;
      this.info = null;
      this.channels = null;
      this.channelViews.clear();
      this.servings.clear();
      this.parked.clear();
    }
    // start() registers the service worker (the one relay.ts registered, by
    // the same name) and opens the source with its reader worker. The raw
    // view has no ops and our views are computed here; Python (Pyodide with
    // numpy and cellmap_flow.portable, one worker) loads now, in the
    // background, for the calls python() makes (the rank's, the carry's), so
    // the first of them does not pay its start.
    const engine = new Engine(() => this.engineChanged());
    await engine.start({ [RAW_VIEW]: { source: url, chunk: RAW_CHUNK } }, (line) => this.setStatus(line), { python: "always", modules: PORTABLE_MODULES, workers: 1 });
    const source = engine.sources[RAW_VIEW];
    if (!source) throw new Error(`the engine opened ${url} but reports no source for it`);
    // Said when it is there, so a rank that waited can be told apart from a slow one.
    const pythonStarted = performance.now();
    engine.ready.then(() => this.opts.log(`Python loaded (Pyodide with numpy and cellmap_flow.portable, ${((performance.now() - pythonStarted) / 1000).toFixed(1)} s): the ranking's calls answer at once`), (e) => this.opts.log(`Python did not load: ${e instanceof Error ? e.message : String(e)}`));
    const channels = await rawChannels(url, source);
    this.engine = engine;
    this.channels = channels;
    this.info = datasetInfoFrom(url, source, channels);
    const finest = this.info.levels[0];
    const channelWords = channels.count > 1 ? `, ${channels.count} channels${channels.labels ? ` (${channels.labels.join(", ")})` : ""}` : "";
    this.opts.log(`opened ${url}: ${source.dtype}${channelWords}, ${source.levels.length} level(s), finest ${finest.shape.join("×")} voxels at ${finest.voxel.join("×")} nm`);
    this.setStatus("dataset open");
    return this.info;
  }

  dataset(): DatasetInfo | null { return this.info; }

  // ------------------------------------------------------------- the models

  async serve(entry: ModelEntry, chain: Chain, blob: string, modelBytes: () => Promise<ArrayBuffer>): Promise<ServedModel> {
    if (!this.engine || !this.info) throw new Error("open a dataset before serving a model");
    // A chain step the browser cannot run is refused here, before the layer
    // exists, rather than failing on every chunk.
    validateNormalizers(chain.input_norm);
    validatePostprocessors(chain.postprocess);
    // A chain this model was served through before (park: another chain
    // applied since) comes back as it was, under the URL it had: the viewer
    // shows what it kept of it and asks again for any chunks it cancelled.
    const named = viewName(entry.name, blob, entry.runVoxelSize);
    const parked = this.parked.get(named);
    if (parked) {
      this.parked.delete(named);
      if (sessionKey(parked.served.entry) === sessionKey(entry)) {
        this.runner.retain(sessionKey(entry));
        this.servedList.push(parked.served);
        return parked.served;
      }
      parked.unserve();  // another model file under that name: not this one's chain
    }
    // What its network ends in, before anything of the layer exists: the
    // layer's display range, the ranking's cut-offs and a seed's
    // probabilities read the class from its info. The engine and dataset are
    // read after it, so a dataset opened meanwhile is the one served on.
    const activation = await this.outputActivation(entry, modelBytes);
    const engine = this.engine, dataset = this.info;
    if (!engine || !dataset) throw new Error("open a dataset before serving a model");
    const from = await this.rawView(selectedChannel(chain.input_norm));

    const geometry = geometryOf(entry);
    const rawLevel = chooseRawLevel(dataset.levels, geometry.input_voxel_size);
    const raw = dataset.levels[rawLevel];  // in nm, for the geometry
    const sourceRaw = engine.sources[RAW_VIEW].levels[rawLevel];  // as the engine declares it, for the view
    const info = modelInfo(entry, activation);
    const effective = effectiveOutputVoxelSize(raw, geometry);
    if (effective) {
      // The level read is not at the model's voxel size: it is read as if it
      // were, and the output lies at its real size (outputLevel declares it
      // there; the viewer's transform from this field changes nothing then).
      info.effective_output_voxel_size = effective;
      this.opts.log(`${entry.name}: no raw level at ${geometry.input_voxel_size.join("×")} nm; reading level ${rawLevel} (${raw.voxel.join("×")} nm) as if it were, so the output really lies at ${effective.join("×")} nm`);
    }
    const channels = outputChannels(chain.postprocess, info.output_channels);
    const dtype = outputDtype(chain.postprocess, "float32", info.output_channels);
    const block = outputShape(geometry);
    const level = outputLevel(sourceRaw, geometry);
    // Unserved before on this engine (its model removed, then added back),
    // the view takes a new name, so the viewer fetches its chunks afresh.
    const servings = (this.servings.get(named) ?? 0) + 1;
    this.servings.set(named, servings);
    const view = servingName(named, servings);

    // One level at the output voxel size, as the Python server serves it, in
    // the source's units and axes (the engine reads the raw level at the
    // voxel size the source declares and grows the chunk by the ratio of the
    // two grids, so both must be in the same units). A channel axis is
    // declared through `added`: the engine puts it first in the array and the
    // chunk, so a chunk's bytes are the model's own [C, z, y, x]. `out` and
    // `added` are the last stage's (serveStages sets them); `halo`, `lead`
    // and `channels` are read only for views the Pyodide workers compute.
    const viewInfo: ViewInfo = {
      dtype, out: dtype, channels: 1, lead: 0, halo: [0, 0, 0],
      kind: isSegmentation(chain.postprocess) ? "label" : "image",
      axes: engine.sources[RAW_VIEW].axes.map((a) => ({ name: a.name, unit: a.unit })),
      levels: [level],
      added: info.has_channel ? [channels] : [],
    };
    // The model under a key that is its identity (one session per model
    // file, shared by the layers using it), its bytes from the catalog (so
    // its IndexedDB cache is used) when the first chunk needs them.
    const name = sessionKey(entry);
    const model: OnnxModel = {
      key: name,
      bytes: async () => {
        this.setStatus(`loading ${name}…`);
        const bytes = await modelBytes();
        this.setStatus(`${name}: building the session…`);
        return bytes;
      },
      input: entry.manifest.io?.input, output: entry.manifest.io?.output,
    };
    const modelKey = modelStageKey(entry, chain);
    // The steps once for this layer, as the server builds its PostprocessOp
    // once per layer: the merger's equivalences live across chunks and reach
    // the viewer through the listeners.
    const postprocessors = buildPostprocessors(chain.postprocess, {
      onEquivalences: (sets) => { for (const listener of this.equivalenceListeners) listener(view, sets); },
    });
    const stages = [
      modelStage({
        key: modelKey, geometry, rawShape: [...sourceRaw.shape], inputVoxelSize: [...sourceRaw.voxel], normalizers: chain.input_norm,
        channels: info.output_channels, hasChannel: info.has_channel,
        run: (data, dims) => this.run(entry.id, model, data, dims),
      }),
      postprocessStage({
        key: postprocessStageKey(modelKey, chain), geometry, steps: chain.postprocess, postprocessors,
        modelChannels: info.output_channels, hasChannel: info.has_channel,
      }),
    ];
    // The volume's edge repeated past it, as the Python server's
    // Pipeline(padding="edge"); the model stage pads its normalized block the
    // same way (stages.ts modelInput).
    engine.serveStages(view, viewInfo, block, from, stages, "edge");
    this.runner.retain(model.key);
    // The model's own output, for readOutput: served only once asked for.
    const output: OutputView = {
      name: `${view}${OUTPUT_SUFFIX}`,
      info: { ...viewInfo, dtype: "float32", out: "float32", kind: "image", added: info.has_channel ? [info.output_channels] : [] },
      chunk: block, stage: stages[0], from, channels: info.output_channels, hasChannel: info.has_channel, levelShape: [...level.shape], registered: false,
    };
    this.outputs.set(view, output);

    // The view's chunks go (viewers cache by URL, and an edit is a new
    // name); its stages' outputs stay in the engine's staged cache for a
    // view served again with a later stage changed.
    const unserve = () => {
      engine.unserve(view);
      if (this.outputs.get(view) === output) {
        if (output.registered) engine.unserve(output.name);
        this.outputs.delete(view);
      }
    };
    const served: ServedModel = {
      entry, view, url: `zarr3://${engine.url(view)}`, info,
      park: async () => {
        const i = this.servedList.indexOf(served);
        if (i < 0) return;
        this.servedList.splice(i, 1);
        this.parked.set(named, { served, unserve });
        await this.runner.release(model.key);
        this.dropParked(model.key);
      },
      dispose: async () => {
        const i = this.servedList.indexOf(served);
        if (i >= 0) this.servedList.splice(i, 1);
        const wasParked = this.parked.get(named)?.served === served;  // its session released when parked
        if (wasParked) this.parked.delete(named);
        unserve();
        if (!wasParked) await this.runner.release(model.key);
        this.dropParked(model.key);
        if (!this.servedList.some((s) => s.entry.id === entry.id)) this.runs.delete(entry.id);
      },
    };
    this.servedList.push(served);
    this.opts.log(`serving ${entry.name} (${entry.variant.variant}): ${block.join("×")} voxels per block at ${level.voxel.join("×")} ${viewInfo.axes[0]?.unit || "nm"}, ${channels} channel(s), ${dtype}, ${level.shape.join("×")} voxels in all`);
    return served;
  }

  served(): ServedModel[] { return [...this.servedList]; }

  /** Unserve the parked views of model file `key` once none of its views is
   * shown (its model removed, or replaced by another file under its name),
   * as a model server stops with its model, and every chain it served with
   * it: a finetuned model's name, and so its views' names, can come back
   * later for other weights. */
  private dropParked(key: string) {
    if (this.servedList.some((s) => sessionKey(s.entry) === key)) return;
    for (const [named, { served, unserve }] of this.parked) {
      if (sessionKey(served.entry) !== key) continue;
      this.parked.delete(named);
      unserve();
    }
  }

  /** What each model file's network ends in, by its session key (sessionKey):
   * read once, by the first serve or the start that asks before it. */
  private activations = new Map<string, Promise<OutputActivation | null>>();

  /** What `entry`'s network ends in (shared/model-info.ts
   * networkActivation), read from its bytes the first time it is asked for
   * its file: a finetuned model's are its own, its head or whole network as
   * trained here. Said in the log once, with what is read when the graph
   * does not say. A read that fails (the bytes, the Python) is said and not
   * kept, so the next serve tries again; the serve goes on with the
   * manifest's text meanwhile. */
  outputActivation(entry: ModelEntry, modelBytes: () => Promise<ArrayBuffer>): Promise<OutputActivation | null> {
    const key = sessionKey(entry);
    const known = this.activations.get(key);
    if (known) return known;
    const reading = (async () => {
      this.setStatus(`loading ${key}…`);
      const activation = await networkActivation(await modelBytes(), entry.manifest.io?.output, this);
      const said = activation
        ? `its network ends in a ${activation.op}, so its output is ${activation.output_class}`
        : `its network's last op does not say what its output is; read from its manifest instead: ${entry.manifest.output || "not stated"}`;
      this.setStatus(`${key}: ${said}`);
      this.opts.log(`${entry.name}: ${said}`);
      return activation;
    })().catch((e: unknown) => {
      this.activations.delete(key);
      this.opts.log(`${entry.name}: what its network ends in was not read (${e instanceof Error ? e.message : String(e)}); read from its manifest instead: ${entry.manifest.output || "not stated"}`);
      return null;
    });
    this.activations.set(key, reading);
    return reading;
  }

  /** Voxels [lo, hi) of channel `channel` of raw level `level`, as the
   * engine's reader reads them for a stage's input (Engine.read on the
   * channel's raw view): what the finetune's samples are cut from. The box
   * must lie within the level. */
  async readRaw(level: number, lo: number[], hi: number[], channel: number): Promise<ArrayBuffer> {
    const engine = this.engine, info = this.info;
    if (!engine || !info) throw new Error("open a dataset before reading it");
    if (level < 0 || level >= info.levels.length) throw new Error(`the dataset has no level ${level}`);
    const bytes = await engine.read(await this.rawView(channel), level, lo, hi);
    if (this.channels?.axis || info.channels === 1) return bytes;
    // The reader read every channel, one after another: the one asked for.
    const each = bytes.byteLength / info.channels;
    return bytes.slice(channel * each, (channel + 1) * each);
  }

  /** The engine view channel `channel` of the raw volume is read from: the
   * raw view for a volume of one (whatever the pick, as the server reads an
   * array without a channel axis: io/raw.py channel_select), for one whose
   * reader reads its channels together (each block holds them all: the
   * model stage and readRaw take the one wanted) and for the first of a zarr
   * channel axis (the raw view was opened with no `select`, at index 0 of
   * it); else a view of the same source with the axis pinned to the channel
   * (chunkmirage's `select`), added the first time it is asked for. A
   * channel past the volume's channels is refused. */
  private rawView(channel: number): Promise<string> {
    const engine = this.engine, info = this.info, axis = this.channels?.axis;
    if (!engine || !info) return Promise.reject(new Error("open a dataset before reading it"));
    const missing = missingChannel(channel, info.channels);
    if (missing) return Promise.reject(new Error(missing));
    if (!axis || channel === 0) return Promise.resolve(RAW_VIEW);
    let view = this.channelViews.get(channel);
    if (!view) {
      const name = `${RAW_VIEW}~c${channel}`;
      view = engine.add({ [name]: { source: info.url, chunk: RAW_CHUNK, select: { [axis]: channel } } }).then(() => name);
      view.catch(() => this.channelViews.delete(channel));  // a failed open is tried again next time
      this.channelViews.set(channel, view);
    }
    return view;
  }

  /** The served model `view` over voxels [lo, hi) of its level, written into
   * `store` (contracts.ts; Run on a region): chunkmirage's
   * Engine.materialize on the layer's own view, at its one level (a model
   * is served at a single level, index 0), so the zarr holds what the
   * viewer shows, its postprocessors applied, from the same stages and
   * caches. The array is exactly the box (extent "box": hi − lo voxels,
   * placed by its OME translation, the box's chunks stitched from the
   * served ones and the last ones cut at the box's far edge), not the
   * level's whole shape. Written as zarr v2 with OME-Zarr 0.4 metadata,
   * which zarr-python 2 and funlib.persistence (what the server's blockwise
   * runs write with) read, empty chunks skipped, and gzip-compressed unless
   * the run asks for none (a reader without gzip, Fiji's): spelled out here
   * because they are what a copy to the cluster relies on. */
  materialize(view: string, store: RegionStore, options: RegionWrite): Promise<RegionWritten> {
    const engine = this.engine, output = this.outputs.get(view);
    if (!engine || !output) return Promise.reject(new Error(`${viewModelName(view)} is not served`));
    const { lo, hi } = options;
    if (lo.length !== 3 || hi.length !== 3 || lo.some((l, a) => !Number.isInteger(l) || !Number.isInteger(hi[a]) || l < 0 || hi[a] > output.levelShape[a] || hi[a] <= l)) {
      return Promise.reject(new Error(`the box ${lo.join(",")}..${hi.join(",")} is not within the model's ${output.levelShape.join("×")} output voxels`));
    }
    return engine.materialize(view, store, {
      level: 0, lo, hi, extent: "box", format: "zarr2", compression: options.compression === undefined ? "gzip" : options.compression, skipEmpty: true,
      attributes: options.attributes, signal: options.signal, onProgress: options.onProgress,
    });
  }

  /** What materialize would hold over the same box (contracts.ts): the
   * engine's materializePlan, asked as materialize asks, so its peak is the
   * run's. Nothing is computed. */
  async materializePlan(view: string, box: { lo: number[]; hi: number[] }): Promise<RegionPlan> {
    const engine = this.engine;
    if (!engine || !this.outputs.get(view)) throw new Error(`${viewModelName(view)} is not served`);
    const p = await engine.materializePlan(view, { level: 0, lo: box.lo, hi: box.hi, extent: "box", format: "zarr2" });
    return { peakBytes: p.peakBytes, split: p.split };
  }

  /** The served model `view`'s own output over voxels [lo, hi) of its level
   * (contracts.ts), from its output view (see the top of this file): the
   * chunks the box touches fetched at once, each placed in the box
   * (output.ts). The engine's demand queue runs the ones not yet computed. */
  async readOutput(view: string, lo: number[], hi: number[]): Promise<{ data: Float32Array; shape: number[] }> {
    const engine = this.engine, output = this.outputs.get(view);
    if (!engine || !output) throw new Error(`${viewModelName(view)} is not served`);
    if (lo.length !== 3 || hi.length !== 3 || lo.some((l, a) => !Number.isInteger(l) || l < 0 || hi[a] > output.levelShape[a] || hi[a] <= l)) {
      throw new Error(`the box ${lo.join(",")}..${hi.join(",")} is not within the model's ${output.levelShape.join("×")} output voxels`);
    }
    if (!output.registered) {
      engine.serveStages(output.name, output.info, output.chunk, output.from, [output.stage], "edge");
      output.registered = true;
    }
    const base = engine.url(output.name);
    return boxFromChunks(lo, hi, output.chunk, output.channels, async (index) => {
      // Level 0, the default chunk key encoding: c/<channel chunk>/z/y/x.
      const response = await fetch(`${base}0/c/${output.hasChannel ? "0/" : ""}${index.join("/")}`);
      if (!response.ok) throw new Error(`chunk ${index.join(",")} of the model's output: HTTP ${response.status} ${(await response.text()).slice(0, 200)}`);
      return new Float32Array(await response.arrayBuffer());
    });
  }

  /** A function of cellmap_flow.portable (contracts.ts): chunkmirage's
   * `Engine.call` by module path, in the worker openDataset started. */
  python<T>(fn: string, args: Record<string, unknown>, arrays: ArrayBuffer[] = []): Promise<T> {
    if (!this.engine) return Promise.reject(new Error("open a dataset before calling its Python"));
    return this.engine.call<T>(fn, args, arrays);
  }

  private readonly equivalenceListeners = new Set<(view: string, sets: string[][]) => void>();

  onEquivalences(listener: (view: string, sets: string[][]) => void): () => void {
    this.equivalenceListeners.add(listener);
    return () => { this.equivalenceListeners.delete(listener); };
  }

  /** The forward pass for the model stage: the runner's, with the stats
   * kept here (blocks, the pass's time, the provider) and how the passes of
   * the model `id` are going (modelRun). The first pass of a model includes
   * its bytes read and its session built; one that fails there, or in the
   * pass, is that model's error until a pass of it succeeds. */
  private async run(id: string, model: OnnxModel, data: Float32Array, dims: number[]): Promise<ModelOutput> {
    if (!this.announcedFirst) {
      this.announcedFirst = true;
      this.opts.log("first inference: compiling GPU kernels, the first block takes a few seconds");
    }
    const mine = this.runOf(id);
    mine.inflight++;
    this.stats.inflight++;
    this.notify();
    try {
      const out = await this.runner.run(model, data, dims);
      mine.blocks++;
      mine.error = null;
      this.stats.blocks++;
      this.stats.lastMs = out.ms;
      this.totalMs += out.ms;
      this.stats.avgMs = this.totalMs / this.stats.blocks;
      this.stats.provider = this.runner.provider;
      if (this.stats.blocks === 1 || this.stats.blocks % 10 === 0) {
        this.setStatus(`running · ${this.stats.blocks} block(s) done · last ${Math.round(out.ms)} ms`);
      }
      return out;
    } catch (e) {
      mine.error = e instanceof Error ? e.message : String(e);
      throw e;
    } finally {
      mine.inflight--;
      this.stats.inflight--;
      this.notify();
    }
  }

  /** The record of model `id`'s passes, started when first asked for. */
  private runOf(id: string): Omit<ModelRun, "provider"> {
    let run = this.runs.get(id);
    if (!run) this.runs.set(id, run = { inflight: 0, blocks: 0, error: null });
    return run;
  }

  /** How the passes of model `id` are going (contracts.ts ModelRun). Where
   * they run is the runner's word once it has built a session; before that,
   * a page the browser offers no WebGPU (navigator.gpu: not there on a page
   * that is neither at localhost nor on https, nor in a browser without
   * WebGPU) can only get the CPU, which is said at once rather than after
   * the first, slow, block. */
  modelRun(id: string): ModelRun {
    const noWebGpu = typeof navigator === "undefined" || !navigator.gpu;
    return { ...(this.runs.get(id) ?? { inflight: 0, blocks: 0, error: null }), provider: this.runner.provider ?? (noWebGpu ? "wasm" : null) };
  }

  // ------------------------------------------------------------- the device

  async gpuLimits(): Promise<GpuLimits> {
    const limits = await this.runner.limits();
    if (this.stats.device === null) {
      this.stats.device = await this.runner.device();
      this.notify();
    }
    return limits;
  }

  async reset(): Promise<void> {
    await this.runner.reset();
    this.announcedFirst = false;
    this.setStatus("reset: sessions released; the next block builds them again");
    this.opts.log("inference reset");
  }

  // ------------------------------------------------------------- the stats

  onStats(listener: (stats: InferenceStats) => void): () => void {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }

  private setStatus(line: string) {
    this.stats.status = line;
    this.notify();
  }

  private notify() {
    for (const listener of this.listeners) listener(this.stats);
  }

  /** The Engine's onChange: its counts moved, and maybe a chunk failed. A
   * chunk that failed is its model's error (modelRun) whatever stage it
   * failed in (the raw volume's read, a postprocessing step), not only the
   * forward pass. */
  private engineChanged() {
    const failure = this.engine?.failure;
    if (failure && failure !== this.seenFailure) {
      this.seenFailure = failure;
      const view = failure.view.endsWith(OUTPUT_SUFFIX) ? failure.view.slice(0, -OUTPUT_SUFFIX.length) : failure.view;
      const served = this.servedList.find((s) => s.view === view) ?? [...this.parked.values()].find((p) => p.served.view === view)?.served;
      if (served) this.runOf(served.entry.id).error = failure.message;
    }
    if (failure && failure.message !== this.lastFailure) {
      this.lastFailure = failure.message;
      this.opts.log(`a chunk of ${viewModelName(failure.view)} failed: ${failure.message}`);
    }
    this.notify();
  }
}
