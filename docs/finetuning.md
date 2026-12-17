# Finetuning Guide

This guide walks through the full finetuning workflow in CellMap-Flow: loading data, creating annotations, and training a finetuned model — all from the dashboard.

## Installation

Finetuning needs an editable checkout, not the PyPI release — the dependency
set is not installable from PyPI alone (see the notes below). So start by
cloning the repository:

```bash
git clone https://github.com/janelia-cellmap/cellmap-flow.git
cd cellmap-flow
```

Everything after this assumes you are in that directory; the `.` in the
install command below refers to the checkout.

```bash
mamba create -n cellmap-flow-finetune python=3.11 minio-server minio-client -c conda-forge -y
mamba activate cellmap-flow-finetune
pip install git+https://github.com/google/neuroglancer@78255dd0457c4e5f4ba1c9bfc1b116aefc4dab01
pip install -e ".[finetune]"
```

### What these install, and why they are not just `pip install cellmap-flow`

- **MinIO** (server + client) — a local S3-compatible server that serves
  annotation zarr files to Neuroglancer for painting. Conda-forge only:
  upstream stopped publishing prebuilt community server binaries, so
  `dl.min.io` returns `410 Gone` and the GitHub releases carry no server
  assets. Conda-forge still builds it from source.
- **Neuroglancer** (a commit of its `master`) — has the voxel-level painting
  tools and the S3 write support they depend on. They were merged into
  Neuroglancer in November 2026 but are in no release yet, so the copy on
  PyPI (2.41.2) has neither. The commit keeps that version number, so a
  version check cannot tell them apart; if painting tools are missing from
  the Draw tab, you have the PyPI build. Installing it builds it, which needs
  Node.js and a C++ compiler.
- **LoRA/PEFT dependencies** — for parameter-efficient finetuning.

Until a release has the tools, it has to be installed as a separate step rather than being listed in
`pyproject.toml`'s `[project.optional-dependencies]`, because a PEP 508 direct
git reference there would make the published PyPI package unuploadable.

## 1. Launch the Dashboard

Start by loading your data and model with a YAML configuration file:

```bash
cellmap_flow yaml my_yamls/jrc_c-elegans-bw-1_affinities.yaml
```

This starts the dashboard with your dataset and model loaded into the Neuroglancer viewer.

## 2. Start painting

Open the **Finetune** tab. It is one pane, in the order of the work, and it shows what the moment takes: before there is paint, the model and **Start painting**; once there is a paint layer, the brush strip (which stays at the top of the panel as you scroll) and *Fill in this view*; then **Rank models** (optional) and **Train**, with a job's status and logs inside it once one exists; then the tab's *Log*. *Manage paint*, closed at the foot of Paint, has what is done to the paint as a whole: another layer, earlier paint, saving it. Each is a box that folds from its heading, numbered in order.

Click **Start painting**. That is all it takes to begin:

- **Model** is the model to finetune; it is already picked when one is running.
- **Save paint to**, above the button, is the folder the paint and the finetuned models go to: the folder you used last, or the first time `~/cellmap_flow_finetune`. The training job reads it, so it has to be on a file system the cluster sees.
- **or continue earlier paint** opens the list of earlier sessions instead (see below).
- The click makes an empty annotation volume over the whole dataset (a sparse zarr, where each chunk maps to one training sample), starts a MinIO server to serve it to Neuroglancer, adds it to the viewer as the layer `annotation_vol-XXXX`, and readies the brush on **Object**. **Start painting** then makes way for the brush strip; *More* has **New empty paint layer** for another.

Its labels are uint8 (ids up to 255), or uint16 (up to 65,535) for an instance model (affinities, Cellpose), whose seeds can hold hundreds of objects. A volume made before keeps its type: make a new one if a seed says its objects do not fit.

You can paint before choosing a model. With no model loaded, a **Voxel size (nm)** field appears under **Start painting**. It offers the raw's pyramid levels, and you can type any other size, as one number or as z, y, x. Left blank, it uses the level the viewer is showing when you click. The volume then lies on the raw's own grid at that size, in chunks of 64 voxels a side, with uint8 labels and no model recorded. **Seed from Prediction** and **Fit to Paint** work on it with the model picked in *Prediction from* (or the only one running). A training job on such a volume is refused, because no model's grid matches it. Instead, open **Rank models**, rank the models on your paint (only the running ones start ticked), and click **Use this model** on the one you want to finetune. That copies the paint onto the model's grid in a new volume, and you train on that volume as usual.

### Resume an existing volume

If you already have a prior annotation session:

1. Set **Keep the paint in** to the root directory where you want the resumed session to be created.
2. Open **Manage paint**, in Paint, and click **Resume Existing Volume**.
3. In the modal, scan the directory containing existing timestamped finetuning sessions.
4. Select a session and click **Load Selected**.

This copies the chosen session's volume, the one it trains on, and its good regions into a new session directory, rather than editing the original in place; the session's other volumes stay behind. Each session is listed with that volume's painted chunks and the model it is for. The copied session records its source in `loaded_from.json`.

### Use existing annotations

If you already have labels for parts of the dataset, such as annotators' crops, you can train on them instead of, or together with, paint. This is in the dashboard only: the browser app keeps its paint in the browser and cannot read label volumes from the cluster's disks.

1. Click **Use existing annotations instead**, under **Start painting** (once there is paint: **Manage paint**, then **Use existing annotations**).
2. For each crop, fill in:
   - **Label volume**: the full path of the folder that holds the labels, a zarr or N5 volume of whole numbers. It has to lie over the dataset that is open; where it lies and its voxel size are read from its own metadata. Labels kept as Amira or TIFF files have to be saved as zarr first.
   - **Object labels**: the numbers that mark the structure you want the model to find, such as `3` or `3, 4`. Blank means every number except 0.
   - **Background labels** (optional): the numbers that mark what is not the structure, such as other organelles.
   - **Everything else in the crop is**: *background*, when the whole crop was labelled, or *not annotated*, when only parts of it were (those voxels are then left out of training).
   - **Give each separate object its own id**: tick it for a model that tells objects apart (affinities, Cellpose) when the crop marks all objects with one number.
3. **+ Add another crop** adds a crop; **Import** copies them into the paint.

The dialog then says how many voxels of object and of background were imported, and for a crop that could not be imported, what is wrong with it and what to do. Nothing is made or changed when a path is wrong. The labels are now in the paint layer, shown with a box around each crop: fix them with the brush, paint more, and **Train** as usual. The crops themselves are not changed.

For many crops, the same list can be kept in a YAML file and imported under **Import from a YAML file instead**:

```yaml
crops:
  - path: /path/to/crop_1.zarr/labels
    fg_ids: [3]        # object labels
    bg_ids: [1, 2]     # background labels
    mode: sparse       # everything else: sparse = not annotated, dense = background (the default)
  - path: /path/to/crop_2.zarr/labels
    fg_ids: [3]
    connected_components: true   # each separate object its own id
```

### Save annotations to disk

While you are painting in Neuroglancer, edits are served through MinIO. They are copied to the folder by themselves, every 30 seconds and when you click **Train**. **Save paint now**, under *Manage paint*, copies them at once, say before you close the dashboard.

Painted regions are also shown in the viewer as bounding boxes through the `annotated_regions` layer.


## 3. Paint

Hold **Ctrl** and drag in the viewer to paint. **Ctrl+Shift+drag** erases, and so does the brush with **Erase** picked. **Fill region**, under **Tool**, fills an enclosed region on a Ctrl+click instead (with the brush, Ctrl+right-click does the same).

What the brush paints is chosen with the buttons of the brush strip:

- **Object**: the structure you want the model to find.
- **Background**: what is not the structure. The model needs both, and a few strokes of each are enough to start.
- **Erase**: takes paint away.

Under them, **Paint value** is what the brush paints: 0 erases, 1 is background, and 2 and up are objects, the last of which *Object* paints. Most models read every object as the structure, so leave it at 2. A model that tells objects apart (affinities, Cellpose) needs an id for each object, and two objects that touch need two ids: step the field up for a separate object, and back to an id to go on with an object painted before.

Then the brush itself: its **Tool** (*Brush: disk* paints in the slice on screen, *Brush: sphere* through the slices around it too, *Fill region* fills on a Ctrl+click), its **Size** (the radius in voxels; for *Fill region*, **Max voxels**, the most one fill may fill), and **Undo** and **Redo**. A button stays lit while its tool is armed in the viewer: when the viewer drops the brush (it does when a layer is added), the button goes out, and a click arms it again.

The lit button is what the brush paints now; the line under the buttons says it too. What you leave unpainted is ignored in training. Paint in as many places as you like across the dataset: only chunks with paint are used.

Each button sets the layer's paint value and arms Neuroglancer's own brush (or flood fill) by the key it is bound to, as Shift+A and Shift+F do; nothing is bound twice. So so there is no paint value to remember, no key to press, and no "Are you sure you want to write to ...?" to answer. If the brush stops painting, click the button again: the viewer builds its layers anew whenever one is added or changed (a model started, a finetuned model's layer arriving), and that drops the brush.

### In Neuroglancer itself

The buttons are a shortcut to what the layer's **Draw** tab in the viewer has, and everything there works as before:

- The layer is selected with its panel open on the Draw tab. (To come back to it later, right-click it in the layer list.)
- **A** is bound to the brush and **F** to flood fill; **Shift + the letter** arms one. To bind another tool (e.g. the value picker), click the small box next to its name and press the letter you want.
- **Paint Value** is what the buttons set: **1** is background, **2** and up are objects (an id each), and **0** is unannotated, which is what erasing leaves. Brush size and shape, **Undo** and **Redo** are there too.
- Armed by its key rather than by a button, the brush asks once whether to write to the volume, and drops the stroke that asked.

### How the labels are read

- A model with one target (a semantic model) reads **1** as background and every id from **2** up as the structure.
- For **affinities models**, paint each object with its own id (step *Paint value* up for each). The finetuning pipeline converts these instance ids into affinity targets using the offsets defined in the model script.
- For **Cellpose models**, paint each cell (or mitochondrion, nucleus...) with its own id, whole within the slice you paint it in, and background too. The pipeline turns them into the flows Cellpose predicts (see [Cellpose models](#cellpose-models)).
- **0**, unpainted, is excluded from the loss during training.

The patch tools below (*Label it*, *AI-assisted annotation*, *Good regions*) are under the brush, in **Fill in this view**, closed until you open it; each of the three is a closed section inside.

### Label the patch on screen in one click

The **Fill in this view** panel acts on a box centred where the viewer looks: one model output patch, unless *Box (voxels)* under *Seed, split and box settings* says otherwise, or with *Field of view* ticked, what the viewer's panel shows. Every button fills or changes only that box, keeps what you painted, and re-reads the paint layer afterwards.

- **Seed from Prediction** copies the prediction of the model picked in *Prediction from* (default: the volume model's latest finetune, else that model) into the unpainted voxels: an id per object (2 and up), background 1. Then fix it with the brush; that is much quicker than painting objects from nothing. An object you already painted part of keeps your id.
- **Fit to Paint** scores the model picked in *Prediction from* on what you have painted and sets the threshold that fits your paint best, and the input window when stretching the raw fits it clearly better (see [Rank models](#which-model-to-start-from)). A line under it says what it set. Nothing is painted, and no volume is made.
- **All Background** labels every unpainted voxel 1, for a region of false positives.
- **Split Objects** gives each connected object an id of its own. To split a merge, paint a background wall through it in every slice it spans (in one slice with *Per z slice*). A stroke joining two objects merges them.
- **Undo** takes back the last of these (up to 10), except voxels painted since.

How a seed makes objects of the prediction is its **Method**, under *Seed, split and box settings*. Only the methods that fit the chosen model's output are listed, picked from what the model outputs, not from its name. The best fit comes first, and a method you pick is kept whenever the model offers it:

| Method | Offered for | What it does |
|---|---|---|
| **Model's instances** | a server that serves integer labels (Cellpose with `output: masks`) | The model's own ids, one object each, numbered afresh. An id repeated in another server chunk is another object, since Cellpose numbers each chunk from 1. |
| **Mutex watershed** | affinity models (offsets in the script, or `_aff` channels) | Reads the offset channels. Neighbours join where the affinity is over the threshold and stay apart where it is under, so touching objects split. A fragment whose mean affinity is under the threshold is background. A channel whose offset reaches past the patch (a 2D model's z channel on one slice) counts for neither. With the threshold a ranking fitted (*set by ranking*), the objects are cut where the score read the model, as the Processing tab's affinity chain cuts the layer's. |
| **Distance watershed** | distance models (`distance` in the name) | Foreground is over the threshold. Objects grow from the distance's peaks (h-maxima 0.05 deep), so touching objects split where the distance dips between them. |
| **Threshold + components** | every model | Foreground is over the threshold, and each connected object gets an id. Touching objects stay one. This is the default when a request names no method. |

The other settings:

- **Box (voxels)** is the box every button covers: z, y, x annotation voxels, or one number for all three. Blank means one model output patch, whose size the field shows. Any size works, in z too, because the model still reads its whole input around the box; the box only picks which of its prediction to copy. A smaller box is less to check and fix (Cellpose's 8 × 512 × 512 patch can hold hundreds of objects), and the unpainted voxels around it are left out of training. *Mark as Good* still marks one whole patch.
- **Field of view** makes the box what the viewer's panel shows at the zoom you see, rather than a box around its centre: the panel's width and height, one slice deep at the slice on screen. *Box* then gives only the depth along the axis the panel looks along (one number is that depth). In the 4panel layout it is the top-left panel, the plane AI annotate reads ([Choosing the plane](ai_annotate.md#choosing-the-plane)); the 3d layout has no slice to take. One slice deep, *Split Objects* needs the wall in that slice only. The page cannot measure Neuroglancer's own panels, so the panel is the viewer frame's size less Neuroglancer's top row and the side panels its state shows open (the layer's Draw panel among them): when the layer chips wrap onto a second row, the box reaches a little below what you see. A view of more than 4,194,304 voxels (2048 × 2048) is refused, saying how far to zoom in: zoomed out past it the viewer shows a coarser level than the paint, so what is labelled cannot be checked voxel by voxel, and every button keeps two copies of the box for Undo. The buttons' titles and the log line say which box they used.
- **Threshold** is a probability whatever the model's activation: 0.5 is the model's own boundary (0.5 on [0, 1] output, 0 on tanh or unbounded output such as logits or signed distances). Higher keeps only confident voxels. The mutex watershed uses it as its bias. Model's instances ignores it. *set by ranking* beside it marks a threshold that Fit to Paint or *Use this model* set; typing another takes the mark away.
- **Min object** turns objects of fewer voxels into background.
- **Connectivity** (used by Seed and by Split Objects) sets which neighbours touch. *faces* (6 neighbours, the default) means a one-voxel background wall cuts an object. *+ edges* (18) and *all* (26) join voxels that touch along an edge or at a corner.
- **Per z slice** (used by threshold + components and by Split Objects) labels each z slice on its own in 2D, which suits objects annotated or segmented slice by slice.

On a uint16/uint32 volume for an instance target (affinities, Cellpose's flows), new ids count up past the patch's largest. Otherwise they reuse ids the patch does not hold, so a uint8 volume never runs out. The settings are kept in the browser. A patch over 128³ voxels is asked about first. Routes: `POST /api/finetune/view-labels/{seed,background,split,undo}` and `GET /api/finetune/view-labels/sources`, which lists the models and the methods each offers. The segmenters are in `cellmap_flow.post.segment`, which `LabelPostprocessor` (with the same `connectivity`, `min_size` and `per_slice` options) and `AffinityPostprocessor` also use.

The browser mode has the same panel ([In the browser](https://janelia-cellmap.github.io/cellmap-flow/browser.html)): a seed reads the prediction the page computes for the viewer, from any model served there, and offers *Threshold + components* and *Mutex watershed*; no browser model outputs a distance or instance ids.

### Ask an AI model to paint a plane

The **AI annotate** panel sends one 2D plane around the point under the mouse (**Shift+G**) to a hosted image model, which paints the structure you pick; you review it, then accept it into the volume or reject it, and **Undo** takes it back. It is off until you turn it on, and the plane leaves the cluster: see [AI-assisted annotation](ai_annotate.md) for setup and what is sent where.

## 4. Train

Open the **Train** step and click **Train**. It saves the paint, submits the training job to the GPU cluster, and shows the finetuned model as a new layer when it is done. The **Training Status** card appears under the button with the loss plot and the live log below it; if a job fails, the card says why. Once the finetuned model is served, the card also says how much of your paint the model found before training and how much it finds now (the same score **Rank** gives a model). That is the paint the model just learned from, so it tells you whether training took hold, not whether the model is right elsewhere: look at its layer away from your paint for that.

The defaults are a good start, and the line under the button says what they are ("20 epochs · rate 0.0001 · LoRA 64 · margin loss"). The first **Train** of a model opens the **Train settings** dialog to show them, with its own **Train** to go ahead; after that, Train, Train again and Shift+R start at once. **Settings**, beside the line, opens the dialog at any time, and *Don't show this before training* stops it opening by itself. The dialog shows the settings changed most; its **Advanced** switch shows the rest. They are described below.

### Rank models

A finetune has least to learn from the model that already gets most of your paint right, and that is not always the one the volume was made for. The Finetune tab's **Rank models**, an optional step between Paint and Train, ranks models by how well each one's prediction matches the volume's paint: open the step (it starts closed, and stays as you leave it), tick the models, press **Rank models**, and each is scored in turn and listed best first. The browser app ranks the same way, with the same code (`cellmap_flow/portable/rank.py`). Each row gives:

- **Match**, which ranks them: the share of painted objects the model calls object and the share of painted background it calls background, multiplied and square-rooted (their geometric mean). Each share is of its own class, so paint that is mostly background does not tilt it, and a model has to get both right: one that calls everything background matches 0%, and one that finds half the objects with the background all right matches 71%. Beside it are the two shares.
- **Threshold**: each model is scored at the threshold that fits your paint best, not only at its own boundary, probability 0.5. A model that sees the objects but calls a little too much or too little at 0.5 is then ranked as it would be once its threshold is set. The row gives that threshold as a probability, as *Seed from Prediction* takes it, with the match at 0.5 beside it when the two differ.
- **Input**: each model is read through its own input normalization: what it declares (an ONNX manifest's steps, or the `input_normalization` of a cellmap-models export's `metadata.json`), or, for a CellMap or DaCapo model that declares none, the CellMap convention, the raw's range mapped to -1 to 1; for any other model, the same -1 to 1 the Processing tab's advice assumes. When the session's input normalization (the Processing tab's) is something else, the model is scored through that too and the better is kept; the row's notes give what the other matched. Read through none, a model's score is noise: `fly_organelles_run07_432000`, ranked on raw 0 to 255, matched 51% with nucleus its best channel for paint of mitochondria. The row says which it was read through (*its own*, *CellMap convention*, *assumed [−1, 1]* or *yours*) and its steps. Then, raw that spans only a few grey levels (`jrc_jurkat-1`'s about 20 of 0 to 255) looks almost flat to a model through its usual normalizer. Where the raw under your paint spans less than a quarter of the MinMax normalizer's range, the model is scored again with the normalizer stretched to that raw (its 1st to 99th percentiles, so those grey levels become 0 to 1), and the stretch is kept when it matches at least 3 points better, with the match unstretched beside it.

A model is scored on what its own finetune would train on: a nucleus or mitochondria model on its channel (the best-matching one of several), an affinity model on the pairs of painted neighbours, the same object or not. Its prediction is read on the paint's grid, so a model at another voxel size is scored on the same paint, and rough strokes are forgiven: for a nucleus or mitochondria model, a painted voxel next to one painted the other class is not counted. With paint on one object, scores a few points apart are as good as tied, and the list says so; a little paint in two or three places ranks them more clearly.

The models are listed as the Models tab lists them, made of the same pieces: a section for each place they come from (on the server the running ones first, then each catalog group, Hugging Face, the BioImage Model Zoo, and the ones added by hand; in the browser the ones served, cellmap's, the ones added and your finetunes), with that tab's search bar and Refresh in the Hugging Face section and its search, *EM only*, *2D* and *3D* in the zoo's. A section not listed yet lists itself when opened, as on the Models tab. The ticks are the ranking's own: ticking a model here does not run it on Submit, and a ticked model stays in view whatever its section's search, so nothing is ranked unseen. A section's header says how many it has ticked, *Ticked only* shows just those, and *Tick all (shown)* ticks the models shown in the sections open. **Add a model** under the sections takes what the Models tab's does, but a Cellpose model, and adds it ticked without starting it, asking for its voxel size when nothing says it.

Only the running ones and the ones added by hand start ticked, in both modes. On the server a model that is not running is started on the cluster for its score, which waits for a GPU, and stopped after, so the Models tab is left as it was; in the browser it is downloaded and run for its score. Each is scored under at most 32 of the painted chunks, spread over the paint.

**Use this model** makes a ranked model the one to finetune: it is started as the Models tab's Add starts one, a volume is made for it in the same corrections folder (so the good regions stay), your paint is copied onto its grid, and its paint layer takes the old one's place. The old volume is retired, so the session has one volume, the new one: it is kept (on the server in `superseded/` in the corrections folder), but no longer listed, resumed, synced or drawn among the annotated regions. The input normalization the model was scored through becomes the session's before the model starts, so it is served through it (the raw is the dataset's, so every model reads it so); its postprocessing is set with it to show what was scored: the sigmoid its output needs (added for logits, taken away from an output that has one) and a threshold at the one fitted to your paint, unless the Processing tab has other steps, which are left as they are. For an affinity model that threshold is on each channel, the painted neighbours it calls joined, and its objects are one click away: the Processing tab offers, as an *Optional* line, the chain into a segmentation in the threshold's place (Sigmoid for logits, DefaultPostprocessor, AffinityPostprocessor), whose watershed joins neighbours above the same threshold (its `bias`, "joined above 0.076 (fitted to your paint)"), where without a ranking it joins them above 0.5. The best channel of a model of several becomes its *Channel* in the training form, and its layer shows that channel; and the threshold becomes *Seed from Prediction*'s, marked *set by ranking* beside the field; a line under the *Label it* buttons says what was set.

**Fit to Paint**, under *Seed, split and box settings*, does the same for the model you already seed from (*Prediction from*), with no new volume and nothing started: it scores that model on your paint as a ranking would, sets *Seed from Prediction*'s threshold to the one that fits best, the input normalization it was scored through when that is not the session's already, and its *Channel* when none is picked. Paint a few strokes of object and background, fit, then seed: the seed is cut where your paint says. It asks `POST /api/finetune/rank/score` for the model's row, then `POST /api/finetune/rank/input-norm` with the row's `input_norm` when it is another.

### Training configuration options

| Parameter | Description |
|---|---|
| **Channel** | Shown for a model with several output channels that trains one at a time (not an affinity or Cellpose model, whose channels each have a target of their own): the channel your paint is for, such as *mito* of `fly_organelles`' eight. Left on *Best match for your paint*, Train first scores the model on your paint as *Rank models* does and trains the channel that matches best, saying which in the log; a ranking or *Fit to Paint* fills it in the same way, and *Use this model* sets it. A channel you pick is never changed. (A job sent with no channel is refused: one target on every channel taught each of them your paint.) That channel learns the paint, and every other one is held to what the model predicted before, on every voxel, so channels that were good stay so; the training log gives how far they moved (*other channels*). *Seed from Prediction* reads the same channel. |
| **Checkpoint Path** | (Optional, Advanced) Override the base model checkpoint to finetune from. Leave empty to auto-detect from the model configuration or script. |
| **Adapter size** (the LoRA rank) | Controls the number of trainable parameters. The UI exposes `4`, `8`, `16`, `64` and `0`. Higher rank = more capacity and more memory use; `0` is a full finetune (every parameter, no adapter). Only the ranks the selected model can take are offered (see [Which models can be finetuned](#which-models-can-be-finetuned)). |
| **Number of Epochs** | How many passes over the training data. The UI currently defaults to `20`. |
| **Batch Size** | Number of samples per training step. The UI currently exposes `1`, `2`, `4`, `8`, `16`, and `32`. Higher = faster but uses more GPU memory. |
| **Learning Rate** | The step size a run starts at. Type any number above 0 (`1e-4`, `0.0003`) or pick a preset beside the field: `1e-7` through `1e-1` on the server, `1e-4` the default (in the browser, `1e-2` for the last layer and `1e-4` for the whole network). With *Ease down to a tenth over the run* ticked beside it (the default), a run eases it down along half a cosine to a tenth of it at its last step (`LEARNING_RATE_FLOOR` in `finetune/options.py`), so it takes big steps while the model is far from your paint and small ones once it is close; unticked, every step takes the rate as typed, for a run you steer yourself by restarting it at a smaller rate. That is the setting `learning_rate_schedule`, `cosine` or `constant` (`--learning-rate-schedule` on the command line). The run's log says which at its start (*Learning rate: 1e-4, cosine to 1e-5 over 40 steps*, or *1e-4, constant over 40 steps*), and TensorBoard's `train/lr` follows it. A restart starts at its rate again, with the box as the form has it then. |
| **Loss Function** | The training objective. The current UI exposes **Margin**, **MSE**, **BCE**, **Dice**, and **Combined (Dice + BCE)**. **Margin** is the default and is generally the best fit for sparse scribble-style annotations. |
| **Margin** | Only used when **Loss Function** is set to **Margin**. Controls how strict the margin loss is; smaller values provide more learning signal, while larger values create a wider no-gradient band. A distance model on scribbles uses neither (see [below](#distance-models-on-scribbles)). |
| **Stay close to original** | Keeps the finetuned model close to the original model's predictions (`distillation_lambda` in a YAML and the CLI). The UI currently exposes `0`, `0.01`, `0.05`, `0.1`, `0.2`, `0.5`, `1.0`, `2.0`, `5.0`, and `10.0`, with `0.01` as the current default. Set to `0` to disable distillation. |
| **Anchor Where** | (Advanced) Where the anchor holds — **Unpainted voxels only** or **All voxels** (`distillation_scope`: `unlabeled` or `all`). |
| **Label Smoothing** | Softens hard `0/1` targets. Useful when annotations are noisy; set to `0` if you want sharp targets. |
| **Balance fg/bg classes** | Weights foreground and background equally in the loss regardless of how much of each you've annotated. Prevents the model from overpredicting whichever class dominates the scribbles. |
| **GPU Queues** | Under *Advanced* in the Train settings: the GPU queues the training job may run on, and the models *Rank* starts for their scores and *Use this model* serves, all ticked at first. It goes to the one with the most free GPUs, and moves to the next one ticked if it has not started in 3 minutes (unless *Move a job that has not started* is off in the Models tab's Server Configuration). |
| **Auto-load model after training** | When checked, the finetuned model will automatically start an inference server and be added to the Neuroglancer viewer once training completes. |

### Which models can be finetuned

What a model can be finetuned with follows from its network, not its name, and the LoRA Rank list offers only that:

| The model's network is... | LoRA and full | Full only (rank 0) | Not finetunable |
|---|---|---|---|
| Plain PyTorch: cellmap and Hugging Face exports, fly checkpoints, DaCapo runs, scripts, BioImage Model Zoo models with PyTorch weights, Cellpose | yes | | |
| Compiled (TorchScript): zoo models whose only weights are TorchScript | | yes: LoRA attaches adapters beside a network's layers, which a compiled network does not allow | |
| ONNX or TensorFlow: zoo models with only those weights | | | yes: they cannot be trained |

A **BioImage Model Zoo** model is trained as it serves: its own normalization, slice by slice for a 2D model, its halo cut off and its sigmoid applied, so the finetuned model reads the data exactly as the original did. The loss is picked from its outputs as for any other model. Descriptions it cannot follow (label outputs, binarize, StarDist) are refused with the reason. The ilastik *Enhancer* models expect a pixel classifier's probabilities, not raw EM: they can be finetuned, but on raw EM their starting point means little.

### Cellpose models

A Cellpose model (Cellpose-SAM) predicts, for every pixel, a flow pointing to its cell's centre and a cell probability, so it trains on those: the dashboard picks the **flow** loss for it. Each painted instance's flows are computed the way Cellpose computes them, slice by slice; unpainted voxels are left out of the loss, and so are the flows of instances cut by the training patch's edge (their centre is unknown). Cellpose's own training (`train_seg`) has no such mask: on sparse painting it would learn "no cell" wherever nothing was painted, which is why finetuning goes through cellmap-flow's trainer.

- Training sees one slice at a time, as Cellpose segments them: paint each instance whole in the slice you paint it in. Where the data's voxels are cubes (8 × 8 × 8 nm FIB-SEM, say), that slice can be x–y, z–y or z–x, whichever panel shows the cells best: each training slice is cut in the plane its paint was drawn in, read off the paint itself (one voxel thick across x is a z–y slice), and turned to face the network. A model served in 3D (`do_3d`) runs its network on all three planes, so paint in the side views trains it there too.
- Where they are not cubes (z coarser than x and y, as in most serial-section data), training slices are x–y only, as a side view is stretched and blurred across z. Paint in x–y slices there: the training log warns when paint lies in a side plane, since an x–y slice sees it as a line one voxel wide, from which Cellpose learns flows along one axis only and segments strips.
- It trains on 256 x 256 tiles, the only size Cellpose-SAM's network takes, one slice at a time.
- LoRA (the default) or a full finetune. At batch size 1 both fit an L4 (24 GB): LoRA trains in 5.6 GB at 0.25 s a step, a full finetune in 8 GB at 0.36 s, and the live server's chunks peak at 9 and 13 GB with training alongside. An H100 runs either at 0.06 s a step; larger batches want one.
- The finetuned model is served as Cellpose is, with its masks or probabilities.
- Cellpose's models are trained on data licensed CC-BY-NC (non-commercial), and so are their finetunes.

### Distance models on scribbles

A distance model (one whose name contains `distance`, such as the cellmap `*_distance_*` models) predicts each voxel's signed distance to the object boundary, `sigmoid(2d/σ)`. Scribbles do not say where that boundary is, so on a session with painted strokes it trains on the interval loss instead of the loss picked in the form:

- Each painted voxel gets bounds on its distance, in nm: at most the distance to the nearest voxel painted as the other class, and at least the distance to the nearest voxel not painted as its own class (unpainted voxels and the patch's edge count as "maybe the other class"). Where the paint is dense the two meet, and the distance is exact.
- The loss is zero between the bounds, grows linearly outside them, and is five times steeper on the wrong side of the boundary; a voxel of slack forgives strokes that stray over an edge (after iSDF, Ortiz et al., RSS 2022).
- The predicted field may not get steeper than a distance field (`--slope-weight`, default 1). Without this, bounds alone let the field collapse into a step.
- Unpainted voxels get no bounds: the anchor to the original, at least 0.5, and the random anchor patches hold them.

The bounds are computed on each training patch, so near its edges they are looser than the paint would allow. Fully labelled crops (imported, with no strokes) still train on the exact distance with BCE.

## 5. Paint more, train again

After looking at the finetuned model's predictions in Neuroglancer:

1. Paint where it is still wrong, or correct what you painted.
2. Click **Train again**: the Train button reads that once the job is waiting. It retrains on the same GPU on the paint as it is now, without submitting a new job, and without asking first.
3. Change the Train settings (epochs, learning rate, loss, etc.) before the click if you want to.

Or, without leaving the viewer, press **Shift+R** over it once the job is waiting for a restart: it does what **Train again** does. The press reaches the dashboard's page at its next status check, so within 3 seconds, and only while the page is open; Neuroglancer's status bar says what it is doing, then how the restart went, and says why not when there is nothing to restart.

To start over from the model as it was, cancel the job (**Cancel** on the Training Status card) and click **Train**.

Repeat this paint, train, look cycle until the model performs well on your data.

## 6. Share the Finetuned Model

Once the finetuned model is served, **Publish to Hugging Face** on the Training Status card puts it in a repository of your own Hugging Face account, where anyone can open it: on any server by the repository's name, `<you>/<repo>`, and, when it fits in a browser, in the browser app with nothing installed (or on a server again) by its folder's ref `<you>/<repo>/<model>`.

1. Sign in: **Sign in with Hugging Face** shows a code to enter at huggingface.co in any browser. The login `hf auth login` (or `HF_TOKEN`) gave this server is used as it is, and a pasted access token with write access works too; **Remember on this server** saves a pasted one where `hf auth login` does. A sign-in Hugging Face will not start is said under the account line, with the token field ready for a token instead.
2. Pick the repository (`<you>/<model name>` by default), whether it is private, and whether the model card links the dataset (only a URL is named, never a path on this file system).
3. **Publish** first exports the model as a cluster job: the LoRA adapter (or the full weights) folded into the network, then the network as cellmap-models exports one (`model.ts`, `model.pt2` and `metadata.json` at the repository's root, as cellmap's own model repositories hold them), and ONNX files for the browser's WebGPU in fp32, fp16 and int8 weights in the model's folder, each checked against PyTorch on your raw data. Then it uploads them with a model card and the manifest cellmap-flow reads, and gives the refs and links that open the model. A box under the button, with the panel open or closed, says how it is going: the export's LSF job and whether it still waits in the queue, each file as it uploads, the training of a smaller copy for the browser, when asked for, epoch by epoch, why it failed, and at the end the links, each with a Copy button.

A model the browser cannot run, whose network is over 2 GB in fp32 (the 800M-parameter UNets), is published for servers alone: the panel and the card say why it has no browser copy. A 2D model's browser copy runs on one z-slice at a time, as the catalog's 2D models do. A Cellpose finetune is not published yet: Cellpose segments with its own eval, which a TorchScript of its network would not reproduce.

For a network too big for the browser (or any other), `cellmap_flow finetune distill --yaml <its serving YAML> --corrections <session>/corrections --output <dir>` trains a small copy of it on a GPU and exports the copy as Publish exports a model's browser copy, into `<dir>/<model>-small/`. The copy has at most a tenth of the parameters and 12M, about what the browser's own models have. A funlib UNet (the cellmap StandardUnets, such as mito-aff-unet-setup-16) gets the same UNet with fewer channels at every level, started from the network's own strongest channels (cellmap-models' `distill_student` and `prune_funlib_unet`: num_fmaps 13 and fmap_inc_factor 3 for setup-16's 16 and 6, 10.8M of its 792M parameters, 43 MB in fp32); any other network (a ResUNet, a Unet3dIso) gets a fly_organelles StandardUnet started at random, which trains longer by default; a 2D model gets the 2D StandardUnet. It trains, for up to `--hours` (3 from a pruned start, 8 from a random one), to reproduce the finetuned network's output on blocks of your raw, half where you painted and half anywhere in the volume, and is exported at the block it trained at and at larger ones it computes as well (up to about 240 voxels a side in 3D, a thousand in 2D), for the browser to pick the largest its GPU holds. Its manifest says how it started and how close it came on blocks it never trained on. A model that writes at another voxel size than it reads (the 16 to 8 nm jrc_mus-livers models) is refused before it trains.
