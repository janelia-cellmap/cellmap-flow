Architecture
============

This page is for whoever maintains cellmap-flow. It says what each module is
for, how the main requests travel through them, where state is kept, and the
conventions a change has to keep. It describes the package as the 0.3.0
cleanup (PR #103) leaves it. Each module's docstring says more about it, and
``CHANGELOG.md`` at the repository root says what changed and why.

Paths below are relative to ``cellmap_flow/``.

.. contents:: On this page
   :local:
   :depth: 1


Module map
----------

Reading data and running a model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``io/``
     - Reading datasets. It imports nothing from the rest of the package (no
       ``globals``, Flask, neuroglancer or torch). Import the submodule you
       need:

       - ``paths``: undoing a shell-escaped space in a path;
       - ``metadata``: ``open_level``, a path opened the way every reader
         does (a group at its first level unless a voxel size asks for
         another), and nanometers per unit (worldarray's unit table, which
         the browser imports too);
       - ``multiscale``: ``closest_raw_scale``, the raw level a model reads,
         from the pyramid's document alone;
       - ``raw``: ``open_raw``, the level a model reads as a worldarray
         ``WorldArray`` (chosen for the voxel size, relabelled or resampled
         when none is at it, its edge repeated past the data), and
         ``RawInput``, that array read through the input chain
         (``to_ndarray_ts(roi)``): what model scripts are given, so its path
         is public;
       - ``CHANNEL_AXIS_NAMES``: the names a channel axis may have.

       Metadata, pyramids, chunk listing, reading and writing are
       worldarray's own (``wa.metadata``, ``wa.open_pyramid``,
       ``list_chunk_keys``, ``read_index``, ``create``, ``write``), called
       where they are needed.
   * - ``norm/``
     - ``input_normalize``: the input normalizers (``InputNormalizer``
       subclasses) and ``SerializableInterface``. ``safe_expression``: the
       whitelist that Lambda normalizer and postprocessor expressions are
       checked against.
   * - ``post/``
     - ``postprocessors``: the postprocessors (``PostProcessor`` subclasses).
   * - ``pipeline_spec.py``
     - ``PipelineSpec``: the normalization and postprocessing chain as data,
       with a reader for every form it travels in (layer URL blob, YAML
       ``json_data``, finetune manifest, pipeline-builder nodes), its
       ``digest()`` and ``build()``. Also ``chain_output_dtype``,
       ``chain_num_channels`` and ``chain_is_segmentation``.
   * - ``process_chain.py``
     - ``process_chain()``: the process's chain, its live steps and their
       configured ``spec``, changed only by ``set()``. See `Where state lives`_.
   * - ``inference/runner.py``
     - ``ModelRunner``: a model on its device, the warmup forward (which
       checks the declared shapes, probes the output range and decides on
       fp16), and ``predict`` of an output region as ``(C, *spatial)``, with
       no postprocessing and no process-wide state. ``DeviceSlots``: how many
       chunks may use the device at once, in arrival order.
   * - ``inferencer.py``
     - ``Inferencer``: a ``ModelRunner`` that also applies a chain
       (``process_chunk``). ``predict`` and ``apply_postprocess`` stay
       importable here for model scripts.

Models
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``models/configs/``
     - One module per model type. ``base`` has ``ModelConfig`` (its
       ``config``, ``geometry``, ``to_dict()`` and ``command``) and
       ``Config``; then ``script``, ``dacapo``, ``fly``, ``bio``,
       ``cellmap``, ``finetune``, ``huggingface``, ``cellpose`` and ``onnx``.
   * - ``models/models_config.py``
     - The classes' public import path, which the docs and plugins use, and
       ``Config``.
   * - ``models/entry.py``
     - A model entry, ``{type, name, env, **arguments}``, the one shape every
       description of a model takes, and ``coerce``: how its values become a
       constructor's arguments, by the constructor's annotations, so the
       same entry gives the same config from a YAML, the command line or the
       form. The helpers the constructors normalize their arguments with
       (``voxel_size``, ``sizes``, ``names``).
   * - ``models/registry.py``
     - The model types (every ``ModelConfig`` subclass, a plugin's included,
       by type name and by class name) and ``build_model(s)``, the one place
       a config is built from an entry; ``click_options`` and
       ``describe_types`` for the CLI and the form.
   * - ``models/geometry.py``
     - ``ModelGeometry``: a model's shapes and voxel sizes, read once from its
       config, with the context and block shape derived.
   * - ``models/geometry_cache.py``
     - A model's geometry without building the model: from a running
       server's ``model_info``, else a cache file, else a build.
   * - ``models/hf_catalog.py``
     - The cellmap models on the Hugging Face Hub, for the Models tab.
   * - ``models/model_merger.py``
     - Merging several models' outputs in a blockwise run (``model_mode``).
   * - ``models/models.yaml``
     - The Models tab's catalog.
   * - ``models/model_registry.py``
     - A deprecated alias; see `Deprecated in 0.3.0`_.

Serving and jobs
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``serving/chunkmirage_server.py``
     - ``ChunkmirageServer``, the inference server: one model's output served
       as a zarr by chunkmirage, plus ``/__control__/model_info`` and
       ``/__control__/restart``. Once its port is bound it prints its
       address and writes the ready file.
   * - ``serving/chunkmirage_ops.py``
     - The model and its chains as chunkmirage ops: ``InferenceOp`` (the
       model on the layer's normalizers, its output cached),
       ``PostprocessOp`` (one per postprocessing step), ``ServedModel`` and
       the chunk grid's arithmetic (``chunk_roi``).
   * - ``serving/engine.py``
     - ``make_server``, which every place that starts a server builds it
       with, and ``check_server`` (``infer --server-check``).
   * - ``serving/launch.py``
     - ``launch``, the one launcher every CLI and dashboard path starts a
       server through, and the one place its command line is built
       (``server_argv``, ``server_command``).
   * - ``serving/protocol.py``
     - What a layer URL carries to a server: ``ARGS_KEY``,
       ``encode_to_str``, ``decode_to_json``, ``split_dataset_url``; and
       ``IP_PATTERN``, the markers a server prints its address between.
   * - ``serving/client.py``
     - ``fetch_model_info``: ask a running server about its model.
   * - ``serving/probe.py``
     - What a model's output range says about the postprocessing it needs.
   * - ``serving/restart_token.py``
     - The secret a finetune job's server takes a restart with.
   * - ``jobs/``
     - Running jobs on LSF or on this machine, without importing ``globals``,
       Flask or torch at module level:

       - ``spec``: ``JobSpec``, ``Job``, ``JobStatus``, ``JobStartError``;
       - ``lsf``: ``bsub_argv`` (the one place a bsub line is built),
         ``submit``, ``LSFJob``, ``statuses`` (one bjobs call for many jobs);
       - ``local``: ``LocalJob``, for when there is no LSF;
       - ``queues``: which GPU queues are usable, and the order to try them;
       - ``site``: ``SiteProfile``, the cluster's numbers (queues, cores,
         walltime, timeouts); only ``JANELIA`` exists;
       - ``settings``: ``launcher_settings()``, the settings saved in
         ``~/.cellmap_flow/server_config.yaml`` (queue, charge group,
         walltime, ...), with their defaults;
       - ``ready``: the file a server writes once it knows its address;
       - ``launch``: ``start_hosts`` (the policy over the others),
         ``submit_bsub_job``, ``started_jobs``, ``install_cleanup_handlers``,
         ``SERVER_COMMAND`` and ``SERVER_LOG_DIR``.

The viewer and the dashboard
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``viewer/``
     - The neuroglancer viewer. It never imports or starts the dashboard;
       callers pass what a layer needs. (The raw layer is a worldarray
       array indexed through ``raw.LazyNormalization``, and so through the
       process's input chain, ``process_chain()``.)

       - ``bootstrap``: ``new_viewer()``;
       - ``layers``: ``prediction_layer``, ``prediction_source``,
         ``prediction_shader_for``, ``prediction_voxel_override`` and
         ``raw_layer``, which every path that shows a layer builds it with;
       - ``raw``: ``get_raw_layer`` (a pyramid as one ``ScalePyramid``), and
         the shaders.
   * - ``dashboard/app.py``
     - The Flask app: its blueprints, the log panel's handler, and
       ``create_and_run_app``.
   * - ``dashboard/state.py``
     - ``Session`` and ``get_session()``; see `Where state lives`_.
   * - ``dashboard/requests.py``
     - The typed bodies of the POST routes (pydantic), and ``parse``, which
       answers a bad body with a 400 ``{"success": false, "error"}`` before
       anything changes.
   * - ``dashboard/progress.py``
     - How far a long request has got (a YAML crop import, a resume), under
       the ``load_id`` the page polls with.
   * - ``dashboard/finetune_layers.py``
     - The job manager's listener: a finetuned model's viewer layer, and its
       ``FinetuneModelConfig`` among the session's models.
   * - ``dashboard/finetune_utils.py``
     - Hands the session's MinIO state and volume records to
       ``finetune.session``'s MinIO and sync functions.
   * - ``dashboard/services/``
     - ``launch``: start the Models tab's picks and show them.
       ``startup``: ``generate_neuroglancer_url``, the CLIs' last step (the
       viewer with their models, then the dashboard).
   * - ``dashboard/routes/``
     - One blueprint per area:

       - ``index_page``: ``/`` and ``/api/set-data``;
       - ``pipeline``: ``PUT /api/pipeline``, its two deprecated aliases,
         ``/api/blockwise-config``, ``/update/equivalences``;
       - ``pipeline_builder_page``: ``/pipeline-builder``;
       - ``models``: the model form, the catalog and Hugging Face picks, the
         saved settings, GPU queues, job logs, ``/api/export-config``;
       - ``model_advice``, ``blockwise``, ``bbx_generator`` (the box tool),
         ``logging_routes`` (the log stream), ``review_routes``;
       - ``finetune/``: ``training``, ``annotation_core``,
         ``annotation_sessions``, ``yaml_crops``, ``overlay``,
         ``good_regions``, ``instance_correction`` and ``layers``, all on the
         blueprint in ``finetune/blueprint.py``, with shared helpers in
         ``finetune/common.py``.
   * - ``dashboard/templates/``, ``dashboard/static/``
     - The two pages; below.

The pages are ES modules served as they are, with no bundler:

.. code-block:: text

   dashboard/templates/
     index.html               the dashboard page; includes _dashboard.html and the
                              _models_tab, _processing_tab, _finetune_tab, _run_tab
                              and _review_tab partials
     pipeline_builder_v2.html the pipeline builder
     _log_panel.html          the dashboard's log at the foot of both pages, with
                              its stylesheet and script
     bbox_json_template.html
   dashboard/static/css/      tokens.css (the palette), dark.css, pipeline_builder.css,
                              log-panel.css
   dashboard/static/js/
     lib/                     api, dom, page-data, poll, sortable, sse: know no page
     shared/                  gpu-queues, op-chain, server-config, log-panel: used by
                              both pages
     dashboard/               main.js (the page's entry), connect, models-tab,
                              model-advice; finetune/ and review/, each an index.js
                              that wires one module per part of its tab
     pipeline-builder/        main.js (the entry), state, canvas, nodes, palette,
                              io, blockwise, bbx, dialogs, messages,
                              model-config-modal, output-channels
     vendor/js-yaml.js

A template hands its scripts data as JSON, in
``<script type="application/json" id="page-data">``, which
``lib/page-data.js`` reads. Nothing is put on ``window`` and no markup has an
inline handler. Build DOM with ``lib/dom.js``'s ``h()`` rather than HTML
strings, so that names from a file or a server never run as script.

Blockwise and finetuning
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``blockwise/``
     - Running models over a whole volume, to disk, with daisy.
       ``blockwise_processor``: ``CellMapFlowBlockwiseProcessor`` (the master
       plans the blocks and creates the outputs; each worker runs blocks),
       ``precheck`` and ``spawn_worker``. ``cli``: ``cellmap_flow
       blockwise``, task YAMLs in turn as master or, with ``--client``, one
       as worker. ``multiple_cli``: the ``python -m`` path the dashboard's
       blockwise tab runs, the same command.
   * - ``finetune/finetune_cli.py``
     - The training job's entry point, ``python -m
       cellmap_flow.finetune.finetune_cli``. The job manager runs this path,
       and a running job outlives a dashboard upgrade, so its path, flags and
       output change only compatibly.
   * - ``finetune/cli.py``
     - The trainer's flags (``build_arg_parser``, ``parse_args``), the model
       and target they describe, and ``RESTARTABLE_ARGS`` with
       ``apply_restart_params``: what a restart may change.
   * - ``finetune/session_loop.py``
     - ``TrainingSession``, the job's loop: train, export, serve, wait for a
       restart, reset, again. ``RestartController``.
   * - ``finetune/run_outputs.py``
     - What each iteration leaves: ``iterations/NNN_<ts>/``, the symlink to
       the newest export, and the serving YAML in the session's ``models/``.
   * - ``finetune/markers.py``
     - The lines the trainer prints for the job manager to find in its log.
   * - ``finetune/adaptation.py``
     - ``LoraStrategy`` and ``FullStrategy``: everything that differs between
       a LoRA adapter and a full finetune (prepare, teacher, reset, restart,
       checkpoint, export, merge).
   * - ``finetune/losses.py``, ``finetune/target_transforms.py``
     - The masked losses; annotations (0 unannotated, 1 background, 2 and up
       objects) as training targets and masks.
   * - ``finetune/lora_trainer.py``, ``finetune/lora_wrapper.py``
     - ``LoRAFinetuner``, the training loop; wrapping a model's layers with
       PEFT adapters.
   * - ``finetune/model_loading.py``
     - ``load_trainable_model``, which the trainer and
       ``FinetuneModelConfig`` share, so a model is trained and served as the
       same module tree.
   * - ``finetune/data/``
     - What the trainer trains on: ``dataset`` (``VirtualPatchDataset``),
       ``sampler`` (the dense, sparse and rehearsal pools), ``reader``,
       ``augment``, ``loader``.
   * - ``finetune/session/``
     - A finetune session on disk, with no Flask, neuroglancer, torch or
       ``globals``; the dashboard passes its state in. ``manifest``
       (``_virtual_sources.json``, ``good_regions.json``), ``volume``
       (annotation volumes), ``store`` (``SessionStore``), ``minio``
       (``MinioServer``), ``sync``, ``instance`` (instance corrections).
   * - ``finetune/job_manager/``
     - Finetune jobs from the dashboard's side: ``manager``
       (``FinetuneJobManager``, what the routes call), ``state`` (a job's
       record and status transitions), ``submit`` (the command line, and
       launching it), ``persistence`` (``metadata.json``, and finding jobs
       again after a dashboard restart), ``monitor``, ``tailer``,
       ``listener``, ``restart``.
   * - ``finetune/crop_loader.py``, ``finetune/build_corrections.py``
     - The schema of a YAML crops manifest; building a corrections directory
       from one without a dashboard.
   * - ``finetune/export_merged.py``
     - Folding a finetune into the base weights and re-exporting it at a
       larger tile.
   * - ``finetune/finetuned_model_templates.py``
     - The YAML that serves a finetuned model.

Entry points and process-wide modules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Module
     - What it is for
   * - ``cli/``
     - The ``cellmap_flow`` command (:doc:`cli`). ``main``: the group, its
       ``main()`` (loads the plugins, then runs it), ``dashboard``,
       ``models``, ``plugins`` and the ``finetune`` tools. ``infer``:
       ``infer <type>``, a command per model type built on request, and
       ``run``. ``yaml_cli`` (``yaml``, and ``run_multiple``),
       ``viewer_cli`` (``view``, a viewer and dashboard with no models),
       ``server_cli`` (``serve``, the inference server on its node, and
       ``cellmap_flow_server``), ``doctor``. ``common``: ``--log-level``,
       ``ModelTypeGroup`` and the deprecation notice; ``aliases``: the
       console scripts before 0.3.0. ``blockwise`` is in ``blockwise/``.
   * - ``config/yaml.py``
     - ``load_config`` and ``ConfigError`` for a ``cellmap_flow yaml`` or
       blockwise YAML, and ``resolve_data_path``, the one rule for a model's
       ``data_path`` and ``scale``.
   * - ``plugins.py``
     - Plugins in ``~/.cellmap_flow/plugins/``: registering them, and
       ``load_plugins``, which the commands, the dashboard
       (``create_and_run_app``) and the finetune job call when they start;
       ``import cellmap_flow`` does not. Also
       ``analyze_script``, the safety check a plugin or a model script
       passes.
   * - ``logging_setup.py``
     - ``configure_logging``: the one log format, applied with ``force=True``.
   * - ``globals.py``
     - Deprecated, and gone after 0.3.0: ``g`` (and its type ``Flow``), which
       forwards each name it had to that name's owner with a
       ``DeprecationWarning``. Importing it configures logging, as it always
       has, so nothing in the package imports it. See `Where state lives`_.
   * - ``review.py``, ``review_index.py``
     - The Review tab's SQLite index: reading it, and building one
       (``python -m cellmap_flow.review_index``). See :doc:`review`.
   * - ``utils/``
     - ``address`` (this machine's address, as links give it, and a free
       port for a server to bind), ``device`` (the device torch work runs
       on), and two deprecated aliases.


Request flows
-------------

A chunk served to Neuroglancer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. A prediction layer's source is
   ``zarr://<server>/<model>__CFLOW_ARGS__<blob>__CFLOW_ARGS__/zarr``
   (``viewer.layers.prediction_source``): the layer's name, then the format
   the server serves it in (``serving.protocol.FORMAT``). The blob is the
   layer's chain with the dashboard's address and the chain's digest,
   ``Session.layer_blob()`` (``PipelineSpec.to_url_blob``): minified JSON
   in URL-safe base64 (``serving.protocol.encode_to_str``). Every request
   Neuroglancer makes for the layer carries it, and every path that draws a
   layer builds it the same way.
#. The server is ``serving.chunkmirage_server.ChunkmirageServer``, built on
   `chunkmirage <https://github.com/JaneliaSciComp/chunkmirage>`_, which
   reads, caches, schedules and serves; cellmap-flow keeps the model, its
   chains and the routes the dashboard reads. Neuroglancer asks it for
   ``<name>/zarr/.zattrs``, ``<name>/zarr/s0/.zarray``, then chunks
   ``<name>/zarr/s0/[<c>/]<z>/<y>/<x>``: one level, s0, at the output voxel
   size from the corner of the level the model reads, with any channel axis
   first. A level read as if it were at the model's voxel size (no
   ``--resample``) is served where it really lies, and model_info says so
   (``input_relabelled_from``).
#. chunkmirage resolves an unknown name on its first request
   (``ChunkmirageServer.pipeline_for``) into a pipeline of
   ``serving.chunkmirage_ops.layer_ops``: the raw data (the level
   ``io.raw.open_raw`` chose, as a chunkmirage source placed where it is
   stored); an
   ``InferenceOp``, the model on the layer's normalizers; one
   ``PostprocessOp`` per postprocessing step (the ``PostProcessor`` steps the
   Output tab builds, run as they always were, with their state kept for the
   layer's lifetime); and chunkmirage's ``cast`` if the chain leaves another
   dtype than the one served. The blob's chain is the layer's own
   (``serving.protocol.split_dataset_url`` finds it in the name), so layers
   sharing a server never share a chain. A name without a blob gets the
   process's chain, ``process_chain()``, which is empty in a server started
   from the command line; the log then warns that the model is fed raw voxel
   values.
#. chunkmirage reads each chunk's input with the model's halo (the data's
   outermost voxels repeated past it) and queues it for the device, finest level first, dropping
   chunks nobody waits for any more (``InferenceOp.slots``, from
   ``CELLMAP_FLOW_GPU_SLOTS``, plus a few chunks whose normalization overlaps
   the running forward). The forward itself runs inside a ``DeviceSlots``
   slot: by default one chunk at a time on the GPU, first come first
   served. ``InferenceOp`` hands the model a ``BlockInput`` for its
   ``to_ndarray_ts``, which applies the normalizers to what lies inside the
   data and repeats its edge after, as ``io.raw.RawInput.to_ndarray_ts``
   does over an array ``open_raw`` padded with ``"edge"``; a
   config with its own ``process_chunk`` (TensorFlow, ONNX, cellpose,
   bioimage.io) reads through the same. A chunk the data ends in is computed
   whole and cropped.
#. The model's output is cached (``CELLMAP_FLOW_PREDICTION_CACHE_BYTES``,
   16 GiB by default, 0 for none; ``CELLMAP_FLOW_RAW_CACHE_BYTES``, 1 GiB,
   bounds the raw data kept): panning back, or changing only the
   postprocessing, does not run the model again. Its cache key includes the
   model's weights version, which the finetune loop bumps after each
   iteration (``ChunkmirageServer.weights_changed``). A postprocessor that
   merges segments across chunks posts its equivalences to
   ``<dashboard_url>/update/equivalences``, at most every 5 s, from a thread
   of its own.

Apply, or ``PUT /api/pipeline``, and the layers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. The dashboard page's Apply, at the top of the Processing tab
   (``templates/_processing_tab.html``), reads the ticked ops of both its lists
   (``static/js/shared/op-chain.js``) and sends ``PUT /api/pipeline`` with
   ``{input_norm, postprocess}`` (``static/js/dashboard/main.js``). Until
   then the bar counts the edits not applied (``op-chain.js``
   ``chainChanges``, against the chain last applied or shown). A model
   advice suggestion's Apply (``static/js/dashboard/model-advice.js``) sets
   its steps in its list and goes through the same Apply. The pipeline
   builder sends the same, and its canvas as ``builder``, 2 s after its last
   edit (``static/js/pipeline-builder/state.js``).
#. ``dashboard/routes/pipeline.put_pipeline`` parses the body as a
   ``PipelineUpdate`` through ``dashboard.requests.parse`` (an unknown op is a
   400), then builds the steps (a value an op's class refuses is a 400).
   Nothing has changed yet.
#. ``_set_chain_and_redraw`` makes it the chain with
   ``Session.set_pipeline``, which sets the live steps and their config
   together, and keeps the canvas if one was sent. With no viewer yet (no
   dataset opened) it stops there.
#. The layers' source is named by the chain's digest,
   ``Session.layer_blob()``. The same chain sent again gives the same URL,
   so Neuroglancer keeps the chunks it has, and each server reuses the
   chain it built; a layer a launch drew over this chain is left alone.
#. It keeps the shaders the user set in the viewer, dropping a layer's
   contrast range when its chain changed. Then, in one ``viewer.txn()``, it
   rebuilds the raw layer (``viewer.layers.raw_layer``) and a prediction
   layer for each job that has a host (``viewer.layers.prediction_layer``,
   given the server's ``model_info`` from ``serving.client.fetch_model_info``).
   A chain that ends in labels gives a segmentation layer, and the server's
   ``effective_output_voxel_size`` places the layer.
#. The answer is ``{"success": true, "pipeline", "digest", "layers"}``; see
   :doc:`viewer_api`. The layers' next chunk requests carry the new blob.

The one other change of the chain a model makes: a model started from the
Models tab when the chain has no input normalizers sets the ones it declares
(``ModelConfig.declared_input_norm``: an onnx model's manifest, or a
cellmap-models export's metadata.json ``input_normalization``, read by
``serving/probe.metadata_input_norm``), or, for a CellMap or DaCapo model
that declares none, their convention ([-1, 1]), before its layer is drawn
(``routes/pipeline.set_declared_input_norm``, through
``_set_chain_and_redraw``; the browser's ``serving.ts``
``setDeclaredInputNorm``, through ``setChain``, whose models all declare
theirs). After every model change the page reads the chain back from
``GET /api/models/loaded``'s ``pipeline``, and a list whose chain the
backend changed shows it, saying so above it, and whether the model
declared it (``input_norm_declared``).

Launching a model server
~~~~~~~~~~~~~~~~~~~~~~~~

#. A model config comes from ``cellmap_flow infer <type>`` (``cli/infer.py``:
   a command per type in ``models.registry.model_types()``, its options from
   ``registry.click_options``, its options made a model entry), from a
   YAML (``cli/yaml_cli.py``: ``config.yaml.load_config``,
   ``registry.build_models``), or from the Models tab (``POST /api/models``,
   ``dashboard/services/launch.py``: each catalog, Hugging Face, zoo and
   Cellpose pick is an entry, built the same way). ``registry.build_model``
   is the one constructor path.
#. ``serving.launch.launch`` is the one launcher: it applies the model's
   ``scale`` to the data path (``config.yaml.resolve_data_path``), falls
   back to the saved queue and charge group, builds the command line (the
   words of ``jobs.launch.SERVER_COMMAND``, ``cellmap_flow serve`` by
   default, then ``--model`` and the model's entry as JSON,
   ``ModelConfig.launch_entry``, then ``-d <data path>``) and starts the job.
#. ``jobs.launch.start_hosts`` submits it to LSF with one GPU
   (``submit_bsub_job``, then ``jobs.lsf.submit`` and ``bsub_argv``). When a
   queue does not start the job it tries the next of
   ``jobs.queues.candidates``. The caller gives the queue and charge group
   (the CLIs default to the saved settings); the walltime is the caller's,
   else the saved setting (``jobs.settings.launcher_settings()``), else
   ``jobs.site``'s. It runs the server
   on this machine (``jobs.local``) only when bsub is not installed; when
   bsub is there and every queue fails, it raises ``JobStartError``.
#. It waits for the server's address: from the ready file named in the
   job's environment (``jobs.ready``), else from the
   ``CELLMAP_FLOW_SERVER_IP(...)`` marker in the job's output, through
   bpeek. Then it adds the job to ``jobs.launch.started_jobs()``.
#. On the GPU node, ``cellmap_flow serve --model <entry> -d <data path>``
   (``cli/server_cli.py``) rebuilds the config with ``registry.build_model``,
   as a YAML's model entry is rebuilt, and starts the server
   (``serving.engine.make_server``). Its ``Inferencer`` loads the model, and the
   warmup forward checks the declared shapes, probes the output range (for
   ``model_info``) and keeps fp16 only if it agrees with fp32
   (``CELLMAP_FLOW_HALF_PRECISION``). ``run()`` serves; once the port is
   bound it prints the address marker and writes the ready file.
#. The launcher adds the model's layer (``viewer.layers.prediction_layer``).
   The CLIs do it in ``dashboard.services.startup.generate_neuroglancer_url``,
   which then serves the dashboard and does not return.

A blockwise run
~~~~~~~~~~~~~~~

#. The pipeline builder's blockwise steps post to ``/api/blockwise/validate``,
   ``/generate``, ``/precheck`` and ``/submit`` (``dashboard/routes/blockwise.py``).
   Each answers 200, with ``valid`` or ``success`` false and an ``error`` when
   it cannot go on. Generate writes the task YAML under
   ``blockwise_tasks_dir``; precheck is
   ``blockwise_processor.precheck``, which loads no model and writes
   nothing. Submit sends the master to LSF as a CPU job:
   ``python -m cellmap_flow.blockwise.multiple_cli <task YAMLs>``. From a
   shell, ``cellmap_flow blockwise <task.yaml>`` runs one master.
#. The master, ``CellMapFlowBlockwiseProcessor(yaml, create=True)``, reads
   the YAML (``config.yaml.load_config``, ``registry.build_models``,
   ``resolve_data_path``), builds no ``Inferencer`` (it needs the geometry
   only), and creates the output arrays with ``worldarray.create``, which
   writes their OME attributes, on a grid that starts at the corner of the
   raw level the model reads. An output covers the raw extent, or only the
   bounding boxes: their bounding box, or each box in its own
   ``<output_path>/box_<n>`` with ``separate_bounding_boxes_zarrs``.
#. ``run()`` makes one daisy task per region (the whole extent, or each
   bounding box), with the id ``predict_<model>_<task>`` (``_roi<n>`` after
   it for each of several boxes), its blocks laid from its output's corner
   and the last ones cut at the region's end, so they meet the output's
   chunks and the task sets no ``read_write_conflict``. Daisy spawns the
   workers through ``spawn_worker``: each is an LSF job, submitted with
   ``jobs.launch.submit_bsub_job``, that runs
   ``cellmap_flow blockwise <task.yaml> --client``, with a walltime and its
   own log.
#. A worker builds an ``Inferencer`` per model, takes blocks from daisy and
   runs ``Inferencer.process_chunk`` on each, merging several models with
   ``models.model_merger``. With ``track_progress`` it writes a marker per
   finished block under ``tmp_dir``, and a resumed run skips the blocks that
   have one.
#. The master exits 1 if any block failed or never ran.

A finetune job
~~~~~~~~~~~~~~

#. The Finetune tab posts ``/api/finetune/submit``.
   ``dashboard/routes/finetune/training.py`` parses it
   (``requests.FinetuneSubmit``), brings the session's
   ``_virtual_sources.json`` up to date, settles the loss and target type
   (painted, sparse annotations change them), has the viewer's listener
   follow the manager (``finetune_layers.follow_jobs``), and calls
   ``FinetuneJobManager.submit_finetuning_job``.
#. The manager (``finetune/job_manager/manager.py``) works out what to run
   with ``submit`` (the model type, checkpoint, corrections, channels and
   voxel sizes), makes the run's directory ``<session>/runs/<model>_<ts>/``
   with its ``restart_token`` and ``metadata.json`` (``persistence``), and
   launches ``submit.build_command``'s line with ``submit.launch``: on LSF
   with one GPU, or here without bsub. The line runs
   ``python -m cellmap_flow.finetune.finetune_cli`` and pipes it through
   ``tee`` into the run's ``training_log.txt``. A monitor thread follows the
   job.
#. The trainer (``finetune_cli.main``) parses its flags (``finetune.cli``),
   loads the model (``model_loading.load_trainable_model``), prepares it
   (``adaptation``), and runs ``session_loop.TrainingSession``. Each
   iteration trains on ``finetune.data``'s patches with ``lora_trainer``,
   exports into ``iterations/NNN_<ts>/`` and writes a serving YAML
   (``run_outputs``), and prints ``FINETUNED_MODEL_YAML`` and
   ``TRAINING_ITERATION_COMPLETE`` (``markers.emit``). Without
   ``--auto-serve`` the job ends there. With it, the job starts an inference
   server (``serving.engine.make_server``) on the model it trained, in the
   same process (its address marker goes into the same log; each later
   iteration tells the server its weights changed), prints
   ``WAITING_FOR_RESTART``, and
   waits for ``/__control__/restart`` or a ``restart_signal.json``.
#. Every 3 s the monitor (``job_manager/monitor.py``) asks the scheduler
   about the job (``state.on_scheduler_status``) and reads the log's new
   lines (``tailer.LogTailer``): epochs and loss, status markers
   (``state.on_status_marker``), the server's address and each finished
   iteration. It records each change in ``metadata.json``. A job the
   scheduler says has completed is COMPLETED only once its export is found
   (``monitor.complete_job``), and FAILED if it is not.
#. The monitor tells the listeners ``on_server_ready`` and
   ``on_iteration_complete``. The dashboard's ``FinetuneLayerListener``
   (``dashboard/finetune_layers.py``) answers with the model's layer, served
   by the job's server, and a ``FinetuneModelConfig`` among the session's
   models, so the pipeline builder offers it.
#. The tab polls ``/api/finetune/job/<id>/status`` and streams
   ``.../logs/stream`` (server-sent events, ``static/js/lib/sse.js``), and
   stops at a final status. A restart (``.../restart``) syncs the
   annotations from MinIO, then ``job_manager/restart.py`` POSTs the new
   settings to the job's ``/__control__/restart`` with the run's token in
   ``X-Restart-Token``, or writes them to ``restart_signal.json`` when the
   server can't be reached. A dashboard started later finds a session's jobs
   again from their ``metadata.json`` and one bjobs call
   (``persistence.rehydrate``). Shift+R over the viewer
   (``routes/finetune/restart_key.py``) counts a press against the job the
   tab polls, if it can take a restart, and the status answer carries the
   count (``restart_requests``): the tab sends the restart with its form's
   values when the count goes up, and the restart route says in the
   viewer's status bar how it answered.

Annotation volumes and MinIO sync
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. Start painting posts ``/api/finetune/create-volume``
   (``routes/finetune/annotation_core.py``). The model's geometry comes from
   ``models.geometry_cache.resolve_model_geometry``: its running server,
   else the cache, else a build. ``finetune.session.volume.plan_volume`` sizes
   the volume over the whole raw dataset, one chunk per model output, and
   ``create_volume_zarr`` writes ``<id>.zarr`` into the session's
   ``corrections/``.
#. ``dashboard.finetune_utils.ensure_minio_serving`` calls
   ``finetune.session.minio.MinioServer.ensure_serving``. It starts
   ``minio server`` if none is running, with the bucket ``annotations`` open
   to anonymous access and the periodic sync thread. Then it pulls any
   chunks painted since the last sync, and mirrors the volume up with
   ``mc mirror``. The volume is registered in the session's
   ``annotation_volumes`` (``session.store.SessionStore``), and its
   ``_virtual_sources.json`` is written (``session.volume.build_manifest``,
   ``session.manifest.write_manifest``); the trainer finds the volume only
   through that file.
#. The page then posts ``/api/finetune/add-to-viewer``
   (``routes/finetune/overlay.py``): a writable segmentation layer on
   ``s3+<MinIO URL>``, selected, with the painting tools bound. The browser
   paints into MinIO directly.
#. ``finetune.session.sync`` brings the painted chunks back to the volume on
   disk: every 30 s, on Save (``/api/finetune/sync-annotations``), before a
   restart, and before each mirror. It lists the volume's chunks in the
   bucket with their ETags and copies those that changed (through ``.part``
   files), recording what it saw in the volume's ``chunk_sync_state``.
   Nothing on disk is deleted because MinIO lacks it.
#. The trainer reads the volume on disk, never MinIO. Volumes are also
   filled by a YAML crop import (``/api/finetune/load-crops``,
   ``session.volume.write_crop_into_volume``), resumed from an earlier
   session (``annotation_sessions``), seeded from a segmentation
   (``session.instance``), or built without a dashboard
   (``python -m cellmap_flow.finetune.build_corrections``).


Where state lives
-----------------

Its owners
~~~~~~~~~~

Four objects hold what a process shares. Each is read through a function, at
call time and never into a module global, because ``tests/conftest.py``
swaps in fresh ones for every test (``_fresh_process_state``).

- ``jobs.settings.launcher_settings()``: the launcher settings, one attribute
  per key of ``SERVER_CONFIG_DEFAULTS`` (``queue``, ``charge_group``,
  ``walltime``, ...), loaded from ``~/.cellmap_flow/server_config.yaml`` the
  first time the process asks, and ``save()``. The CLIs and
  ``/api/server-config`` write them; ``start_hosts``, blockwise and the
  dashboard's finetune submit read them.
- ``process_chain.process_chain()``: the process's chain. ``input_norms``
  and ``postprocess`` are the live steps, which can hold state;
  ``input_norm_config`` and ``postprocess_config`` the steps as the dashboard
  received them; ``spec`` the chain as data, from the configs or else the
  live steps; ``set(spec, built=None)`` the one way to change it. In the
  dashboard it is the chain the user submitted. In a server or a blockwise
  worker it is the fallback for a layer URL or model script that gives no
  chain.
- ``jobs.launch.started_jobs()``: the servers this process started, which
  ``start_hosts`` appends to, ``cleanup_handler`` kills, and
  ``serving.client.running_job_host`` looks a model's host up in.
- ``dashboard.state.get_session()``: the dashboard's own state (below).

The dashboard's ``Session``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dashboard code reads and writes its state through
``dashboard.state.get_session()``, a module registry rather than Flask's
``app.extensions``: the CLIs fill it before ``dashboard.app`` is imported,
and launch threads, job monitors, the MinIO sync thread and the log panel's
handler run without an app context. It holds:

- the dataset and the viewer: ``dataset_path``, ``viewer``, ``raw``,
  ``shaders``, ``shader_controls``, ``extra_layers``, ``neuroglancer_url``;
- the models: ``models_config``, ``model_catalog``;
- the pipeline builder's last apply: ``builder_state``,
  ``builder_model_configs``;
- blockwise's ``tmp_dir`` and ``blockwise_tasks_dir``, and ``tasks_dir()``;
- the finetune and review tabs: ``minio_state``, ``annotation_volumes``,
  ``output_sessions``, ``finetune_job_manager`` (made when first asked for),
  ``review``;
- the log panel's ``log_buffer``, ``log_ids`` and ``log_clients``, and the
  box tool's ``bbx_generator_state``.

It forwards the rest to the owners above: each setting, ``settings``,
``server_config`` and ``save_server_config()``; ``input_norms`` and
``postprocess`` (read-only), ``pipeline_spec`` and ``set_pipeline(spec)``;
and ``jobs``, whose assignment replaces the started list's contents. It has
``__slots__``, so a misspelt attribute raises instead of being stored.

The deprecated ``g``
~~~~~~~~~~~~~~~~~~~~

``cellmap_flow.globals.g`` stays for one release, for scripts and plugins.
Each name it had forwards to its owner with a ``DeprecationWarning`` that
names the replacement. The warnings are silent in the servers and the
dashboard, whose code is not ``__main__``, and show under pytest.

Nothing in the package imports ``globals``, and ``test_import_targets``
checks it. Importing ``globals`` also configures logging, so a module that
imported it reset a CLI's ``--log-level`` to INFO whenever the CLI imported
that module after parsing the flag, as ``cellmap_flow_server`` imports the
server. New code uses the owners:

- no ``import cellmap_flow.globals``, and no ``g.x``;
- dashboard code reads state through ``get_session()``;
- everything else takes what it needs as arguments, as ``finetune.session``
  does: its MinIO and sync functions are given the dashboard's
  ``minio_state`` and volume records, and keep none of their own.

On disk
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Where
     - What
   * - ``~/.cellmap_flow/server_config.yaml``
     - The saved job settings: read by ``launcher_settings()`` the first time
       a process asks, and by ``config.yaml.load_config``.
   * - ``~/.cellmap_flow/plugins/``
     - Registered plugins.
   * - ``~/.cellmap_flow/server_logs/``
     - Inference-server job logs and ready files (``jobs.launch.SERVER_LOG_DIR``).
   * - ``~/.cellmap_flow/model_geometry_cache.json``, ``~/.cellmap_flow/hugging_face/``
     - The geometry cache and the Hugging Face listing.
   * - ``~/.cellmap_flow/blockwise_tasks/``, ``~/.cellmap_flow/blockwise_tmp/``
     - The dashboard's blockwise task YAMLs and master logs, and its default
       ``tmp_dir`` for progress markers.
   * - ``~/.cellmap_flow/user_prefs.json``, ``~/.cellmap_flow/corrections/``
     - The Finetune tab's saved form, and the corrections directory used when
       no output path is given.
   * - ``<base>/<YYYYmmdd_HHMMSS>/``, a finetune session
     - ``corrections/`` (the volumes, ``_virtual_sources.json``, MinIO's
       ``.minio``), ``good_regions.json``, ``runs/<model>_<ts>/`` (per job:
       ``metadata.json``, ``training_log.txt``, ``restart_token``,
       ``iterations/``), and ``models/`` (the serving YAMLs).

The session layout, ``metadata.json``, the markers and the annotation volume
format are read by dashboards older and newer than whatever wrote them, so
they change only compatibly.


Conventions
-----------

An OME translation is voxel 0's centre
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

OME-NGFF, and Neuroglancer, put ``translation`` at the centre of voxel 0,
and so does worldarray: a ``WorldArray``'s and an ``ArrayMeta``'s
``translation`` is that centre and ``corner`` the lower corner of voxel 0,
and worldarray converts when it reads a store's documents and when it
writes them (``create``); no code in cellmap-flow adds or subtracts half a
voxel. Janelia pyramids have
``translation = scale/2 − 4`` nm, so every level's corner is at −4 nm. The
served zarr and the blockwise output start at the corner of the raw level the
model reads. The legacy
``resolution``/``offset`` and N5 ``transform`` attributes keep their old
meaning. An annotation volume's root attribute ``dataset_offset_nm`` is voxel
0's centre, and ``session.volume.volume_corner_nm`` gives the corner.

The chain format
~~~~~~~~~~~~~~~~

A chain is ``{"input_norm": [...], "postprocess": [...]}``, each an ordered
list of steps, each step a flat ``{"name": <op class>, **constructor
arguments}``. It is the same in layer URL blobs, exported YAMLs, blockwise
task YAMLs' ``json_data`` and finetune manifests, and it is read and written
through ``pipeline_spec.PipelineSpec``. A step is never nested as
``{"name", "params"}`` on the wire, because older servers pass every key but
``name`` to the constructor. Values are kept as given: the dashboard's forms
send strings and the constructors parse them. Files may still hold the older
``{Name: {params}}`` dict, which the readers accept (it can't hold the same
op twice); ``PUT /api/pipeline`` refuses it.

"Behaviour change:" commits
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A change to anything a user, a file or another version of cellmap-flow sees
(served data or metadata, files written, HTTP answers, the CLI, training
results) is its own commit, whose subject starts ``Behaviour change:``. It
carries a test that fails on its parent, and it is listed under
"Behaviour-change commits" in ``CHANGELOG.md``. A refactor leaves every test
below passing unchanged, so that a behaviour change can be reviewed, reverted
or dropped on its own.

Tests
~~~~~

- **One behavioural test per feature, in each mode.** Each user-facing
  feature has a test that goes through a public entry point (a dashboard
  route, the CLI, a served chunk, a training run; in the browser app, a
  backend route over the fakes in ``web/test/unit/backend-fakes.ts``) and
  that a refactor keeping the behaviour leaves passing. A behaviour is tested
  once, at its outermost layer, not again at each layer beneath it (the
  route, then the job manager, then the command line, then the CLI).
- **Tests live next to their subject**, in ``tests/utils/`` (most of the
  package, whatever its package), ``tests/cli/``, ``tests/finetune/``,
  ``tests/blockwise/``, ``tests/ai_annotate/`` or ``tests/web/``, and test
  through the public interface: nothing on private helpers, and no test that
  would fail only because of an internal rename.
- **Tables with readable row ids**: near-duplicates are one parametrized
  test, each ``pytest.param(..., id="...")`` named for its case, and a test's
  name says the behaviour it protects.
- **No wording or shape pins.** A test checks what a user or another program
  acts on: a status code and the kind of error, the values served, the files
  written, a YAML read back with ``yaml.safe_load``. It does not freeze an
  error's sentence, help text or a prompt, a command line or a task YAML byte
  for byte, a list of element ids, a hash of trained weights or a table of
  per-epoch losses. Where another party reads a contract, the test is that
  party's check: ``test_deployability`` runs what Fileglancer's
  ``runnables.yaml`` runs, and ``test_import_hygiene`` and
  ``test_import_targets`` (every ``from cellmap_flow... import`` in the
  package and the tests resolves) guard the imports.
- **Parity where both modes must agree.** The browser app's ports are checked
  in ``web/test/parity/`` against JSON that ``web/test/fixtures/make_*.py``
  writes from the Python, for what a user sees the same in either mode: the
  ``__CFLOW_ARGS__`` blob and its digest (a shared link names the same
  layer), the input norms and the postprocessors, the ids from Morton codes,
  connected components, mutex watershed and the merger, the finetune targets,
  Label it, and AI-annotate's planes and paint. ``tests/web/test_fixtures_fresh.py``
  fails while a fixture is stale. An op that parity covers gets no
  TypeScript unit test of hand-copied Python values.
- **Characterization tests stay on their branch.** A refactor that wants the
  current behaviour pinned first writes the snapshot on its branch, runs it on
  the code before and after the change, and drops it before the merge.
- **Shared fixtures** are in the conftest files. ``tests/conftest.py``
  points ``HOME`` at a temporary directory before anything imports
  cellmap_flow, gives every test fresh owners of the process's state
  (``_fresh_process_state``), restores the root logger after it, and has
  ``raw_zarr``, ``ome_pyramid``, ``write_array``, ``model_script``,
  ``fake_lsf``, ``viewer`` and ``dashboard``. ``tests/finetune/conftest.py``
  and ``tests/blockwise/conftest.py`` have their areas' fixtures.
- **Patch where the name is used.** A test that monkeypatches a name patches
  it on the module that calls it, and asserts its fake was called, so a move
  can't turn it into a test of nothing, or of real bsub or ``mc``.
- **Markers**: ``finetune`` (needs peft, skipped without it), ``gpu``,
  ``lsf``, ``minio``, ``network`` (opt in with
  ``CELLMAP_FLOW_NETWORK_TESTS=1``) and ``slow``. CI runs
  ``pytest -n auto -m "not gpu and not lsf and not minio and not network"``
  with and without the ``finetune`` extra; ``-n auto`` spreads the tests over
  the machine's cores with pytest-xdist (in the ``test`` extra), so a test
  may not rely on another having run before it in the same process.
- **Import hygiene**: what jobs, servers, finetune runs and the dashboard's
  request threads import must not drag in the dashboard or a model. No
  module imports ``globals`` (``test_import_targets``). A new module imports
  Flask, neuroglancer, huggingface_hub and peft only where it needs them,
  never at module level, and torch likewise outside ``finetune/`` and
  ``inference/``. ``test_import_hygiene`` checks it in a fresh interpreter
  per group: ``jobs/`` and the job manager (through ``jobs.launch`` and
  ``job_manager.manager``, which import the rest), ``serving/`` (with
  ``models.geometry``, ``geometry_cache``, ``inference.runner``, the
  ``Inferencer`` and ``io.raw``), the registry (with
  ``config.yaml`` and ``serving.launch``), ``models.resolve``, the state's
  owners (with ``process_chain``), ``finetune/session/`` and a finetune
  run's modules (``adaptation``, ``losses``, ``data`` and the training
  loop); that importing the server, ``blockwise/`` or the finetune CLI
  leaves logging alone, and ``jobs.launch`` imported off the main thread
  leaves the signal handlers alone; that plugins run when a command starts,
  not on import; and that ``import cellmap_flow`` writes nothing under
  ``HOME``.

The dashboard's JavaScript
~~~~~~~~~~~~~~~~~~~~~~~~~~

The repository has no JavaScript test runner. CI checks that every file in
``static/js`` parses as an ES module (``node --input-type=module --check``;
plain ``node --check`` passes a module with a syntax error), and pytest
checks what it can without a browser: what the two pages hand their scripts
(``test_dashboard_pages``), that every element id the builder's and the
tabs' scripts look up is on the page and that no markup runs an inline
script (``test_dashboard_tab_scripts``), and that every module the pages
load and every import resolves (``test_static_assets``). That the wheel
ships every file is CI's ``package`` job.

What a page does was checked during the cleanup with a headless-Chrome
harness. It renders each page from the tree with Flask's test client and
loads it in ``chrome-headless-shell`` with the tree's own scripts and styles.
``fetch``, ``EventSource`` and the dialogs are stubbed, timers run on
virtual time, and scripted scenarios drive the page. Each scenario records
every request (method, URL, body, headers and the script that sent it),
every error and alert, and a signature of each rendered element;
``compare.py`` diffs a run on the base against one on the change, and a
refactor must show no difference. The harness is not in the repository: it
is kept with the cleanup's working notes, in
``cleanup_review/tools/fe_harness/`` (``harness.py``, ``compare.py``, the
``*_scenarios.py`` files and ``libcheck/``), with one machine's Chrome and
node paths written into it.

The deployability contract
~~~~~~~~~~~~~~~~~~~~~~~~~~

Fileglancer runs cellmap-flow from this repository with pixi, and
``tests/utils/test_deployability.py`` pins what that needs:

- ``runnables.yaml`` runs ``pixi run <console script> [<subcommand>]`` for
  scripts in ``[project.scripts]``, with flags they accept (``-d`` for
  ``cellmap_flow view``, a positional config for ``cellmap_flow yaml``). A
  change to a command's name or flags changes the manifest in the same
  commit.
- The dashboard binds a free port with a threaded server, prints its URL, and
  writes it to the file named by ``SERVICE_URL_PATH`` when that is set.
- ``jobs.launch.SERVER_COMMAND`` comes from ``CELLMAP_FLOW_SERVER_COMMAND``,
  which pixi's activation sets to ``pixi run cellmap_flow serve``. It is
  read at import and used at call time; no other module keeps a copy of it.
  The value before 0.3.0, ``pixi run cellmap_flow_server``, still takes the
  ``--model`` the launchers pass.
- ``cellmap_flow view`` bills the models it launches to ``LSB_PROJECT_NAME``,
  the Fileglancer job's project, unless ``-P`` is given.
- CI runs ``pixi lock --check``, so a change to the environment is re-locked
  in the same commit.

See :doc:`install` for running from pixi.


Deprecated in 0.3.0
-------------------

Each of these still works in 0.3.0, warns, and goes in the next release.
``CHANGELOG.md`` has the details.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Deprecated
     - Use instead
   * - The separate console scripts (``cellmap_flow_yaml``,
       ``cellmap_flow_view``, ``cellmap_flow_server``, the blockwise scripts,
       ``cellmap_flow_app``), and ``cellmap_flow <type>``, ``run`` and the
       plugin commands
     - The subcommands of the one ``cellmap_flow`` command (K2, K3); servers
       start with ``cellmap_flow serve --model`` (K4). The old names stay
       for one release as aliases that say so. :doc:`cli` lists each one
       and its replacement.
   * - ``POST /api/process`` and ``POST /api/pipeline/apply``
     - ``PUT /api/pipeline`` (K11), which also redraws the layers. The old
       routes answer as they did, log a warning, and send a
       ``Deprecation`` header and a ``Link`` to the new route. See
       :doc:`viewer_api`.
   * - ``cellmap_flow.utils.bsub_utils.install_cleanup_handlers``
     - ``cellmap_flow.jobs.launch.install_cleanup_handlers``
   * - ``cellmap_flow.utils.serialize_config.Config``
     - ``cellmap_flow.models.models_config.Config``
   * - ``cellmap_flow.models.model_registry.list_huggingface_models`` and
       ``refresh_huggingface_models``
     - The same names in ``cellmap_flow.models.hf_catalog``
   * - ``cellmap_flow.image_data_interface.ImageDataInterface`` (removed, no
       alias: its ``output_voxel_size`` and ``custom_fill_value`` had been
       deprecated as K18)
     - ``cellmap_flow.io.raw``: ``open_raw(path, voxel_size, resample=)``
       for the array, ``RawInput(array)`` for ``to_ndarray_ts(roi)``.

Using a name through one of the three alias modules raises a
``DeprecationWarning`` that names its new path;
``tests/utils/test_deprecated_imports.py`` checks that each name still gives
the very same object. These went in 0.3.0 without an alias; nothing in the
docs or the examples used them:

- the rest of ``cellmap_flow.utils``, dissolved into ``io/``, ``jobs/``,
  ``serving/``, ``config/yaml.py``, ``models/``, ``norm/safe_expression``,
  ``dashboard/services/``, ``plugins`` and ``logging_setup``;
  ``python -m cellmap_flow.utils.doctor`` is
  ``python -m cellmap_flow.cli.doctor``;
- ``finetune/finetune_job_manager.py``, now ``finetune/job_manager/``, and
  ``finetune/virtual_dataset.py``, now ``finetune/data/``;
- ``lora_wrapper.merge_lora_into_base`` (K19), replaced by
  ``adaptation.LoraStrategy.merge``.
