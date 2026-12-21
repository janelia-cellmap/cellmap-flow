"""Start the models picked on the Models tab, and show each in the viewer.

- ``update_run_models()``: stop and forget the models no longer picked,
  start the ones newly picked, each in its own thread. A finetune job's
  server is the Finetune tab's to stop, never this one's. A chain with no
  input normalizers takes the ones the first model started declares. A
  model whose pixi environment is not installed yet refuses the Submit
  (``EnvsNotInstalled``) until the Submit agrees to install it.
- ``run_model()``: start one model's inference server
  (``serving.launch.launch``, which records the job) and add its layer, the
  one Submit would give it. Every model the tab picks goes through it, as a
  model config built from the entry its row describes
  (``registry.build_model``): a catalog, Hugging Face, BioImage Model Zoo or
  Cellpose model, one Add a model resolved (``routes/model_resolve``), or one
  ticked again by name. Each is served from its environment: its entry's,
  else its type's ``default_env`` (a zoo model from pixi's ``bioimageio``
  environment, a Cellpose one from ``cellpose4``).
- ``loaded_models()`` / ``remove_model()``: the Models tab's *Loaded
  models* list, every model running or starting with where it came from,
  and its ✕: stop that one model and take its layer away, whatever else is
  ticked on the tab and not submitted.
- ``launching()`` / ``start_error()``: whether a model's start is still
  going, and why its last one failed, which the Finetune tab's Use this
  model waits on (routes/finetune/rank_routes.py _served_geometry), and the
  model advice says while any is (routes/model_advice.py).
  ``others_starting()``: the starts the chain's postprocessing waits on
  (routes/pipeline.py set_start_postprocess).
- ``served_at_run_voxel_size()``: the models running or starting at a voxel
  size not their own (``ModelConfig.run_voxel_size``), whose Run at (nm)
  fields the Models tab fills in.
- ``watch_layer_deletes()``: a model whose layer the person deletes in the
  viewer is stopped, as its ✕ stops it.
- ``draw_layer()``: a running model's layer, as Submit draws it, which
  opening another dataset draws too (services.datasets).

A model whose server serves another dataset than the one open (its switch
failed, services.datasets) gets no layer, is listed as not on this volume,
and is started again by the next Submit.
"""

from cellmap_flow.config.yaml import ConfigError
from cellmap_flow.dashboard.services.datasets import to_open_dataset
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.serving.launch import launch as launch_server
from cellmap_flow.jobs.launch import allow_install, install_allowed, starting_jobs
from cellmap_flow.jobs.spec import JobStartError
from cellmap_flow.viewer.raw import PREDICTION_COLORS
from cellmap_flow.models import bioimage_catalog
from cellmap_flow.models.models_config import (
    BioModelConfig, CellposeModelConfig, FinetuneModelConfig, HuggingFaceModelConfig, MiaModelConfig,
)
from cellmap_flow.models.registry import build_model
from cellmap_flow.pipeline_spec import PipelineSpec
from cellmap_flow.serving.protocol import DATA_KEY
from cellmap_flow.viewer.layers import deleted_layers, limit_downloads, prediction_layer, replace_layer
import copy
import threading
from typing import List
import re
import functools
import logging

logger = logging.getLogger(__name__)


def _sanitize_job_name(name: str) -> str:
    """A Hugging Face model's name: its repo's last part, spaces and hyphens
    made underscores. It names the bsub job, the viewer layer and the
    model's config. (routes/blockwise has a _sanitize_job_name of its own,
    which keeps hyphens in a task's name: making the two one would rename
    either the Hugging Face models or the blockwise tasks.)"""
    return re.sub(r"[\s\-]+", "_", name)


def _start(config, queue=None):
    """``serving.launch.launch`` for ``config`` on the session's data, on
    ``queue`` (the Models tab's queues when None), or None after logging why
    the job did not start.

    These run in the dashboard's launch threads: an uncaught JobStartError
    (including a bsub timeout) only reached stderr, never the log panel.

    A model removed from the Loaded models list while it was starting
    (``remove_model``) is not left running: its job is killed and
    forgotten as it comes up, and its failure to start, when the removal
    killed it in its queue, is no error.
    """
    session = get_session()
    name = config.name
    try:
        job = launch_server(
            config, session.dataset_path, queue=queue or session.queue, charge_group=session.charge_group,
            resample=session.resample,
        )
    except JobStartError as e:
        if _withdrawn():
            logger.info(f"Stopped '{name}' while it was starting: it was removed from the loaded models")
            return None
        logger.error(f"Could not start model '{name}': {e}")
        with _launching_lock:
            _start_errors[name] = str(e)
        return None
    if _withdrawn():
        logger.info(f"Stopping '{name}', which was removed from the loaded models while it was starting")
        # No layer of its own yet: one of its name is a later launch's.
        _stop_jobs([job], drop_layers=False)
        return None
    return job


def draw_layer(job, viewer, st_data=None, info=None):
    """Draw ``job``'s model's layer into ``viewer``, the one Submit gives it:
    over ``st_data`` (the session's layer blob when None), with the shader
    and controls the user set on its name, the colour of its place among
    the session's jobs and the channel picked to show (Session.shown_channel).
    ``info``, its server's model_info, saves asking for it again. In place
    of a layer of its name, keeping what the user set on that one."""
    session = get_session()
    names = [j.model_name for j in session.jobs]
    index = names.index(job.model_name) if job.model_name in names else 0
    layer = prediction_layer(
        job.model_name, job.host, st_data or session.layer_blob(), dataset_path=session.dataset_path,
        postprocess=session.postprocess, shader=session.shaders.get(job.model_name),
        shader_controls=session.shader_controls.get(job.model_name),
        color=PREDICTION_COLORS[index % len(PREDICTION_COLORS)], info=info,
        channel=session.shown_channel(job.model_name),
    )
    with viewer.txn() as s:
        # A model started again keeps what the user set on its layer.
        replace_layer(s.layers, job.model_name, layer)
        limit_downloads(s)


def _on_open_dataset(job) -> bool:
    """Whether ``job``'s server serves the dataset open now, once asked to:
    one launched before another was opened is switched to it first
    (services.datasets). One that cannot switch gets no layer; the Loaded
    models list says why, and Submit starts it again on this dataset."""
    error = to_open_dataset(job)
    if error:
        logger.warning(f"{job.model_name} is up, but not shown: its server could not open "
                       f"{get_session().dataset_path} ({error}). Submit starts it again on it.")
    return error is None


def _show(job, st_data):
    """Add the started model's layer, the one Submit would give it; none for
    a model removed from the Loaded models list since its job came up
    (``remove_model`` stopped that job).

    Another dataset may have been opened while it started: its server is
    switched to it first, and gets no layer if it cannot be
    (``_on_open_dataset``). Its layer is then drawn over the session's
    blob, which names the dataset open, rather than ``st_data``, which
    names the one it was launched on."""
    if _withdrawn() or not _on_open_dataset(job):
        return
    session = get_session()
    if PipelineSpec.from_url_blob(st_data)[1].get(DATA_KEY) not in (None, session.dataset_path):
        st_data = session.layer_blob()
    draw_layer(job, session.viewer, st_data)


def _reported(launch):
    """Log what a launch thread raises: it runs on its own thread, whose
    exceptions only reach the terminal, so a model that failed before its
    job was submitted looked, on the page, like one that was never started."""
    @functools.wraps(launch)
    def run(*args, **kwargs):
        try:
            return launch(*args, **kwargs)
        except Exception as e:
            logger.error(f"Could not start a model ({launch.__name__}): {e}", exc_info=True)
    return run


@_reported
def run_model(config, st_data, queue=None):
    """Start ``config``'s inference server, in its environment, and add its
    layer with ``st_data``, the session's layer blob. The one launcher behind
    Submit, Add a model and the Finetune tab's Use this model, which gives
    the Finetune tab's GPU queues as ``queue`` (the Models tab's otherwise).

    A model that runs at the raw data's own voxel size is set to run at the
    finest of the session's raw first (at_native_voxel_size). A chain with
    no postprocessing takes the step a model's metadata declares follows
    it, else the sigmoid a model's logits need, once every model started
    has its server (routes.pipeline.set_start_postprocess); the redraw that
    sets it draws this model's layer too. A start that ended without a
    server is told too, also one that raised: the others may have waited
    on it."""
    from cellmap_flow.dashboard.routes.pipeline import set_start_postprocess

    # Started anew: a chain the user Applied over an earlier run of it no
    # longer speaks for it (Session.applied_over).
    get_session().applied_over.discard(config.name)
    at_native_voxel_size(config)
    try:
        job = _start(config, queue)
    except BaseException:
        # The others may have waited on this start, and no later one decides
        # for them. What it raised is still reported (_reported).
        try:
            set_start_postprocess()
        except Exception as e:
            logger.warning(f"Could not set the postprocessing the models started need: {e}")
        raise
    # Switched first, should another dataset have been opened while it
    # started: the redraw set_start_postprocess makes draws only the models
    # on the open one.
    on_open_dataset = job is not None and _on_open_dataset(job)
    if not set_start_postprocess() and on_open_dataset:
        _show(job, st_data)


def at_native_voxel_size(config, data_path=None):
    """Have ``config`` run at the finest voxel size of the session's raw when
    the model runs at the data's own (a cellmap-models export whose metadata
    says native_voxel_size, as a mia-train model's does), as its server,
    its trainer and blockwise run it (ModelConfig.adopt_native_voxel_size):
    then the dashboard's config says the sizes the model is served at, in
    the entry its server is started with and in what the Finetune tab lists
    of it while its server is not up, or stopped (its declared_geometry:
    the training form's sizes, the ranking's facts). The Models tab's Run at
    (nm) shows it as the voxel size it runs at (served_at_run_voxel_size).
    A run voxel size its entry gives wins, as it does there.

    Only once what the model declares is known (its declared_geometry
    answers, from its metadata): asked before that, a mia model converts
    itself to answer (MiaModelConfig.runs_at_native_voxel_size), which is
    its server's to do, never the dashboard's. Reading its metadata and the
    raw's levels may go over the network, so this is never called under a
    lock. Never raises: a model whose raw cannot be read is left for its
    server to set. ``data_path`` is the session's raw unless given (a YAML's
    models, started before the session has its dataset: yaml_cli)."""
    data_path = data_path or get_session().dataset_path
    try:
        # A voxel size it took from the raw it was started on before is
        # asked again: the raw open now may be another (a model started
        # again after another dataset was opened).
        if data_path and config.follows_native_voxel_size():
            config.run_voxel_size = None
        if config.run_voxel_size is not None or not data_path or config.declared_geometry() is None:
            return
        config.adopt_native_voxel_size(data_path)
    except Exception as e:
        logger.warning(f"Could not tell the voxel size {getattr(config, 'name', None)} runs at on "
                       f"{data_path}; its server works it out: {e}")


def _built(entry: dict, label: str):
    """``registry.build_model`` of ``entry``, a problem said as a ValueError naming ``label``."""
    try:
        return build_model(entry)
    except ConfigError as e:
        raise ValueError(f"{label}: {e}") from e


def bioimage_job_name(key: str) -> str:
    """A zoo model's job, layer and config name, from the key it is loaded
    by: "affable-shark" is affable_shark. A DOI's slash and dots go too."""
    return re.sub(r"\W+", "_", key).strip("_")


def bioimage_model_entry(model, voxel_size=None, *, online: bool = True):
    """``(entry, choice, refusal)``: the model entry the Models tab's Submit
    starts for a zoo model at ``voxel_size`` (what its row says; None when
    blank), how its voxel size was decided, and why its server would refuse
    it, or None.

    ``model`` is its row of the cached list, or the id a row was ticked by,
    which is looked up in it: the listed id may be a DOI, and the model is
    loaded by its nickname when the list has one, and named
    ``bioimage_job_name`` of that. Its voxel size is decided as its server
    decides it (``bioimage_catalog.entry_voxel_size``, ``choice``); a model
    that declares none, and that cellmap-flow does not know the training
    voxel size of, would be refused by its server after its job started,
    where nothing on the page shows it, so ``refusal`` says so in a sentence
    (unless it is running already), and the caller refuses it. ``online``
    False decides from the cached list alone, as the Finetune tab's ranking
    lists every zoo model (routes/finetune/rank_routes.py) without a fetch
    for each.
    """
    found = model if isinstance(model, dict) else bioimage_catalog.find_bioimage_model(model)
    key = found["key"] if found else model
    name = bioimage_job_name(key)
    choice = bioimage_catalog.entry_voxel_size(key, voxel_size, listed=found, online=online)
    refusal = None
    if choice.source in ("none", "unread") and name not in running_names():
        how = "does not say" if choice.source == "none" else "could not be read, so it is not known whether it says"
        refusal = f"{found['name']} ({key}) {how} what voxel size it was trained at"
    return bioimage_catalog.bioimage_entry(key, choice.voxel_size, name), choice, refusal


def _bioimage_configs(selections) -> list:
    """A BioModelConfig for each ticked zoo model ({"id", "voxel_size"}), of
    the entry ``bioimage_model_entry`` gives it.

    Built before anything is stopped or started, so a model whose voxel size
    is missing refuses the whole Submit (ValueError) rather than half of it.
    """
    configs = []
    for selection in selections:
        entry, choice, refusal = bioimage_model_entry(selection["id"], selection.get("voxel_size"))
        if refusal:
            raise ValueError(f"{refusal}: enter one (nm) in its row")
        if choice.source == "trained":
            logger.info(f"{entry['model']}: at {choice.voxel_size} nm, the voxel size it was trained at "
                        f"({choice.trained['trained_on']})")
        configs.append(_built(entry, entry["model"]))
    return configs


# The Cellpose models the Models tab lists: (name, what it is). Not the DINO
# ones (cpdino, cpdino-vitb): they need facebookresearch's dinov3 package,
# which pixi's cellpose4 environment does not have, so their servers would
# fail on startup. They can still be added by name or in a YAML, where an
# env can give them one that has it.
CELLPOSE_MODELS = {
    "cpsam_v2": ("Cellpose-SAM v2", "the default: Cellpose-SAM retrained, the best of Cellpose 4's models"),
    "cpsam": ("Cellpose-SAM", "the first Cellpose-SAM (Cellpose 4.0's)"),
}


def cellpose_job_name(model: str, output: str, do_3d: bool = False) -> str:
    """A Cellpose model's job, layer and config name: "cpsam_v2" serving all
    its channels (flows, the default) is cellpose_sam_v2, its probability
    alone cellpose_sam_v2_probability and its masks cellpose_sam_v2_masks;
    in 3D each ends in _3d.

    The output and 3D are in the name, so one model's outputs can run side
    by side (the probability to look at, the masks to proofread; 2D beside
    3D to compare), each its own job and layer; the default output keeps
    the plain name. The voxel size and the slice linking are not: changing
    them restarts that job instead (``update_run_models``), rather than
    leaving the old one running beside.
    """
    base = "cellpose_" + re.sub(r"^cp", "", model)
    if output != "flows":
        base += "_" + output
    if do_3d:
        base += "_3d"
    return re.sub(r"\W+", "_", base).strip("_")


def is_panel_cellpose(mc) -> bool:
    """Whether ``mc`` is one of the Cellpose panel's own rows: a model it
    lists, named as the row names its job, so its Submit names it alike."""
    return (isinstance(mc, CellposeModelConfig) and mc.pretrained_model in CELLPOSE_MODELS
            and mc.name == cellpose_job_name(mc.pretrained_model, mc.output, mc.do_3d))


def _cellpose_configs(selections) -> list:
    """A CellposeModelConfig for each ticked Cellpose model
    ({"model", "voxel_size", "output", "do_3d", "stitch_threshold"}).

    Built before anything is stopped or started, so a blank voxel size or a
    bad setting refuses the whole Submit (ValueError) rather than half of
    it. There is no voxel size to fall back on, as there is for some zoo
    models: Cellpose sees any scale, and segments well only at the one
    where objects are about 30 voxels across, which only the user knows.
    ``stitch_threshold`` is read for 2D masks only (the tab sends it with
    those only), and 0 is left out.
    """
    configs, names = [], set()
    for selection in selections:
        model, output = selection["model"], selection.get("output") or "flows"
        do_3d = bool(selection.get("do_3d"))
        label = CELLPOSE_MODELS[model][0] if model in CELLPOSE_MODELS else model
        if model not in CELLPOSE_MODELS:
            raise ValueError(f"{model} is not one of the Models tab's Cellpose models ({', '.join(CELLPOSE_MODELS)})")
        if not selection.get("voxel_size"):
            raise ValueError(
                f"{label} ({model}) needs a voxel size: enter one (nm) in its row, the scale at which "
                "the objects are about 30 voxels across"
            )
        entry = {"type": "cellpose", "pretrained_model": model, "voxel_size": selection["voxel_size"],
                 "output": output, "name": cellpose_job_name(model, output, do_3d)}
        if do_3d:
            entry["do_3d"] = True
        elif output == "masks" and selection.get("stitch_threshold"):
            entry["stitch_threshold"] = selection["stitch_threshold"]
        if entry["name"] in names:
            raise ValueError(f"{label} ({model}) is ticked twice with output {output}"
                             f"{' in 3D' if do_3d else ''}: untick one")
        names.add(entry["name"])
        configs.append(_built(entry, f"{label} ({model})"))
    return configs


def _settings_changed(config) -> bool:
    """Whether the model named as ``config`` was started with other settings
    than ``config``'s: another run voxel size, or, a Cellpose model, another
    voxel size or slice linking.

    A model that runs at the raw's own voxel size was started at the raw's
    finest (run_model's at_native_voxel_size); ticked again with no run
    voxel size typed, it is asked the same before the two are compared, so
    it is not started again for that, unless the raw it would run on now
    is another."""
    for mc in get_session().models_config:
        if getattr(mc, "name", None) != config.name:
            continue
        if getattr(mc, "run_voxel_size", None) is not None and config.run_voxel_size is None:
            at_native_voxel_size(config)
        if getattr(mc, "run_voxel_size", None) != config.run_voxel_size:
            return True
        if isinstance(mc, CellposeModelConfig) and isinstance(config, CellposeModelConfig):
            return mc.to_dict() != config.to_dict()
        return False
    return False


def _at_run_voxel_size(config, run_voxel_size):
    """``config``, a session's model ticked by name, at ``run_voxel_size``
    (None: its own): itself when it is at it already, else a copy, so that
    the model running from ``config`` is still known as it was started
    (``_settings_changed``) until the copy replaces it. A ValueError for a
    model that reads its input itself (``ModelConfig.run_voxel_size``)."""
    moved = copy.copy(config)
    moved.run_voxel_size = run_voxel_size
    return config if moved.run_voxel_size == config.run_voxel_size else moved


# The names whose launch thread has not returned yet: from Submit until the
# job is in the session's jobs, which can be minutes (bsub, the queue, the
# model loading). They count as running, so a second Submit in that time
# (Resample toggled, say) does not start the same model again: two
# "impartial_shrimp" jobs once ran side by side, one resampling and one not,
# and the layer showed whichever came up last. {name: its _Launch}.
_launching: dict = {}
_launching_lock = threading.Lock()


class _Launch:
    """One launch thread's model. ``withdrawn`` once the model is removed
    from the Loaded models list before its launch returned
    (``remove_model``): ``_start`` then stops whatever it starts."""

    def __init__(self, name):
        self.name, self.withdrawn = name, False


# The launch the current thread runs, for _start to ask whether it was withdrawn.
_this_launch = threading.local()

# Why each model's last start failed (its JobStartError's message: no queue
# took the job, it died loading), by name, until it is started again: the
# Finetune tab's Use this model, which waits for the start, says why it
# gave up (start_error).
_start_errors: dict = {}


def _withdrawn() -> bool:
    """Whether the launch this thread runs has been withdrawn (``remove_model``)."""
    launch = getattr(_this_launch, "current", None)
    return launch is not None and launch.withdrawn


def _launch(name, target, *args, daemon=False):
    """Run ``target(*args)`` in its own thread, with ``name`` counted as
    running (``running_names``) until it returns, or until it is withdrawn:
    then a Submit may start the model again, in a launch of its own."""
    launch = _Launch(name)
    with _launching_lock:
        _launching[name] = launch
        _start_errors.pop(name, None)

    def run():
        _this_launch.current = launch
        try:
            target(*args)
        finally:
            _this_launch.current = None
            with _launching_lock:
                if _launching.get(name) is launch:
                    del _launching[name]

    thread = threading.Thread(target=run, daemon=daemon)
    thread.start()
    return thread


def running_names() -> set:
    """The models running, or on their way: the session's jobs and the
    launches not finished yet."""
    with _launching_lock:
        launching = set(_launching)
    return {job.model_name for job in get_session().jobs} | launching


def launching(name=None) -> bool:
    """Whether ``name``'s start is still going: its launch thread waits for
    its job's host (jobs/launch.py start_hosts: the job pending on a GPU
    queue, falling back to the next, or its server loading the model). With
    no ``name``, whether any model's is."""
    with _launching_lock:
        return bool(_launching) if name is None else name in _launching


def others_starting() -> set:
    """The models whose start is still going, but for the one the calling
    thread runs: launched, and with no job of theirs serving yet. A launch
    whose server is up is not waited on, though its thread has still to
    draw its layer and return. The postprocessing the starts set waits for
    them (routes.pipeline.set_start_postprocess)."""
    current = getattr(_this_launch, "current", None)
    with _launching_lock:
        launching = {name for name, launch in _launching.items() if launch is not current}
    return launching - {job.model_name for job in get_session().jobs if job.host}


def start_error(name):
    """Why ``name``'s last start failed, or None: it has not failed, or was
    started again since."""
    with _launching_lock:
        return _start_errors.get(name)


def _owned_by_finetune(job) -> bool:
    """A finetune job's server: the Finetune tab's to stop, never the Models tab's."""
    return getattr(job, "owned_by_finetune", False)


def _stop_jobs(jobs, *, drop_layers=True):
    """Stop ``jobs`` and forget them (a killed job left among the jobs counts as running).

    The session's shaders for their names stay, so a model started again is
    drawn with what the user set on it; only the ✕ forgets them. Jobs are
    forgotten by identity: another of the same name may be a later launch's.
    """
    session = get_session()
    if drop_layers and jobs and session.viewer is not None:
        with session.viewer.txn() as s:
            for name in {job.model_name for job in jobs}:
                if name in s.layers:
                    del s.layers[name]
    for job in jobs:
        if not _owned_by_finetune(job):
            job.kill()
    session.jobs = [j for j in session.jobs if not any(j is job for job in jobs)]


def configs_by_name() -> dict:
    return {getattr(mc, "name", None): mc for mc in get_session().models_config}


# The configs a ✕ took out of the session's models, by name (remove_model).
# A model that no catalog names (Add a model's, the YAML's) keeps its row on
# the Models tab after its ✕, and only its config can start it: ticked
# again, it is started from here (_picked). Export Config and the pipeline
# builder read the session's models, so they still leave it out.
_removed_configs: dict = {}


def drop_config(name):
    """Take the model config named ``name`` out of the session's models;
    nothing when none is. Export Config and the pipeline builder list what
    is left."""
    session = get_session()
    session.models_config = [mc for mc in session.models_config if getattr(mc, "name", None) != name]


def _keep_config(config):
    """Put ``config`` among the session's models, in place of one of its
    name: for the pipeline builder, Export Config and the Models tab's rows
    on its next render (index_page). One left from an earlier run is
    replaced, its settings (a zoo model's voxel size) may be others."""
    session = get_session()
    models = list(session.models_config)
    if any(mc is config for mc in models):
        return
    if any(getattr(mc, "name", None) == config.name for mc in models):
        models = [config if getattr(mc, "name", None) == config.name else mc for mc in models]
    else:
        models.append(config)
    session.models_config = models
    _removed_configs.pop(config.name, None)


def _catalog_groups() -> dict:
    return {name: group for group, models in get_session().model_catalog.items() for name in models}


def huggingface_job_name(repo: str, taken=()) -> str:
    """The job, layer and config name of the Hugging Face model ``repo``:
    its repo's last part (``_sanitize_job_name``), "setup_53" for
    cellmap/setup-53, as it has always been. When that name is another
    repo's, one of ``taken`` (the names of the repos picked ahead of it in
    this Submit) or a model of the session's from another repo (ai-hhmi/setup-53, running
    as setup_53), it is named with its organization, cellmap_setup_53, so
    both run, each with its own job and layer, and the first keeps its name.
    A repo the session has a model of keeps that model's name, whatever is
    ticked beside it."""
    base = _sanitize_job_name(repo.split("/")[-1])
    configs = configs_by_name()
    for name, config in configs.items():
        if listed_repo(config) == repo and name not in taken:
            return name
    if base in taken or listed_repo(configs.get(base)) not in (None, repo):
        return _sanitize_job_name(repo.replace("/", "_"))
    return base


def huggingface_job_names(repos) -> dict:
    """``{repo: name}`` for ``repos`` in their order, each named
    ``huggingface_job_name`` after those before it: the name each model of a
    Hugging Face list runs as, which the Models tab's list and the
    ranking's show it under, so a model reads the same in both, in Loaded
    models and as its layer."""
    names = {}
    for repo in repos:
        names[repo] = huggingface_job_name(repo, set(names.values()))
    return names


def _picked(names, hf_repos, bioimage_models, cellpose_models, run_voxel_sizes) -> list:
    """``[(name, config)]`` for everything ticked, in the order the tab lists
    them: the catalog's models, Hugging Face's, the zoo's, the Cellpose
    panel's, then the models ticked by name alone (one that Add a model
    started, or that the YAML the dashboard was started with did, stopped
    since and ticked again: no catalog entry names them, so their config
    starts them, the one a ✕ put aside when it removed the model; not a
    finetuned model's, whose server is its finetune job's).

    A catalog model, a Hugging Face one and one ticked by name is run at its
    ``run_voxel_sizes`` entry, by the name or repo it is ticked by, and at
    its own voxel size without one. A running Hugging Face model is ticked by
    its repo and, as a running model, by its name too: its repo's entry
    decides, as its repo's config is the one started.

    Each config is built here, before anything is stopped or started, so a
    bad entry refuses the whole Submit (ValueError) rather than half of it.
    Two Hugging Face repos of one name under two organizations (cellmap/X
    and ai-hhmi/X) are both started, each under a name of its own
    (``huggingface_job_name``). Any other name picked twice keeps its first
    config: the Cellpose panel's row
    wins over a YAML's model of the same name (a YAML's "cellpose_sam"
    serving probability, and the panel's cpsam with flows), the panel's
    settings being the ones asked for.
    """
    session = get_session()
    picked, taken = [], set()

    def add(name, config):
        if name not in taken:
            taken.add(name)
            picked.append((name, config))

    for group in session.model_catalog.values():
        for name, folder in group.items():
            if name in names:
                add(name, _built({"type": "cellmap", "folder_path": folder, "name": name,
                                  "run_voxel_size": run_voxel_sizes.get(name)}, name))
    if hf_repos:
        from cellmap_flow.models.hf_catalog import cached_huggingface_models, listed_entry

        # As the list has each: a mia-train model's repo is type mia.
        listed = cached_huggingface_models() or {}
    hf_names = set()
    for repo in hf_repos:
        name = huggingface_job_name(repo, hf_names)
        hf_names.add(name)
        add(name, _built({**listed_entry(repo, listed.get(repo), name),
                          "run_voxel_size": run_voxel_sizes.get(repo)}, repo))
    for config in _bioimage_configs(bioimage_models) + _cellpose_configs(cellpose_models):
        add(config.name, config)
    configs = configs_by_name()
    for name in names:
        config = configs.get(name) or _removed_configs.get(name)
        if name not in taken and config is not None and not isinstance(config, FinetuneModelConfig):
            add(name, _at_run_voxel_size(config, run_voxel_sizes.get(name)))
    return picked


class EnvsNotInstalled(Exception):
    """A Submit whose models run in pixi environments that are not installed
    yet, and that did not agree to install them: nothing was stopped or
    started. ``missing`` is ``{env: [model name, ...]}`` (envs.to_install),
    for the Models tab to ask with."""

    def __init__(self, missing: dict):
        self.missing = missing
        # As the 409's ``needs_install`` lists them.
        self.needs = [{"env": env, "models": names} for env, names in missing.items()]
        super().__init__("; ".join(
            f"{', '.join(names)} {'runs' if len(names) == 1 else 'run'} in the pixi environment {env!r}, "
            "which is not installed yet" for env, names in missing.items()
        ))


def agree_to_install(configs, install_envs) -> List[str]:
    """The pixi environments ``configs`` (model configs about to start) run
    in that are not installed yet (envs.to_install), now agreed to be
    installed before their first job, sorted. Raises EnvsNotInstalled, with
    nothing agreed, when one of them is neither named in ``install_envs``
    (the request's agreement) nor agreed to earlier: what the Models tab's
    Submit and its Add a model both ask with."""
    from cellmap_flow.models import envs

    to_install = envs.to_install(configs)
    agreed = set(install_envs or ())
    unagreed = {env: names for env, names in to_install.items() if env not in agreed and not install_allowed(env)}
    if unagreed:
        raise EnvsNotInstalled(unagreed)
    allow_install(to_install)
    return sorted(to_install)


def update_run_models(names: List[str], hf_repos: List[str] = None, bioimage_models: List[dict] = None,
                      cellpose_models: List[dict] = None, run_voxel_sizes: dict = None,
                      install_envs: List[str] = None) -> List[str]:
    """Run ``names`` (catalog models, and models ticked by name), ``hf_repos``,
    ``bioimage_models`` ({"id", "voxel_size"} each) and ``cellpose_models``
    ({"model", "voxel_size", "output", "do_3d", "stitch_threshold"} each),
    and stop every other model. ``run_voxel_sizes`` ({name or repo: [z, y,
    x]}) is what voxel size a catalog, Hugging Face or by-name model is run
    at, when not its own (``_picked``). A model running on another dataset
    than the one open, its server unable to switch, is started again on
    it. A ValueError, before anything
    changes, when an entry cannot be built: a zoo model needs a voxel size, a
    Cellpose model's settings are missing or wrong, a catalog folder is not
    there, a model that reads its input itself is given a run voxel size.

    A model to start whose pixi environment is not installed yet needs the
    Submit to agree to install it, by naming it in ``install_envs``; one
    agreed to before in this process needs nothing more. Otherwise
    EnvsNotInstalled, before anything changes, which the Models tab asks
    about. Returns the environments this Submit installs before their
    models' jobs (jobs.launch._install_env_first), [] for none.

    When the chain has no input normalizers, the first model started that
    declares some (an onnx model's manifest) sets them, as part of its start
    (routes.pipeline.set_declared_input_norm). When it has no
    postprocessing, the step a model's metadata declares is applied after
    it (a sigmoid), or else the sigmoid a model's logits need, is set once
    the servers are up and say what each output is (run_model). Any other
    chain is left as it is, and only the page's Apply changes it; but for
    postprocessing the dashboard set (an Apply over models, a start) when
    none of the models running before this Submit is left after it, which
    is cleared before the starts
    (routes.pipeline.reset_postprocess_of_models_gone)."""
    # One Submit at a time, from deciding what starts to its launches being
    # counted as running: two at once (the page's button pressed again while
    # the first's answer was slow to come back) each found the model not
    # started yet, and each submitted a GPU job for it.
    with _submit_lock:
        return _update_run_models(names, hf_repos, bioimage_models, cellpose_models, run_voxel_sizes, install_envs)


_submit_lock = threading.Lock()


def _update_run_models(names, hf_repos, bioimage_models, cellpose_models, run_voxel_sizes, install_envs):
    session = get_session()
    picked = _picked(names, hf_repos or [], bioimage_models or [], cellpose_models or [], run_voxel_sizes or {})

    # A running model whose run voxel size was changed, or a Cellpose model's
    # voxel size, output or slice linking, is stopped and started again with
    # them: its name does not say them, so it would otherwise be kept as it
    # was, and the change silently ignored. So is one whose server serves
    # another dataset than the one open (its switch failed: a server from
    # before switching, or one started without a token), as the Loaded
    # models list says Submit does; not one whose switch is still under way.
    elsewhere = {j.model_name for j in session.jobs if not _owned_by_finetune(j) and not session.on_current_dataset(j)
                 and getattr(j, "switching_to", None) != session.dataset_path}
    restarted = {name for name, config in picked if _settings_changed(config) or name in elsewhere}
    kept = (set(names) | {name for name, _ in picked}) - restarted
    # Not a finetune job's server (finetune_layers marks it): it is the
    # training job itself, and its name, new with each iteration, has no
    # box on a Models tab rendered before it, so every Submit bkilled it.
    to_be_killed = [j for j in session.jobs if j.model_name not in kept and not _owned_by_finetune(j)]
    names_running = running_names() - {j.model_name for j in to_be_killed}
    starting = [(name, config) for name, config in picked if name not in names_running]

    installing = agree_to_install([config for _, config in starting], install_envs)

    # The models that were running and still are once this Submit's stops and
    # starts are done, one started again with other settings among them.
    staying = running_names() & (names_running | {name for name, _ in starting})
    _stop_jobs(to_be_killed)
    # A chain with no input normalizers takes the first starting model's
    # declared ones, before the blob its layers are drawn with is taken, so
    # they are drawn through them (routes.pipeline.set_declared_input_norm).
    # After the stop, so the layers of the models stopped are not redrawn.
    from cellmap_flow.dashboard.routes.pipeline import reset_postprocess_of_models_gone, set_declared_input_norm

    # Postprocessing the dashboard set for models none of which is left is
    # cleared first, so the starts set what these models declare or need.
    if starting:
        reset_postprocess_of_models_gone(staying)
    set_declared_input_norm([config for _, config in starting])
    st_data = session.layer_blob()
    for name, config in starting:
        _keep_config(config)
        # launch_entry, not to_dict(): a Hugging Face model's to_dict() fetches its metadata.
        logger.info(f"To be submitted: {name} ({config.launch_entry})")
        _launch(name, run_model, config, st_data)
    return installing


def listed_repo(config):
    """The Hugging Face repo ``config`` serves, as the Hugging Face list
    lists it: a huggingface model's, or a mia model's from a repo (not one
    from a folder); None for any other."""
    if isinstance(config, HuggingFaceModelConfig) or (isinstance(config, MiaModelConfig) and config.repo):
        return config.repo
    return None


def served_at_run_voxel_size() -> list:
    """The configs of the models running or starting at a voxel size not
    their own (``ModelConfig.run_voxel_size``): the Models tab fills in their
    rows' Run at (nm) with it, the catalog's from the page
    (routes/index_page) and Hugging Face's from its listing
    (routes/models)."""
    running = running_names()
    return [mc for mc in get_session().models_config
            if getattr(mc, "run_voxel_size", None) is not None and getattr(mc, "name", None) in running]


# Where each model on the Loaded models list came from: the "source" of its
# entry, which js/dashboard/models/loaded.js labels. The browser's backend
# (web/src/backend/routes/models.ts) answers the same keys.
SOURCES = ("catalog", "huggingface", "bioimage", "cellpose", "added", "finetuned")


def _finetune_note(training):
    """What ✕ does to a finetune job's model, whose server is ``training``
    (its FinetuneJob): whether that job has ended, the entry's note, and,
    while the job is alive, what the ✕ asks before it cancels the job."""
    from cellmap_flow.finetune.job_manager.state import TERMINAL_STATUSES

    if training is None:
        return True, "Its finetune job is not known here any more: ✕ takes its layer away.", None
    status = training.status.value
    if training.status in TERMINAL_STATUSES:
        return True, f"Its finetune job has ended ({status}), and its server with it: ✕ takes its layer away.", None
    # Cancelling deletes nothing: each iteration exported into the run's
    # iterations/ (run_outputs), and its serving YAML is in models/.
    return False, (
        f"Served by its finetune job ({status}): ✕ cancels that job, as Cancel on the Finetune tab "
        "does, and takes its layer away."
    ), (
        f"This model is served by its finetune job ({status}). Removing it cancels that job: "
        "Restart training is no longer possible, and any training under way stops. The weights "
        f"of each iteration it finished stay saved in {training.output_dir}.\n\n"
        "Remove it and cancel the job?"
    )


def _loaded_entry(name, job, config, catalog_group):
    """One model's entry of ``loaded_models``."""
    entry = {"name": name, "title": None, "status": "running" if job is not None else "starting", "removable": True,
             "note": None, "confirm": None, "hf_id": None, "zoo_id": None, "cellpose": None}
    if _owned_by_finetune(job) or isinstance(config, FinetuneModelConfig):
        from cellmap_flow.dashboard.finetune_layers import training_job_of

        training = training_job_of(job) if _owned_by_finetune(job) else None
        base = training.model_name if training is not None else None
        entry.update(source="finetuned", detail=f"from {base}" if base else None)
        if _owned_by_finetune(job):
            ended, note, confirm = _finetune_note(training)
            entry.update(note=note, confirm=confirm, status="running" if not ended else "ended")
    elif listed_repo(config):
        entry.update(source="huggingface", detail=config.repo, hf_id=config.repo)
    elif isinstance(config, BioModelConfig):
        # Its title in the zoo's list, as its row there shows it, when the list is cached.
        listed = bioimage_catalog.find_bioimage_model(config.model)
        entry.update(source="bioimage", detail=config.model, zoo_id=config.model, title=listed["name"] if listed else None)
    elif isinstance(config, CellposeModelConfig):
        output = config.output + (", 3D" if config.do_3d else "")
        entry.update(source="cellpose", detail=f"{config.pretrained_model}, {output}")
        # Its row in the Cellpose panel, to untick.
        if is_panel_cellpose(config):
            entry["cellpose"] = {"model": config.pretrained_model, "output": config.output, "do_3d": config.do_3d}
    elif catalog_group is not None:
        entry.update(source="catalog", detail=catalog_group)
    else:
        from cellmap_flow.models.registry import cli_name_of

        entry.update(source="added", detail=cli_name_of(type(config)) if config is not None else None)
    session = get_session()
    if job is not None and entry["status"] != "ended" and not session.on_current_dataset(job):
        if getattr(job, "switching_to", None) == session.dataset_path:
            entry["status"] = "switching"
        else:
            # The note is the ✕'s tooltip too, so it says what the ✕ does:
            # a finetune job's own note, which says what it does to the job.
            reason = getattr(job, "switch_error", None) or "it reads another dataset"
            then = entry["note"] or "Submit starts it again on this volume; ✕ stops it."
            entry.update(status="not on this volume", note=f"Not shown on this volume: {reason}. {then}")
    return entry


def loaded_models() -> list:
    """The models running and starting, for the Models tab's Loaded models
    list: the session's jobs in order, then the launches not returned yet.

    Each is ``{"name"`` (the name it runs as, its layer's), ``"title"`` (a
    zoo model's title in the zoo's list, shown with its name; else None),
    ``"source"`` (one of SOURCES), ``"detail"`` (the
    catalog group, the repo, the zoo id, the Cellpose model and output, the
    model type, or the base a finetune started from), ``"status"``
    ("running", "starting", "ended" for a finetune job's model whose job
    has, "switching" while its server opens the dataset just opened, "not
    on this volume" when it serves another: services.datasets),
    ``"removable"`` (true: every model's ✕ works), ``"note"`` (what ✕
    does, for a finetune job's, and why a model is not on this volume),
    ``"confirm"`` (what ✕ asks first, when it
    does more than stop the model: a finetune job's, which it cancels; else
    None), and what the tab's rows know it by, to untick them: ``"hf_id"``
    (the Hugging Face row's repo), ``"zoo_id"`` (the zoo row's id) and
    ``"cellpose"`` ({model, output, do_3d} of its Cellpose panel row)``}``.
    """
    session = get_session()
    configs, groups = configs_by_name(), _catalog_groups()
    jobs = list(session.jobs)
    with _launching_lock:
        launching = list(_launching)  # a withdrawn launch is no longer among them
    loaded, seen = [], set()
    for name, job in [(j.model_name, j) for j in jobs] + [(name, None) for name in launching]:
        if name in seen:
            continue
        seen.add(name)
        loaded.append(_loaded_entry(name, job, configs.get(name), groups.get(name)))
    return loaded


class NotRemovable(Exception):
    """A model ✕ could not remove: a finetune job's, whose job could not be cancelled."""


def remove_model(name: str, *, cancel_finetune=True) -> list:
    """Stop the one model ``name`` and take its layer away; every other
    model, and anything ticked on the Models tab and not submitted, stays as
    it is. Returns the Loaded models list as it is then.

    A running model's job is killed and forgotten, as Submit does for one
    unticked. A model still starting is withdrawn: a job of it waiting in a
    queue is killed now, and whatever its launch still starts is stopped
    as it comes up (``_start``), so a Submit may start it again at once. A
    finetune job's model is that job's server: while the job is alive, ✕
    (once the page has asked, see _finetune_note) cancels it as the
    Finetune tab's Cancel does, and NotRemovable if it cannot; once the job
    has ended, its server has too, and only its layer and its entry among
    the jobs are left to take away. With ``cancel_finetune`` False a live
    job is left running and its model only forgotten here: for a layer
    deleted in the viewer, which cannot ask first (``_layers_deleted``).
    The model's config goes with it, so Export Config no longer lists a
    model taken off (a model unticked on Submit keeps its config, for the
    Models tab's rows and the pipeline builder). It is kept aside
    (``_removed_configs``) for the model's row, ticked again, to start it.

    Raises LookupError when no model of that name is running or starting.
    """
    session = get_session()
    jobs = [j for j in session.jobs if j.model_name == name]
    with _launching_lock:
        launch = _launching.get(name)
    if not jobs and launch is None:
        raise LookupError(f"No model named {name} is running")
    for job in jobs:
        if cancel_finetune and _owned_by_finetune(job):
            from cellmap_flow.dashboard.finetune_layers import training_job_of
            from cellmap_flow.finetune.job_manager.state import TERMINAL_STATUSES

            training = training_job_of(job)
            ended, _, _ = _finetune_note(training)
            if not ended:
                # Its server is the job itself: cancelled as the Finetune tab's Cancel does it.
                session.finetune_job_manager.cancel_job(training.job_id)
                if training.status not in TERMINAL_STATUSES:
                    raise NotRemovable(
                        f"{name}: its finetune job could not be cancelled (the dashboard's log says why); "
                        f"it is still {training.status.value}."
                    )

    if launch is not None:
        with _launching_lock:
            launch.withdrawn = True
            if _launching.get(name) is launch:
                del _launching[name]
        for job in starting_jobs():
            if getattr(job, "model_name", None) == name:
                logger.info(f"Killing '{name}', removed from the loaded models while it was starting")
                job.kill()
    _stop_jobs(jobs)
    session.forget_layer(name)
    config = configs_by_name().get(name)
    if config is not None and not isinstance(config, FinetuneModelConfig):
        _removed_configs[name] = config
    drop_config(name)
    logger.info(f"Removed model {name}")
    return loaded_models()


def watch_layer_deletes(viewer):
    """Have a layer the person deletes in ``viewer`` (the trash button of a
    layer in neuroglancer's top bar, or Delete layer in its panel) mean what
    it shows (``_layers_deleted``). Called for each viewer the dashboard
    makes: /api/set-data's and the CLIs'.

    Neuroglancer calls a state's changed callbacks from the thread that
    changed it, holding the state's lock, so this one only compares the
    layers with the state's before and hands any deleted to a thread of its
    own (stopping a model bkills its job). A change the browser made is one
    whose generation neuroglancer names ``<client id>/<generation>``
    (server.SetStateHandler), where this process's own are bare tokens: a
    layer the dashboard takes away itself (a ✕, a Submit, a finetune's next
    iteration in place of its last) is not the person's.
    """
    shown = [_layer_list(viewer.shared_state.raw_state)]

    def changed():
        layers = _layer_list(viewer.shared_state.raw_state)
        deleted = deleted_layers(shown[0], layers)
        shown[0] = layers
        if deleted and "/" in viewer.shared_state.state_generation:
            threading.Thread(target=_layers_deleted, args=(deleted,), daemon=True).start()

    viewer.shared_state.add_changed_callback(changed)


def _layer_list(raw_state):
    """A viewer state's layers, as the JSON list neuroglancer keeps."""
    layers = raw_state.get("layers") if isinstance(raw_state, dict) else None
    return list(layers) if isinstance(layers, list) else []


# One deletion handled at a time: the record's numbers count up.
_deleting = threading.Lock()


def _layers_deleted(names):
    """The layers ``names``, deleted by the person in the viewer. A model's is
    that model stopped as its ✕ on the Loaded models list stops it
    (``remove_model``), and recorded in the session's ``deleted_in_viewer``
    for the list to untick its rows, as the ✕ does. A finetune job's model
    whose job is alive is forgotten rather than stopped: its ✕ cancels the
    job after asking, which a deleted layer cannot, so the job is left to
    the Finetune tab, and a Restart shows its next iteration.

    Any other layer is only gone. What redraws the viewer on its own does
    not draw it again (the raw: routes.pipeline's _set_chain_and_redraw; the
    annotated regions' boxes, but for their Redraw button:
    overlay.refresh_annotated_regions_layer), and the others are drawn only
    when asked for (a volume added to the viewer, a region marked as good).
    A paint volume stays the session's: its manifest, on disk, is what a
    restart and a resumed session train on.
    """
    session = get_session()
    with _deleting:
        for name in names:
            entry = next((m for m in loaded_models() if m["name"] == name), None)
            if entry is None:
                continue
            try:
                remove_model(name, cancel_finetune=False)
            except LookupError:
                continue  # stopped meanwhile
            except Exception as e:
                # On a thread of its own, whose exceptions reach only the terminal.
                logger.error(f"Could not stop {name}, whose layer was deleted in the viewer: {e}", exc_info=True)
                continue
            number = 1 + max((d["number"] for d in session.deleted_in_viewer), default=0)
            untick = {key: entry[key] for key in ("name", "hf_id", "zoo_id", "cellpose")}
            session.deleted_in_viewer = [d for d in session.deleted_in_viewer if d["name"] != name] + [
                {"number": number, **untick}]
            logger.info(f"Stopped {name}: its layer was deleted in the viewer")
