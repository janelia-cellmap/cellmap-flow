"""What the dashboard shows of a finetune job's model as it trains.

The job manager (finetune.job_manager) knows nothing of the viewer:
it tells its listeners when a job's inference server is up and when an
iteration finishes (FinetuneJobListener). The dashboard's listener,
``FinetuneLayerListener``, answers each event with the dashboard's two
views of the model:

- ``add_finetuned_layer()``: its viewer layer, served by the job's server,
  replacing the previous iteration's; and its job among the session's jobs;
- ``register_finetuned_model()``: its FinetuneModelConfig among the
  session's models, so the pipeline builder offers it.

``training_job_of()`` goes the other way, from such a server's job to its
finetune job: the Models tab's Loaded models list asks whether that job is
still alive before it lets the model be removed (services.launch).

``follow_jobs(manager)`` has the listener told of a manager's jobs; the
routes that put jobs into the manager (submit, and finding the jobs of an
earlier dashboard) call it first.
"""

import logging
import threading

import neuroglancer

from cellmap_flow.dashboard.services.datasets import to_open_dataset
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.finetune.job_manager.listener import FinetuneJobListener
from cellmap_flow.finetune.job_manager.persistence import finetune_export_kwargs, recorded_model_entry
from cellmap_flow.jobs.lsf import LSFJob
from cellmap_flow.jobs.spec import JobStatus, public_server_url
from cellmap_flow.models.models_config import FinetuneModelConfig
from cellmap_flow.serving.client import fetch_model_info
from cellmap_flow.serving.restart_token import read_restart_token
from cellmap_flow.viewer.layers import (
    layer_like, limit_downloads, prediction_layer, replace_layer, unused_prediction_color,
)

logger = logging.getLogger(__name__)


def _is_finetuned_from(model_name, base_model_name):
    """Whether ``model_name`` is an iteration of a model finetuned from ``base_model_name``."""
    return bool(model_name) and model_name.startswith(f"{base_model_name}_finetuned")


def training_job_of(inference_job):
    """The FinetuneJob whose server ``inference_job`` is, by the id
    add_finetuned_layer records; None when the job manager has no such job."""
    training_job_id = getattr(inference_job, "training_job_id", None)
    return None if training_job_id is None else get_session().finetune_job_manager.jobs.get(training_job_id)


def _served_dataset(job):
    """The dataset ``job``'s server was started on, as the dashboard names it:
    the one its corrections were painted on (job_manager.submit, which
    starts the server on it), or None when that cannot be read."""
    corrections = getattr(job, "corrections_path", None)
    if not corrections:
        return None
    from cellmap_flow.finetune.job_manager.submit import extract_data_path_from_corrections

    try:
        return extract_data_path_from_corrections(corrections)
    except (OSError, ValueError) as e:
        logger.debug(f"Not known which dataset {job.job_id}'s server reads: {e}")
        return None


def add_finetuned_layer(job, model_name):
    """Add (or replace) the layer of ``job``'s model, ``model_name``.

    The layer is the one every model gets (viewer.layers.prediction_layer),
    over the job's inference server, in red; the previous iteration's layer
    (``job.finetuned_model_name``) goes. The session's jobs get a job for
    the server in place of any earlier iteration's, so Submit and the
    pipeline builder see the model as running. Nothing is added before the
    server is up.

    The server is the training job's own, one process for every iteration,
    so it serves the dataset the previous iteration's job last had it
    switch to (services.datasets), else the one the job was started on, the
    one its paint was made on. When that is not the dataset open, it is
    switched first, with the job's restart token, and no layer is drawn if
    it cannot be: the Loaded models list says why.
    """
    session = get_session()
    server_url = job.inference_server_url
    if not server_url:
        # The trainer prints its completion marker before it starts the
        # server, and with auto-serve off never starts one. A layer made
        # now had the source zarr://None/..., and came with a jobs entry
        # whose host was None -- permanently, without auto-serve.
        logger.info(f"No inference server for {model_name} yet; the layer is added once it is up.")
        return

    # A local run is a LocalJob, which has a process and no job_id.
    inference_job = LSFJob(job_id=getattr(job.lsf_job, "job_id", None) or "local", model_name=model_name)
    # The address viewers use (see jobs.spec.public_server_url); the
    # dashboard's own requests and the restart control keep server_url.
    inference_job.host = public_server_url(server_url)
    inference_job.status = JobStatus.RUNNING
    # The Finetune tab owns it: the Models tab's Submit must not kill it.
    inference_job.owned_by_finetune = True
    inference_job.training_job_id = job.job_id
    # A switch asks the server where the dashboard reaches it, with the
    # token its control routes take (a restart's).
    inference_job.control_url = server_url
    output_dir = getattr(job, "output_dir", None)
    inference_job.control_token = read_restart_token(output_dir) if output_dir else None
    previous = next((j for j in session.jobs if getattr(j, "training_job_id", None) == job.job_id), None)
    inference_job.dataset_path = (getattr(previous, "dataset_path", None) if previous is not None
                                  else _served_dataset(job))

    # Replace any old finetuned jobs for this base model. One assignment of
    # a new list, rather than filter-then-append on the shared one: this
    # runs on the monitor thread while request threads use the jobs.
    session.jobs = [
        j for j in list(session.jobs) if not _is_finetuned_from(getattr(j, "model_name", None), job.model_name)
    ] + [inference_job]
    logger.info(f"Added finetuned job to the session's jobs: {model_name}")

    # The chain as every other model's layer carries it.
    st_data = session.layer_blob()

    viewer = session.viewer
    if viewer is None:
        logger.error("The viewer is None - neuroglancer not initialized yet")
        return
    error = to_open_dataset(inference_job)
    if error:
        logger.warning(f"{model_name} is not shown: its server could not open {session.dataset_path} ({error})")
        return

    # The server is asked at the address the dashboard reaches it by; the
    # layer's source is the viewers' address. The job's record of its voxel
    # size stands in for a server too old to report one. It opens on the
    # channel picked to show of the model it finetunes, unless one was
    # picked for it (Session.shown_channel).
    # Drawn as the layer it takes over from (this name's on a re-add, else
    # the previous iteration's: paint more, train again, and the layer looks
    # as it was left, colour and contrast included). The first of a job has
    # none: it takes the look of its base model's layer, which it is compared
    # with, in a colour no layer has.
    old_layer_name = job.finetuned_model_name
    shown = {layer["name"]: layer for layer in viewer.state.to_json().get("layers", [])}
    old = shown.get(model_name) or shown.get(old_layer_name)
    layer = prediction_layer(
        model_name, inference_job.host, st_data, dataset_path=session.dataset_path, postprocess=session.postprocess,
        shader=(old or {}).get("shader"), color=unused_prediction_color(shown.values()),
        info=fetch_model_info(server_url),
        fallback_output_voxel_size=job.params.get("output_voxel_size"), channel=session.shown_channel(model_name),
    )
    if old is None:
        layer = neuroglancer.viewer_state.make_layer(layer_like(shown.get(job.model_name), layer.to_json()))
    logger.info(f"Adding neuroglancer layer: {model_name}")

    with viewer.txn() as s:
        # In place of the layer it takes over from, keeping what the user
        # set on it: its place in the list, its blending, being hidden.
        if old_layer_name and old_layer_name != model_name and old_layer_name in s.layers:
            logger.info(f"Replacing old finetuned layer: {old_layer_name}")
        replace_layer(s.layers, model_name, layer, replacing=old_layer_name)
        limit_downloads(s)

    logger.info(f"Successfully added neuroglancer layer: {model_name}")


def _yaml_model_entry(yaml_path):
    """The first models: entry of a serving YAML, or None if it cannot be read."""
    if not yaml_path:
        return None
    try:
        import yaml

        with open(yaml_path) as f:
            models = (yaml.safe_load(f) or {}).get("models") or []
    except Exception:
        return None
    entry = models[0] if models else None
    return entry if isinstance(entry, dict) and entry.get("base_model") else None


def register_finetuned_model(job, model_name):
    """Put a FinetuneModelConfig for ``job``'s model ``model_name`` among the
    session's models, in place of any earlier iteration's, so the pipeline
    builder offers it with its parameters filled in."""
    session = get_session()
    params = job.params

    # The trainer's own YAML for this iteration says exactly what it
    # exported and on which base; registering from it keeps the pipeline
    # builder's model identical to the one the YAML serves. Without one,
    # fall back to the run's latest export and the base model's entry.
    entry = _yaml_model_entry(job.model_yaml_path)
    if entry is not None:
        export = {k: entry[k] for k in ("lora_adapter_path", "weights_path") if entry.get(k)}
        base_model_dict = entry.get("base_model")
    else:
        export = finetune_export_kwargs(job.output_dir, params)
        base_model_dict = None

    # Find the base model's to_dict() among the session's models
    if base_model_dict is None:
        for mc in session.models_config or []:
            if getattr(mc, "name", None) == job.model_name:
                base_model_dict = mc.to_dict()
                break

    if base_model_dict is None:
        # The model the run's trainer was given, as its record has it: a
        # Fly, cellmap or finetune model's (job_manager.submit.model_entry).
        base_model_dict = recorded_model_entry(job.output_dir)

    if base_model_dict is None:
        # Last, rebuilt from the job's params as a Fly model. Its sizes are
        # not among them, so they are what the checkpoint's folder says, else
        # 178 in and what the network makes of it: what a Fly run's trainer
        # built before its entry was recorded.
        base_model_dict = {"type": "fly"}
        if params.get("model_checkpoint"):
            base_model_dict["checkpoint_path"] = params["model_checkpoint"]
        for key in ("channels", "input_voxel_size", "output_voxel_size"):
            if key in params:
                base_model_dict[key] = params[key]

    ft_config = FinetuneModelConfig(base_model=base_model_dict, name=model_name, scale=params.get("scale"), **export)

    # Remove any previous finetuned versions of the same base model
    session.models_config = [
        mc for mc in session.models_config if not _is_finetuned_from(getattr(mc, "name", None), job.model_name)
    ]
    session.models_config.append(ft_config)
    logger.info(f"Registered FinetuneModelConfig: {model_name}")


class FinetuneLayerListener(FinetuneJobListener):
    """The dashboard's listener: on each event, the model's layer and its
    pipeline-builder model. Either failing is logged, and does not stop the
    other."""

    def on_server_ready(self, job, url, model_name):
        self._show(job, model_name, "Failed to add finetuned model to neuroglancer")

    def on_iteration_complete(self, job, model_name):
        self._show(job, model_name, "Failed to update neuroglancer layer")

    @staticmethod
    def _show(job, model_name, failure):
        try:
            add_finetuned_layer(job, model_name)
        except Exception as e:
            logger.error(f"{failure}: {e}", exc_info=True)
        try:
            register_finetuned_model(job, model_name)
        except Exception as e:
            logger.error(f"Failed to register FinetuneModelConfig: {e}", exc_info=True)


_LISTENER = FinetuneLayerListener()
_FOLLOWING = threading.Lock()


def follow_jobs(manager):
    """Have the dashboard's listener told of ``manager``'s jobs, once however
    often this is called (request threads call it concurrently)."""
    with _FOLLOWING:
        manager.add_listener(_LISTENER)
