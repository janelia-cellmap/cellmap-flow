"""
YAML-based CLI for running multiple models.
Uses YAML configuration files for batch processing.

This dynamically discovers ModelConfig subclasses just like cellmap_flow,
making it easy to add new model types without modifying this file.
"""

import os
import sys
import logging
import click
from typing import TYPE_CHECKING, List
from concurrent.futures import ThreadPoolExecutor, as_completed

from cellmap_flow.jobs.launch import install_cleanup_handlers
from cellmap_flow.jobs.spec import JobStartError
from cellmap_flow.serving.launch import launch
from cellmap_flow.config.yaml import ConfigError, load_config
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.jobs.settings import launcher_settings
from cellmap_flow.cli.common import StartupProblem, agree_to_install, log_level_option, plain_failures

if TYPE_CHECKING:  # ModelConfig is only needed for the annotation below
    from cellmap_flow.models.models_config import ModelConfig

logger = logging.getLogger(__name__)


def _step_names(chain) -> str:
    """The names of a json_data chain's steps, for a log line: the dict form
    is keyed by name, the list form names each step. "none" for an empty
    chain. (The whole json_data was logged, parameters and all: one line of
    dicts nobody read.)"""
    if isinstance(chain, dict):
        names = list(chain)
    elif isinstance(chain, (list, tuple)):
        names = [str(step.get("name", "?")) if isinstance(step, dict) else str(step) for step in chain]
    else:
        names = []
    return ", ".join(names) if names else "none"

EXTRA_LAYER_TYPES = ("image", "segmentation")


def extra_layer_entries(config) -> list:
    """The YAML's ``extra_layers``, checked; [] when there are none.

    Each entry is ``{name, path, layer_type?, shader?, blend?,
    disable_meshes?}``: a volume shown beside the raw data under ``name``.

    Raises:
        ConfigError: an entry lacks a name or path, repeats a name or uses
            the raw layer's (its dataset's, viewer.layers.raw_layer_name),
            or has an unknown layer_type.
    """
    entries = config.get("extra_layers") or []
    if not isinstance(entries, list):
        raise ConfigError("YAML 'extra_layers' must be a list")
    from cellmap_flow.viewer.layers import raw_layer_name

    names = {raw_layer_name(config.get("data_path"))}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("name") or not entry.get("path"):
            raise ConfigError(f"Each extra_layers entry needs a name and a path: {entry!r}")
        if entry["name"] in names:
            raise ConfigError(f"extra_layers name {entry['name']!r} is taken")
        names.add(entry["name"])
        if entry.get("layer_type", "image") not in EXTRA_LAYER_TYPES:
            raise ConfigError(
                f"extra_layers {entry['name']!r}: layer_type must be one of {EXTRA_LAYER_TYPES}"
            )
    return entries


def build_extra_layers(entries) -> dict:
    """``{name: neuroglancer layer}`` for extra_layers entries.

    Read as stored, without the input normalizers. An image entry's
    ``shader`` and ``blend`` are applied to its layer; a segmentation colours
    its ids itself, and has no blend. An entry whose volume cannot be opened
    is left out, rather than stopping the dashboard, and the dashboard's
    page says so (Session.notify), as the log does.
    """
    from cellmap_flow.io.check import DatasetProblem, check_dataset
    from cellmap_flow.viewer.raw import get_raw_layer

    layers = {}
    for entry in entries:
        name = entry["name"]
        segmentation = entry.get("layer_type", "image") == "segmentation"
        try:
            check_dataset(entry["path"])
            layer = get_raw_layer(
                entry["path"],
                normalize=False,
                segmentation=segmentation,
                disable_meshes=bool(entry.get("disable_meshes", False)),
            )
        except Exception as e:
            logger.error(f"Could not open extra layer {name!r} ({entry['path']}): {e}")
            why = str(e) if isinstance(e, DatasetProblem) else f"{entry['path']} could not be opened: {e}"
            get_session().notify(
                f"The layer {name} is not shown.",
                f"{why} Correct its path under extra_layers in the config file and start again; "
                "everything else is running.",
            )
            continue
        if segmentation:
            if entry.get("shader") or entry.get("blend"):
                logger.warning(f"Extra layer {name!r} is a segmentation: ignoring shader and blend")
        else:
            if entry.get("shader"):
                layer.shader = entry["shader"]
            if entry.get("blend"):
                layer.blend = entry["blend"]
        layers[name] = layer
    return layers


def run_multiple(
    models: List["ModelConfig"],
    dataset_path: str,
    charge_group: str,
    queue: List[str],
    wrap_raw: bool = True,
    resample: bool = True,
) -> None:
    """
    Submit multiple model inference jobs, then serve the dashboard.

    Args:
        models: List of ModelConfig instances to run, each through
            ``serving.launch.launch`` (which applies its ``scale``)
        dataset_path: Base path to the dataset
        charge_group: Billing/chargeback group
        queue: The GPU queues each job may run on (a list)
        resample: start each server with --resample, else --no-resample (the YAML's ``resample``)
    """
    # Imported here so --help and config errors do not pay for the dashboard.
    from cellmap_flow.dashboard.services.launch import at_native_voxel_size

    def _submit_model(model):
        model_name = getattr(model, "name", None) or type(model).__name__
        logger.info(f"Submitting job for model: {model_name}")
        # As the dashboard's own starts do (services.launch.run_model): the
        # config the dashboard keeps says the voxel size the model runs at.
        at_native_voxel_size(model, dataset_path)
        launch(model, dataset_path, queue=queue, charge_group=charge_group, resample=resample)
        return model_name

    # Asked here, before the launches' threads: a question from one of them
    # would interleave with the others' logging.
    agree_to_install(models)
    # {model name: why it did not start}
    failed = {}
    if models:
        with ThreadPoolExecutor(max_workers=len(models)) as executor:
            futures = {executor.submit(_submit_model, model): model for model in models}
            for future in as_completed(futures):
                try:
                    name = future.result()
                    logger.info(f"Job for {name} is ready")
                except Exception as e:
                    model = futures[future]
                    model_name = getattr(model, "name", None) or type(model).__name__
                    logger.error(f"Failed to start job for {model_name}: {e}")
                    failed[model_name] = str(e)

    # Some models starting is worth a dashboard; none of them is a failed
    # run, not an empty viewer to leave running. Each one's reason is in
    # the error, which ends the command's output: the log lines that gave
    # it are far above by then.
    if models and len(failed) == len(models):
        raise JobStartError(
            "None of the config file's models started, so there is nothing to show:\n"
            + "\n".join(f"  - {name}: {why}" for name, why in failed.items())
        )
    # A model that did not start beside ones that did: the dashboard opens
    # without its layer, and says so on its page, where the person is
    # looking; its job's own output is under Show Job Logs (jobs.launch
    # failed_starts).
    for name, why in failed.items():
        get_session().notify(
            f"The model {name} did not start, so it has no layer.",
            f"{why} What its job printed is on the Models tab, under Show Job Logs. "
            "Correct the config file and start again; the other models are running.",
        )

    # Imported here so --help and config errors do not pay for the viewer
    # stack (~16s before this).
    from cellmap_flow.dashboard.services.startup import generate_neuroglancer_url

    # Serves the dashboard; does not return.
    generate_neuroglancer_url(dataset_path,wrap_raw=wrap_raw)


@click.command(name="yaml")
@click.argument("config_path", type=click.Path(exists=True), required=False)
@log_level_option()
@click.option("--list-types", is_flag=True, help="List available model types and exit")
@click.option(
    "--validate-only",
    is_flag=True,
    help="Validate YAML configuration without running jobs",
)
@click.pass_context
@plain_failures
def main(ctx, config_path: str, list_types: bool, validate_only: bool):
    """
    Run multiple model inference jobs from a YAML configuration file.

    The YAML file should have the following structure:

    \b
    data_path: /path/to/data
    charge_group: my_group # on the cluster; not needed without bsub
    queue: gpu_h100        # optional; one GPU queue, or a list of them
                           # ([gpu_h100, gpu_h200]): each job goes to the one
                           # with the most free GPUs, and moves to the next
                           # if it has not started in 3 minutes. Defaults to
                           # the saved queues, else every GPU queue.
    walltime: "08:00"      # optional; LSF run limit, "HH:MM" or minutes.
                           # Without it the queue's own default applies,
                           # which is 2 hours on the Janelia GPU queues.
    cycle_gpu_queues: true # optional; false pins each job to the first of
                           # `queue` above instead of moving it on.
    wrap_raw: true         # optional; false serves raw straight from the file
    resample: true         # optional, the default: resample the data to each
                           # model's input voxel size when it has no level at
                           # it; false reads the nearest level as if it were.
    extra_layers:          # optional; more volumes to show beside the raw data
      - name: mito_pred
        path: /path/to/pred.zarr/mito
        shader: "..."      # optional, image layers only
        blend: additive    # optional, image layers only
      - name: instances
        path: /path/to/instances.zarr/s0
        layer_type: segmentation  # default: image
        disable_meshes: true      # optional; no meshes computed on a pick
    json_data:             # optional; normalization and postprocessing
      input_norm:
        MinMaxNormalizer: {min_value: 0, max_value: 255}
        LambdaNormalizer: {expression: "x*2-1"}
      postprocess:
        SigmoidPostprocessor: {}
    models:
      - type: dacapo
        name: my_model
        run_name: my_run
        iteration: 100
      - type: fly
        name: fly_model
        checkpoint: /path/to/checkpoint.ts
        classes: [mito, er, nucleus]
        resolution: [4, 4, 4]

    Models may also be given as a mapping, where each key is the model name:

    \b
    models:
      my_model:
        type: dacapo
        run_name: my_run

    json_data is an inline mapping (or a JSON string), not a path to a file.

    Model types are automatically discovered from ModelConfig subclasses.
    Use --list-types to see all available types.

    Examples:

    \b
        cellmap_flow yaml config.yaml
        cellmap_flow yaml config.yaml --log-level DEBUG
        cellmap_flow yaml --list-types
        cellmap_flow yaml config.yaml --validate-only
    """
    # List available model types
    if list_types:
        from cellmap_flow.models import registry

        model_types = registry.model_types()
        click.echo("Available model types:\n")
        for type_name, config_class in sorted(model_types.items()):
            click.echo(f"  {type_name:20s} - {config_class.__name__}")

            required = registry.required_params(config_class)
            if required:
                click.echo(f"                       Required: {', '.join(required)}")

        click.echo("\nSee example YAML configuration in the docstring with --help")
        return

    # Ensure config_path is provided when not listing types
    if not config_path:
        click.echo("Error: Missing argument 'CONFIG_PATH'.")
        click.echo(f"Try '{ctx.command_path} --help' for help.")
        sys.exit(1)

    # Everything that can be checked is, here and below, before any job is
    # submitted or environment installed: the file, the dataset, each model's
    # entry and the files it names. What fails says so as the command's last
    # lines (StartupProblem): no page exists yet to say it on.
    # Imported here so --help does not pay for the array readers.
    from cellmap_flow.io.check import DatasetProblem, check_dataset

    logger.info(f"Loading configuration from: {config_path}")
    try:
        config = load_config(config_path)
        extra_layers = extra_layer_entries(config)
        check_dataset(config["data_path"])
    except DatasetProblem as e:
        raise StartupProblem(f"The config file's data_path cannot be opened. {e}")
    except ConfigError as e:
        raise StartupProblem(str(e))

    # Handle optional json_data for normalization/postprocessing
    if "json_data" in config:
        json_data = config["json_data"]
        logger.info(f"Input normalization: {_step_names(json_data.get('input_norm'))}; "
                    f"postprocessing: {_step_names(json_data.get('postprocess'))}")
        from cellmap_flow.pipeline_spec import PipelineSpec

        # The dashboard's chain, as if submitted there: the live steps and
        # the steps as written, which pipeline_spec (the finetune manifest,
        # the exported YAML, the builder) then reads.
        get_session().set_pipeline(PipelineSpec.from_json_data(json_data, strict=True))
    else:
        logger.info("Using default normalization and postprocessing")

    data_path = config["data_path"]
    charge_group = config["charge_group"]
    queue = config["queue"]
    wrap_raw = config.get("wrap_raw", True)
    # Optional; falls back to the cached dashboard setting, then to the
    # site's default_walltime (jobs/site.py). Accepts "08:00" or plain minutes.
    walltime = config.get("walltime")
    # Optional; None means "leave whatever the dashboard setting is". Only an
    # explicit false pins submissions to the first of `queue`.
    cycle_gpu_queues = config.get("cycle_gpu_queues")

    # The launcher settings; they are saved below, once this is a real run
    # rather than a --validate-only check.
    settings = launcher_settings()
    settings.queue = queue
    settings.charge_group = charge_group
    if walltime:
        settings.walltime = walltime
    if cycle_gpu_queues is not None:
        settings.cycle_gpu_queues = bool(cycle_gpu_queues)

    logger.info(f"Data {data_path}; charge group {charge_group}; queues {', '.join(queue)}")
    if not settings.cycle_gpu_queues:
        logger.info(f"GPU queue cycling: off (jobs wait for {queue[0]})")

    # Build model configuration objects dynamically
    logger.debug("Building model configurations...")
    session = get_session()
    if config["models"]:
        from cellmap_flow.models.registry import build_models

        try:
            # A relative path an entry gives (an onnx model's downloaded
            # file) is the YAML's folder's, not the working directory's.
            session.models_config = build_models(
                config["models"], base_dir=os.path.dirname(os.path.abspath(config_path))
            )
        except ConfigError as e:
            raise StartupProblem(f"The config file's models cannot be used. {e}")
        from cellmap_flow.models.registry import missing_files

        for model in session.models_config:
            for parameter, path in missing_files(model):
                raise StartupProblem(
                    f"The config file's model {model.name} names a file that is not there: "
                    f"{parameter}: {path}\nCheck the path for a typo, and that this account may read it."
                )
    else:
        session.models_config = []
        logger.info("No models configured — starting dashboard for interactive use")

    logger.info(f"Configured {len(session.models_config)} model(s):")
    for i, model in enumerate(session.models_config, 1):
        model_name = getattr(model, "name", None) or type(model).__name__
        logger.info(f"  {i}. {model_name} ({type(model).__name__})")

    # Validation mode - exit without running
    if validate_only:
        click.echo("\n✓ Configuration is valid!")
        click.echo(f"  - Models: {len(session.models_config)}")
        click.echo(f"  - Data path: {data_path}")
        click.echo(f"  - Queues: {', '.join(queue)}")
        if extra_layers:
            click.echo(f"  - Extra layers: {len(extra_layers)}")
        return

    settings.save()
    session.extra_layers = build_extra_layers(extra_layers)
    # Also for the models launched later from the dashboard, its finetunes
    # and its blockwise runs, not only for the YAML's own models.
    session.resample = config.get("resample", True)

    # Run the models; Ctrl+C or SIGTERM from here on kills what was started.
    install_cleanup_handlers()
    try:
        run_multiple(
            session.models_config, data_path, charge_group, queue, wrap_raw=wrap_raw,
            resample=session.resample,
        )
    except JobStartError as e:
        from cellmap_flow.jobs.launch import SERVER_LOG_DIR

        raise StartupProblem(
            f"{e}\nWhat each model's job printed is in a file named after the model, in {SERVER_LOG_DIR}."
        )


if __name__ == "__main__":
    from cellmap_flow.plugins import load_plugins

    load_plugins()
    main()
