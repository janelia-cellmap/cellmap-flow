"""What a submission runs, and where.

The manager's submit_finetuning_job validates a request and writes the
run's directory; this module answers the questions on the way:

- ``resolve_model_type``: the trainer's ``--model-type`` for a model
  config, refusing one it cannot train; ``model_entry``: the model as the
  trainer takes it with ``--model-entry``, for the types that go that way;
- ``find_checkpoint``, ``count_corrections``: the checkpoint to start from,
  and whether the session has anything to train on;
- ``model_settings``: the channels and voxel sizes to train with;
- ``extract_data_path_from_corrections``: the raw data the job's server
  serves;
- ``build_command``: the trainer's shell command line, which LSF runs on a
  GPU node (``python -m cellmap_flow.finetune.finetune_cli``);
  ``module_command``: such a line for any module, in the model's
  environment (the web export's, finetune/export_web.py, too);
- ``launch``: that command on LSF, or here when there is no bsub;
  ``QueueFallback``: the job moved to the next of its queues when it has
  not started on one.
"""

import functools
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

from cellmap_flow.jobs import lsf as jobs_lsf
from cellmap_flow.jobs.site import current_site
from cellmap_flow.jobs.spec import JobSpec, shell_join, shell_quote
# Module globals, looked up when a job is submitted, so tests can replace
# them here.
from cellmap_flow.jobs.lsf import available as is_bsub_available
from cellmap_flow.jobs.local import run as run_locally

from cellmap_flow.finetune.options import TrainingOptions

logger = logging.getLogger(__name__)


# The model types finetune_cli takes by flags of their own; every other one
# goes as --model-entry (the model's to_dict()). fly has flags, but they
# leave out its input and output sizes and its sigmoid, which the trainer
# then took to be 178 and 56 whatever the model's were, so it goes as an
# entry too.
FLAG_MODEL_TYPES = frozenset({"dacapo", "huggingface", "script"})


def trainable_model_types() -> list:
    """The model types the trainer can train: those that say so (``ModelConfig.finetunable``)."""
    from cellmap_flow.models.registry import model_types

    return sorted(name for name, cls in model_types().items() if getattr(cls, "finetunable", False))


def resolve_model_type(model_config) -> str:
    """Infer the finetuning CLI model type from the model config.

    Raises ValueError for a type the trainer cannot train, rather than
    submitting a GPU job whose argparse exits with code 2.
    """
    model_type = getattr(type(model_config), "cli_name", "fly")
    if model_type == "fly" and "dacapo" in model_config.name.lower():
        return "dacapo"
    if model_type not in trainable_model_types():
        raise ValueError(
            f"Models of type {model_type!r} cannot be finetuned; the trainer "
            f"supports {trainable_model_types()}."
        )
    # Here, before the job manager makes the run's directory, so a refusal
    # leaves nothing behind.
    refusal = model_config.finetune_refusal()
    if refusal:
        raise ValueError(refusal)
    _check_env_can_finetune(model_config)
    return model_type


def model_entry(model_config, model_type: str, checkpoint_path: Optional[Path]) -> Optional[dict]:
    """The model as the trainer takes it with --model-entry, or None for a type
    that goes by its own flags (FLAG_MODEL_TYPES).

    The entry is the model's to_dict(), so the trainer builds the model the
    dashboard serves; ``checkpoint_path`` (find_checkpoint's) replaces the
    entry's own checkpoint, which is how an override reaches a Fly model.
    A model with an ``env`` always goes as an entry: no other flag carries
    the env, and without it the serving YAMLs the trainer writes would run
    the finetuned model in the default environment. Its type's
    ``default_env`` needs no entry: the trainer builds the same type, and
    a finetuned model runs where its base type does. So does one run at a
    voxel size not its own (``run_voxel_size``), which no flag carries
    either: the trainer would read the data at the model's own.
    """
    by_flags = not getattr(model_config, "env", None) and getattr(model_config, "run_voxel_size", None) is None
    if model_type in FLAG_MODEL_TYPES and by_flags:
        return None
    entry = model_config.to_dict()
    if checkpoint_path and "checkpoint_path" in entry:
        entry["checkpoint_path"] = str(checkpoint_path)
    return entry


def find_checkpoint(model_config, override=None) -> Optional[Path]:
    """The checkpoint to finetune from: ``override``, else the config's own.

    None when there is neither: a script model passes its script instead.
    Raises ValueError for a checkpoint that does not exist.
    """
    checkpoint_path = None

    # Check for checkpoint override first
    if override:
        checkpoint_path = Path(override)
        logger.info(f"Using checkpoint path override: {checkpoint_path}")
    # For FlyModelConfig, get checkpoint_path attribute
    elif hasattr(model_config, 'checkpoint_path') and model_config.checkpoint_path:
        checkpoint_path = Path(model_config.checkpoint_path)
        logger.info(f"Found checkpoint_path: {checkpoint_path}")

    # Validate checkpoint exists if specified
    if checkpoint_path and not checkpoint_path.exists():
        raise ValueError(
            f"Model checkpoint not found: {checkpoint_path}\n"
            f"Please verify the path exists and is accessible."
        )
    return checkpoint_path


def count_corrections(corrections_path: Path) -> int:
    """How many corrections the session holds.

    Raises ValueError when there is nothing to train on.
    """
    if not corrections_path.exists():
        raise ValueError(f"Corrections path does not exist: {corrections_path}")

    # The trainer reads the session's virtual-sources manifest and nothing
    # else, so a session without one failed on the GPU node with
    # FileNotFoundError after queueing. This used to count *.zarr
    # directories instead: always "Only 1 corrections" for a volume
    # session, and any crop zarr passed.
    from cellmap_flow.finetune.session.manifest import VIRTUAL_MANIFEST_FILENAME, read_manifest

    if read_manifest(str(corrections_path)) is None:
        raise ValueError(
            f"No {VIRTUAL_MANIFEST_FILENAME} in {corrections_path}, so there is "
            "nothing to train on. Create an annotation volume, or import crops, first."
        )
    correction_dirs = list(corrections_path.glob("*/"))
    return len([d for d in correction_dirs if (d / ".zattrs").exists()])


def model_settings(model_config, warned: set):
    """(channels, input voxel size, output voxel size) to train ``model_config`` with.

    Each is the config's own, else its geometry's, else a guess: channels
    ["mito"], 16 nm voxels. A guess is logged once per model; ``warned``
    holds the names of the models already warned about.
    """
    geometry = _geometry_lookup(model_config)

    # Get channels - try multiple attribute names
    channels = None
    for attr_name in ["channels", "classes", "class_names"]:
        channels = _get_model_metadata(model_config, attr_name, geometry)
        if channels:
            break
    made_up = {}
    if channels is None:
        channels = made_up["channels"] = ["mito"]  # Default fallback
    channels = _normalize_metadata_list(channels, ["mito"])

    # Get voxel sizes. A model run at a voxel size not its own has them in
    # its geometry alone: its attributes say its own (a fly model's
    # input_voxel_size).
    sized = model_config if getattr(model_config, "run_voxel_size", None) is None else None
    input_voxel_size = _get_model_metadata(sized, "input_voxel_size", geometry)
    if input_voxel_size is None:
        input_voxel_size = made_up["input_voxel_size"] = [16, 16, 16]
    output_voxel_size = _get_model_metadata(sized, "output_voxel_size", geometry)
    if output_voxel_size is None:
        output_voxel_size = made_up["output_voxel_size"] = [16, 16, 16]
    _warn_made_up(model_config, made_up, warned)

    input_voxel_size = _normalize_metadata_list(input_voxel_size, [16, 16, 16])
    output_voxel_size = _normalize_metadata_list(output_voxel_size, [16, 16, 16])
    return channels, input_voxel_size, output_voxel_size


def _get_model_metadata(model_config, attr_name: str, geometry):
    """``model_config``'s ``attr_name``, else its geometry's (``geometry()``),
    else None. ``model_config`` None: its geometry's alone."""
    # First try direct attribute access
    if hasattr(model_config, attr_name):
        value = getattr(model_config, attr_name, None)
        if value is not None:
            return value

    # Then the model's geometry. This used to read model_config.config,
    # which for a script, Hugging Face or DaCapo model builds the model in
    # the dashboard process -- weights download, torch.export, a CUDA
    # context -- just to read two voxel sizes and the channel names.
    # resolve_model_geometry asks the model's running server, then its
    # cache, and builds the model only when neither can answer.
    config = geometry()
    if config is not None:
        value = getattr(config, attr_name, None)
        if value is not None:
            return value

    return None


def _geometry_lookup(model_config):
    """The model's geometry (see models/geometry_cache), as a function that
    looks it up on its first call only, and never when the config says it all."""

    @functools.cache
    def geometry():
        from cellmap_flow.models.geometry_cache import resolve_model_geometry

        try:
            return resolve_model_geometry(getattr(model_config, "name", None), model_config)
        except Exception as e:
            logger.debug(f"Could not resolve the geometry of {model_config}: {e}")
            return None

    return geometry


def _warn_made_up(model_config, made_up: dict, warned: set) -> None:
    """Say, once per model, which of its settings the trainer is guessing.

    A model that says nothing of its channels or voxel sizes is trained as
    if it predicted mito at 16 nm, which is quietly wrong for most models.
    """
    name = getattr(model_config, "name", None)
    if not made_up or name in warned:
        return
    warned.add(name)
    guesses = ", ".join(f"{key}={value}" for key, value in made_up.items())
    logger.warning(
        f"Model {name!r} does not say its {', '.join(made_up)}; training it "
        f"with {guesses}. Set them in the model's config if that is wrong."
    )


def _normalize_metadata_list(value, default):
    """Return model metadata as a plain list for CLI serialization."""
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return value
    return list(value)


def extract_data_path_from_corrections(corrections_path: Path) -> str:
    """Extract dataset path from corrections metadata.

    The manifest's raw_dataset_path first -- it is what the trainer reads
    -- and only then the first correction zarr's attrs, which a crop zarr
    may not have.
    """
    from cellmap_flow.finetune.session.manifest import read_manifest

    try:
        raw = (read_manifest(str(corrections_path)) or {}).get("raw_dataset_path")
    except (OSError, ValueError):
        raw = None
    if raw:
        return raw

    # Look for first .zarr directory
    zarr_dirs = sorted(corrections_path.glob("*.zarr"))
    if not zarr_dirs:
        raise ValueError("No .zarr directories found in corrections")

    # Read .zattrs
    zattrs_file = zarr_dirs[0] / ".zattrs"
    if not zattrs_file.exists():
        raise ValueError("No .zattrs metadata found in corrections")

    with open(zattrs_file) as f:
        metadata = json.load(f)

    if "dataset_path" not in metadata:
        raise ValueError("No 'dataset_path' found in corrections metadata")

    return metadata["dataset_path"]


_TRAINER_MODULE = "cellmap_flow.finetune.finetune_cli"
# The tee the trainer's output goes through (see module_command), and the
# interpreter it runs with: this process's, as it starts, since the tee needs
# only the standard library, whichever environment the trainer runs in.
SYNCED_TEE = str(Path(__file__).resolve().parents[2] / "jobs" / "synced_tee.py")
TEE_PYTHON = sys.executable


def _model_env(model_config):
    """The environment the model is served from (``envs.model_env``: its
    ``env``, else its type's ``default_env``), or None for this one."""
    from cellmap_flow.models import envs

    return envs.model_env(model_config)


def _python_argv(model_config, module: str) -> List[str]:
    """``python -P -m module``: this interpreter, or the model's environment's.

    A model that is served from an environment of its own is trained there
    too, since the trainer builds it, and exported there, since the export
    builds it the same way. A pixi environment that cannot import the
    trainer is refused here (ValueError) rather than as a job that dies on
    its first import.
    """
    env = _model_env(model_config)
    if not env:
        return [sys.executable, "-P", "-m", module]
    from cellmap_flow.models import envs

    _check_env_can_finetune(model_config)
    return envs.python_argv(env, module)


def _check_env_can_finetune(model_config) -> None:
    """Raise ValueError when the model's environment cannot run the trainer."""
    env = _model_env(model_config)
    if not env:
        return
    from cellmap_flow.models import envs

    problem = envs.finetune_problem(env)
    if problem:
        raise ValueError(f"Cannot finetune {model_config.name}: {problem}")


def _env_lib_dir(model_config) -> str:
    """The lib directory of the environment ``_python_argv`` runs in."""
    env = _model_env(model_config)
    if not env:
        return os.path.join(sys.prefix, "lib")
    from cellmap_flow.models import envs

    return envs.lib_dir(env)


def build_command(
    *,
    model_config,
    model_type: str,
    checkpoint_path: Optional[Path],
    corrections_path: Path,
    output_dir: Path,
    log_file: Path,
    channels: List[str],
    input_voxel_size: List[int],
    output_voxel_size: List[int],
    options: TrainingOptions,
    auto_serve: bool,
    serve_data_path: Optional[str],
    models_dir: Optional[Path] = None,
    queue: Optional[List[str]] = None,
    charge_group: Optional[str] = None,
) -> str:
    """Build the shell command used to launch finetuning, for ``bash -c``.

    The training settings go as ``cli.training_flags(options)``, every one
    said, so the command stands on its own whatever the defaults become.
    """
    # Here, not at the top: cli imports this module for the model types.
    from cellmap_flow.finetune.cli import training_flags

    command_parts = ["--model-type", model_type]

    entry = model_entry(model_config, model_type, checkpoint_path)
    if entry is not None:
        # encode_to_str() is URL-safe base64, so it needs no quoting.
        from cellmap_flow.serving.protocol import encode_to_str

        command_parts += ["--model-entry", encode_to_str(entry)]
    elif model_type == "huggingface":
        command_parts += ["--repo", str(model_config.repo)]
        if getattr(model_config, "revision", None):
            command_parts += ["--revision", str(model_config.revision)]
    elif checkpoint_path:
        command_parts += ["--model-checkpoint", str(checkpoint_path)]
    elif hasattr(model_config, "script_path"):
        command_parts += ["--model-script", str(model_config.script_path)]

    command_parts += [
        "--corrections", str(corrections_path),
        "--output-dir", str(output_dir),
        "--model-name", str(model_config.name),
        "--channels", *map(str, channels),
        "--input-voxel-size", *map(str, input_voxel_size),
        "--output-voxel-size", *map(str, output_voxel_size),
        *training_flags(options),
    ]

    if auto_serve and serve_data_path:
        command_parts += ["--auto-serve", "--serve-data-path", str(serve_data_path)]
    if models_dir is not None:
        command_parts += ["--models-dir", str(models_dir)]
    # Only written into the serving YAMLs, so a model served from one runs
    # on the queues this job could rather than on hard-coded defaults.
    if queue:
        command_parts += ["--queue", *map(str, queue)]
    if charge_group:
        command_parts += ["--charge-group", str(charge_group)]
    return module_command(model_config, _TRAINER_MODULE, command_parts, log_file)


def module_command(model_config, module: str, args: List[str], log_file: Path) -> str:
    """``python -P -m <module> <args>`` in the environment ``model_config``
    trains in (``_python_argv``), as a shell line for ``bash -c`` that writes
    its output to ``log_file`` and exits as the module does: the trainer's
    (build_command), and the web export's (finetune/export_web.py).
    """
    # -P: without it `python -m` puts the job's working directory first on
    # sys.path, so a job started from inside another cellmap-flow checkout
    # ran that checkout's trainer instead of the installed one (and failed on
    # the flags it did not know).
    argv = [*_python_argv(model_config, module), *args]
    if os.name == "nt":
        # No bash, and no LSF either: launch() splits this line and starts
        # it with no shell. The tee runs the trainer itself and exits as it
        # does (jobs/synced_tee.py); local.run sets PYTHONUNBUFFERED, and a
        # Windows program finds its environment's libraries without a
        # loader path.
        return shell_join([TEE_PYTHON, "-P", SYNCED_TEE, str(log_file), "--", *argv])
    command = shell_join(argv)

    # Put this interpreter's own lib directory first on the loader path.
    #
    # We launch sys.executable directly rather than through the
    # environment's activation script, so nothing sets LD_LIBRARY_PATH for
    # us -- and LSF runs the exec host's login shell first, which can put
    # system paths ahead of ours. When that happens the system
    # libstdc++.so.6 is loaded before anything from this environment, and
    # the first extension module built against a newer toolchain fails
    # with "version `CXXABI_1.3.15' not found" even though the
    # environment ships a libstdc++ that has it. Seen with scipy pulled in
    # via cellpose on a GCC 13+ build.
    env_lib = _env_lib_dir(model_config)
    loader_path = (
        f"LD_LIBRARY_PATH={shell_quote(env_lib)}"
        '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} '
    )
    # PYTHONUNBUFFERED on the trainer: it writes every line it prints at
    # once. Not stdbuf, which macOS does not have ("stdbuf: command not
    # found" failed every training on a Mac), and which never reached
    # Python's own buffering anyway: it sets C stdio's, which Python's
    # print does not go through. The log is
    # written by jobs/synced_tee.py, not tee: tee's lines sat in the job
    # node's NFS page cache for about 30 s before the dashboard's node could
    # read them, so its log and loss plot got ten epochs at once. Run as a
    # script with this interpreter: it needs only the standard library.
    #
    # pipefail, so that the job's exit status is the trainer's. A pipeline's
    # is otherwise its last command's, tee's: a trainer that failed ended
    # its job DONE to LSF, and the monitor made it COMPLETED.
    return (
        f"set -o pipefail; {loader_path}PYTHONUNBUFFERED=1 {command} 2>&1 "
        f"| {shell_join([TEE_PYTHON, '-P', SYNCED_TEE, str(log_file)])}"
    )


def launch(job_name: str, command: str, queue: Optional[str], charge_group: Optional[str],
           walltime: Optional[str] = None):
    """Start ``command`` (build_command's) as the job ``job_name``.

    On LSF with one GPU when bsub is available, for ``walltime`` ("HH:MM"
    or minutes) or else the site's; otherwise as a process here.
    Returns its LSFJob or LocalJob; raises RuntimeError if it did not start.
    """
    # Check if bsub is available
    if is_bsub_available():
        logger.info("Submitting to LSF cluster via bsub")
        try:
            # Training runs epochs, not chunks, so it is the likeliest
            # thing here to outlive the queue's 120-minute default.
            lsf_job = jobs_lsf.submit(JobSpec(
                name=job_name,
                # A shell line: it sets LD_LIBRARY_PATH and pipes through tee.
                shell=command,
                queue=queue,
                charge_group=charge_group,
                gpus=1,
                cpus=4,
                walltime=walltime or current_site().default_walltime,
            ))
            logger.info(f"Submitted LSF job {lsf_job.job_id} for finetuning")
        except Exception as e:
            logger.error(f"Failed to submit job to LSF: {e}")
            raise RuntimeError(f"Job submission to LSF failed: {e}")
    else:
        # Fallback to local execution
        logger.info("bsub not available - running finetuning locally")
        try:
            # command is a shell command: it sets LD_LIBRARY_PATH as a
            # prefix assignment and pipes through tee. run_locally splits
            # with shlex and runs shell=False on purpose, so handing it
            # this string would exec "LD_LIBRARY_PATH=..." as a program.
            # Give it an argv list with an explicit shell instead -- the
            # list form skips run_locally's shlex.split entirely.
            lsf_job = run_locally(
                # On Windows the line has no shell syntax in it
                # (module_command): run_locally splits it and starts that.
                command=command if os.name == "nt" else ["bash", "-c", command],
                name=job_name,
                # The command tees its own output to training_log.txt;
                # a second copy under ~/.cellmap_flow/server_logs is noise.
                log_file=os.devnull,
            )
            logger.info(f"Started local finetuning job (PID: {lsf_job.process.pid})")
        except Exception as e:
            logger.error(f"Failed to start local job: {e}")
            raise RuntimeError(f"Local job execution failed: {e}")
    return lsf_job


class QueueFallback:
    """Moving a training job that has not started to the next of its queues.

    start_hosts does this for a server, while it waits for the server's
    address. A training job is not waited on but followed, by its monitor,
    which calls ``move`` at each poll at which LSF says the job is PENDING.
    Once the job has been pending the site's pending_fallback_seconds on one
    queue, it is submitted to the next of ``queues`` (those after the first
    in queues.candidates' order, so only queues the job may run on) and the
    waiting one is killed; on the last queue it waits however long that
    takes. A queue that refuses the submission is not asked again, and the
    next one is asked at once.

    ``submit`` is ``launch`` with the job's name and command: a queue in, the
    job submitted there out.
    """

    def __init__(self, queues: List[str], submit: Callable[[str], object]):
        self.queues = list(queues)
        self.submit = submit
        self.since = time.monotonic()

    def move(self, job) -> bool:
        """Move ``job``, a FinetuneJob LSF says is pending, to the next queue
        if it has waited long enough on this one; whether it was moved."""
        wait = current_site().pending_fallback_seconds
        if time.monotonic() - self.since < wait:
            return False
        while self.queues:
            queue = self.queues.pop(0)
            try:
                moved = self.submit(queue)
            except Exception as e:
                logger.error(f"Job {job.job_id} could not be moved to {queue}: {e}")
                continue
            waiting, job.lsf_job = job.lsf_job, moved
            waiting.kill()
            # A cancel that came while this was being submitted killed the
            # job waiting, not this one, which would train with nothing
            # following it.
            if job.cancel_requested:
                moved.kill()
            self.since = time.monotonic()
            logger.warning(f"Job {job.job_id} had not started after {wait}s; moved to {queue}")
            return True
        return False
