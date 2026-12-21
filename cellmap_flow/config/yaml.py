"""Reading a ``cellmap_flow yaml`` or blockwise YAML file.

``load_config`` reads and checks the file's top level, filling
``charge_group`` and ``queue`` from the dashboard's saved settings (then the
site's default queues) when the file leaves them out, reading ``queue``
as a list (one queue, ``queue: gpu_h200``, is a list of one) and ``data_path``
as pasted (``portable/pasted.py``: one copied from Neuroglancer without the
format it names); the model entries under
``models`` are built by ``models.registry.build_models``. Every problem is a ``ConfigError``.
``resolve_data_path`` is the one rule for a model's ``data_path`` and
``scale``, used by every launcher. Every model's input is resampled to its
voxel size when the data has no level at it (``cellmap_flow yaml`` passes
``--resample`` to each server; blockwise opens the raw with
``io.raw.open_raw(..., resample=True)``) unless the YAML says
``resample: false``.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

import yaml

from cellmap_flow.jobs.queues import queue_list
from cellmap_flow.jobs.site import current_site
from cellmap_flow.portable.pasted import pasted_path

logger = logging.getLogger(__name__)


class ConfigError(ValueError):
    """The YAML configuration is not usable; the message says why.

    Raised rather than calling sys.exit: this code also runs inside the
    dashboard (the blockwise precheck, a finetuned model's base config),
    where SystemExit slips past ``except Exception`` and the request thread
    dies without sending a response. The CLIs catch it and exit non-zero.
    """


def yaml_syntax_problem(error: yaml.YAMLError) -> str:
    """What PyYAML found wrong with a text, as the end of a sentence that
    says the text is not YAML: where (" at line 2, column 7"), what (":
    expected ',' or ']', but got ':'"), and, when the parser says what it was
    reading and that began on another line, where that was (" (while parsing
    a flow sequence at line 1, column 12)"): a bracket or a quote left open
    is on that line, not on the one the parser stopped at.

    Not the parser's own excerpt of the text: the line and column are what a
    person can act on, and the caller's sentence names the file or the text.
    Used by every reader whose YAML a person wrote: ``load_config`` and the
    crop import's ``finetune/crop_loader.py`` ``parse_crops_yaml``.
    """

    def at(mark) -> str:
        return f"line {mark.line + 1}, column {mark.column + 1}"

    mark = getattr(error, "problem_mark", None)
    # A ReaderError (a character YAML does not allow) has no ``problem``; its
    # first line says which character.
    problem = getattr(error, "problem", None) or str(error).split("\n")[0] or "it could not be read"
    said = f"{f' at {at(mark)}' if mark else ''}: {problem}"
    context, context_mark = getattr(error, "context", None), getattr(error, "context_mark", None)
    if context and context_mark is not None and (mark is None or context_mark.line != mark.line):
        said += f" ({context} at {at(context_mark)})"
    return said


def _node_kind(path) -> Optional[str]:
    """"array" or "group" for a local zarr (v2 or v3) or N5 node, else None.

    None also covers remote URLs and paths that do not exist yet: nothing
    here can tell what they are without opening them.
    """
    local = str(path)
    if local.startswith("file://"):
        local = local[len("file://"):]
    elif "://" in local:
        return None
    if os.path.isfile(os.path.join(local, ".zarray")):
        return "array"
    if os.path.isfile(os.path.join(local, ".zgroup")):
        return "group"
    for name, key, is_array in (
        ("zarr.json", "node_type", lambda v: v == "array"),
        ("attributes.json", "dimensions", lambda v: v is not None),  # N5
    ):
        meta_path = os.path.join(local, name)
        if os.path.isfile(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                return None
            return "array" if is_array(meta.get(key)) else "group"
    return None


def resolve_data_path(data_path: str, scale: Optional[str]) -> str:
    """The dataset a model reads: ``data_path``, with ``scale`` applied.

    The one rule every launcher uses (``cellmap_flow infer``, ``yaml`` and
    ``blockwise``), so the same YAML reads the same data in each:

    - ``data_path`` is an array: it is used as it is. A ``scale`` naming a
      different level is ignored, with a warning.
    - otherwise (a multiscale group, or a path that cannot be inspected
      here, such as a URL): ``scale`` selects the level under it.
    """
    if not scale:
        return data_path
    scale = str(scale).strip("/")
    # A path on a Windows disk may be written with backslashes; a URL never is.
    as_posix = str(data_path).replace(os.sep, "/").rstrip("/")
    is_url = "://" in as_posix
    if _node_kind(data_path) == "array":
        tail = as_posix
        if tail != scale and not tail.endswith("/" + scale):
            logger.warning(
                f"data_path {data_path} is an array, so it is used as is; "
                f"scale {scale!r}, which names a different level, is ignored"
            )
        return data_path
    # os.path.join for a path on disk alone: on Windows it would put a backslash into a URL.
    return f"{as_posix}/{scale}" if is_url else os.path.join(os.path.normpath(data_path), scale)


def load_config(path: str) -> Dict[str, Any]:
    """
    Load and validate the YAML configuration.

    Args:
        path: Path to YAML configuration file: a str, bytes or os.PathLike.
            Anything else is refused, because open() takes an int as a file
            descriptor: it would read through whatever the process has open
            under that number, and then close it.

    Returns:
        Validated configuration dictionary

    Raises:
        ConfigError: ``path`` is not a path, or a required field is missing
            or malformed
    """
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise ConfigError(f"A YAML file is named by its path, not by {path!r}")
    try:
        with open(path, "r") as f:
            config = yaml.safe_load(f)
    except OSError as e:
        raise ConfigError(f"The config file {path} could not be read: {e.strerror or e}")
    except yaml.YAMLError as e:
        # Where and what ("at line 3, column 1: could not find expected
        # ':'"): the line is what the person needs.
        raise ConfigError(
            f"The config file {path} is not written as YAML, so it could not be read"
            f"{yaml_syntax_problem(e)}.\n"
            "Usual causes: a line indented differently from the ones around it, a tab instead of "
            "spaces, or a missing colon or quote."
        )

    if not isinstance(config, dict):
        raise ConfigError(
            f"The config file {path} has no settings in it: it should be lines such as "
            "`data_path: /path/to/image` and `models:`."
        )

    from cellmap_flow.jobs.settings import load_server_config_cache, SERVER_CONFIG_DEFAULTS

    # Required top-level fields
    if "data_path" not in config:
        raise ConfigError(
            f"The config file {path} has no data_path line. Add one naming the image to open: "
            "`data_path: /path/to/image`."
        )
    if not isinstance(config["data_path"], str) or not config["data_path"].strip():
        raise ConfigError(
            f"The config file's data_path must be the path or address of an image, not {config['data_path']!r}."
        )
    # A path copied from Neuroglancer is read without the format it names.
    config["data_path"] = pasted_path(config["data_path"])

    from cellmap_flow.jobs import lsf

    # Fall back to cache then defaults for charge_group and queue
    cached = load_server_config_cache() or {}

    if not lsf.available():
        # No cluster (no bsub): every server runs on this machine
        # (jobs.launch) and nothing reads LSF's charge group or queue, so a
        # YAML without them, as one exported on a Mac is, loads there.
        config["charge_group"] = config.get("charge_group") or SERVER_CONFIG_DEFAULTS["charge_group"]
    elif "charge_group" not in config or not config["charge_group"]:
        # The one saved from an earlier run, else the one this process's
        # own job is billed to (a Fileglancer app's).
        fallback = cached.get("charge_group", SERVER_CONFIG_DEFAULTS.get("charge_group")) or lsf.own_charge_group()
        if fallback:
            logger.warning(f"Missing 'charge_group' in YAML, using: {fallback}")
            config["charge_group"] = fallback
        else:
            raise ConfigError(
                f"The config file {path} has no charge_group line, and none is saved from an earlier run. "
                "Add one naming the group the GPU time is billed to: `charge_group: yourlab`."
            )

    # The GPU queues the models may run on, a list: a YAML names one queue or
    # several (queues.queue_list), and start_hosts sends each job to the one
    # with the most free GPUs.
    try:
        queue = queue_list(config.get("queue"))
    except ValueError as e:
        raise ConfigError(f"YAML 'queue': {e}")
    if not queue:
        queue = queue_list(cached.get("queue")) or current_site().default_queues
        if lsf.available():
            logger.warning(f"Missing 'queue' in YAML, using: {', '.join(queue)}")
    config["queue"] = queue

    # Models field: must be a dict, list, or empty/missing (for dashboard-only mode)
    if "models" not in config or config["models"] is None:
        config["models"] = {}

    if not isinstance(config["models"], (dict, list)):
        raise ConfigError("YAML 'models' must be either a dict or list")

    # A string such as "false" would be truthy and turn it on.
    if not isinstance(config.get("resample", True), bool):
        raise ConfigError(f"YAML 'resample' must be true or false, got {config['resample']!r}")

    return config
