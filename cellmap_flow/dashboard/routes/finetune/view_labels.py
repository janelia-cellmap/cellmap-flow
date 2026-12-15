"""Labelling the box on screen in one click: from the model's prediction, or all background.

Two buttons beside "Mark This View as Good", over the same box (one model
output patch centred where the viewer looks, ``good_regions.view_box_nm``,
or ``box_voxels`` annotation voxels when the request gives them; with
``field_of_view``, what the viewer's panel shows, ``_field_of_view_nm``):

- POST ``/api/finetune/view-labels/seed``: the model's prediction there,
  segmented into objects, each written with an id of its own (2 and up),
  and background 1. The user then cleans it up with the brush; it is far
  quicker than painting a whole object from nothing. How it is segmented
  is the request's ``method``, one of the ``post.segment`` segmenters that
  fits what the model outputs (``SEED_METHODS``); ``seed_sources`` says
  which fit each running model.
- POST ``/api/finetune/view-labels/background``: every unannotated voxel 1,
  for a region the model fills with false positives.

A seed's maths (its options, the channels it reads, where the prediction
lies on the paint's grid, the probability and the components method) is
``cellmap_flow/portable/label_it.py``'s, which the browser runs too; this
module reads the model's server and writes the paint around it.

Both fill only unannotated voxels (``session.fill``): a voxel the user
painted is a decision, a seed is a guess. The write goes to MinIO, which
neuroglancer reads, and the changed chunks are pulled to disk at once.
Neuroglancer keeps the chunks it has already read, so the page reloads the
viewer afterwards to show the new labels.

A box over LARGE_BOX_VOXELS voxels is only labelled when the request says
``confirm: true``; without it the answer is a 409 with
``needs_confirmation``, for the page to ask first.
"""

import functools
import json
from collections import deque
import logging
import time

import numpy as np
import tensorstore as ts
import worldarray as wa
from flask import jsonify, request

from cellmap_flow.ai_annotate import geometry
from cellmap_flow.dashboard.finetune_utils import sync_annotation_volume_from_minio
from cellmap_flow.dashboard.routes.finetune.blueprint import finetune_bp
from cellmap_flow.dashboard.routes.finetune.common import (
    INSTANCE_TARGETS,
    autodetect_output_type,
    find_model_config,
    session_store,
)
from cellmap_flow.dashboard.routes.finetune.good_regions import view_box_nm
from cellmap_flow.dashboard.routes.finetune.overlay import refresh_annotation_layer
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.finetune.session import fill
from cellmap_flow.pipeline_spec import PipelineSpec
from cellmap_flow.portable import label_it
from cellmap_flow.portable.label_it import SEED_METHODS, probability
from cellmap_flow.post import segment
from cellmap_flow.serving.client import fetch_model_info
from cellmap_flow.serving.protocol import DATA_KEY
from cellmap_flow.viewer.layers import prediction_url, prediction_voxel_override
from cellmap_flow.viewer.raw import view_of

logger = logging.getLogger(__name__)

# Past this many voxels (128^3) the page asks before labelling: a seed of
# that size is a lot to clean up, and all-background a lot to undo. One
# output patch, the default box, is well under it for the models in use.
LARGE_BOX_VOXELS = 128**3

# A chunk can be the first the server computes, which waits on its warm-up.
# worldarray waits this long for a read, then twice and three times as long
# when it asks again.
PREDICTION_TIMEOUT_SECONDS = 120
# Metadata only, asked while the page polls the picker: a server that does
# not answer by then is left out of the methods until it does.
METADATA_TIMEOUT_SECONDS = 5


@functools.cache
def _server_context():
    """The tensorstore context every read of a model's server shares: 8
    requests at once, and a failed one asked again 3 times (tensorstore's own
    default goes on asking for minutes)."""
    return ts.Context({
        "http_request_retries": {"max_retries": 3, "initial_delay": "1s", "max_delay": "30s"},
        "http_request_concurrency": {"limit": 8},
    })


class _Refused(Exception):
    """A request these routes will not act on: ``status``, a message and extra answer fields."""

    def __init__(self, message, status=409, **extra):
        super().__init__(message)
        self.status = status
        self.extra = extra


def _error(message, status, **extra):
    return jsonify({"success": False, "error": message, **extra}), status


def _target_box(data):
    """``(volume_id, volume, lo, hi)``: the session's volume and the box's voxels in it.

    The box is centred where the viewer looks: ``size_nm``, or
    ``box_voxels``, or one output patch; with ``field_of_view``, what the
    viewer's panel shows, ``box_voxels`` saying only its depth.
    """
    volume_id, volume = session_store().session_volume()
    if volume is None:
        raise _Refused("No annotation volume to label. Create or resume one first.", needs_volume=True)
    state = get_session().minio_state
    if not state.get("ip") or not state.get("port"):
        raise _Refused("MinIO is not serving the annotation volume. Create or resume one first.",
                       needs_volume=True)
    try:
        size_nm = data.get("size_nm")
        box_nm = _box_nm(data["box_voxels"], volume) if data.get("box_voxels") is not None else None
        if data.get("field_of_view"):
            size_nm = _field_of_view_nm(data.get("viewer_px"), volume, box_nm)
        elif box_nm is not None:
            size_nm = box_nm
        centre_nm, size_nm = view_box_nm(size_nm)
    except ValueError as e:
        raise _Refused(str(e), 400)
    shape = wa.metadata(f"{volume['zarr_path']}/annotation/s0").shape
    box = fill.box_voxels(volume, centre_nm - size_nm / 2, size_nm, shape)
    if box is None:
        raise _Refused("The view is outside the annotation volume.", 400)
    return volume_id, volume, box[0], box[1]


def _box_nm(box_voxels, volume):
    """The size in nm of a box of ``box_voxels`` annotation voxels (z, y, x,
    or one number for every axis).

    Any size: the box only says which of the served prediction to copy, and
    the model reads its own input around it whatever its size. A box
    smaller than a patch is less to check and fix by hand, and the voxels
    left unpainted around it are left out of training."""
    refusal = f"The box is z, y, x voxels, or one number, each at least 1; got {box_voxels}"
    try:
        voxels = np.asarray(box_voxels, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(refusal) from None
    if voxels.size not in (1, 3) or not np.all(np.isfinite(voxels)) or np.any(voxels < 1):
        raise ValueError(refusal)
    return (np.repeat(voxels, 3 // voxels.size) * np.asarray(volume["output_voxel_size"], dtype=float)).tolist()


def _field_of_view_nm(viewer_px, volume, box_nm=None):
    """The size in nm of what the viewer's panel shows, ``box_nm``'s depth
    deep along the axis it looks along when the request gives a box, else
    one voxel: ``label_it.field_of_view_nm``, as the browser's routes have
    it, of the session viewer's state and ``viewer_px``, the size of the
    page's frame of it, which only the page knows.

    The panel's plane is the AI annotation's (``geometry.depth_axis_for_view``),
    its zoom the raw's contrast reads (``view_of``'s pixel size). A
    ValueError when there is no viewer or the view cannot be taken.
    """
    viewer = get_session().viewer
    if viewer is None:
        raise ValueError("Viewer not initialized")
    state = viewer.state
    view = view_of(state)
    depth_axis = geometry.depth_axis_for_view(state)
    return label_it.field_of_view_nm(
        viewer_px, state.to_json(), view.pixel_nm if view else None, depth_axis,
        geometry.display_dimensions_for_view(state), volume["output_voxel_size"],
        None if box_nm is None else box_nm[depth_axis],
    )


def _confirmation_needed(data, lo, hi):
    """The 409 asking the page to confirm a large box, or None."""
    voxels = int(np.prod(np.asarray(hi) - np.asarray(lo)))
    if voxels <= LARGE_BOX_VOXELS or data.get("confirm"):
        return None
    return _error(
        f"The box is {voxels:,} voxels. Label it all?", 409, needs_confirmation=True, voxels=voxels
    )


# How many one-click label actions per volume Undo can take back.
UNDO_DEPTH = 10


def _undo_stack(volume_id):
    return get_session().label_undo.setdefault(volume_id, deque(maxlen=UNDO_DEPTH))


def _after_write(volume_id, what):
    """Pull the written box to disk and re-read the paint layer; whether the layer was refreshed."""
    # Now rather than at the next periodic sync, so training submitted
    # straight after sees the box. A failure is only late: the periodic
    # sync pulls the same chunks.
    try:
        sync_annotation_volume_from_minio(volume_id)
    except Exception as e:
        logger.warning(f"Could not pull the {what} box of {volume_id} to disk yet: {e}")
    return _refresh_layer(volume_id)


def _fill(volume_id, volume, lo, hi, labels_for):
    """Fill the box in MinIO and pull it to disk; returns the answer's counts."""
    n_foreground, n_background = fill.fill_unpainted(
        get_session().minio_state, volume_id, lo, hi, labels_for, volume.get("zarr_path"),
        undo=_undo_stack(volume_id),
    )
    layer_refreshed = False
    if n_foreground or n_background:
        layer_refreshed = _after_write(volume_id, "labelled")
    logger.info(
        f"Labelled box {lo.tolist()}..{hi.tolist()} of {volume_id}: "
        f"{n_foreground} foreground and {n_background} background voxels filled"
    )
    return {
        "success": True,
        "offset_voxels": lo.tolist(),
        "shape_voxels": (hi - lo).tolist(),
        "filled_foreground": n_foreground,
        "filled_background": n_background,
        # Neuroglancer shows the chunks it already read until the paint layer
        # is re-read: done here, under a new URL, when the layer was found;
        # else the page reloads the viewer.
        "reload_viewer": bool(n_foreground or n_background),
        "layer_refreshed": layer_refreshed,
        "can_undo": bool(_undo_stack(volume_id)),
    }


def _refresh_layer(volume_id) -> bool:
    try:
        return refresh_annotation_layer(get_session().viewer, volume_id)
    except Exception as e:
        logger.warning(f"Could not refresh the paint layer of {volume_id}: {e}")
        return False


# ---------------------------------------------------------------------------
# The prediction
# ---------------------------------------------------------------------------

def _prediction_sources():
    """``[(model_name, host)]``: every running server on the open dataset,
    oldest first.

    Any of them can seed: a prediction is read where the annotation voxels
    lie, whatever the server's voxel size. Only listing the volume's model
    and its finetunes left the picker empty before a volume existed, and
    whenever a job's name differed from the one the volume recorded. Not
    one serving another dataset (Session.on_current_dataset: its switch
    failed, or is under way), which would seed this one with that one's
    prediction.
    """
    session = get_session()
    return [
        (job.model_name, job.host)
        for job in session.jobs
        if getattr(job, "model_name", None) and getattr(job, "host", None) and session.on_current_dataset(job)
    ]


def _prediction_server(base_model, chosen=None):
    """``(model_name, host)`` of the server whose prediction a seed reads.

    ``chosen``, when the page names a running one. Else the latest
    finetuned iteration of the model the volume is for (finetune_layers
    names each iteration's job ``<base>_finetuned...``), when its server is
    up: it is the model as it is now. Else the model's own server, else
    the only server running. (None, None) when there is no pick to make.
    """
    sources = _prediction_sources()
    if chosen:
        for name, host in sources:
            if name == chosen:
                return name, host
        raise _Refused(f"No running server for {chosen}. Pick another model to seed from.")
    if base_model:
        finetuned = [s for s in sources if s[0].startswith(f"{base_model}_finetuned")]
        own = [s for s in sources if s[0] == base_model]
        if finetuned or own:
            return (finetuned or own)[-1]
    return sources[0] if len(sources) == 1 else (None, None)


def _serves_cellpose_flows(model_name):
    """Whether ``model_name`` is a Cellpose model served with ``output: flows``
    (channels flow_y, flow_x, cell): its instances are Cellpose's masks,
    which its server makes on asking (CellposeMasksPostprocessor)."""
    model_config = find_model_config(model_name)
    return getattr(type(model_config), "cli_name", None) == "cellpose" and getattr(model_config, "output", None) == "flows"


def _model_read_as(model_name, base_model):
    """The model whose config says what ``model_name`` outputs: a finetune's is its base's."""
    if base_model and model_name.startswith(f"{base_model}_finetuned"):
        return base_model
    return model_name


def model_output(model_name):
    """``(output_type, offsets)``: what the model is trained on, as submit decides it.

    ``autodetect_output_type``: "affinities" (with the offsets, a JSON
    list) when the model's script or channel names say so, "distance" for
    a distance model, a type's declared target ("flows" for Cellpose), else
    "binary". A model with no config here, or affinities without offsets,
    is "binary": a threshold is all a seed can do with it.
    """
    model_config = find_model_config(model_name)
    if model_config is None:
        return "binary", None
    try:
        return autodetect_output_type(model_config, None, None)
    except ValueError as e:
        logger.info(f"Seeding from {model_name} as a binary model: {e}")
        return "binary", None


def methods_for(output_type, serves_integers):
    """The seed methods that fit a model's output, the best fit first.

    ``components`` fits every output (an instance label is foreground where
    it is not 0), so it is always offered, last unless nothing else fits.
    """
    methods = []
    if serves_integers:
        methods.append("instances")
    if output_type == "affinities":
        methods.append("mutex_watershed")
    if output_type == "distance":
        methods.append("distance_watershed")
    return methods + ["components"]


def _served_base(host, model_name, postprocess=(), input_norm=None):
    """The URL of the model's served array, with the dashboard's input
    normalization (or ``input_norm``, step dicts) and ``postprocess`` (none by
    default), over the open dataset, as the model's layer names it
    (Session.layer_blob): a server that has not opened it refuses, rather
    than answer with another dataset's prediction."""
    session = get_session()
    spec = PipelineSpec.from_steps(session.input_norms, postprocess)
    data = {DATA_KEY: session.dataset_path} if session.dataset_path else {}
    blob = (spec if input_norm is None else PipelineSpec(input_norm, spec.postprocess)).to_url_blob(**data)
    url = prediction_url(host.rstrip("/"), model_name, blob)
    return url[len("zarr://"):]


def _serves_integers(host, model_name):
    """Whether the model's raw output is integer labels, from the served array's dtype; None when unknown.

    The documents alone, no array opened, and one attempt of
    METADATA_TIMEOUT_SECONDS: the page polls this."""
    try:
        meta = wa.metadata(
            f"{_served_base(host, model_name)}/s0", open=False,
            retries=wa.Retry(timeout=METADATA_TIMEOUT_SECONDS, max_attempts=1),
        )
        return np.dtype(meta.dtype).kind in "iu"
    except Exception as e:
        logger.debug(f"Could not read {model_name}'s served dtype: {e}")
        return None


# {(model name, host, base model): (job, methods)}, so the page's polling
# asks each server once. A restarted job is a new object, and is asked again.
_methods_seen = {}
# {(model name, host, base model): when it last failed to answer}: one that
# did not is asked again only after this long, rather than on every poll of
# the page, each of which waited METADATA_TIMEOUT_SECONDS on it.
_unanswered = {}
UNANSWERED_RETRY_SECONDS = 60


def seed_methods(model_name, host, base_model=None):
    """The methods a seed from ``model_name``'s server can use (``methods_for``)."""
    job = next(
        (j for j in get_session().jobs if getattr(j, "model_name", None) == model_name
         and getattr(j, "host", None) == host),
        None,
    )
    key = (model_name, host, base_model)
    seen = _methods_seen.get(key)
    if seen is not None and job is not None and seen[0] is job:
        return seen[1]
    failed_at = _unanswered.get(key)
    if failed_at is not None and time.monotonic() - failed_at < UNANSWERED_RETRY_SECONDS:
        integers = None
    else:
        integers = _serves_integers(host, model_name)
        if integers is None:
            _unanswered[key] = time.monotonic()
        else:
            _unanswered.pop(key, None)
    read_as = _model_read_as(model_name, base_model)
    methods = methods_for(model_output(read_as)[0], bool(integers) or _serves_cellpose_flows(read_as))
    if integers is not None and job is not None:
        _methods_seen[key] = (job, methods)
    return methods


@finetune_bp.route("/api/finetune/view-labels/sources", methods=["GET"])
def seed_sources():
    """The models a seed can read, for the page's picker: ``models`` (every
    running server, oldest first), ``default``, the one a seed reads when
    none is chosen (None when that is a choice for the user), and
    ``methods``, {model: the seed methods that fit its output, best first};
    ``box_voxels``, the volume's output patch (z, y, x), the box a label
    action covers when it gives no other; and ``paint_first``, whether the
    volume was made with no model, so that box is a chunk of the volume and
    no model's patch."""
    volume_id, volume = session_store().session_volume()
    base_model = (volume or {}).get("model_name")
    sources = _prediction_sources()
    default = _prediction_server(base_model)[0]
    methods = {name: seed_methods(name, host, base_model) for name, host in sources}
    # The page polls this, so it also says whether Undo has anything to take back.
    can_undo = bool(volume_id and get_session().label_undo.get(volume_id))
    return jsonify({
        "success": True, "models": [name for name, _ in sources], "default": default,
        "methods": methods, "can_undo": can_undo, "box_voxels": (volume or {}).get("output_size"),
        "paint_first": volume is not None and not base_model,
    })


def read_prediction(host, model_name, volume, lo, hi, info, postprocess=(), input_norm=None):
    """The model's raw output over annotation voxels ``[lo, hi)``.

    Read from its server as a layer is, with the dashboard's input
    normalization (``input_norm``, step dicts, instead: the server runs the
    chain each request names) and no postprocessing: the trainer's target is set on the
    raw output, and that is where its decision boundary is. (``postprocess``
    asks for one anyway: Cellpose's masks of a flows server's output, for a
    seed of its instances.) Each annotation
    voxel takes the served voxel its centre lies in (``label_it.placement``),
    placed where neuroglancer draws the layer (``prediction_voxel_override``),
    so the seed lies under the prediction the user sees.

    The served level is read with worldarray, as any zarr is, and placed by
    its OME metadata. A server that fails to answer raises RuntimeError.

    Returns ``(prediction, lo, hi)``: a (channels, z, y, x) array, float32
    or, when the server serves integer labels, as served (an id past 2^24
    is not exact in float32); and the box, shrunk to what the server covers.
    """
    base = _served_base(host, model_name, postprocess, input_norm)
    try:
        # The open waits under the same retries as the read below (worldarray
        # 0.7), so a server that takes the connection and never answers is an
        # error, not a hang.
        served = wa.open(
            f"{base}/s0", strict_units=False, context=_server_context(),
            retries=wa.Retry(timeout=PREDICTION_TIMEOUT_SECONDS, max_attempts=3, base_delay=5),
        )
    except (ValueError, OSError) as e:
        # tensorstore's errors are ValueErrors; nothing at the URL is an OSError.
        raise RuntimeError(f"{model_name}'s server: {e}") from e
    # The channel axis comes first; the axes are found by name all the same.
    if not all(axis in served.axes for axis in "zyx"):
        raise RuntimeError(f"{model_name}'s server serves axes {served.axes}, not z, y and x")
    spatial = [served.axes.index(axis) for axis in "zyx"]
    channel = next((i for i in range(len(served.axes)) if i not in spatial), None)
    # Every axis, the spatial ones in nm; the translation is voxel 0's
    # centre, the OME translation as written, which placement takes.
    grid = served.grid
    # The voxel size neuroglancer draws the layer at, when not the declared one.
    drawn = prediction_voxel_override(host, get_session().dataset_path, info) or None
    placed = label_it.placement(
        lo, hi, volume["output_voxel_size"], volume.get("dataset_offset_nm"),
        [grid.translation[i] for i in spatial], [grid.voxel_size[i] for i in spatial],
        [grid.shape[i] for i in spatial], drawn,
    )
    if placed is None:
        raise _Refused("The view is outside what the model's server predicts.", 400)
    indices, new_lo, new_hi = placed
    read_lo, read_hi = label_it.read_box(indices)

    begin, end = [0] * len(grid.shape), list(grid.shape)
    for axis, a, b in zip(spatial, read_lo, read_hi):
        begin[axis], end[axis] = a, b
    try:
        region = served.read_index(begin, end)
    except (ValueError, OSError) as e:
        # A timeout on every attempt is a TimeoutError, an OSError.
        raise RuntimeError(f"{model_name}'s server: {e}") from e
    region = region[None] if channel is None else np.moveaxis(region, channel, 0)
    prediction = label_it.gather(region, indices)
    if prediction.dtype.kind not in "iu":
        prediction = prediction.astype(np.float32)
    return prediction, np.asarray(new_lo), np.asarray(new_hi)


def _seed_plan(base_model, select_channel):
    """``(channels, output_type, offsets)``: the channels a seed reads, and what the model outputs.

    ``label_it.seed_channels``' (the selected channel; else an affinity
    model's offset channels; else every one), with the server's one case
    more: a Cellpose flows model's probability channel. ``output_type`` and
    ``offsets`` are ``model_output``'s.
    """
    output_type, offsets = model_output(base_model)
    channels = label_it.seed_channels(output_type, json.loads(offsets) if offsets else None, select_channel)
    if channels is None and _serves_cellpose_flows(base_model):
        # Thresholding reads the probability, not the flows beside it: after
        # flow_y and flow_x (and flow_z first in 3D), as the config says.
        channel = getattr(find_model_config(base_model), "display_channel", None)
        channel = 2 if channel is None else channel
        return slice(channel, channel + 1), output_type, offsets
    return channels, output_type, offsets


def segment_prediction(method, prediction, output_class, channels, offsets, threshold=0.5, min_size=0,
                       connectivity=1, per_slice=False):
    """The objects ``method`` makes of the prediction: 0 background, 1..n (``post.segment``).

    ``threshold`` is a probability (``label_it.probability``) for every
    method that thresholds: the foreground boundary for components and the
    distance watershed, and the mutex watershed's bias, the affinity above
    which two voxels join. ``connectivity`` and ``per_slice`` are the
    connected components'; the watersheds take ``connectivity`` too.
    ``instances`` splits an id's disconnected parts: a server numbers each
    chunk's objects on its own (Cellpose's from 1), and the box can span
    chunks. Components and the mutex watershed's input are
    ``label_it``'s, as the browser's are; the mutex watershed itself, the
    distance watershed and the instances are the server's.
    """
    if method == "components":
        return label_it.components(prediction, output_class, channels, threshold, min_size, connectivity, per_slice)
    if method == "mutex_watershed":
        offsets = json.loads(offsets)
        affinities = label_it.affinities(prediction, output_class, offsets)
        return segment.mutex_watershed(affinities, offsets, bias=threshold, min_size=min_size)
    if method == "distance_watershed":
        distance = probability(prediction, output_class, channels).mean(axis=0)
        return segment.distance_watershed(distance, threshold, connectivity=connectivity, min_size=min_size)
    if method == "instances":
        channel = channels.start if channels is not None else 0
        if prediction.dtype.kind not in "iu":
            raise ValueError(f"The model serves {prediction.dtype}, not instance labels")
        return segment.relabel_instances(
            prediction[channel], split_disconnected=True, connectivity=connectivity, min_size=min_size
        )
    raise ValueError(f"method must be one of {', '.join(SEED_METHODS)}, got {method!r}")


@finetune_bp.route("/api/finetune/view-labels/seed", methods=["POST"])
def seed_view_from_prediction():
    """Fill the unannotated voxels of the box on screen from the model's prediction.

    JSON body, all optional: ``size_nm`` (as for mark-view) or
    ``box_voxels``, ``field_of_view`` with ``viewer_px`` (the box is what
    the viewer's panel shows, ``box_voxels`` its depth), ``confirm``
    (label a large box), ``select_channel`` (the channel the session
    trains, when it trains one: an index into the volume's model's
    channels, so read only from that model or one of its finetunes),
    ``model`` (a name from ``seed_sources``;
    the latest finetune, else the base, when absent), ``method`` (one of
    the model's ``seed_sources`` methods; "components" when absent),
    ``threshold`` (probability, 0 to 1; the model's own boundary, 0.5, when
    absent: see ``segment_prediction``), ``min_size`` (objects of fewer
    voxels are background), ``connectivity`` (1 faces, the default; 2 and
    edges; 3 all neighbours) and ``per_slice`` (components per z slice).
    """
    data = request.get_json(silent=True) or {}
    try:
        # As the browser reads them (label_it.seed_options): a refusal is a ValueError, 400.
        options = label_it.seed_options(data)
        method = options["method"]
        volume_id, volume, lo, hi = _target_box(data)
        refused = _confirmation_needed(data, lo, hi)
        if refused:
            return refused
        # None for a volume made before a model was chosen: the model picked
        # under Prediction from seeds it, or the only server running.
        base_model = volume.get("model_name")
        model_name, host = _prediction_server(base_model, data.get("model"))
        if host is None:
            raise _Refused(
                f"No running server for {base_model}. Start it from the Models tab, or pick a model."
                if base_model else
                "Pick the model to seed from under Prediction from: the volume was made before a model was chosen."
            )
        # The model read decides the channels: a finetune's are its base's.
        read_as = _model_read_as(model_name, base_model)
        # The session's channel (the training form's Channel) numbers the
        # volume's model's channels, so only that model and its finetunes
        # read it; any other seeds as it would without it (a one-channel
        # model is not asked for the volume model's channel 2).
        select_channel = data.get("select_channel") if read_as == base_model else None
        channels, output_type, offsets = _seed_plan(read_as, select_channel)
        offered = seed_methods(model_name, host, base_model)
        if method not in offered:
            raise _Refused(f"{model_name} cannot seed by {method}; it offers {', '.join(offered)}", 400)
        info = fetch_model_info(host)
        cellpose_masks = method == "instances" and _serves_cellpose_flows(read_as)
        if cellpose_masks:
            # Its server makes Cellpose's masks of its flows on asking.
            from cellmap_flow.post.postprocessors import CellposeMasksPostprocessor

            channels = None
        prediction, lo, hi = read_prediction(
            host, model_name, volume, lo, hi, info,
            postprocess=(CellposeMasksPostprocessor(),) if cellpose_masks else (),
        )
        objects = segment_prediction(
            method, prediction, info.get("output_class"), channels, offsets,
            options["threshold"], options["min_size"], options["connectivity"], options["per_slice"],
        )
        # An instance target needs ids apart from its neighbours'; a selected
        # channel trains as a binary target.
        instance_target = output_type in INSTANCE_TARGETS and select_channel is None

        def labels_for(existing):
            # Ids counting up need room: an instance target on a uint16/uint32
            # volume gets them; a uint8 volume reuses free ids.
            return fill.seed_labels(objects, existing, count_up=instance_target and existing.dtype.itemsize > 1)

        answer = _fill(volume_id, volume, lo, hi, labels_for)
        return jsonify({**answer, "model": model_name, "threshold": data.get("threshold"), "method": method})
    except _Refused as e:
        return _error(str(e), e.status, **e.extra)
    except FileNotFoundError as e:
        return _error(str(e), 409)
    except ValueError as e:
        return _error(str(e), 400)
    except RuntimeError as e:
        logger.warning(f"Could not read the prediction to seed from: {e}")
        return _error(f"Could not read the model's prediction: {e}", 502)
    except Exception as e:
        logger.error(f"Error seeding the view from the prediction: {e}", exc_info=True)
        return _error(str(e), 500)


@finetune_bp.route("/api/finetune/view-labels/background", methods=["POST"])
def label_view_background():
    """Label every unannotated voxel of the box on screen background (1).

    JSON body, all optional: the box (``size_nm``, ``box_voxels``,
    ``field_of_view``) and ``confirm``, as for seed.
    """
    data = request.get_json(silent=True) or {}
    try:
        volume_id, volume, lo, hi = _target_box(data)
        refused = _confirmation_needed(data, lo, hi)
        if refused:
            return refused
        return jsonify(_fill(volume_id, volume, lo, hi, np.ones_like))
    except _Refused as e:
        return _error(str(e), e.status, **e.extra)
    except FileNotFoundError as e:
        return _error(str(e), 409)
    except Exception as e:
        logger.error(f"Error labelling the view background: {e}", exc_info=True)
        return _error(str(e), 500)


@finetune_bp.route("/api/finetune/view-labels/split", methods=["POST"])
def split_view_objects():
    """Relabel the box on screen's foreground by connected component.

    For a merge the model made: paint a background wall through the object,
    in every slice it spans, and click; the two sides get ids of their own
    (``fill.relabel_objects``). A stroke joining two objects merges them.
    JSON body, all optional: the box (``size_nm``, ``box_voxels``,
    ``field_of_view``) and ``confirm``, as for seed; ``connectivity`` and
    ``per_slice``, as for a seed's components (with ``per_slice``, a wall
    in one slice is enough, and each slice of an object gets an id of its
    own). A field of view one slice deep is that slice alone, so a wall
    there splits the object in it.
    """
    data = request.get_json(silent=True) or {}
    try:
        relabel = functools.partial(
            fill.relabel_objects,
            connectivity=segment.as_connectivity(data.get("connectivity", 1)),
            per_slice=segment.as_bool(data.get("per_slice", False)),
        )
        volume_id, volume, lo, hi = _target_box(data)
        refused = _confirmation_needed(data, lo, hi)
        if refused:
            return refused
        n_changed, counts = fill.rewrite_foreground(
            get_session().minio_state, volume_id, lo, hi, relabel, volume.get("zarr_path"),
            undo=_undo_stack(volume_id),
        )
        layer_refreshed = False
        if n_changed:
            layer_refreshed = _after_write(volume_id, "relabelled")
        logger.info(
            f"Relabelled box {lo.tolist()}..{hi.tolist()} of {volume_id}: {counts['objects']} objects, "
            f"{counts['split']} split off, {counts['merged']} merged, {n_changed} voxels changed"
        )
        return jsonify({
            "success": True,
            "offset_voxels": lo.tolist(),
            "shape_voxels": (hi - lo).tolist(),
            "changed": n_changed,
            "reload_viewer": bool(n_changed),
            "layer_refreshed": layer_refreshed,
            "can_undo": bool(_undo_stack(volume_id)),
            **counts,
        })
    except _Refused as e:
        return _error(str(e), e.status, **e.extra)
    except FileNotFoundError as e:
        return _error(str(e), 409)
    except ValueError as e:
        return _error(str(e), 400)
    except Exception as e:
        logger.error(f"Error splitting the view's objects: {e}", exc_info=True)
        return _error(str(e), 500)


@finetune_bp.route("/api/finetune/view-labels/undo", methods=["POST"])
def undo_view_labels():
    """Take back the last Seed, All Background or Split of the session's volume.

    The box goes back to what it held before, on the voxels still as that
    action left them: a stroke painted there since is kept. 409 when there
    is nothing to undo.
    """
    try:
        volume_id, volume = session_store().session_volume()
        if volume is None:
            raise _Refused("No annotation volume to undo in.")
        stack = _undo_stack(volume_id)
        if not stack:
            raise _Refused("Nothing to undo.")
        lo, hi, before, after = stack.pop()
        restored = fill.restore_box(get_session().minio_state, volume_id, lo, hi, before, after)
        layer_refreshed = _after_write(volume_id, "restored") if restored else False
        logger.info(f"Undid the label action on box {lo.tolist()}..{hi.tolist()} of {volume_id}: "
                    f"{restored} voxels restored")
        return jsonify({
            "success": True,
            "restored": restored,
            "reload_viewer": bool(restored),
            "layer_refreshed": layer_refreshed,
            "can_undo": bool(stack),
        })
    except _Refused as e:
        return _error(str(e), e.status, **e.extra)
    except FileNotFoundError as e:
        return _error(str(e), 409)
    except Exception as e:
        logger.error(f"Error undoing the label action: {e}", exc_info=True)
        return _error(str(e), 500)
