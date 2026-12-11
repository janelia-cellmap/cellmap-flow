"""What the viewer shows of the annotations: a volume's editable layer, and
boxes around the regions that have annotations in them.

Routes: POST ``/api/finetune/add-to-viewer`` (a volume's paintable layer),
POST ``/api/finetune/refresh-annotated-regions`` (redraw the boxes) and POST
``/api/finetune/sync-annotations`` (pull the annotations from MinIO now).
"""

import json
import logging
import os

import neuroglancer
import numpy as np
import worldarray as wa
from flask import jsonify, request

from cellmap_flow.dashboard.finetune_utils import sync_all_annotations_from_minio
from cellmap_flow.dashboard.routes.finetune.blueprint import finetune_bp
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.finetune.session.manifest import trained_volume_name
from cellmap_flow.finetune.session.volume import volume_corner_nm
from cellmap_flow.viewer.layers import replace_layer

logger = logging.getLogger(__name__)

# What refresh_annotated_regions_layer() last wrote into the viewer.
#
# Every push from python costs the browser its whole UI state, not just the
# part we changed. On receiving a state from python, the browser runs
# `trackable.reset(); trackable.restoreState(state)`
# (ClientStateSynchronizer.setServerState, src/python_integration/api.ts) --
# a teardown and rebuild of the entire state object graph. Layer data sources
# are cached, so the imagery does not flicker and the annotations stay put;
# what does not survive is everything reconstructed from JSON, including the
# layer's tool binder. That is why the brush toolbar vanishes and the "are you
# sure you want to annotate" confirmation re-arms mid-session.
#
# neuroglancer's txn() is also unconditional -- it deep-copies the state on
# entry and calls set_state() on exit whether or not the body changed
# anything -- so a refresh that decides nothing needs saying still pays that
# cost.
#
# So nothing refreshes these boxes on a timer. The 30s annotation sync used
# to, which meant a teardown every time a chunk finished syncing, i.e.
# continuously while you were drawing. They are refreshed on demand instead,
# from a button. The cache below still matters: clicking the button twice
# with nothing changed in between should not cost a rebuild either.
_last_annotated_regions = None

# Keys pre-bound on every annotation layer we add, so the tools are reachable
# without hunting for them in the tool palette first.
#
# Tool ids are neuroglancer's voxel-editing tools (src/voxel_editing/base.ts,
# merged upstream as google/neuroglancer#858; its python side registers them,
# PaintBrushTool and FloodFillTool in viewer_state.py). pickPaintValue is its
# Value Picker: Shift+P with the pointer on a painted voxel makes that
# voxel's value the paint value. It acts where the pointer is when it is
# started, so the Draw tab's button for it, clicked with the pointer on the
# panel, picks nothing: it needs a key. The keys must be a
# single capital letter -- anything else is rejected, see TOOL_KEY_PATTERN in
# src/ui/tool.ts.
ANNOTATION_TOOL_BINDINGS = {
    "A": "paintBrush",
    "F": "floodFill",
    "P": "pickPaintValue",
}


def _register_voxel_editing_tools():
    """Teach an older neuroglancer's python bindings the voxel-editing tools.

    neuroglancer validates tool names against a registry built by
    @export_tool, and assigning an unregistered name raises KeyError. The
    commit pixi installs registers these itself; PyPI's newest release
    (2.41.2, which a plain pip install and CI have) is from before the tools
    were merged and does not.

    Registering them here is additive: on a neuroglancer whose frontend does
    not have these tools the binding is simply inert, which is the same
    outcome as not setting it.
    """
    try:
        from neuroglancer.viewer_state import Tool, tool_types
    except Exception as e:  # pragma: no cover - neuroglancer always present
        logger.debug(f"Could not register voxel editing tools: {e}")
        return

    for tool_id in ANNOTATION_TOOL_BINDINGS.values():
        if tool_id in tool_types:
            continue
        tool_types[tool_id] = type(f"_{tool_id}_Tool", (Tool,), {"__slots__": (), "TOOL_TYPE": tool_id})


_register_voxel_editing_tools()


def add_annotation_layer(viewer, layer_name, annotation_url, *, keep_existing=False):
    """Add the writable layer that paints into a volume, and select it.

    ``annotation_url`` is the volume's ``annotation`` group as MinIO serves
    it. This is the one builder of that layer: add-to-viewer (after
    create-volume and resume), load-crops and instance corrections all add
    it here. So each gets the draw tools pre-bound (ANNOTATION_TOOL_BINDINGS)
    and is selected with its panel open, ready to paint without hunting for
    it in the layer list; load-crops and instance corrections used to build
    their own, with neither. The panel opens on its Draw tab, where the
    brush and flood fill are.

    A layer of that name is replaced, unless ``keep_existing``: then it is
    left as it is, selection included, and False is returned.
    """
    with viewer.txn() as s:
        if keep_existing and layer_name in s.layers:
            return False
        layer = neuroglancer.SegmentationLayer(source={
            "url": f"s3+{annotation_url}",
            "subsources": {"default": {"writingEnabled": True}, "bounds": {}},
        })
        try:
            layer.tool_bindings = dict(ANNOTATION_TOOL_BINDINGS)
        except Exception as e:
            # A neuroglancer without the voxel-editing tools (a release from
            # before they were merged) should still get its layer; the keys
            # just will not be pre-bound.
            logger.warning(f"Could not pre-bind annotation tools: {e}")
        # The tab's id in the neuroglancer build that has the voxel tools.
        layer.tab = "Draw"
        # Keeping what the user set on a layer of this name already.
        replace_layer(s.layers, layer_name, layer)
        s.selected_layer.layer = layer_name
        s.selected_layer.visible = True
    return True


def _respelled_port(url):
    """``url`` with one more leading zero on its port: the same server, a new URL.

    Neuroglancer keeps a data source, and the chunks it read, per URL: a
    layer taken out and added back with the same URL re-read nothing. Its
    S3 reader takes the host text as written, so ``host:09000`` is a source
    it has never seen; the browser parses that port as 9000, so the
    requests go where they always did. None when the URL names no port.
    """
    scheme, sep, rest = url.partition("://")
    host, slash, path = rest.partition("/")
    name, colon, port = host.rpartition(":")
    if not sep or not colon or not port.isdigit():
        return None
    return f"{scheme}://{name}:0{port}{slash}{path}"


def refresh_annotation_layer(viewer, volume_id) -> bool:
    """Make neuroglancer re-read the paint layer of ``volume_id``'s volume, and only it.

    Labels written behind its back (a seed, a relabel) show only once the
    layer's chunks are read again. The layer keeps everything the browser
    set on it (its paint value, brush size, tool, colours) and only its
    source moves to a new spelling of the same URL (``_respelled_port``);
    rebuilding it with add_annotation_layer reset those. The view, the other
    layers and their servers are left alone; reloading the viewer re-read
    every layer and had every server recompute the view. Returns whether a
    layer was found and refreshed.
    """
    if viewer is None:
        return False
    marker = f"/{volume_id}.zarr/annotation"
    refreshed = False
    with viewer.txn() as s:
        for managed in list(s.layers):
            state = managed.layer.to_json()
            sources = state.get("source")
            listed = sources if isinstance(sources, list) else [sources]
            for i, source in enumerate(listed):
                url = source.get("url") if isinstance(source, dict) else source
                if not isinstance(url, str) or marker not in url:
                    continue
                respelled = _respelled_port(url)
                if respelled is None:
                    continue
                listed[i] = {**source, "url": respelled} if isinstance(source, dict) else respelled
                state["source"] = listed if isinstance(sources, list) else listed[0]
                s.layers[managed.name] = neuroglancer.viewer_state.make_layer(state)
                refreshed = True
                break
    return refreshed


def _chunk_outside_all_bboxes(
    chunk_lo_voxels: np.ndarray,
    chunk_hi_voxels: np.ndarray,
    bbox_offsets: np.ndarray,
    bbox_ends: np.ndarray,
) -> bool:
    """Return True if the chunk does not overlap any ``imported_crops`` bbox
    -- i.e. it represents painted-scribble work that the per-import yellow
    boxes don't already cover.

    A YAML crop's own voxel offset (relative to the annotation volume) is
    essentially never a multiple of the volume's chunk size -- externally
    authored crops (e.g. Amira exports) land at arbitrary nm offsets, not
    chunk-aligned ones. So every chunk straddling an import bbox's boundary
    only partially overlaps it; requiring *full* containment misclassifies
    that entire boundary layer of chunks as "painted-only" and draws a small
    box for each one, producing a fence of duplicate-looking boxes right
    along the real import box's edges. Any overlap is enough to call a
    chunk covered.
    """
    if bbox_offsets.shape[0] == 0:
        return True
    overlaps = np.all(
        (chunk_lo_voxels < bbox_ends) & (chunk_hi_voxels > bbox_offsets),
        axis=1,
    )
    return not bool(overlaps.any())


def refresh_annotated_regions_layer(corrections_path=None, *, add=False):
    """Draw a box around every region that has annotations in it, in each
    session's current volume.

    Only ever called for something the user just did: creating a volume,
    importing crops, resuming a session, clicking "Save Annotations to
    Disk" or "Redraw Annotated Regions". Nothing calls this on a timer: see
    the note on _last_annotated_regions for why a push the user did not ask
    for is destructive.

    A layer drawn before and gone from the viewer since (the person deleted
    it, or the viewer is a new one) is drawn again only with ``add``, which
    the Redraw button asks for (refresh_annotated_regions): the other
    callers leave it out, so a layer the person deleted is not put back by
    something else they did.
    """
    session = get_session()
    viewer = session.viewer
    if viewer is None:
        return 0

    scan_dirs = []
    if corrections_path:
        scan_dirs.append(corrections_path)
    else:
        for volume in (session.annotation_volumes or {}).values():
            corrections_dir = volume.get("corrections_dir")
            if corrections_dir and corrections_dir not in scan_dirs:
                scan_dirs.append(corrections_dir)
        # Also scan corrections dirs from active output sessions so
        # YAML-loaded crops show up even when no annotation_volume
        # has been registered for the session.
        for session_path in (session.output_sessions or {}).values():
            session_corrections = os.path.join(session_path, "corrections")
            if session_corrections not in scan_dirs and os.path.isdir(session_corrections):
                scan_dirs.append(session_corrections)
    if not scan_dirs:
        return 0

    boxes = []
    for corrections_dir in scan_dirs:
        if not os.path.isdir(corrections_dir):
            continue
        # A session's boxes are its current volume's, the one its manifest
        # trains on, not every volume's in the directory: they are the one
        # paint on different grids, and their boxes would overlap. A
        # directory without a manifest (a volume painted before any model,
        # instance corrections' volumes, one per ROI) draws every volume in
        # it.
        trained = trained_volume_name(corrections_dir)
        entries = (
            [trained] if trained and os.path.isdir(os.path.join(corrections_dir, trained))
            else sorted(os.listdir(corrections_dir))
        )
        for entry in entries:
            # Per-imported-YAML-crop large boxes (one per crop, read from the
            # annotation_volume.zarr's root attrs that the YAML loader writes)
            # plus per-painted-chunk small boxes for any populated chunk that
            # isn't already covered by an import bbox.
            if entry.endswith(".zarr"):
                vol_attrs_file = os.path.join(corrections_dir, entry, ".zattrs")
                if not os.path.exists(vol_attrs_file):
                    continue
                try:
                    with open(vol_attrs_file) as f:
                        vol_meta = json.load(f)
                    if vol_meta.get("type") != "annotation_volume":
                        continue
                    voxel = vol_meta.get("output_voxel_size")
                    dataset_offset = vol_meta.get("dataset_offset_nm")
                    if not voxel:
                        continue
                    voxel_arr = np.array(voxel, dtype=np.float64)
                    # Boxes are drawn from voxel edges, i.e. from the corner.
                    corner_arr = volume_corner_nm(dataset_offset, voxel_arr)

                    # Pass 1: yellow boxes for each imported crop.
                    imported = vol_meta.get("imported_crops") or []
                    bbox_off_list = []
                    bbox_end_list = []
                    for crop in imported:
                        offset_vox = crop.get("annotation_offset_voxels")
                        shape_vox = crop.get("annotation_shape_voxels")
                        if not (offset_vox and shape_vox):
                            continue
                        offset_arr = np.array(offset_vox, dtype=np.int64)
                        shape_arr = np.array(shape_vox, dtype=np.int64)
                        bbox_off_list.append(offset_arr)
                        bbox_end_list.append(offset_arr + shape_arr)
                        lo = (
                            corner_arr
                            + offset_arr.astype(np.float64) * voxel_arr
                        )
                        hi = lo + shape_arr.astype(np.float64) * voxel_arr
                        label = crop.get("name") or os.path.basename(
                            crop.get("path", "imported_crop").rstrip("/")
                        )
                        boxes.append(
                            {"label": f"yaml_crop:{label}", "lo": lo.tolist(), "hi": hi.tolist()}
                        )
                    bbox_offsets = (
                        np.stack(bbox_off_list, axis=0)
                        if bbox_off_list
                        else np.zeros((0, 3), dtype=np.int64)
                    )
                    bbox_ends = (
                        np.stack(bbox_end_list, axis=0)
                        if bbox_end_list
                        else np.zeros((0, 3), dtype=np.int64)
                    )

                    # Pass 2: small boxes for painted-only chunks. Walk the
                    # volume zarr's annotation/s0/ chunk files and emit a box
                    # per chunk that isn't fully contained in any import bbox.
                    # Cheap: just lists chunk file names and compares spatial
                    # bbox to import bboxes -- never reads chunk contents.
                    chunk_size = vol_meta.get("chunk_size")
                    if not chunk_size:
                        continue
                    chunk_size_arr = np.array(chunk_size, dtype=np.int64)
                    s0_path = os.path.join(corrections_dir, entry, "annotation", "s0")
                    if not os.path.isdir(s0_path):
                        continue
                    for index in wa.list_chunk_keys(s0_path, separator=".", ndim=3):
                        chunk_lo_vox = np.array(index, dtype=np.int64) * chunk_size_arr
                        chunk_hi_vox = chunk_lo_vox + chunk_size_arr
                        if not _chunk_outside_all_bboxes(
                            chunk_lo_vox, chunk_hi_vox, bbox_offsets, bbox_ends
                        ):
                            continue
                        lo = (
                            corner_arr
                            + chunk_lo_vox.astype(np.float64) * voxel_arr
                        )
                        hi = (
                            corner_arr
                            + chunk_hi_vox.astype(np.float64) * voxel_arr
                        )
                        boxes.append(
                            {
                                "label": "painted:" + ".".join(map(str, index)),
                                "lo": lo.tolist(),
                                "hi": hi.tolist(),
                            }
                        )
                except Exception as e:
                    logger.warning(
                        f"Could not read annotation_volume metadata for {entry}: {e}"
                    )

    global _last_annotated_regions

    layer_name = "annotated_regions"
    if not boxes:
        try:
            # Only open a transaction if there is actually something to remove.
            if layer_name in viewer.state.layers:
                with viewer.txn() as s:
                    if layer_name in s.layers:
                        del s.layers[layer_name]
        except Exception:
            pass
        _last_annotated_regions = None
        return 0

    axes_names = ["z", "y", "x"]
    try:
        if session.raw is not None:
            source = getattr(session.raw, "source", None)
            if source is not None and hasattr(source, "dimensions"):
                axes_names = list(source.dimensions.names)
    except Exception:
        pass

    annotations = [
        neuroglancer.AxisAlignedBoundingBoxAnnotation(
            point_a=box["lo"],
            point_b=box["hi"],
            id=str(index),
            description=box["label"],
        )
        for index, box in enumerate(boxes)
    ]

    # Nothing to say that we have not already said: leave the viewer alone.
    # Checked against the live layer list too, so the button puts back a
    # layer that went away (a reset, a manual delete), which nothing else
    # does.
    signature = (tuple(axes_names), tuple(
        (tuple(box["lo"]), tuple(box["hi"]), box["label"]) for box in boxes
    ))
    try:
        shown = layer_name in viewer.state.layers
        if not shown and not add and _last_annotated_regions is not None:
            return len(boxes)
        if signature == _last_annotated_regions and shown:
            return len(boxes)
    except Exception:
        pass

    try:
        with viewer.txn() as s:
            # Whether the layer is shown is the user's call, not ours.
            #
            # This used to force visible=True on every refresh, and the
            # periodic sync thread calls this every 30s -- so turning the boxes
            # off in neuroglancer un-did itself moments later, over and over.
            # Keep whatever visibility the layer already has, and start hidden
            # when creating it: the boxes are an occasional orientation aid,
            # not something to draw over the data by default.
            new = layer_name not in s.layers
            replace_layer(s.layers, layer_name, neuroglancer.LocalAnnotationLayer(
                dimensions=neuroglancer.CoordinateSpace(
                    names=axes_names,
                    units="nm",
                    scales=[1, 1, 1],
                ),
                annotations=annotations,
            ))
            if new:
                s.layers[layer_name].visible = False
    except Exception as e:
        logger.warning(f"Could not update annotated_regions layer: {e}")
        return 0

    _last_annotated_regions = signature
    return len(boxes)


@finetune_bp.route("/api/finetune/refresh-annotated-regions", methods=["POST"])
def refresh_annotated_regions():
    """Redraw the annotated-regions boxes because the user asked for it.

    This is the only way the boxes update during a session. It pushes viewer
    state, which rebuilds every layer browser-side, so it is deliberately a
    button: you click it when you want to see where you have painted, not
    while you are in the middle of painting.
    """
    data = request.get_json() or {}
    try:
        if get_session().viewer is None:
            return jsonify({"success": False, "error": "Viewer not initialized"}), 400
        count = refresh_annotated_regions_layer(corrections_path=data.get("corrections_path"), add=True)
        return jsonify({"success": True, "count": count})
    except Exception as e:
        logger.error(f"Error refreshing annotated regions: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@finetune_bp.route("/api/finetune/add-to-viewer", methods=["POST"])
def add_crop_to_viewer():
    data = request.get_json() or {}
    try:
        crop_id = data.get("crop_id")
        minio_url = data.get("minio_url")
        viewer = get_session().viewer
        if viewer is None:
            return jsonify({"success": False, "error": "Viewer not initialized"}), 400

        layer_name = data.get("layer_name", f"annotation_{crop_id}")
        add_annotation_layer(viewer, layer_name, minio_url)

        return jsonify({"success": True, "message": "Layer added to viewer", "layer_name": layer_name})
    except Exception as e:
        logger.error(f"Error adding layer to viewer: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@finetune_bp.route("/api/finetune/sync-annotations", methods=["POST"])
def sync_annotations_manually():
    data = request.get_json() or {}
    try:
        force = data.get("force", True)
        synced = sync_all_annotations_from_minio(force=force)
        refresh_annotated_regions_layer()
        if synced == -1:
            return jsonify({"success": False, "error": "MinIO not initialized"}), 400
        return jsonify(
            {
                "success": True,
                "message": f"Synced {synced} annotations",
                "synced_count": synced,
            }
        )
    except Exception as e:
        logger.error(f"Error in sync endpoint: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500
