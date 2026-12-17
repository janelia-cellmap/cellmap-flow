"""Annotation volumes: planning, creating, reading and writing crops into them.

An annotation volume is a zarr v2 group ``<id>.zarr`` whose
``annotation/s0`` holds the labels: 0 unannotated, 1 background, 2 and up
foreground (instance ids, for instance corrections). It covers the whole raw
dataset on the grid predictions are made on, with one chunk per model output,
so each chunk is one training sample. Only painted or imported chunks exist
on disk. MinIO and neuroglancer write chunks straight into it, so its layout
-- uint8 unless the labels are instance ids, "." separated chunk keys, Blosc
zstd level 3 (``ANNOTATION_CODEC``) -- and its root attrs are a format.
worldarray writes it and reads it back, as zarr v2; the root attrs are read
and set with ``read_root_attrs`` and ``update_root_attrs``.

The root attr ``dataset_offset_nm`` is voxel 0's *centre* and is also the
OME translation, since that is where Neuroglancer draws voxel 0 while it is
painted; ``volume_corner_nm`` gives the corner.

Where a new volume lies (``plan_volume``; ``plan_paint_volume`` for one
painted before any model, on the raw's grid) is planned by
``cellmap_flow.portable.volume`` on the numbers read here, as the browser
plans one on its own reads; this module reads and writes the zarrs.
"""

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import worldarray as wa

from cellmap_flow.io.multiscale import closest_raw_scale
from cellmap_flow.portable import volume as portable_volume
# Voxel 0's corner from a volume's dataset_offset_nm, its centre; imported
# from here by the server's readers of volumes.
from cellmap_flow.portable.volume import volume_corner_nm  # noqa: F401

logger = logging.getLogger(__name__)

# The labels' compressor, part of the format (neuroglancer encodes a
# painted chunk with the one .zarray names): what zarr-python's
# Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE) wrote.
ANNOTATION_CODEC = {"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 1, "blocksize": 0}

# The root attrs a record's geometry comes from: record key -> attr.
GEOMETRY_ATTRS = {
    "output_size": "chunk_size",
    "input_size": "input_size",
    "input_voxel_size": "input_voxel_size",
    "output_voxel_size": "output_voxel_size",
}


class NotAnAnnotationVolume(ValueError):
    """``read_volume`` was given a zarr whose root ``type`` is not annotation_volume."""


def _values(x) -> tuple:
    """A sequence as a tuple of plain Python numbers, keeping ints ints."""
    return tuple(x.tolist() if hasattr(x, "tolist") else list(x))


@dataclass(frozen=True)
class VolumeGeometry:
    """Where a volume lies and what model it is for; see ``plan_volume``.

    Sequences become tuples of the numbers given, ints kept ints, since the
    root attrs are written from them as they are. ``resample``: the raw is
    read resampled to the model's voxel sizes (see ``plan_volume``).
    """

    output_voxel_size: tuple
    input_voxel_size: tuple
    claimed_output_voxel_size: Optional[tuple]
    claimed_input_voxel_size: Optional[tuple]
    chunk_size: tuple
    input_size: tuple
    dataset_offset_nm: tuple  # voxel 0's centre == the OME translation
    dataset_shape_voxels: tuple
    resample: bool = False

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and not isinstance(value, bool):
                object.__setattr__(self, field.name, _values(value))

    def record(self, zarr_path, *, dataset_path, model_name, corrections_dir) -> dict:
        """The registry record of a volume at ``zarr_path`` with this geometry."""
        def listed(value):
            return None if value is None else list(value)

        return {
            "zarr_path": zarr_path,
            "model_name": model_name,
            "output_size": list(self.chunk_size),
            "input_size": list(self.input_size),
            "input_voxel_size": list(self.input_voxel_size),
            "output_voxel_size": list(self.output_voxel_size),
            "claimed_input_voxel_size": listed(self.claimed_input_voxel_size),
            "claimed_output_voxel_size": listed(self.claimed_output_voxel_size),
            "dataset_path": dataset_path,
            "dataset_offset_nm": list(self.dataset_offset_nm),
            "corrections_dir": corrections_dir,
            "resample": self.resample,
        }


def new_volume_id() -> str:
    """``vol-<8 hex>-<YYYYmmdd-HHMMSS>``; the volume's zarr and bucket key are ``<id>.zarr``."""
    return f"vol-{uuid.uuid4().hex[:8]}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def raw_level(raw_dataset_path: str, input_voxel_size, resample: bool = False) -> dict:
    """The raw level a model at ``input_voxel_size`` reads, as the numbers
    ``cellmap_flow.portable.volume.plan_volume`` plans on: ``voxel`` and
    ``corner`` in nm and ``shape`` in voxels, z, y, x.

    The level ``select_level``'s "floor" picks (``closest_raw_scale``), at its
    own voxel size; with ``resample``, the raw resampled to
    ``input_voxel_size``, as the trainer and a --resample server read it.
    """
    from cellmap_flow.io.raw import open_raw, spatial_shape

    if resample:
        voxel_size = input_voxel_size
    else:
        # Opened at the level's own voxel size, so that it is read as it is
        # stored and its corner is its own, not one relabelled to the model's.
        voxel_size = closest_raw_scale(raw_dataset_path, tuple(input_voxel_size)) or input_voxel_size
    array = open_raw(raw_dataset_path, voxel_size, resample=resample)
    axes = len(input_voxel_size)
    # The data's own extent is its shape times its voxel size, which the plan
    # takes: not a whole-nm box around the data, up to 2 nm larger, which
    # would add a voxel to every level whose extent is not whole nm (10.48 nm...).
    return {
        "voxel": [float(v) for v in array.voxel_size][-axes:],
        "corner": [float(o) for o in array.corner][-axes:],
        "shape": [int(n) for n in spatial_shape(array)][-axes:],
    }


def plan_volume(raw_dataset_path: str, model_geometry, resample: bool = False) -> VolumeGeometry:
    """Where a new volume over ``raw_dataset_path`` lies, for a model.

    ``model_geometry`` has ``input_voxel_size`` and ``output_voxel_size``,
    and either ``input_shape``/``output_shape`` in voxels or
    ``read_shape``/``write_shape`` in nm, which is what a server reports.
    The planning is ``cellmap_flow.portable.volume.plan_volume``'s, which the
    browser runs too: the volume lies on the grid the model's prediction is
    served on, that of the raw level it reads (``raw_level``), one chunk per
    model output, and covers the level padded to whole chunks; the model's
    own voxel sizes are kept as the claimed ones.

    With ``resample`` (the dashboard's Resample setting) the level is the raw
    resampled to the model's input voxel size, so the volume is at the
    model's own voxel sizes, and the trainer reads the raw resampled to them,
    as a server started with --resample serves it.
    """
    level = raw_level(raw_dataset_path, model_geometry.input_voxel_size, resample)
    return VolumeGeometry(**portable_volume.plan_volume(level, model_geometry), resample=bool(resample))


def raw_voxel_sizes(raw_dataset_path: str) -> list:
    """The voxel sizes (nm, z, y, x) of the raw's levels, finest first: what
    a volume painted before any model is offered to be painted at.

    A group's levels (its multiscales, else its s0, s1, ...) or a
    precomputed volume's scales, as worldarray's pyramid lists them: from
    the group's document where it gives their scales, else by opening each.
    The path of one array, or of one precomputed scale, is that one level,
    as ``open_raw`` reads it. Unit conversion's float noise is snapped away
    (0.009 um is 9 nm, not 8.999999999999998).
    """
    from cellmap_flow.io.metadata import AXES_ORDER, open_level, snap_integral
    from cellmap_flow.io.paths import normalize_path

    path = normalize_path(raw_dataset_path)
    node = wa.detect(path)
    if node.kind == "group" and node.scale_key is None:
        sizes = [size for _, size in wa.open_pyramid(path, units="nanometer", strict_units=False, axes_order=AXES_ORDER).voxel_sizes()]
    else:
        sizes = [open_level(path).voxel_size]
    sizes = [[float(v) for v in snap_integral(size)][-3:] for size in sizes]
    return sorted(sizes, key=lambda size: float(np.prod(size)))


def plan_paint_volume(raw_dataset_path: str, voxel_size, resample: bool = False) -> VolumeGeometry:
    """Where a new volume over ``raw_dataset_path`` lies when it is painted
    before any model: on the raw's grid at ``voxel_size`` (nm, z, y, x).

    The planning is ``cellmap_flow.portable.volume.plan_paint_volume``'s,
    which the browser runs too, over the raw level ``raw_level`` opens for
    that voxel size, as a model reading it would read it (with ``resample``,
    the raw resampled to it): the volume's voxels are that level's when the
    size is a level's own, and it has no claimed sizes, as it has no model.
    """
    level = raw_level(raw_dataset_path, list(voxel_size), resample)
    return VolumeGeometry(**portable_volume.plan_paint_volume(level, voxel_size), resample=bool(resample))


def create_volume_zarr(
    zarr_path: str,
    geometry: VolumeGeometry,
    *,
    dataset_path: str,
    model_name: Optional[str],
    input_norm=None,
    postprocess=None,
    annotation_dtype="uint8",
    annotation_type="annotation_volume",
) -> str:
    """Write an empty volume: its metadata only, no chunks. Returns ``zarr_path``.

    ``model_name`` is None for a volume painted before any model
    (``plan_paint_volume``), and its attr is then null.
    ``input_norm`` and ``postprocess`` are the dashboard's chains when the
    volume was made, as YAML-style lists: a resumed session inherits the
    normalization, and a model finetuned on the volume is served with the
    postprocessing. ``annotation_dtype`` is uint16 or uint32 when the labels
    are instance ids.

    worldarray creates ``annotation/s0`` and writes the ``annotation``
    group's OME multiscales, which place it, and the root group; nothing at
    ``zarr_path`` is overwritten (an existing volume there raises
    FileExistsError).
    """
    wa.create(
        str(Path(zarr_path, "annotation", "s0")),
        geometry.dataset_shape_voxels,
        annotation_dtype,
        geometry.output_voxel_size,
        # dataset_offset_nm is voxel 0's centre, so it is the OME translation
        # as it stands (see volume_corner_nm).
        geometry.dataset_offset_nm,
        axes=("z", "y", "x"),
        chunks=geometry.chunk_size,
        codecs=ANNOTATION_CODEC,
        format="zarr2",
        separator=".",
        fill_value=0,
    )

    attrs = {
        "type": annotation_type,
        "model_name": model_name,
        "dataset_path": dataset_path,
        "chunk_size": list(geometry.chunk_size),
        "output_voxel_size": list(geometry.output_voxel_size),
        "input_size": list(geometry.input_size),
        "input_voxel_size": list(geometry.input_voxel_size),
        "dataset_offset_nm": list(geometry.dataset_offset_nm),
        "dataset_shape_voxels": list(geometry.dataset_shape_voxels),
        "created_at": datetime.now().isoformat(),
    }
    # Only when on, so volumes made before it existed read the same.
    if geometry.resample:
        attrs["resample"] = True
    # The model's own voxel sizes, for provenance: the ones above are the raw
    # levels closest to them.
    for key in ("claimed_output_voxel_size", "claimed_input_voxel_size"):
        if getattr(geometry, key) is not None:
            attrs[key] = list(getattr(geometry, key))
    # Stored as the YAML-style chains, so they round-trip through json and yaml.
    for key, chain in (("input_norm", input_norm), ("postprocess", postprocess)):
        if chain is not None:
            attrs[key] = chain
    update_root_attrs(zarr_path, attrs)

    logger.info(
        f"Created annotation volume zarr at {zarr_path} "
        f"(shape={list(geometry.dataset_shape_voxels)}, chunks={list(geometry.chunk_size)})"
    )
    return zarr_path


def read_root_attrs(zarr_path) -> dict:
    """The root attrs of the volume at ``zarr_path`` (its root group's
    ``.zattrs``): its record, as create_volume_zarr wrote it and imports and
    seeding added to it; ``{}`` when there is no such file. ValueError when
    it cannot be read or is not JSON."""
    return wa.write.read_group_attrs(wa.store.Location(str(zarr_path)), "zarr2")[0]


def open_labels(zarr_path, mode: str = "r") -> "wa.WorldArray":
    """The labels of the volume at ``zarr_path`` (its ``annotation/s0``), in
    voxels: read and written by index, ``mode="r+"`` to write. Its writes
    store nothing for a chunk that ends up all 0, unannotated."""
    return wa.open(str(Path(zarr_path, "annotation", "s0")), mode=mode, units=None)


def update_root_attrs(zarr_path, attrs: dict) -> None:
    """Set ``attrs`` in the root attrs of the volume at ``zarr_path``, every
    other key kept: a read, a merge and a write, unlocked, as zarr-python's
    ``attrs.update`` was."""
    root = wa.store.Location(str(zarr_path))
    current, raw = wa.write.read_group_attrs(root, "zarr2")
    wa.write.write_group_attrs(root, "zarr2", {**current, **attrs}, raw)


def read_volume(zarr_path: str, *, require_geometry: bool = True) -> dict:
    """The registry record of the annotation volume at ``zarr_path``, from its attrs.

    Nothing missing is guessed (it used to be 56^3 chunks, a 178^3 input and
    16 nm voxels). Raises ValueError naming the geometry attrs the volume
    lacks, unless ``require_geometry`` is False, when they are None in the
    record: serving and syncing a volume need none of them. Raises
    NotAnAnnotationVolume (a ValueError) if it is not an annotation volume
    at all.
    """
    attrs = read_root_attrs(zarr_path)
    if attrs.get("type") != "annotation_volume":
        raise NotAnAnnotationVolume(f"{zarr_path} is not an annotation volume (type {attrs.get('type')!r})")
    missing = [attr for attr in GEOMETRY_ATTRS.values() if not attrs.get(attr)]
    if missing and require_geometry:
        raise ValueError(
            f"Annotation volume {zarr_path} has no {', '.join(missing)} in its attrs, "
            "so the geometry to train it with is not known."
        )
    return {
        "zarr_path": zarr_path,
        "model_name": attrs.get("model_name"),
        **{key: attrs.get(attr) for key, attr in GEOMETRY_ATTRS.items()},
        "dataset_path": attrs.get("dataset_path"),
        "dataset_offset_nm": attrs.get("dataset_offset_nm"),
        "corrections_dir": str(Path(zarr_path).parent),
        "resample": bool(attrs.get("resample", False)),
        "chunk_sync_state": {},
    }


def build_manifest(volume_meta: dict, *, input_norm, postprocess, overrides: Optional[dict] = None) -> dict:
    """The ``_virtual_sources.json`` that trains on the volume a record describes.

    ``input_norm`` and ``postprocess`` travel in it because the trainer runs
    on LSF, where the dashboard's chains are not: without the normalization
    it would feed the model raw uint8 while inference feeds it [-1, 1].
    ``overrides`` replaces any key, e.g. a crops manifest's
    patches_per_epoch. Raises ValueError naming what the record lacks
    (the geometry read_volume reads, the zarr path, the raw dataset).
    """
    overrides = overrides or {}
    missing = [key for key in ("zarr_path", *GEOMETRY_ATTRS) if not volume_meta.get(key)]
    if not overrides.get("raw_dataset_path", volume_meta.get("dataset_path")):
        missing.append("dataset_path")
    if missing:
        raise ValueError(
            f"The record of volume {volume_meta.get('zarr_path')} has no {', '.join(missing)}: "
            "a training manifest for it cannot be written."
        )
    return {
        "kind": "volume_zarr_v1",
        "volume_zarr_path": volume_meta["zarr_path"],
        "raw_dataset_path": volume_meta.get("dataset_path"),
        "input_size_voxels": list(volume_meta["input_size"]),
        "output_size_voxels": list(volume_meta["output_size"]),
        "input_voxel_size_nm": list(volume_meta["input_voxel_size"]),
        "output_voxel_size_nm": list(volume_meta["output_voxel_size"]),
        # None means "one patch per populated chunk": full coverage of what
        # was annotated, rather than a fixed count.
        "patches_per_epoch": None,
        "jitter_voxels": None,
        "seed": 0,
        "input_norm": input_norm,
        "postprocess": postprocess,
        # None: auto-balance the dense and sparse pools.
        "dense_to_sparse_ratio": None,
        # Read the raw resampled to the volume's voxel sizes, and serve the
        # finetuned model that way (plan_volume's resample).
        "resample": bool(volume_meta.get("resample", False)),
        **overrides,
    }


def majority_vote_downsample(labels: np.ndarray, factors) -> np.ndarray:
    """Downsample integer labels by whole per-axis factors: the majority vote of each block.

    Nearest-neighbour sampling always picks one fixed corner of each block
    (scipy.ndimage.zoom with grid_mode=True picks the block's *last* voxel on
    every axis). Here each output voxel is the value most common across its
    whole footprint: no systematic corner bias, and fewer boundary voxels
    flipped by an unrepresentative single sample.
    """
    factors = tuple(int(round(f)) for f in factors)
    trimmed_shape = tuple((s // f) * f for s, f in zip(labels.shape, factors))
    block_dims = tuple(s // f for s, f in zip(trimmed_shape, factors))
    # (z, y, x, the block's voxels): each output voxel's block along the last axis.
    blocks = (
        labels[tuple(slice(0, s) for s in trimmed_shape)]
        .reshape(block_dims[0], factors[0], block_dims[1], factors[1], block_dims[2], factors[2])
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(*block_dims, -1)
    )

    best_count = np.zeros(block_dims, dtype=np.int32)
    result = np.zeros(block_dims, dtype=labels.dtype)
    for val in np.unique(labels):
        count = (blocks == val).sum(axis=-1)
        better = count > best_count
        result[better] = val
        best_count[better] = count[better]
    return result


def write_crop_into_volume(volume_meta: dict, entry, *, progress_callback=None) -> dict:
    """Write an imported crop's labels into the volume at the crop's physical place.

    ``entry`` is a :class:`~cellmap_flow.finetune.crop_loader.CropEntry`.
    The labels are remapped to 1 background and 2+ foreground, resampled to
    the volume's voxel size if it differs, and written into ``annotation/s0``
    in parallel slabs, in the volume's dtype; ``progress_callback(done,
    total)`` follows the slabs. The import is recorded in the volume's
    ``imported_crops`` attr, in place of an earlier import of the same path
    (the overlay's boxes, and with its ``mode`` the trainer's pools:
    ``session.manifest.dense_crop_boxes``), and returned: where it lies, and
    how many voxels of object and of background it brought.

    Raises ``crop_loader.CropImportError``, a sentence for the person
    importing, and writes nothing, for a crop that cannot be read as a label
    volume (``locate_crop``), none of whose voxels has a label asked for
    (``no_matching_labels``), or that lies outside the volume
    (``outside_dataset``).
    """
    from cellmap_flow.finetune.crop_loader import CropImportError, locate_crop, remap_labels
    from cellmap_flow.io.metadata import open_level

    started = time.time()
    sub, src_voxel_size_nm, src_offset_nm = locate_crop(entry.path)
    # The whole crop at once, decoding chunks on the job's threads
    # (worldarray's shared context, sized by its thread_budget).
    crop = open_level(str(Path(entry.path, *sub)), units=None)
    src_data = crop.read_index((0,) * crop.meta.ndim, crop.meta.shape)
    remapped = remap_labels(
        src_data,
        fg_ids=entry.fg_ids,
        bg_ids=list(entry.bg_ids),
        mode=entry.mode,
        connected_components=entry.connected_components,
    )
    if not remapped.any():
        # Nothing would be annotated: say which numbers the crop does hold,
        # which is what the person needs to put the labels right.
        held = np.unique(src_data)
        shown = ", ".join(str(int(v)) for v in held[:12]) + (" and more" if held.size > 12 else "")
        asked = sorted({*(entry.fg_ids or []), *entry.bg_ids})
        raise CropImportError(
            f"No voxel of {entry.path} has "
            + (f"the label{'' if len(asked) == 1 else 's'} {', '.join(map(str, asked))}" if asked
               else "a label other than 0")
            + f": it holds {shown}. Set the object and background labels to numbers it holds.",
            "no_matching_labels",
        )

    voxel_size = np.array(volume_meta["output_voxel_size"], dtype=float)
    if not np.allclose(src_voxel_size_nm, voxel_size):
        scale_ratio = src_voxel_size_nm / voxel_size
        factors = voxel_size / src_voxel_size_nm
        logger.info(f"Crop {entry.path} is at {tuple(src_voxel_size_nm)} nm, the volume at "
                    f"{tuple(voxel_size)}: resampling by {tuple(scale_ratio)}.")
        if np.all(scale_ratio <= 1.0) and np.allclose(factors, np.round(factors), atol=1e-6):
            # An exact integer downsample: a majority vote over each block,
            # rather than one arbitrary corner sample.
            remapped = majority_vote_downsample(remapped, factors)
        else:
            from scipy.ndimage import zoom

            # grid_mode=True aligns the grids' edges, as block voting does,
            # where the default aligns the end voxels' centres (wrong, and
            # more so toward the edges). It still takes each output voxel from
            # a single input voxel, so it is only the fallback for non-integer
            # ratios and upsampling, where block voting does not apply.
            remapped = zoom(remapped, scale_ratio, order=0, grid_mode=True, mode="nearest")
    n_fg = int(np.count_nonzero(remapped >= 2))
    n_bg = int(np.count_nonzero(remapped == 1))

    # Corner to corner (src_offset_nm is the crop's voxel-0 lower corner):
    # resampling keeps that corner where it was (block voting and grid_mode
    # zoom both align the grids' edges), so no shift per resampling factor
    # is needed, as comparing centres would.
    z0, y0, x0 = np.round(
        (src_offset_nm - volume_corner_nm(volume_meta["dataset_offset_nm"], voxel_size)) / voxel_size
    ).astype(int).tolist()
    sz, sy, sx = remapped.shape
    arr = open_labels(volume_meta["zarr_path"], mode="r+")
    # remap_labels gives uint8; an instance volume holds uint16 or uint32.
    remapped = remapped.astype(arr.dtype, copy=False)
    if (
        min(z0, y0, x0) < 0
        or z0 + sz > arr.shape[0]
        or y0 + sy > arr.shape[1]
        or x0 + sx > arr.shape[2]
    ):
        # The usual cause is not a bad translation but a crop belonging to a
        # different dataset than the session: a crop annotated on a larger
        # volume lands past the end of a smaller one, with everything about
        # it internally consistent. The error names the dataset this volume
        # was built over, which next to the crop's path often makes the
        # mismatch obvious.
        raise CropImportError(
            f"{entry.path} lies outside the dataset being annotated, "
            f"{volume_meta.get('dataset_path', 'an unknown dataset')}: by its metadata it covers voxels "
            f"[{z0}:{z0+sz}, {y0}:{y0+sy}, {x0}:{x0+sx}] (z, y, x) of the paint, whose shape is "
            f"{tuple(arr.shape)}. Check that the crop was annotated on this dataset (a crop from "
            "another one is the usual cause); if it was, its voxel size or offset is wrong in its metadata.",
            "outside_dataset",
        )

    # Z slabs, as many as there are threads to write them (worldarray's
    # thread_budget: the slots the job was given), cut on the volume's chunk
    # rows: two threads writing parts of one chunk each rewrite it whole, and
    # one's part is lost. The cuts used to be whole chunks from the crop's own
    # first row, which is almost never on a chunk boundary.
    chunk_z = max(int(arr.meta.chunk_shape[0]), 1)
    first_row, end_row = z0 // chunk_z, -(-(z0 + sz) // chunk_z)
    n_slabs = max(1, min(wa.thread_budget(), end_row - first_row))
    rows_per_slab = max(1, -(-(end_row - first_row) // n_slabs))
    edges = [0, *(row * chunk_z - z0 for row in range(first_row + rows_per_slab, end_row, rows_per_slab)), sz]
    slabs = [(a, b) for a, b in zip(edges, edges[1:]) if a < b]

    def write(slab):
        # partial: a slab's z rows are its own, but it covers the crop's
        # extent in y and x, which is rarely whole chunks.
        a, b = slab
        arr.write_index((z0 + a, y0, x0), (z0 + b, y0 + sy, x0 + sx), remapped[a:b], partial=True)

    with ThreadPoolExecutor(max_workers=max(1, len(slabs))) as ex:
        for done, fut in enumerate(as_completed([ex.submit(write, s) for s in slabs]), start=1):
            fut.result()
            if progress_callback is not None:
                progress_callback(done, len(slabs))
    logger.info(f"Crop {entry.path}: {n_fg} fg voxels of {src_data.shape} "
                f"written in {len(slabs)} slabs, {time.time() - started:.2f}s")

    record = {
        "path": entry.path,
        "name": entry.name,
        "annotation_offset_voxels": [int(z0), int(y0), int(x0)],
        "annotation_shape_voxels": [int(sz), int(sy), int(sx)],
        # dense or sparse: whether its box is the trainer's dense pool.
        "mode": entry.mode,
        "n_fg_voxels": n_fg,
        "n_bg_voxels": n_bg,
    }
    # One record per path: a crop imported again (say after its labels were
    # put right) is written over itself, and counts once.
    imported = [
        c for c in read_root_attrs(volume_meta["zarr_path"]).get("imported_crops", [])
        if c.get("path") != entry.path
    ]
    update_root_attrs(volume_meta["zarr_path"], {"imported_crops": imported + [record]})
    return record


def carry_paint(from_meta: dict, to_meta: dict) -> dict:
    """Copy the paint of the volume ``from_meta`` into ``to_meta``, an empty
    volume over the same dataset on another model's grid: Which model to
    start from's Use this model. The maths is ``cellmap_flow.portable.carry``,
    which the browser runs too (web/src/backend/routes/rank.ts); here are
    the reads and writes around it.

    Each new voxel takes the paint of the old voxels whose centres lie
    inside it (one for a grid as fine as the old, several for a coarser
    one), or, where none does (a finer grid), the old voxel its own centre
    lies in. A new voxel whose old voxels were painted different labels is
    left unpainted, on a boundary the coarser grid cannot draw; unpainted old
    voxels do not count against it, so a stroke thinner than the new voxel
    still lands, a voxel wide. Only the boxes of the old volume's painted
    chunks are visited. Both are local zarrs (``zarr_path``); the caller
    mirrors the new one to MinIO.

    Returns ``{"painted", "source", "conflicts", "chunks"}``: the new voxels
    painted, the old painted voxels they came from, the new voxels left
    unpainted where their old voxels disagreed, and the new chunks written.
    """
    from cellmap_flow.portable.carry import Grid, carry

    old, new = open_labels(from_meta["zarr_path"]), open_labels(to_meta["zarr_path"], mode="r+")
    old_chunks, new_chunks = old.meta.chunk_shape, new.meta.chunk_shape
    grids = [
        Grid(tuple(volume_corner_nm(meta.get("dataset_offset_nm"), meta["output_voxel_size"]).tolist()),
             tuple(float(v) for v in meta["output_voxel_size"]), tuple(array.shape), tuple(array.meta.chunk_shape))
        for meta, array in ((from_meta, old), (to_meta, new))
    ]
    # Each painted chunk whole: one at the array's end padded with 0, unpainted.
    painted = (
        (index, old.read_index(lo, [l + c for l, c in zip(lo, old_chunks)]))
        for index in old.list_chunks()
        for lo in [[i * c for i, c in zip(index, old_chunks)]]
    )
    chunks, counts = carry(*grids, painted, old.read_index, new.dtype)
    for index, labels in chunks.items():
        lo = [i * c for i, c in zip(index, new_chunks)]
        hi = [min(l + c, n) for l, c, n in zip(lo, new_chunks, new.shape)]
        part = labels[tuple(slice(0, h - l) for l, h in zip(lo, hi))]
        new.write_chunk(index, np.where(part > 0, part, new.read_index(lo, hi)))
    return counts
