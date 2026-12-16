"""The files a session is trained from, besides the volume itself.

``_virtual_sources.json`` in ``corrections/`` points the trainer at the
annotation volume and carries the patch geometry and normalization;
``good_regions.json``, one level up, lists the regions the user marked as
already right. ``has_painted_annotations`` says whether a volume holds
scribbles as well as imported crops; ``read_chunk`` reads one chunk of the
volume's ``annotation/s0`` for it, for the sampler and for the ranking.
"""

import json
import logging
import os
from typing import Optional, Tuple

import numpy as np
import worldarray as wa

logger = logging.getLogger(__name__)

VIRTUAL_MANIFEST_FILENAME = "_virtual_sources.json"
GOOD_REGIONS_FILENAME = "good_regions.json"



def write_manifest(corrections_dir: str, manifest: dict) -> str:
    """Persist a manifest sentinel that ``create_dataloader`` looks for."""
    os.makedirs(corrections_dir, exist_ok=True)
    path = os.path.join(corrections_dir, VIRTUAL_MANIFEST_FILENAME)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path


def read_manifest(corrections_dir: str) -> Optional[dict]:
    """Return the manifest if present, else ``None``."""
    path = os.path.join(corrections_dir, VIRTUAL_MANIFEST_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def remove_manifest(corrections_dir: str) -> bool:
    """Remove the session's manifest from ``corrections_dir``; whether there was one.

    For a session whose volume is now one no manifest can name (a volume
    painted before any model): a manifest left naming the volume before it
    would keep that one the session's (trained_volume_name), and Rank, Seed
    and Use this model would read the old paint while the user paints the
    new volume. The manifest is derived (write_volume_manifest builds it
    again from a volume record), and the volume it named stays where it is.
    """
    path = os.path.join(str(corrections_dir), VIRTUAL_MANIFEST_FILENAME)
    if not os.path.exists(path):
        return False
    os.remove(path)
    return True


def trained_volume_name(corrections_dir) -> Optional[str]:
    """The directory name (``<id>.zarr``) of the volume the session in
    ``corrections_dir`` trains on, its manifest's ``volume_zarr_path``: the
    session's current volume, which every route and both modes mean by "the
    session's volume". None without a manifest, or one that names none or
    cannot be read.

    By name, not by path: a resumed session's manifest names its own copy,
    and the corrections dir may be spelled another way (a symlink, a
    trailing slash) by whoever asks.
    """
    try:
        path = (read_manifest(str(corrections_dir)) or {}).get("volume_zarr_path")
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read the manifest in {corrections_dir}: {e}")
        return None
    return os.path.basename(str(path).rstrip("/")) if path else None


def good_regions_path(corrections_dir: Optional[str]) -> Optional[str]:
    """Where the good regions of the session owning ``corrections_dir`` live:
    beside it, in the session directory. None without a corrections dir."""
    if not corrections_dir:
        return None
    return os.path.join(os.path.dirname(str(corrections_dir).rstrip("/")), GOOD_REGIONS_FILENAME)


def load_good_regions(path: Optional[str]) -> list:
    """The regions stored at ``path``; [] when there are none or they can't be read."""
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            regions = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read good regions from {path}: {e}")
        return []
    if not isinstance(regions, list):
        logger.warning(f"Ignoring good regions at {path}: expected a list.")
        return []
    return regions


def save_good_regions(path: str, regions: list) -> bool:
    """Replace the regions at ``path`` atomically; False if it could not be written."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(regions, f, indent=2)
        os.replace(tmp, path)
        return True
    except OSError as e:
        logger.error(f"Could not save good regions to {path}: {e}")
        return False


def load_good_regions_for(corrections_dir: Optional[str]) -> list:
    """Read the session's good regions, if any were marked.

    Deliberately read here rather than snapshotted into the manifest: the
    manifest is written when crops are imported, and regions get marked
    afterwards, for as long as the user keeps browsing. Reading at training
    time means the run uses every region marked up to the moment it started.
    """
    path = good_regions_path(corrections_dir)
    regions = load_good_regions(path)
    if regions:
        logger.info(f"Loaded {len(regions)} good region(s) from {path}")
    return regions


def voxels_inside_any_bbox(
    voxels: np.ndarray, bbox_offsets: np.ndarray, bbox_ends: np.ndarray
) -> np.ndarray:
    """Return a boolean mask: ``True`` where ``voxels[i]`` lies inside any
    ``[bbox_offsets[j], bbox_ends[j])`` half-open box.

    voxels: (N, 3) int. bbox_offsets, bbox_ends: (M, 3) int. Vectorized
    over both: builds an (N, M) inside-test matrix and reduces along M.
    For typical M ~ 1-10 the temporary stays small.
    """
    if voxels.shape[0] == 0 or bbox_offsets.shape[0] == 0:
        return np.zeros(voxels.shape[0], dtype=bool)
    # (N, M, 3) broadcast: voxels[:, None, :] vs bbox_offsets[None, :, :]
    ge = np.all(voxels[:, None, :] >= bbox_offsets[None, :, :], axis=-1)
    lt = np.all(voxels[:, None, :] < bbox_ends[None, :, :], axis=-1)
    return np.any(ge & lt, axis=-1)


def read_chunk(array: wa.WorldArray, index) -> np.ndarray:
    """Chunk ``index`` of ``array``, cut short at the array's end as the
    stored chunk is."""
    chunk = array.meta.chunk_shape
    lo = [int(i) * c for i, c in zip(index, chunk)]
    hi = [min(l + c, n) for l, c, n in zip(lo, chunk, array.shape)]
    return array.read_index(lo, hi)


def dense_crop_boxes(root_attrs: dict) -> Tuple[np.ndarray, np.ndarray]:
    """The boxes of a volume's densely labelled imported crops, in annotation
    voxels: ``(offsets, ends)``, each (M, 3) int64, from its root attrs.

    A crop imported as ``dense`` is labelled through and through, and its box
    is where the trainer's dense pool lies. One imported as ``sparse`` is
    labelled here and there with unannotated voxels between, which is what
    paint is: it has no box here, and its voxels count as painted, for the
    sampler and for :func:`has_painted_annotations` alike. A crop recorded
    before the import kept its ``mode`` counts as dense, as all did then.
    """
    dense = [c for c in root_attrs.get("imported_crops") or [] if c.get("mode") != "sparse"]
    if not dense:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    offsets = np.array([c["annotation_offset_voxels"] for c in dense], dtype=np.int64)
    return offsets, offsets + np.array([c["annotation_shape_voxels"] for c in dense], dtype=np.int64)


def has_painted_annotations(volume_zarr_path: str) -> bool:
    """Whether the volume holds annotations outside its densely labelled
    imported crops (:func:`dense_crop_boxes`).

    Those are painted, or imported as sparse: scribbles, with unannotated
    voxels all around them. Chunks entirely inside a dense crop are not read.
    """
    s0_path = os.path.join(volume_zarr_path, "annotation", "s0")
    try:
        with open(os.path.join(volume_zarr_path, ".zattrs")) as f:
            bbox_offsets, bbox_ends = dense_crop_boxes(json.load(f))
        arr = wa.open(s0_path, units=None)
        chunks = wa.list_chunk_keys(s0_path, separator=".", ndim=3)  # the z.y.x chunk files
    except (OSError, ValueError, KeyError) as e:
        logger.debug(f"Could not look for painted annotations in {volume_zarr_path}: {e}")
        return False
    chunk_shape = np.array(arr.meta.chunk_shape, dtype=np.int64)
    for index in chunks:
        origin = np.array(index, dtype=np.int64) * chunk_shape
        end = origin + chunk_shape
        if bbox_offsets.shape[0] and np.any(
            np.all(origin >= bbox_offsets, axis=1) & np.all(end <= bbox_ends, axis=1)
        ):
            continue  # all of it inside one crop
        annotated = np.argwhere(read_chunk(arr, index) >= 1).astype(np.int64) + origin
        if not annotated.size:
            continue
        if not bbox_offsets.shape[0] or not voxels_inside_any_bbox(annotated, bbox_offsets, bbox_ends).all():
            return True
    return False
