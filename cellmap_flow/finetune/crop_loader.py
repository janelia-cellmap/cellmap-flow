"""
YAML manifest schema and helpers for importing externally annotated crops.

Each manifest entry points at a 3D zarr (typically OME-NGFF) of instance
labels or class IDs. The dashboard's YAML loader (see
``cellmap_flow.dashboard.routes.finetune.yaml_crops``) reads these crops,
remaps their values into the trainer's
``0 = unannotated, 1 = background, >=2 = foreground instance`` convention,
and writes them into the session's annotation_volume.zarr at the crops'
physical offsets.

This module owns:
    - The pydantic schema (:class:`CropEntry`, :class:`CropsConfig`), and
      the one way into it (:func:`parse_crops`), for the dashboard's form
      and for a YAML alike.
    - What a person can get wrong, each as a :class:`CropImportError` whose
      ``key`` names the mistake and whose message says what to do.
    - The label remap function (:func:`remap_labels`).
    - Where a crop sits (:func:`_read_voxel_size_and_offset`): its voxel
      size, the corner of its voxel 0 and the array's sub-path inside a
      group, read by worldarray from the crop's documents (the array itself
      is read with worldarray too, opened by ``io.metadata.open_level``).
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, List, Literal, Optional, Tuple

import numpy as np
import worldarray as wa
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cellmap_flow.io.metadata import AXES_ORDER

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# What a person can get wrong
# ---------------------------------------------------------------------------


class CropImportError(ValueError):
    """An import that cannot go ahead for a reason its user can put right.

    The message is a sentence for that person: what is wrong and what to do.
    ``key`` names the kind of mistake, for the page and the tests:

    - ``yaml_file``: the YAML file named cannot be read (:class:`YamlFileRefused`);
    - ``yaml_syntax``: the text is not YAML;
    - ``not_a_crop_list``: YAML, but not a list of crops (no ``crops:``);
    - ``no_crops``: the list is empty;
    - ``invalid_crop``: an entry has a setting that is unknown, of the wrong
      kind or at odds with another;
    - ``path_not_found``: there is nothing at a crop's path;
    - ``not_a_volume``: what is there is not a zarr or N5 array;
    - ``no_placement``: the volume does not say where it lies;
    - ``not_3d``, ``not_labels``: it is not a 3D volume of whole numbers;
    - ``no_matching_labels``: none of its voxels has a label asked for;
    - ``outside_dataset``: it lies outside the dataset being annotated;
    - ``nothing_imported``: every crop of the import failed (the route's).
    """

    key = "crop_import"

    def __init__(self, message: str, key: Optional[str] = None):
        super().__init__(message)
        if key is not None:
            self.key = key


# ---------------------------------------------------------------------------
# YAML schema
# ---------------------------------------------------------------------------


class CropEntry(BaseModel):
    """One annotation crop to import.

    Fields other than ``path`` are optional with sensible defaults:
        - ``fg_ids=None`` means "every nonzero source value is foreground"
        - ``bg_ids=[]`` means "no explicit BG ids, see mode for what 0 means"
        - ``mode='dense'`` treats unmatched voxels (incl. 0) as background
        - ``mode='sparse'`` treats unmatched voxels as unannotated
        - ``connected_components=False`` keeps source ids as instance ids;
          set True with a single-id ``fg_ids`` to split same-id blobs into
          per-instance ids for affinity-style training.
    """

    model_config = ConfigDict(extra="forbid")

    path: str
    name: Optional[str] = None
    fg_ids: Optional[List[int]] = None
    bg_ids: List[int] = Field(default_factory=list)
    mode: Literal["dense", "sparse"] = "dense"
    connected_components: bool = False

    @field_validator("fg_ids", "bg_ids")
    @classmethod
    def _no_zero_ids(cls, value):
        if value is not None and 0 in value:
            raise ValueError("cannot include 0: 0 is what unlabelled voxels hold")
        return value

    @model_validator(mode="after")
    def _validate(self):
        if self.fg_ids is not None and self.bg_ids:
            overlap = set(self.fg_ids) & set(self.bg_ids)
            if overlap:
                raise ValueError(
                    f"{', '.join(map(str, sorted(overlap)))} cannot be both an object label "
                    "(fg_ids) and a background label (bg_ids)"
                )
        if self.connected_components and self.fg_ids is None:
            raise ValueError(
                "giving each separate object its own id (connected_components) needs "
                "the object labels (fg_ids) filled in"
            )
        return self


class CropsConfig(BaseModel):
    """Top-level YAML schema.

    ``patches_per_epoch``, ``jitter_voxels``, and ``seed`` are passed through
    to the :class:`VirtualPatchDataset` manifest the loader writes — they
    govern epoch length, patch-center jitter (in voxels), and the per-worker
    RNG base seed for reproducible patch sampling across runs.

    ``patches_per_epoch=None`` (the default) means "cover every annotated
    chunk roughly once per epoch" — the dataset substitutes the number of
    chunks holding a voxel of either pool at index build time. Override
    with an explicit int to cap the epoch length.

    ``dense_to_sparse_ratio=None`` (the default) means "auto-balance":
    half the patches are centred in the dense pool (foreground inside the
    imported crops) and half in the sparse one (every annotated voxel
    outside them, background included: the painted scribbles) when both
    have voxels, and all in the one that has when only one does (see
    ``finetune.data.sampler``).
    """

    model_config = ConfigDict(extra="forbid")

    crops: List[CropEntry]
    patches_per_epoch: Optional[int] = None
    jitter_voxels: Optional[List[int]] = None
    seed: int = 0
    dense_to_sparse_ratio: Optional[float] = None

    @field_validator("crops", mode="before")
    @classmethod
    def _coerce_bare_strings(cls, value):
        if not isinstance(value, list):
            return value
        out = []
        for entry in value:
            if isinstance(entry, str):
                out.append({"path": entry})
            else:
                out.append(entry)
        return out


YAML_SUFFIXES = (".yaml", ".yml")
YAML_SIZE_LIMIT = 1_000_000


class YamlFileRefused(CropImportError):
    """A path :func:`read_yaml_file` will not read; the message says why."""

    key = "yaml_file"


def read_yaml_file(path: str) -> str:
    """Return the text of the YAML file at ``path``, or raise :class:`YamlFileRefused`.

    The dashboard listens on every interface without authentication, and two
    of its routes read a file the request names: read-yaml, for the editor,
    and load-crops. Both used to read any file the dashboard's user could, so
    this reads only a regular file that is YAML by name once symlinks are
    resolved, and at most 1 MB of it.

    A file that is missing, is not YAML, is not a regular file or cannot be
    opened is refused with the same message, so the answer does not tell a
    caller which paths exist either.
    """
    real = os.path.realpath(os.path.expanduser(path))
    refused = YamlFileRefused(
        "That YAML file cannot be read. Give the full path of an existing file whose "
        "name ends in .yaml or .yml, or paste its text instead."
    )
    if not real.lower().endswith(YAML_SUFFIXES) or not os.path.isfile(real):
        raise refused
    if os.path.getsize(real) > YAML_SIZE_LIMIT:
        raise YamlFileRefused("That YAML file is larger than 1 MB. Paste its text instead.")
    try:
        with open(real) as f:
            return f.read()
    except OSError:
        raise refused from None


def parse_crops_yaml(yaml_text_or_path: str) -> CropsConfig:
    """Parse YAML text, or the path to a YAML file, into a validated config.

    A single line that ends in ``.yaml`` or ``.yml`` is a path, read through
    :func:`read_yaml_file`; anything else is YAML text. Deciding by the name
    rather than by whether the file exists is what keeps load-crops from
    opening arbitrary files, or answering differently for one that exists.
    Raises :class:`CropImportError`: ``yaml_file``, ``yaml_syntax``, or what
    :func:`parse_crops` refuses.
    """
    text = yaml_text_or_path
    if "\n" not in text and text.strip().lower().endswith(YAML_SUFFIXES):
        text = read_yaml_file(text.strip())
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as e:
        # The parser's own words, less its excerpt of the text: the line and
        # column are what a person can act on.
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        problem = getattr(e, "problem", None) or "it could not be read"
        raise CropImportError(
            f"The text is not valid YAML{where}: {problem}. Check the indentation and "
            "the colons there, or fill in the form instead.",
            "yaml_syntax",
        ) from None
    return parse_crops(document)


# What an entry's settings are called on the dashboard's form, for the
# sentences below: a person who filled in the form never saw "fg_ids".
_FIELD_NAMES = {
    "path": "the label volume's path (path)",
    "fg_ids": "the object labels (fg_ids)",
    "bg_ids": "the background labels (bg_ids)",
    "mode": "what the rest counts as (mode)",
    "connected_components": "each object its own id (connected_components)",
}


def _validation_sentence(error: dict) -> str:
    """One pydantic error as a sentence: which crop, which setting, what is wrong."""
    loc = list(error["loc"])
    where = ""
    if loc[:1] == ["crops"] and len(loc) > 1 and isinstance(loc[1], int):
        where = f"Crop {loc[1] + 1}: "
        loc = loc[2:]
    elif loc[:1] == ["crops"]:
        loc = []
    field = next((str(part) for part in loc if isinstance(part, str)), None)
    if field:
        name = _FIELD_NAMES.get(field, f"`{field}`")
    else:
        name = "this entry" if where else "the list of crops"
    kind = error["type"]
    if kind == "extra_forbidden":
        allowed = CropEntry.model_fields if where else CropsConfig.model_fields
        return f"{where}`{field}` is not a setting. The settings are {', '.join(allowed)}."
    if kind == "missing":
        return f"{where}{name} is missing."
    if kind == "value_error":
        # Our own validators' words (pydantic puts "Value error, " before them).
        # An entry's fields are checked one by one and then together.
        said = error["msg"].removeprefix("Value error, ")
        return f"{where}{name} {said}." if field else f"{where}{said}."
    if kind == "literal_error":
        return f"{where}{name} must be dense or sparse."
    if field in ("fg_ids", "bg_ids"):
        return f"{where}{name} must be whole numbers, such as 3 or 3, 4."
    return f"{where}{name}: {error['msg']}."


def parse_crops(document) -> CropsConfig:
    """Validate a crops document, from the dashboard's form or a parsed YAML.

    ``document`` is ``{"crops": [...], ...}`` as :class:`CropsConfig`
    describes it. Raises :class:`CropImportError` with a sentence for the
    person who wrote it: ``not_a_crop_list`` for anything else (a YAML that
    launches cellmap-flow was imported once: it has ``data_path`` and
    ``models``, no ``crops``), ``invalid_crop`` for an entry the schema
    refuses, ``no_crops`` for an empty list.
    """
    if not isinstance(document, dict) or "crops" not in document:
        has = ""
        if isinstance(document, dict) and document:
            has = f" It has {', '.join(f'`{key}`' for key in list(document)[:6])} instead"
            if {"data_path", "models"} & set(document):
                has += ", which is a file that starts cellmap-flow, not one that lists annotated crops"
            has += "."
        raise CropImportError(
            f"This is not a list of crops: it has no `crops:` entry.{has} "
            "Fill in the form instead, or write `crops:` followed by one `- path: ...` line per label volume.",
            "not_a_crop_list",
        )
    try:
        config = CropsConfig.model_validate(document)
    except ValidationError as e:
        raise CropImportError(
            " ".join(dict.fromkeys(_validation_sentence(error) for error in e.errors())),
            "invalid_crop",
        ) from None
    if not config.crops:
        raise CropImportError("No crop is listed. Add at least one label volume's path.", "no_crops")
    return config


# ---------------------------------------------------------------------------
# Where a crop sits
# ---------------------------------------------------------------------------


def locate_crop(
    zarr_path: str,
) -> Tuple[Tuple[str, ...], np.ndarray, np.ndarray]:
    """Return ``(array_subpath, voxel_size, offset)`` for an annotation zarr.

    Read from the crop's documents alone, none of its voxels, so the
    dashboard checks every crop of an import this way before it makes or
    changes anything. Raises :class:`CropImportError` for a crop that cannot
    be imported: ``path_not_found``, ``not_a_volume``, ``no_placement``,
    ``not_3d`` or ``not_labels``.

    ``offset`` is the lower corner of voxel 0; ``array_subpath`` is the path
    components from ``zarr_path`` down to the array (none for an array).
    The placement is read as worldarray reads it (``wa.metadata``, from the
    documents alone, in the file's units, every axis): a group's first level
    (the first its multiscales list, else ``s0``) by the group's multiscales,
    an array by them when its group lists it, else by its own attributes
    (funlib's ``resolution``/``offset``, a COSEM ``transform`` whose
    ``translate`` is voxel 0's centre, the group's funlib attributes when the
    array has none), else voxels of 1 with the corner at 0. Zarr v2 and v3
    alike.
    """
    # Say which path is missing, and how far down it stopped existing. A
    # manifest listing .../rc_amphiuma-means-liver-1/... instead of
    # .../jrc_amphiuma-.../ once got "nothing found at path ''", twice, with
    # nothing to go on.
    if not os.path.exists(zarr_path):
        existing = zarr_path
        while existing and not os.path.exists(existing):
            parent = os.path.dirname(existing)
            if parent == existing:
                existing = ""
                break
            existing = parent
        detail = (
            f" The deepest part that does exist is {existing}."
            if existing
            else " None of that path exists."
        )
        raise CropImportError(
            f"There is nothing at {zarr_path}.{detail} Check the path for a typing mistake, "
            "and that it is on a file system the dashboard's machine sees.",
            "path_not_found",
        )

    try:
        node = wa.detect(zarr_path)
        meta = wa.metadata(zarr_path, level=None if node.kind == "array" else 0, units=None, open=False, axes_order=AXES_ORDER)
    except Exception as e:
        logger.info(f"Crop {zarr_path} could not be read as a volume: {e}")
        raise CropImportError(
            f"{zarr_path} is not a zarr or N5 volume: give the folder of the label volume itself "
            "(inside a .zarr or .n5, the folder that holds the labels). Labels kept in another "
            "format, such as Amira (.am) or TIFF files, have to be saved as zarr first.",
            "not_a_volume",
        ) from None
    if meta.placed_by is None:
        # worldarray then reads voxels of 1 with the corner at 0, and the
        # crop would be shrunk into the dataset's first corner without a word.
        raise CropImportError(
            f"{zarr_path} does not say where it lies in the dataset: it has no voxel size "
            "and offset in its metadata (OME-NGFF multiscales, or resolution and offset). "
            "Save it again with them, so that it opens over the raw data in the viewer.",
            "no_placement",
        )
    if len(meta.shape) != 3:
        raise CropImportError(
            f"{zarr_path} has {len(meta.shape)} dimensions (shape {tuple(meta.shape)}); "
            "a label volume has three: z, y, x. Give one 3D volume per crop.",
            "not_3d",
        )
    if meta.dtype.kind not in "iub":
        raise CropImportError(
            f"{zarr_path} holds decimal numbers ({meta.dtype}), so it looks like an image or a "
            "prediction rather than labels. Give the volume whose voxels are whole label numbers.",
            "not_labels",
        )
    subpath = tuple(meta.path[len(node.path):].strip("/").split("/")) if meta.path != node.path else ()
    return subpath, np.array(meta.voxel_size, dtype=float), np.array(meta.corner, dtype=float)


# ---------------------------------------------------------------------------
# Label remap
# ---------------------------------------------------------------------------


def remap_labels(
    source: np.ndarray,
    fg_ids: Optional[Iterable[int]],
    bg_ids: Iterable[int],
    mode: Literal["dense", "sparse"],
    connected_components: bool,
) -> np.ndarray:
    """Map source label values to ``0=unannotated, 1=BG, >=2=FG instance``.

    Mapping rules:
        - source value in ``fg_ids`` (or any nonzero if ``fg_ids is None``)
          becomes a unique instance id >=2. If ``connected_components`` is True,
          each connected blob within an fg_id class gets its own instance.
          Otherwise, source ids map to consecutive 2,3,... in order.
        - source value in ``bg_ids`` -> 1 (background).
        - everything else -> 1 if ``mode='dense'``, else 0 (unannotated).

    Returns ``uint8``. If the number of distinct instances would overflow
    ``uint8``, all FG voxels collapse to id=2 and a warning is emitted.
    """
    bg_set = {int(v) for v in bg_ids}

    if connected_components:
        return _remap_with_cc(source, fg_ids, bg_set, mode)

    # Fast path: build a lookup table over source's value range and apply it
    # as a single fancy-index pass. ~10-100x faster than the previous
    # per-class boolean-mask loop on 600^3 arrays.
    try:
        import fastremap

        unique_vals = fastremap.unique(source)
    except Exception:
        unique_vals = np.unique(source)

    if fg_ids is None:
        fg_classes = [int(v) for v in unique_vals if int(v) != 0 and int(v) not in bg_set]
    else:
        # Preserve caller order for deterministic instance ids.
        fg_classes = [int(v) for v in fg_ids]

    src_max = int(unique_vals.max()) if len(unique_vals) else 0
    # Sanity cap: a 32-bit max would blow memory. Real label crops top out in
    # the thousands; bail to the slow per-class path if someone hands us a
    # pathological array.
    if src_max > 8_000_000:
        return _remap_per_class(source, fg_classes, bg_set, mode)

    default = 1 if mode == "dense" else 0
    # The result is uint8. When the instance ids already fit in a byte -- which
    # is every ordinary crop -- build the table as uint8 so the fancy-index
    # pass writes one byte per voxel instead of four and needs no second copy
    # to convert. On the 850x800x600 crop that made this step 11s, that is
    # 408 MB of output instead of 1.6 GB plus a 408 MB astype.
    # uint32 is only needed for the overflow path, where ids exceed 255 before
    # being collapsed.
    fits_uint8 = 2 + len(fg_classes) <= 256
    lookup = np.full(src_max + 1, default, dtype=np.uint8 if fits_uint8 else np.uint32)
    if mode != "dense":
        # sparse: source==0 stays 0 (unannotated)
        lookup[0] = 0
    else:
        lookup[0] = 1
    for bg in bg_set:
        if 0 <= bg <= src_max:
            lookup[bg] = 1
    next_instance_id = 2
    for cls in fg_classes:
        if 0 <= cls <= src_max:
            lookup[cls] = next_instance_id
        next_instance_id += 1

    out = lookup[source]

    if fits_uint8:
        return out

    logger.warning(
        f"Crop produced {next_instance_id - 2} instances; collapsing to single FG class "
        "to fit uint8. Affinities between distinct blobs may be inaccurate."
    )
    np.minimum(out, 2, out=out, where=(out >= 2))
    return out.astype(np.uint8)


def _remap_with_cc(source, fg_ids, bg_set, mode):
    """Connected-components path: per-class CC labeling, retained for the
    rare ``connected_components=True`` case. Slower than the lookup-table
    fast path but produces distinct instance ids per blob."""
    from scipy.ndimage import label as cc_label

    if fg_ids is None:
        try:
            import fastremap

            unique_vals = fastremap.unique(source)
        except Exception:
            unique_vals = np.unique(source)
        fg_classes = [int(v) for v in unique_vals if int(v) != 0 and int(v) not in bg_set]
    else:
        fg_classes = [int(v) for v in fg_ids]

    out = np.zeros(source.shape, dtype=np.uint32)
    next_instance_id = 2
    for cls in fg_classes:
        cls_mask = source == cls
        if not cls_mask.any():
            continue
        labeled, n = cc_label(cls_mask)
        for i in range(1, n + 1):
            out[labeled == i] = next_instance_id
            next_instance_id += 1

    fg_set = out >= 2
    if bg_set:
        bg_mask = np.isin(source, list(bg_set))
        out[bg_mask & ~fg_set] = 1
    if mode == "dense":
        out[(out == 0) & ~fg_set] = 1

    if next_instance_id > 256:
        logger.warning(
            f"Crop produced {next_instance_id - 2} instances; collapsing to single FG class "
            "to fit uint8. Affinities between distinct blobs may be inaccurate."
        )
        out[out >= 2] = 2
    return out.astype(np.uint8)


def _remap_per_class(source, fg_classes, bg_set, mode):
    """Fallback for pathologically-large source IDs: original per-class loop."""
    out = np.zeros(source.shape, dtype=np.uint32)
    next_instance_id = 2
    for cls in fg_classes:
        cls_mask = source == cls
        if cls_mask.any():
            out[cls_mask] = next_instance_id
        next_instance_id += 1
    fg_set = out >= 2
    if bg_set:
        bg_mask = np.isin(source, list(bg_set))
        out[bg_mask & ~fg_set] = 1
    if mode == "dense":
        out[(out == 0) & ~fg_set] = 1
    if next_instance_id > 256:
        logger.warning(
            f"Crop produced {next_instance_id - 2} instances; collapsing to single FG class "
            "to fit uint8. Affinities between distinct blobs may be inaccurate."
        )
        out[out >= 2] = 2
    return out.astype(np.uint8)
