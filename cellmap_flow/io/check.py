"""Whether a dataset a person gave can be shown, checked before anything starts.

``check_dataset(path)`` is run where a person names a dataset: the CLIs'
``-d`` (``cli/common.py`` ``dataset_path``), a YAML's ``data_path``
(``cellmap_flow yaml``) and the dashboard's Open Dataset
(``/api/set-data``). It opens what the viewer's raw layer will open and,
when that fails, raises a ``DatasetProblem`` whose message says what is
wrong and what to give instead, in words for someone who has never opened a
zarr by hand: the alternative was worldarray's list of the metadata files
it did not find, at the bottom of a traceback, or a GPU job that waited in
its queue only to die on the same path.

The usual mistake is a folder one or two levels too high (the ``.zarr``
itself, or ``recon-1/em``, rather than the image inside it), so for a
folder on disk the message lists the images found inside it
(``images_inside``).
"""

import os

import worldarray as wa

from cellmap_flow.io import paths
from cellmap_flow.io.raw import open_raw

DATA_PATHS_DOC = "https://janelia-cellmap.github.io/cellmap-flow/data_paths.html"

# How far images_inside looks: a CellMap zarr's image is three folders down
# (recon-1/em/fibsem-uint8), and a volume with hundreds of label groups must
# not turn a wrong path into a minute of listing folders on a network disk.
SEARCH_DEPTH = 4
SEARCH_FOLDERS = 200
SUGGESTIONS = 5


class DatasetProblem(ValueError):
    """The dataset cannot be shown; the message says why and what to give."""


def is_level(name: str) -> bool:
    """Whether ``name`` names a pyramid level the way N5 and funlib do: s0,
    s1, ... ``images_inside`` does not go into such a folder, and the
    viewer's raw layer (``viewer/raw.py`` ``_pyramid``) takes an sN path
    for one of its parent's levels."""
    return name.startswith("s") and name[1:].isdigit()


def images_inside(folder: str) -> list:
    """The images in ``folder``, a folder on disk: the paths, at most
    SUGGESTIONS of them, of the multiscale groups and lone arrays found up
    to SEARCH_DEPTH folders down, nearest first.

    A multiscale image is named by its group, not by its levels; the search
    does not go into an image, and gives up after SEARCH_FOLDERS folders.
    """
    found, looked = [], 0
    queue = [(folder, 0)]
    while queue and len(found) < SUGGESTIONS and looked < SEARCH_FOLDERS:
        current, depth = queue.pop(0)
        looked += 1
        try:
            children = sorted(entry.name for entry in os.scandir(current) if entry.is_dir())
        except OSError:
            continue
        if current != folder:
            try:
                wa.open_pyramid(current, strict_units=False)
            except Exception:
                pass
            else:
                found.append(current)
                continue
        if depth < SEARCH_DEPTH:
            queue.extend((os.path.join(current, child), depth + 1) for child in children if not is_level(child))
    return found


def check_dataset(path: str) -> None:
    """Raise a DatasetProblem unless ``path`` opens as the viewer opens it: a
    multiscale image, one of its levels, or a single array, in zarr, N5 or
    precomputed; on disk or at an http(s), s3 or gs URL.
    """
    location = paths.normalize_path(path)
    on_disk = "://" not in location
    if on_disk and not os.path.exists(location):
        raise DatasetProblem(
            f"There is no folder {location}. Check the path for a typo, and that this account may read it."
        )
    try:
        open_raw(location)
        return
    except Exception as e:
        reason = str(e)
    if not on_disk:
        raise DatasetProblem(
            f"{location} could not be opened as an image ({reason}). Give the address of the image itself, "
            f"the folder that holds s0, s1, ... ({DATA_PATHS_DOC})."
        )
    if not os.path.isdir(location):
        raise DatasetProblem(f"{location} is a file. Give the image's folder: the one that holds s0, s1, ...")
    inside = images_inside(location)
    if inside:
        raise DatasetProblem(
            f"{location} is not an image itself, but there {'is one' if len(inside) == 1 else 'are images'} "
            f"inside it. Give {'this path' if len(inside) == 1 else 'one of these'} instead:\n"
            + "\n".join(f"    {image}" for image in inside)
        )
    raise DatasetProblem(
        f"{location} is not a zarr, N5 or precomputed image, and no image was found inside it. Give the "
        f"image's folder: the one that holds s0, s1, ... ({DATA_PATHS_DOC})."
    )
