"""The BioImage Model Zoo's models, for the dashboard's picker.

They come from bioimage.io's artifact server (Hypha), whose listing holds
each model's whole description: its axes (so 2D or 3D, and any declared
voxel size, without a fetch per model) and weights. The legacy
``collection.json`` index, which lags it (125 models to its 157 in
October 2026), is the fallback when the server cannot be reached.

``list_bioimage_models`` answers from a cache file under
``~/.cellmap_flow/bioimage`` once there is one, so opening the Models tab
does not download the zoo's index each time; ``refresh_bioimage_models``
fetches it again; ``cached_bioimage_models`` reads the cache alone, never
fetching. They give ``{"fetched": <ISO time>, "models": [...]}``,
the index's models in its order, each as ``normalise`` gives it. A failed
fetch raises ``ZooIndexError``, whose message says why, and leaves the
cache as it was.

None of the zoo's models declares the voxel size it was trained at, so the
EM ones' were looked up by hand, in ``bioimage_voxel_sizes.yaml`` beside
this module: ``trained_at`` reads it, and each listed model carries its
row as ``trained`` (None for a model not in it).

``bioimage_entry`` is the model entry of a zoo model, and ``entry_voxel_size``
decides what ``voxel_size`` it carries, by the rule the model's server
applies (``BioModelConfig._input_voxel_size``): the one place the Models
tab's Submit and ``models.resolve`` decide it.
"""

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import NamedTuple, Optional

ZOO_INDEX_URL = "https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/collection.json"
HYPHA_ARTIFACTS = "https://hypha.aicell.io/bioimage-io/artifacts"
HYPHA_MODELS_URL = (
    HYPHA_ARTIFACTS + '/bioimage.io/children?limit=1000&filters={"type":"model"}'
).replace('{"type":"model"}', "%7B%22type%22%3A%22model%22%7D")
# The index is ~300 kB; a stalled connection must not hang the dashboard's
# request thread.
FETCH_TIMEOUT_S = 30
BIOIMAGE_CACHE_DIR = os.path.expanduser("~/.cellmap_flow/bioimage")
BIOIMAGE_CACHE_FILE = os.path.join(BIOIMAGE_CACHE_DIR, "models_cache.json")
# Raised when the cached entries change shape: a cache written by an older
# cellmap-flow is fetched again rather than read. One without the entries'
# description links left Submit unable to tell whether a model declares a
# voxel size.
CACHE_FORMAT = 2
# A cached list older than this is marked "stale" when read: the Models tab
# then fetches it again in the background, so a model added to the zoo, or
# a description changed, shows without anyone clicking Refresh.
STALE_AFTER_S = 3600
ZOO_PAGE_URL = "https://bioimage.io/#/artifacts/{}"

# Tags (lower case) that mark an electron microscopy model. The zoo has no
# controlled vocabulary: "electron-microscopy" and "electron microscopy"
# both occur, and many EM models carry only a dataset or field tag.
_EM_TAGS = {
    "electron-microscopy", "electron microscopy", "em", "tem", "sem", "stem", "fib-sem", "fibsem",
    "sbem", "sbf-sem", "sstem", "ssem", "vem", "volume-em", "connectomics", "cremi", "isbi2012-challenge",
}
_ELECTRON_MICROSCOPY = re.compile(r"electron[\s-]+microscop", re.IGNORECASE)
# Upper case only, and not inside a word: "SEM" is a modality, "semantic" is
# not. An underscore counts as a separator, as in the name "SEM_N2V".
_EM_ACRONYM = re.compile(r"(?<![A-Za-z])(?:v?EM|TEM|STEM|FIB-?SEM|SBF?-?SEM|ss(?:T)?EM|SEM)(?![A-Za-z])")

# Weight formats as the RDF names them, and the tags that stand for them in
# the index, which lists no weights.
_WEIGHT_FORMATS = {
    "pytorch_state_dict": "pytorch",
    "torchscript": "torchscript",
    "onnx": "onnx",
    "tensorflow_saved_model_bundle": "tensorflow",
    "tensorflow_js": "tensorflow",
    "keras_hdf5": "keras",
}
_WEIGHT_TAGS = {"pytorch": "pytorch", "torchscript": "torchscript", "onnx": "onnx",
                "tensorflow": "tensorflow", "keras": "keras"}


class ZooIndexError(RuntimeError):
    """The zoo's index could not be fetched or read."""


def _words(text: str) -> set:
    return set(re.split(r"[^a-z0-9]+", text.lower())) - {""}


def _dims(tags: list, name: str) -> Optional[str]:
    """"2d" or "3d" from the tags ("2d", "3d-segmentation", ...), else from the
    name ("3D UNet ..."); None when neither says, or both do."""
    tag_words = set()
    for tag in tags:
        tag_words |= _words(tag)
    for words in (tag_words, _words(name)):
        found = {"2d", "3d"} & words
        if found:
            return found.pop() if len(found) == 1 else None
    return None


def _is_em(tags: list, text: str) -> bool:
    if any(t.lower() in _EM_TAGS for t in tags):
        return True
    return bool(_ELECTRON_MICROSCOPY.search(text) or _EM_ACRONYM.search(text))


def _weight_formats(raw: dict, tags: list) -> list:
    weights = raw.get("weights")
    if isinstance(weights, dict) and weights:
        found = {_WEIGHT_FORMATS.get(key, key) for key in weights}
    else:
        found = {_WEIGHT_TAGS[t.lower()] for t in tags if t.lower() in _WEIGHT_TAGS}
    return sorted(found)


def _is_doi(zoo_id: str) -> bool:
    return zoo_id.startswith("10.")


def normalise(raw: dict) -> dict:
    """One index entry as the picker shows it.

    ``id`` is the index's (a Zenodo DOI for older models, the nickname for
    newer ones), ``nickname`` the animal name ("affable-shark") or None, and
    ``key`` the one to load it by, the nickname when there is one. ``dims``
    is "2d", "3d" or None; ``em`` whether its tags, name or description say
    electron microscopy; ``weight_formats`` short names ("pytorch", "onnx").
    """
    zoo_id = str(raw["id"])
    nickname = raw.get("nickname") or None
    key = nickname or zoo_id
    tags = [str(t) for t in raw.get("tags") or []]
    name = str(raw.get("name") or key)
    description = " ".join(str(raw.get("description") or "").split())
    covers = raw.get("covers") or []
    return {
        "id": zoo_id,
        "nickname": nickname,
        "key": key,
        "name": name,
        "description": description,
        "tags": tags,
        "dims": _dims(tags, name),
        "em": _is_em(tags, f"{name} {description}"),
        "weight_formats": _weight_formats(raw, tags),
        "license": raw.get("license"),
        "cover": covers[0] if covers and isinstance(covers[0], str) else None,
        # The model's description, read for its declared voxel size
        # (declared_voxel_size) without bioimageio.core.
        "rdf_source": raw.get("rdf_source") if isinstance(raw.get("rdf_source"), str) else None,
        # A DOI-only entry has no page of its own on bioimage.io; its DOI
        # resolves to the Zenodo record.
        "url": f"https://doi.org/{key}" if _is_doi(key) else ZOO_PAGE_URL.format(key),
    }


def _fetch_index(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "cellmap-flow"})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as response:
            return json.load(response)
    except (urllib.error.URLError, OSError) as e:
        raise ZooIndexError(f"Could not fetch the BioImage Model Zoo index from {url}: {e}") from e
    except ValueError as e:
        raise ZooIndexError(f"The BioImage Model Zoo index at {url} is not JSON: {e}") from e


def _space_axes(axes):
    """The ids of an RDF input's space axes, and nm per voxel for those with a unit.

    ``axes`` is spec 0.5's list of axis objects, or 0.4's string ("bczyx"),
    which carries no units.
    """
    if isinstance(axes, str):
        return [a for a in axes if a in "zyx"], {}
    # The one unit table (io.metadata's), read as the model's server reads it.
    from cellmap_flow.models.configs.bio import nm_per_unit

    ids, sizes = [], {}
    for axis in axes if isinstance(axes, list) else []:
        if isinstance(axis, dict) and axis.get("type") == "space":
            ids.append(axis.get("id"))
            per_unit = nm_per_unit(axis.get("unit"))
            if per_unit is not None:
                sizes[axis.get("id")] = float(axis.get("scale", 1.0)) * per_unit
    return ids, sizes


def _voxel_size_from(sizes: dict) -> Optional[list]:
    if "y" in sizes and "x" in sizes:
        # A 2D model's z is its slices' spacing, which BioModelConfig takes as its y.
        return [sizes.get("z", sizes["y"]), sizes["y"], sizes["x"]]
    return None


def normalise_artifact(artifact: dict) -> Optional[dict]:
    """One Hypha artifact as the picker shows it: ``normalise``'s fields from
    its description, with 2D/3D and the declared voxel size from its input's
    axes. None for an artifact with no description."""
    manifest = artifact.get("manifest")
    alias = artifact.get("alias")
    if not isinstance(manifest, dict) or not alias:
        return None
    files = f"{HYPHA_ARTIFACTS}/{alias}/files/"
    covers = [c if str(c).startswith("http") else files + str(c) for c in manifest.get("covers") or []]
    entry = normalise({
        **manifest, "id": alias, "nickname": alias, "covers": covers, "rdf_source": files + "rdf.yaml",
    })
    inputs = manifest.get("inputs") or []
    ids, sizes = _space_axes(inputs[0].get("axes") if inputs and isinstance(inputs[0], dict) else None)
    if ids:
        entry["dims"] = "3d" if "z" in ids else "2d"
    entry["declared_voxel_size"] = _voxel_size_from(sizes)
    entry["downloads"] = artifact.get("download_count")
    return entry


def _fetch_from_hypha() -> list:
    listing = _fetch_index(HYPHA_MODELS_URL)
    artifacts = listing.get("items") if isinstance(listing, dict) else listing
    if not isinstance(artifacts, list):
        raise ZooIndexError(f"bioimage.io's model listing at {HYPHA_MODELS_URL} is not a list")
    return [e for e in (normalise_artifact(a) for a in artifacts if isinstance(a, dict)) if e]


def _fetch_from_index() -> list:
    index = _fetch_index(ZOO_INDEX_URL)
    entries = index.get("collection") if isinstance(index, dict) else None
    if not isinstance(entries, list):
        raise ZooIndexError(f"The BioImage Model Zoo index at {ZOO_INDEX_URL} has no 'collection' list.")
    return [normalise(e) for e in entries if isinstance(e, dict) and e.get("type") == "model" and e.get("id")]


def _fetch_models() -> dict:
    """Fetch and normalise the models, and cache them: the cache document.

    From bioimage.io's artifact server, else (unreachable, or an answer
    not understood) from the legacy index; both failing raises the
    server's error with the index's.
    """
    try:
        models, source = _fetch_from_hypha(), "hypha"
    except ZooIndexError as hypha_error:
        try:
            models, source = _fetch_from_index(), "index"
        except ZooIndexError as index_error:
            raise ZooIndexError(f"{hypha_error}; and {index_error}") from index_error
    document = {"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "format": CACHE_FORMAT, "source": source, "models": models}

    # Written beside and moved into place: a reader never sees half a file.
    os.makedirs(os.path.dirname(BIOIMAGE_CACHE_FILE), exist_ok=True)
    partial = BIOIMAGE_CACHE_FILE + ".partial"
    with open(partial, "w") as f:
        json.dump(document, f)
    os.replace(partial, BIOIMAGE_CACHE_FILE)
    return document


def _read_cache() -> Optional[dict]:
    try:
        with open(BIOIMAGE_CACHE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _age_s(document: dict) -> float:
    """Seconds since ``document`` was fetched; infinite when it does not say."""
    try:
        fetched = datetime.fromisoformat(document["fetched"])
    except (KeyError, TypeError, ValueError):
        return float("inf")
    return (datetime.now(timezone.utc) - fetched).total_seconds()


TRAINED_VOXEL_SIZES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bioimage_voxel_sizes.yaml")
_trained = {}


def trained_at(model) -> Optional[dict]:
    """What ``bioimage_voxel_sizes.yaml`` says the model (an entry, or its
    nickname) was trained at: {"voxel_size" (absent when trained across
    resolutions), "trained_on", "confidence", "source", "note"?}, or None."""
    if not _trained:
        import yaml

        with open(TRAINED_VOXEL_SIZES_FILE) as f:
            _trained.update(yaml.safe_load(f) or {})
    keys = [model] if isinstance(model, str) else [model.get("nickname"), model.get("key")]
    for key in keys:
        if key in _trained:
            return dict(_trained[key])
    return None


def _annotated(document: dict) -> dict:
    """``document`` with each model's ``trained`` row: read at each call, not
    cached, so a corrected table needs no refetch."""
    return {**document, "models": [{**m, "trained": trained_at(m)} for m in document.get("models", [])]}


def list_bioimage_models() -> dict:
    """The zoo's models, from the cache when there is a current one, with
    ``stale`` saying whether it is older than STALE_AFTER_S.

    A cache in an older format is fetched again; when that fails it is
    still read, as a list that is older is better than none.
    """
    current = cached_bioimage_models()
    if current is not None:
        return current
    cached = _read_cache()
    try:
        return _annotated(_fetch_models())
    except ZooIndexError:
        if cached:
            return _annotated(cached)
        raise


def cached_bioimage_models() -> Optional[dict]:
    """``list_bioimage_models``'s answer from the cache alone: None when
    nothing is cached in this format, rather than fetching the index. The
    Finetune tab's ranking lists the zoo's models so
    (routes/finetune/rank_routes.py): its list must not wait on bioimage.io,
    and the Models tab's BioImage Zoo list, once opened, has cached them."""
    cached = _read_cache()
    if cached and cached.get("format") == CACHE_FORMAT:
        return _annotated({**cached, "stale": _age_s(cached) > STALE_AFTER_S})
    return None


def refresh_bioimage_models() -> dict:
    """Fetch the zoo's index again, and cache it."""
    return _annotated(_fetch_models())


def find_bioimage_model(key: str) -> Optional[dict]:
    """The cached model whose id, nickname or key is ``key``, or None.

    Only the cache is read: the Models tab's submit must not wait on the
    network, and a model the tab listed is in it.
    """
    for model in _cached_models():
        if key in (model["id"], model["nickname"], model["key"]):
            return model
    return None


_parsed = (None, [])


def _cached_models() -> list:
    """The cache's models, parsed again only when the file has changed (its
    modification time and size). Loaded models asks for each running zoo
    model's title each time the page lists them, and the file is 150 KB."""
    global _parsed
    try:
        stat = os.stat(BIOIMAGE_CACHE_FILE)
    except OSError:
        return []
    stamp = (BIOIMAGE_CACHE_FILE, stat.st_mtime_ns, stat.st_size)
    if _parsed[0] != stamp:
        _parsed = (stamp, (_read_cache() or {}).get("models", []))
    return _parsed[1]


_declared = {}


def declared_voxel_size(entry: dict) -> Optional[list]:
    """The voxel size (nm, z y x) the model's description declares, None when it declares none.

    Read from its RDF (``rdf_source``) with a plain fetch, so the dashboard,
    which has no bioimageio.core, can refuse a blank voxel size at Submit:
    the server would otherwise refuse it after its job started, out of
    sight. Remembered per model. Raises ZooIndexError when the description
    cannot be read, which the caller treats as "don't know".
    """
    if "declared_voxel_size" in entry:
        return entry["declared_voxel_size"]  # read from the listing's description
    source = entry.get("rdf_source")
    if not source:
        raise ZooIndexError(f"{entry.get('key')} names no description to read")
    if source not in _declared:
        import yaml

        request = urllib.request.Request(source, headers={"User-Agent": "cellmap-flow"})
        try:
            with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as response:
                rdf = yaml.safe_load(response.read())
        except (urllib.error.URLError, OSError, ValueError, yaml.YAMLError) as e:
            raise ZooIndexError(f"Could not read {source}: {e}") from e
        inputs = (rdf or {}).get("inputs") or []
        _, sizes = _space_axes(inputs[0].get("axes") if inputs and isinstance(inputs[0], dict) else None)
        _declared[source] = _voxel_size_from(sizes)
    return _declared[source]


def bioimage_entry(model: str, voxel_size=None, name: Optional[str] = None) -> dict:
    """The model entry of the zoo model ``model`` (an id or nickname
    bioimageio.core loads, or a description's path or URL), at ``voxel_size``
    (nm, z y x; None leaves it to the model's server, see
    ``entry_voxel_size``) and called ``name``."""
    entry = {"type": "bioimage", "model": model}
    if voxel_size is not None:
        entry["voxel_size"] = list(voxel_size)
    if name is not None:
        entry["name"] = name
    return entry


class VoxelSizeChoice(NamedTuple):
    """What ``entry_voxel_size`` decided.

    ``voxel_size`` is what the entry gets, None to leave it to the model's
    server; ``source`` says why: "given", "declared" (the description
    declares one, which the server reads), "trained" (cellmap-flow's table
    says what it was trained at), "none" (it declares none, and the table
    does not know it: its server would refuse it), "unread" (listed, but its
    description could not be read) or "unlisted" (not in the cached
    listing). ``declared`` and ``trained`` are what was found.
    """

    voxel_size: Optional[list]
    source: str
    declared: Optional[list]
    trained: Optional[dict]


def entry_voxel_size(model: str, given=None, *, listed: Optional[dict] = None, online: bool = True) -> VoxelSizeChoice:
    """The ``voxel_size`` a zoo model's entry gets, by the rule its server
    applies (``BioModelConfig._input_voxel_size``: the one given, else the
    description's, else the one it was trained at, else a refusal), with what
    the launcher can see of it.

    ``given`` is what the user typed, if anything. ``listed`` is the model's
    entry in the zoo's listing (``find_bioimage_model``), when it is in it:
    its description's declared voxel size is read from the listing, or
    fetched when the listing lacks it and ``online``. A declared voxel size
    is left to the server to read. The one it was trained at is written into
    the entry, so the server need not find the table's row by another key.
    """
    if given is not None:
        return VoxelSizeChoice(list(given), "given", None, None)
    trained = trained_at(listed if listed is not None else model)
    declared, readable = None, listed is not None
    if listed is not None and ("declared_voxel_size" in listed or online):
        try:
            declared = declared_voxel_size(listed)
        except ZooIndexError:
            readable = False
    elif listed is not None:
        readable = False
    if declared is not None:
        return VoxelSizeChoice(None, "declared", declared, trained)
    if trained and trained.get("voxel_size"):
        return VoxelSizeChoice(list(trained["voxel_size"]), "trained", None, trained)
    if listed is None:
        return VoxelSizeChoice(None, "unlisted", None, trained)
    return VoxelSizeChoice(None, "none" if readable else "unread", None, trained)
