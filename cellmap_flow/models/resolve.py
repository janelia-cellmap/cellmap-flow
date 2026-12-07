"""A model from whatever reference a user has in hand, without knowing the model types.

``resolve(ref)`` turns a path, a URL, a Hugging Face repo, a zoo nickname or
a Cellpose model name into a ``Resolved``: the model type, its constructor
arguments, a name, and what the user must still give. ``Resolved.entry()``
is the model entry that ``registry.build_model`` (and so a YAML's
``models:``) takes. The dashboard's ``POST /api/models/resolve`` and
``cellmap_flow add`` answer with it.

The checks, in this order; the first that matches wins. Each is cheap: a
stat, a file name, a regex, or (only when ``online``) one request.

1. A local file or folder (``~`` expanded; the entry gets its absolute path):

   - a ``.py`` file: ``script``;
   - a folder with ``metadata.json``: ``cellmap`` (a cellmap-models export,
     which is served from its ``model.ts``);
   - a folder with a mia-train model's ``config.json`` and
     ``model.safetensors`` (cellmap_models' ``MIA_FILES``) whose config
     cellmap_models can serve (``is_mia_config``): ``mia``; with any other
     config.json (a pretraining checkpoint's, or no mia-train model's at
     all), the folder is whatever the checks below make of it;
   - a folder with ``rdf.yaml`` or ``bioimageio.yaml``, such a file itself
     (``*.rdf.yaml`` too), or a ``.zip`` with one inside: ``bioimage``;
   - ``model_checkpoint_<n>``, a ``.ts`` or a ``model.pt``: ``fly``, which
     reads the channels and voxel sizes from the files beside it; what it
     cannot find is reported in ``needs``;
   - a folder with ``adapter_config.json`` (a PEFT LoRA adapter), or a full
     finetune's ``model_state_dict.pt``: ``finetune``, which needs its
     ``base_model``;
   - Cellpose-SAM weights (Cellpose 4 saves a torch state dict without an
     extension; its keys say what it is): ``cellpose``;
   - an ``.onnx`` file: ``onnx``. One the browser finetuned carries its
     manifest, which says its geometry; any other needs its voxel size.

2. A prefix, to say outright what a reference is: ``hf:org/repo[@revision]``
   (``hf:org/repo/folder``: that folder's ONNX web export),
   ``bioimageio:<id, nickname, URL or path>``, ``cellpose:<name or path>``,
   ``fly:<path>``, ``dacapo:<run>@<iteration>``, ``script:<path>``,
   ``onnx:<path, folder or org/repo/folder>``, ``mia:<org/repo[@revision] or
   folder>``. The type's own name works as
   its prefix too (``huggingface:``, ``bioimage:``). Nothing after a prefix
   is looked up online.

3. A Cellpose model name (``cpsam_v2``, ``cpsam``, ``cpdino``,
   ``cpdino-vitb``): ``cellpose``.

4. A URL: a bioimage.io model page, a Zenodo record, a DOI link, a Hypha
   artifact or the URL of an ``rdf.yaml`` or zip: ``bioimage``;
   ``huggingface.co/<org>/<repo>`` (``/tree/<revision>`` too): as 5, and
   with a folder after the revision (``/tree/main/setup_54``, or a file in
   it), as 5's ``org/repo/folder``.

5. ``org/repo/folder`` (``@revision`` optional): a folder of a Hugging Face
   repo of ONNX web exports, as cellmap/onnx-web-models holds them, one
   model a folder with its ``manifest.json``: ``onnx``. ``org/repo``
   (``@revision`` optional; not a DOI, which is 7's): a Hugging Face repo.
   Online, its file list is read: with ``metadata.json`` and ``model.ts`` it
   is a cellmap-models export, ``huggingface``; without ``metadata.json`` but
   with a mia-train model's files, its ``config.json`` is read too (a few
   kB) and the repo is ``mia`` when cellmap_models can serve that config
   (``is_mia_config``), else answered as any other repo is; a repo of web
   exports is refused with its folders, one of which to add; anything else
   is refused with what to do instead. A model a server published has both: the
   export at the root, which ``org/repo`` serves (only the root's files are
   downloaded), and its web export in a folder, ``org/repo/folder``. Offline, or when the Hub cannot be reached,
   either is taken to be what it looks like, with a note.

6. A BioImage Model Zoo id or nickname (``affable-shark``,
   ``10.5281/zenodo.5764892``): ``bioimage``. Online, it is looked up in
   the zoo's model list; offline, a nickname- or DOI-shaped one is taken to be
   one, with a note.

7. A folder of cellmap/onnx-web-models by its name (``setup_54``), online
   only: ``onnx``.

Anything else is a ValueError that says what was tried.

Importing this module imports only the standard library (and
``models.entry``, which has no more). Resolving imports
the model config classes (numpy and funlib, as the registry does), the
online checks huggingface_hub, and a mia-train model's check cellmap_models'
``model_export.mia_model`` (which imports torch, never mia-train); nothing
else imports torch or a model's framework, and ``Resolved.entry()`` is a
plain dict.
"""

import os
import re
import zipfile
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from cellmap_flow.models import entry as model_entry

# Seconds to wait for the Hub before treating them as
# unreachable: a dashboard request waits this long at most.
ONLINE_TIMEOUT = 20

# What a cellmap-models export holds; the cellmap and huggingface types serve
# the TorchScript.
EXPORT_METADATA, EXPORT_MODEL = "metadata.json", "model.ts"
# A PEFT LoRA adapter's folder has this; the finetune trainer saves one.
ADAPTER_CONFIG = "adapter_config.json"
# What the finetune trainer saves a full finetune (--lora-r 0) as.
FULL_FINETUNE_WEIGHTS = "model_state_dict.pt"
# The repo of ONNX web exports the browser mode runs (the onnx type's default).
ONNX_REPO = "cellmap/onnx-web-models"
# A bioimage.io model description, by file name.
_RDF_NAMES = ("rdf.yaml", "bioimageio.yaml")
_RDF_SUFFIXES = (".rdf.yaml", ".bioimageio.yaml")
# Keys only Cellpose-SAM's weights have: its SAM image encoder's patch
# embedding and neck. They are plain strings in the pickle inside the zip
# that torch.save writes, so they are found without torch.
_CELLPOSE_SAM_KEYS = (b"encoder.patch_embed", b"encoder.neck")

_PREFIX = re.compile(r"^([A-Za-z]+):(?!//)(.*)$", re.DOTALL)
_HF_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(?:@[\w./-]+)?$")
# org/repo/folder[@revision]: a folder of a repo of ONNX web exports.
_ONNX_REF = re.compile(r"^([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)(?:@([\w./-]+))?$")
_FOLDER = re.compile(r"^[A-Za-z0-9][\w.-]*$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_NICKNAME = re.compile(r"^[a-z]+(?:-[a-z]+)+$")
_VERSION = re.compile(r"^v?\d+(?:\.\d+)*$")


@dataclass
class Resolved:
    """What a reference resolved to.

    Attributes:
        type: the model type's name (``registry.model_types``).
        params: its constructor arguments, as a YAML entry gives them.
        name: the model's name: the one asked for, else one from the reference.
        env: the type's default environment for this model (``default_env``),
            for display; None runs it in cellmap-flow's own. Not in ``entry()``.
        how: one line saying what the reference was taken to be.
        needs: constructor arguments the user must still give (a key of
            ``params`` once given), e.g. ``voxel_size`` for Cellpose.
        notes: anything else worth saying: what was assumed, or ignored.
    """

    type: str
    params: Dict[str, Any]
    name: str
    env: Optional[str]
    how: str
    needs: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def entry(self) -> Dict[str, Any]:
        """The model entry ``registry.build_model`` takes: type, params and name.

        While ``needs`` is not empty, building it fails on what is missing.
        """
        return {"type": self.type, **self.params, "name": self.name}

    def to_json(self) -> Dict[str, Any]:
        """Every field, as the dashboard's route answers with them."""
        return asdict(self)


def resolve(ref: str, *, name: str = None, voxel_size=None, online: bool = True) -> Resolved:
    """The model ``ref`` refers to (see the module docstring for the checks, in order).

    Args:
        ref: what the user pasted.
        name: the model's name; by default one is made from ``ref``.
        voxel_size: nm per voxel (one number, one per axis, or "8,8,8"):
            given to Cellpose and bioimage.io models as ``voxel_size`` and to
            a fly model (and an onnx one without a manifest) as
            ``input_voxel_size``; any other model is run at it, as its
            entry's ``run_voxel_size`` (``ModelConfig.run_voxel_size``),
            unless it reads its input itself (a script with its own
            ``process_chunk``), which ignores it with a note.
        online: whether a Hugging Face repo or zoo id may be checked online.

    Raises:
        ValueError: ``ref`` is none of the things checked, or is one that
            cellmap-flow cannot serve; the message says which and why.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("Give a model reference: a path, a URL, a Hugging Face repo or a model name")
    ref = ref.strip()
    given = None if model_entry.blank(voxel_size) else list(model_entry.voxel_size(voxel_size))
    request = _Request(name=name or None, voxel_size=given, online=online)
    for check in (_local_path, _prefixed, _cellpose_name, _url, _onnx_ref, _hf_repo, _zoo_id, _onnx_web_folder):
        resolved = check(ref, request)
        if resolved is not None:
            return resolved
    raise ValueError(
        f"Could not tell what model {ref!r} is. Tried, in order: a local file or folder (there is "
        f"none{' at ' + _expanded(ref) if _looks_like_path(ref) else ''}); a prefix (hf:, bioimageio:, "
        "cellpose:, fly:, dacapo:, script:, onnx:, mia:); a Cellpose model name; a URL; a Hugging Face repo "
        f"(org/repo, or org/repo/folder of ONNX exports); a BioImage Model Zoo id or nickname; and a folder "
        f"of {ONNX_REPO}{' (offline: not looked up)' if not online else ''}. Say what it is with a prefix, "
        "e.g. fly:/path/to/checkpoint or dacapo:my_run@100000."
    )


@dataclass
class _Request:
    name: Optional[str]
    voxel_size: Optional[list]
    online: bool


# --- what a Resolved says ------------------------------------------------------

def _type_class(type_name: str):
    from cellmap_flow.models import registry

    return registry.model_type(type_name)


def _default_env(type_name: str, params: Dict[str, Any]) -> Optional[str]:
    """The type's ``default_env`` for a model with ``params``, without building one.

    A type that decides per model does so with a property, which reads the
    model's attributes; those are its constructor arguments by name (fly's
    ``checkpoint_path``), so it is asked with them. When it needs more than
    that (a finetune's base model), None.
    """
    from cellmap_flow.models import envs

    declared = envs.declared_default(_type_class(type_name))
    if not envs.decides_per_model(declared):
        return declared
    try:
        return declared.__get__(SimpleNamespace(**params))
    except Exception:
        return None


def _reads_input_itself(type_name: str, params: Dict[str, Any]) -> bool:
    """Whether the model reads its input itself, so that it runs only at its
    own voxel size (``ModelConfig.reads_input_itself``), as far as is known
    without building it: a type with a ``process_chunk`` of its own does,
    and a script that defines one, or a ``predict``."""
    if type_name == "script":
        from cellmap_flow.models.configs.script import script_reads_input_itself

        return script_reads_input_itself(params["script_path"])
    return callable(getattr(_type_class(type_name), "process_chunk", None))


def _resolved(type_name, params, name, how, request, needs=(), notes=(), takes_voxel_size=False) -> Resolved:
    """A Resolved of ``params``. ``takes_voxel_size``: the type has its own
    voxel size argument, which its caller gave ``request.voxel_size`` to;
    any other model is run at it (``run_voxel_size``)."""
    notes = list(notes)
    if request.voxel_size is not None and not takes_voxel_size:
        if _reads_input_itself(type_name, params):
            notes.append("voxel_size is not used: the model reads its input itself (its own process_chunk or "
                         "predict), so it runs only at its own voxel size")
        else:
            params["run_voxel_size"] = request.voxel_size
            notes.append(f"run at {request.voxel_size} nm, not at its own voxel size: its sizes in nm scale with it")
    return Resolved(
        type=type_name,
        params=params,
        name=request.name or name,
        env=_default_env(type_name, params),
        how=how,
        needs=list(needs),
        notes=notes,
    )


def _with_voxel_size(type_name, params, how, name, request, notes=()) -> Resolved:
    """A type whose ``voxel_size`` is required (Cellpose): given, or needed."""
    needs = []
    if request.voxel_size is not None:
        params["voxel_size"] = request.voxel_size
    else:
        needs.append("voxel_size")
    return _resolved(type_name, params, name, how, request, needs=needs, notes=notes, takes_voxel_size=True)


# --- 1. a local file or folder ---------------------------------------------------

def _expanded(ref: str) -> str:
    return os.path.abspath(os.path.expanduser(ref))


# As Windows writes a path: from a drive (D:\\models, D:/models) or relative with backslashes.
_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/]|\.{0,2}\\")


def _looks_like_path(ref: str) -> bool:
    """Whether ``ref`` is written as a path, so that its absence is worth saying."""
    return ref.startswith(("/", "./", "../", "~")) or (os.name == "nt" and _WINDOWS_PATH.match(ref)) or (
        "://" not in ref and ref.lower().endswith((".py", ".ts", ".pt", ".zip", ".yaml", ".yml", ".onnx"))
    )


def _local_path(ref: str, request: _Request) -> Optional[Resolved]:
    path = _expanded(ref)
    if not os.path.exists(path):
        return None
    if os.path.isdir(path):
        return _folder(path, request)
    return _file(path, request)


def _folder(path: str, request: _Request) -> Resolved:
    folder = os.path.basename(os.path.normpath(path))
    if os.path.isfile(os.path.join(path, EXPORT_METADATA)):
        if not os.path.isfile(os.path.join(path, EXPORT_MODEL)):
            raise ValueError(
                f"{path} has a {EXPORT_METADATA} but no {EXPORT_MODEL}, which type: cellmap serves. "
                f"Its model.pt, if it has one, can be served as fly:{os.path.join(path, 'model.pt')}."
            )
        return _resolved("cellmap", {"folder_path": path}, folder, "a cellmap-models export folder", request)
    mia = _mia_folder(path, request)
    if mia is not None:
        return mia
    rdf = _bioimage_source(path)
    if rdf is not None:
        return _bioimage(rdf, folder, "a bioimage.io model folder", request)
    if os.path.isfile(os.path.join(path, ADAPTER_CONFIG)):
        return _finetune("lora_adapter_path", path, "a finetune's LoRA adapter", request)
    checkpoints = sorted(
        (n for n in os.listdir(path) if _is_fly_checkpoint(n)), key=_checkpoint_order
    )
    hint = f", such as {os.path.join(path, checkpoints[-1])}" if checkpoints else ""
    raise ValueError(
        f"{path} is a folder, but not one cellmap-flow knows: no {EXPORT_METADATA} (a cellmap-models "
        f"export), rdf.yaml (a bioimage.io model) or {ADAPTER_CONFIG} (a LoRA adapter). Give the "
        f"model file in it instead{hint}."
    )


def _file(path: str, request: _Request) -> Resolved:
    base = os.path.basename(path)
    if base.endswith(".py"):
        return _resolved("script", {"script_path": path}, base[:-3], "a Python script that defines the model", request)
    rdf = _bioimage_source(path)
    if rdf is not None:
        how = "a bioimage.io model package" if path.endswith(".zip") else "a bioimage.io model description"
        return _bioimage(rdf, _bioimage_name(path), how, request)
    if _is_fly_checkpoint(base):
        return _fly(path, request)
    if base == FULL_FINETUNE_WEIGHTS:
        return _finetune("weights_path", path, "a full finetune's weights", request)
    if _is_cellpose_weights(path):
        return _with_voxel_size("cellpose", {"pretrained_model": path}, "Cellpose-SAM weights", base, request)
    if base.lower().endswith(".onnx"):
        return _onnx_file(path, request)
    if path.endswith(".zip"):
        raise ValueError(f"{path} is a zip without an rdf.yaml or bioimageio.yaml in it: not a bioimage.io model")
    if base.endswith((".yaml", ".yml")):
        _refuse_a_config(path)
    raise ValueError(
        f"Could not tell what model {path} is from its name or contents. Say it with a prefix: "
        f"fly:{path} (a fly_organelles checkpoint), cellpose:{path} (Cellpose weights), onnx:{path} (an ONNX "
        "model) or script:<a .py that loads it>."
    )


def _refuse_a_config(path: str) -> None:
    """Raise ValueError saying how to run ``path`` when it is a cellmap-flow
    config (a YAML with ``models``), which is a whole run, not one model."""
    import yaml

    try:
        with open(path) as f:
            config = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return
    if isinstance(config, dict) and "models" in config:
        models = config["models"]
        names = list(models) if isinstance(models, dict) else [m.get("name", "?") for m in models if isinstance(m, dict)]
        raise ValueError(
            f"{path} is a cellmap-flow config ({len(names)} model(s): {', '.join(map(str, names))}), a whole run "
            f"rather than one model. Run it with `cellmap_flow yaml {path}` (in Fileglancer: Run From a Config "
            "File), or add its models one at a time by what each loads (a script's path, a checkpoint, a repo)."
        )


def _bioimage_source(path: str) -> Optional[str]:
    """What bioimageio.core loads for a local ``path``, or None when it is not a model of the zoo's kind.

    A folder's rdf.yaml (or bioimageio.yaml); the file itself when it is
    one; a zip with one inside, as the zip.
    """
    def is_rdf(name):
        name = os.path.basename(name)
        return name in _RDF_NAMES or name.endswith(_RDF_SUFFIXES)

    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if is_rdf(name):
                return os.path.join(path, name)
        return None
    if is_rdf(path):
        return path
    if path.endswith(".zip") and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as package:
            return path if any(is_rdf(n) for n in package.namelist()) else None
    return None


def _is_fly_checkpoint(name: str) -> bool:
    return name.startswith("model_checkpoint_") or name.endswith(".ts") or name == "model.pt"


def _checkpoint_order(name: str):
    number = name.rsplit("_", 1)[-1]
    return (int(number) if number.isdigit() else -1, name)


def _is_cellpose_weights(path: str) -> bool:
    """Whether ``path`` is Cellpose-SAM's weights, by the key names in its pickle.

    torch.save writes a zip whose ``<name>/data.pkl`` holds the state dict's
    keys as plain strings; the tensors are separate members, so this reads
    tens of kB of a GB file.
    """
    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as weights:
            pickles = [n for n in weights.namelist() if n.endswith("data.pkl")]
            if len(pickles) != 1:
                return False
            with weights.open(pickles[0]) as f:
                keys = f.read(8 << 20)
    except (OSError, zipfile.BadZipFile):
        return False
    return all(key in keys for key in _CELLPOSE_SAM_KEYS)


# --- the types that need more than a path ----------------------------------------

def _bioimage(model: str, name: str, how: str, request: _Request, notes=(), listed=None) -> Resolved:
    """A bioimage model: its entry, with the voxel size decided as its server
    decides it (``bioimage_catalog.entry_voxel_size``); ``listed`` is its
    entry in the zoo's listing, when the reference was found there."""
    from cellmap_flow.models import bioimage_catalog

    notes = list(notes)
    choice = bioimage_catalog.entry_voxel_size(model, request.voxel_size, listed=listed, online=request.online)
    trained = choice.trained or {}
    if choice.source == "declared":
        notes.append(f"reads its voxel size ({choice.declared} nm) from its description")
    elif choice.source == "trained":
        notes.append(f"voxel_size {choice.voxel_size} is what it was trained at, on {trained['trained_on']} "
                     f"({trained['confidence']} confidence; {trained['source']})")
    elif choice.source == "none":
        notes.append("its description declares no voxel size, and cellmap-flow does not know what it was "
                     "trained at: give voxel_size (nm), or its server refuses it")
    if trained.get("note"):
        notes.append(trained["note"])
    entry = bioimage_catalog.bioimage_entry(model, choice.voxel_size)
    params = {key: value for key, value in entry.items() if key != "type"}
    return _resolved("bioimage", params, name, how, request, notes=notes, takes_voxel_size=True)


def _bioimage_name(source: str) -> str:
    """A model name from a bioimage.io source: its nickname, record or folder, not "files" or "1.2"."""
    parts = [p for p in re.split(r"[/\\:]", source) if p]  # a backslash: a path on Windows
    for part in reversed(parts):
        stem = part
        for suffix in (*_RDF_SUFFIXES, ".zip", ".yaml"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        if stem and stem not in ("files", "rdf", "bioimageio") and not _VERSION.match(stem):
            return stem
    return "bioimage_model"


_FLY_NEEDS = re.compile(r"needs (\w+):")


def _fly(path: str, request: _Request) -> Resolved:
    """A fly model: what the constructor reads beside the checkpoint, and what it says is missing.

    The constructor is the one that knows which files say what, so it is
    asked; it reads small files beside the checkpoint and loads no weights.
    It stops at the first argument it lacks, so after missing channels it is
    asked again with stand-ins, to hear about the voxel size too.
    """
    cls = _type_class("fly")
    params = {"checkpoint_path": path}
    if request.voxel_size is not None:
        params["input_voxel_size"] = request.voxel_size
    needs, notes = [], []
    attempt = dict(params)
    while True:
        try:
            model = cls(**attempt)
            break
        except ValueError as e:
            missing = _FLY_NEEDS.search(str(e))
            if missing is None or missing[1] in needs or missing[1] in attempt:
                raise
            needs.append(missing[1])
            attempt[missing[1]] = ["channel"] if missing[1] == "channels" else [1, 1, 1]
    if not needs:
        read = f"channels {', '.join(model.channels)}"
        if "input_voxel_size" not in params:
            read += f" and voxel size {list(model.input_voxel_size)}"
        notes.append(f"reads {read} from the files beside the checkpoint")

    from cellmap_flow.models.configs.fly import PICKLE, TORCHSCRIPT, checkpoint_format

    base, run = os.path.basename(path), os.path.basename(os.path.dirname(path))
    kind = checkpoint_format(path)
    if kind == TORCHSCRIPT:
        how, name = "a TorchScript model, served as a fly model", base[:-3] if base != "model.ts" else run
    elif kind == PICKLE:
        how, name = "a whole pickled fly_organelles model (model.pt)", run
        notes.append("unpickled only when CELLMAP_FLOW_ALLOW_PICKLE=1 is set where it is served")
    else:
        iteration = base[len("model_checkpoint_"):]
        how, name = "a fly_organelles training checkpoint", f"{run}_{iteration}" if run else base
    return _resolved("fly", params, name, how, request, needs=needs, notes=notes, takes_voxel_size=True)


def _finetune(key: str, path: str, how: str, request: _Request) -> Resolved:
    # The trainer saves <run>/lora_adapter and <run>/full_finetune/model_state_dict.pt,
    # so the run's folder names the model when the path is one of those.
    folder = os.path.dirname(path) if key == "weights_path" else path
    if os.path.basename(folder) in ("lora_adapter", "full_finetune"):
        folder = os.path.dirname(folder)
    return _resolved(
        "finetune", {key: path}, os.path.basename(folder), how, request,
        needs=["base_model"],
        notes=["base_model is the model entry it was finetuned from; its serving YAML has it"],
    )


# --- 2. a prefix -------------------------------------------------------------------

def _prefixed(ref: str, request: _Request) -> Optional[Resolved]:
    match = _PREFIX.match(ref)
    if match is None:
        return None
    prefix, value = match[1].lower(), match[2].strip()
    handler = {
        "hf": _hf_prefixed, "huggingface": _hf_prefixed,
        "bioimageio": _bioimage_prefixed, "bioimage": _bioimage_prefixed,
        "cellpose": _cellpose_prefixed,
        "fly": _fly_prefixed,
        "dacapo": _dacapo_prefixed,
        "script": _script_prefixed,
        "onnx": _onnx_prefixed,
        "mia": _mia_prefixed,
    }.get(prefix)
    if handler is None:
        return None
    if not value:
        raise ValueError(f"{prefix}: needs something after it")
    return handler(value, request)


def _existing(value: str, prefix: str) -> str:
    path = _expanded(value)
    if not os.path.exists(path):
        raise ValueError(f"{prefix}:{value}: there is no {path}")
    return path


def _hf_prefixed(value: str, request: _Request) -> Resolved:
    # A folder of a repo can only be an ONNX web export: the browser names a
    # model of any repo so (hf:<owner>/<repo>/<folder>, as a published model's
    # link does), and either mode takes the other's refs.
    match = _ONNX_REF.match(value)
    if match is not None:
        return _onnx_folder(match[1], match[2], match[3], request)
    repo, _, revision = value.partition("@")
    return _huggingface(repo, revision or None, "a cellmap-models export on Hugging Face", request)


def _bioimage_prefixed(value: str, request: _Request) -> Resolved:
    if value.startswith(("http://", "https://")):
        source = _bioimage_url(value) or value
        return _bioimage(source, _bioimage_name(source), "a bioimage.io model at a URL", request)
    path = _expanded(value)
    if os.path.exists(path):
        source = _bioimage_source(path)
        if source is None:
            raise ValueError(f"{path} is not a bioimage.io model: no rdf.yaml or bioimageio.yaml in it")
        return _bioimage(source, _bioimage_name(path), "a bioimage.io model", request)
    return _bioimage(value, _bioimage_name(value), "a BioImage Model Zoo model", request)


def _cellpose_prefixed(value: str, request: _Request) -> Resolved:
    path = _expanded(value)
    if os.path.exists(path):
        return _with_voxel_size("cellpose", {"pretrained_model": path}, "Cellpose weights",
                                os.path.basename(path), request)
    # Not checked here: Cellpose also knows the models a user has added to
    # it by name (models.get_user_models), and says so when the model is built.
    return _with_voxel_size("cellpose", {"pretrained_model": value}, "a Cellpose 4 pretrained model", value, request)


def _fly_prefixed(value: str, request: _Request) -> Resolved:
    return _fly(_existing(value, "fly"), request)


def _script_prefixed(value: str, request: _Request) -> Resolved:
    path = _existing(value, "script")
    return _resolved("script", {"script_path": path}, os.path.splitext(os.path.basename(path))[0],
                     "a Python script that defines the model", request)


def _dacapo_prefixed(value: str, request: _Request) -> Resolved:
    # rpartition: the iteration follows the last @, so a run name may hold one.
    run, at, iteration = value.rpartition("@")
    if not at:
        run, iteration = value, ""
    params, needs = {"run_name": run}, []
    if iteration:
        if not iteration.isdigit():
            raise ValueError(f"dacapo:{value}: the iteration after @ must be a whole number, not {iteration!r}")
        params["iteration"] = int(iteration)
    else:
        needs.append("iteration")
    name = f"{run}_{iteration}" if iteration else run
    return _resolved("dacapo", params, name, "a DaCapo run at one iteration", request, needs=needs)


# --- 3. a Cellpose model name ---------------------------------------------------------

def _cellpose_name(ref: str, request: _Request) -> Optional[Resolved]:
    from cellmap_flow.models.configs.cellpose import PRETRAINED_MODELS

    if ref not in PRETRAINED_MODELS:
        return None
    return _with_voxel_size("cellpose", {"pretrained_model": ref}, "a Cellpose 4 pretrained model", ref, request)


# --- 4. a URL ---------------------------------------------------------------------------

def _url(ref: str, request: _Request) -> Optional[Resolved]:
    if not ref.startswith(("http://", "https://")):
        return None
    parsed = urlparse(ref)
    host = (parsed.hostname or "").lower()
    if host in ("huggingface.co", "www.huggingface.co", "hf.co"):
        repo, revision, rest = _hf_url(parsed)
        if rest:
            # A folder of the repo (tree/<rev>/<folder>), or a file in one:
            # an ONNX export's, as cellmap/onnx-web-models holds them.
            file = rest[1] if len(rest) == 2 and rest[1].lower().endswith(".onnx") else None
            return _onnx_checked(repo, rest[0], revision, request, file=file)
        return _hf_checked(repo, revision, request)
    source = _bioimage_url(ref)
    if source is not None:
        return _bioimage(source, _bioimage_name(source), "a bioimage.io model at a URL", request)
    raise ValueError(
        f"{ref} is a URL, but not one of a model cellmap-flow knows: a Hugging Face repo, a bioimage.io "
        "or Zenodo page, or the URL of an rdf.yaml or zip"
    )


def _hf_url(parsed) -> Tuple[str, Optional[str], List[str]]:
    """(repo, revision, the path after it) from a huggingface.co URL: /<org>/<repo>,
    /tree/<rev>[/<folder>] or /blob/<rev>/<folder>/<file>."""
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2 or parts[0] in ("datasets", "spaces", "models", "docs", "collections"):
        raise ValueError(f"{parsed.geturl()} is not a Hugging Face model repo's page (huggingface.co/<org>/<repo>)")
    if len(parts) > 3 and parts[2] in ("tree", "blob", "resolve"):
        return f"{parts[0]}/{parts[1]}", parts[3], parts[4:]
    return f"{parts[0]}/{parts[1]}", None, []


def _bioimage_url(url: str) -> Optional[str]:
    """What bioimageio.core loads for a bioimage.io-ish URL, or None when it is none.

    A description or package's own URL (rdf.yaml, bioimageio.yaml, .zip) is
    loaded as it is. A page is turned into the id it shows: a bioimage.io
    page's ``id``, a Zenodo record's DOI (``10.5281/zenodo.<record>``), a
    doi.org link's DOI, a Hypha artifact's name.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path
    name = os.path.basename(path)
    if name in _RDF_NAMES or name.endswith(_RDF_SUFFIXES) or name.endswith(".zip"):
        return url
    if host == "bioimage.io" or host.endswith(".bioimage.io"):
        # The site routes in its fragment: #/?id=affable-shark or #/artifacts/affable-shark.
        fragment = urlparse(parsed.fragment)
        ids = parse_qs(fragment.query).get("id") or parse_qs(parsed.query).get("id")
        if ids:
            return ids[0]
        artifact = _after(fragment.path, "artifacts") or _after(path, "artifacts")
        return artifact
    if host in ("zenodo.org", "www.zenodo.org"):
        record = re.search(r"/records?/(\d+)", path)
        return f"10.5281/zenodo.{record[1]}" if record else None
    if host in ("doi.org", "dx.doi.org"):
        doi = path.lstrip("/")
        return doi if _DOI.match(doi) else None
    if host.endswith("aicell.io"):
        return _after(path, "artifacts")
    return None


def _after(path: str, segment: str) -> Optional[str]:
    parts = [p for p in path.split("/") if p]
    return parts[parts.index(segment) + 1] if segment in parts[:-1] else None


# --- 5. a Hugging Face repo ---------------------------------------------------------------

def _hf_repo(ref: str, request: _Request) -> Optional[Resolved]:
    # A zoo DOI is org/repo-shaped too, and so is a relative path such as
    # runs/model.ts that is not there; they are 6's and the error's.
    if not _HF_REPO.match(ref) or _DOI.match(ref) or _looks_like_path(ref):
        return None
    repo, _, revision = ref.partition("@")
    return _hf_checked(repo, revision or None, request)


def _hf_files(repo: str, revision: Optional[str]) -> List[str]:
    """The files of a Hugging Face model repo.

    Raises:
        LookupError: there is no such repo (or revision) that can be read.
        Exception: anything else, such as the Hub being unreachable.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError

    try:
        return HfApi().list_repo_files(repo, revision=revision)
    except RevisionNotFoundError as e:
        raise LookupError(f"Hugging Face repo {repo} has no revision {revision!r}") from e
    except RepositoryNotFoundError as e:
        raise LookupError(f"There is no Hugging Face model repo {repo} (or it is private or gated)") from e


def _hub_files(repo: str, revision: Optional[str], request: _Request,
               taken_as: str) -> Tuple[Optional[List[str]], List[str]]:
    """``(files, notes)``: ``repo``'s files at ``revision``, to check a
    reference against, and no notes; or None and a note that the reference is
    taken to be ``taken_as`` unchecked, when offline or when the Hub cannot
    be reached.

    Raises:
        ValueError: there is no such repo (or revision) that can be read.
    """
    if not request.online:
        return None, [f"not checked (offline): taken to be {taken_as}"]
    try:
        return _hf_files(repo, revision), []
    except LookupError as e:
        raise ValueError(str(e)) from None
    except Exception as e:
        return None, [f"could not reach Hugging Face to check it ({e}): taken to be {taken_as}"]


def _hf_checked(repo: str, revision: Optional[str], request: _Request) -> Resolved:
    how = "a cellmap-models export on Hugging Face"
    files, notes = _hub_files(repo, revision, request, "a cellmap-models export")
    if files is None:
        return _huggingface(repo, revision, how, request, notes=notes)
    if EXPORT_METADATA not in files and _mia_files(files):
        mia = _mia_repo(repo, revision, request)
        if mia is not None:
            return mia
    folders = _onnx_folders(files)
    if EXPORT_METADATA not in files and folders:
        raise ValueError(
            f"{repo} is a repo of ONNX web exports, one model a folder ({', '.join(folders)}): add one as "
            f"{repo}/<folder>, e.g. {repo}/{folders[0]} (type: onnx)"
        )
    if EXPORT_METADATA not in files:
        raise ValueError(
            f"{repo} is on Hugging Face but is not a cellmap-models export (it has no {EXPORT_METADATA}), "
            "so cellmap-flow cannot serve it as it is. Wrap it in a Python script that loads it and "
            "says its geometry (type: script; see the custom script docs), and add that script."
        )
    if EXPORT_MODEL not in files:
        raise ValueError(
            f"{repo} has a {EXPORT_METADATA} but no {EXPORT_MODEL}, which the huggingface type serves"
        )
    return _huggingface(repo, revision, how, request)


def _huggingface(repo, revision, how, request, notes=()) -> Resolved:
    if not re.match(r"^[^/\s]+/[^/\s]+$", repo):
        raise ValueError(f"{repo!r} is not a Hugging Face repo id (org/repo)")
    params = {"repo": repo}
    if revision:
        params["revision"] = revision
    return _resolved("huggingface", params, repo.split("/")[-1], how, request, notes=notes)


# --- 1, 2 and 5. a model trained with mia-train -------------------------------------------------

_MIA_HOW = "a model trained with mia-train, converted into a cellmap-models export once, on its first start"
_MIA_NOTE = ("its first start converts it on the job's GPU, in the mia environment, and keeps the export for every "
             "start after; it runs on a server only")


# What knows mia-train's networks: which configs it serves, the files a
# model comes in, what its export will declare, and how to export it.
MIA_MODULE = "cellmap_models.model_export.mia_model"


def mia_model():
    """cellmap_models' ``model_export.mia_model``, imported now (it imports
    torch, never mia-train). The one loader of it: resolving asks it which
    references are mia-train models, the mia type (configs/mia.py) what they
    are and how to export them.

    Raises:
        ImportError: the cellmap_models installed has none.
    """
    import importlib

    try:
        return importlib.import_module(MIA_MODULE)
    except ImportError as e:
        raise ImportError(
            f"A model trained with mia-train needs a cellmap-models that has {MIA_MODULE} ({e})"
        ) from e


def _mia_files(files) -> bool:
    """Whether ``files``, the names of a repo's or a folder's files, hold a
    mia-train model's at the top: every one of cellmap_models' MIA_FILES;
    never with a cellmap_models that has no mia_model. Only names with a
    ``.safetensors`` among them can (mia-train's weights), so the module,
    which imports torch, is imported for no others."""
    if not any(name.endswith(".safetensors") for name in files):
        return False
    try:
        return all(name in files for name in mia_model().MIA_FILES)
    except ImportError:
        return False


def _hf_config(repo: str, revision: Optional[str]) -> dict:
    """The ``config.json`` of a Hugging Face repo, downloaded (a few kB).

    Raises:
        Exception: it cannot be downloaded or read.
    """
    import json

    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json", revision=revision, etag_timeout=ONLINE_TIMEOUT)) as f:
        return json.load(f)


def servable_mia_config(config) -> bool:
    """Whether cellmap_models can serve the mia-train model whose
    ``config.json`` is ``config`` (``is_mia_config``: a segmentation network,
    not a pretraining checkpoint). False for any other config.json, and with
    a cellmap_models that has no mia_model. What makes a repo or a folder a
    mia model, here and in the Hugging Face listing (hf_catalog)."""
    try:
        return bool(mia_model().is_mia_config(config))
    except ImportError:
        return False


def _mia_resolved(params: dict, name: str, request: _Request) -> Resolved:
    """The ``mia`` answer, with what its first start does."""
    return _resolved("mia", params, name, _MIA_HOW, request, notes=[_MIA_NOTE])


def _mia_repo(repo: str, revision: Optional[str], request: _Request) -> Optional[Resolved]:
    """A Hugging Face repo with a mia-train model's files, ``mia`` when its
    config.json (read now) is one cellmap_models serves; None when it is not,
    for the repo to be answered as any other is: many repos have a
    config.json and a model.safetensors.

    Raises:
        ValueError: its config.json, which says which it is, cannot be read.
    """
    try:
        config = _hf_config(repo, revision)
    except Exception as e:
        raise ValueError(f"{repo} has a config.json and a model.safetensors, as a model trained with mia-train has, "
                         f"but its config.json, which says whether it is one cellmap-flow can serve, could not be "
                         f"read ({e})") from None
    if not servable_mia_config(config):
        return None
    params = {"repo": repo}
    if revision:
        params["revision"] = revision
    return _mia_resolved(params, repo.split("/")[-1], request)


def _mia_folder(path: str, request: _Request) -> Optional[Resolved]:
    """A folder with a mia-train model's files and a config.json
    cellmap_models serves: ``mia``. None for any other folder (without those
    files, or with a config.json that cannot be read or is not one it
    serves), for the checks after this one to say what else it is."""
    import json

    if not _mia_files(os.listdir(path)):
        return None
    try:
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    if not servable_mia_config(config):
        return None
    return _mia_resolved({"path": path}, os.path.basename(path.rstrip("/")), request)


def _mia_prefixed(value: str, request: _Request) -> Resolved:
    """``mia:`` a folder (checked, from its files), or ``org/repo[@revision]`` (not looked up)."""
    path = _expanded(value)
    if os.path.isdir(path):
        if not _mia_files(os.listdir(path)):
            raise ValueError(f"mia:{value}: {path} has no config.json and model.safetensors, a mia-train model's files")
        resolved = _mia_folder(path, request)
        if resolved is None:
            raise ValueError(
                f"mia:{value}: {path}'s config.json is not one cellmap-flow can serve: cellmap_models serves "
                "mia-train segmentation networks (a semantic_seg or affinity_seg model), and a pretraining "
                "checkpoint, such as a SimMIM one, has no head that predicts anything"
            )
        return resolved
    if not _HF_REPO.match(value) or os.path.exists(path):
        raise ValueError(f"mia:{value}: neither a folder with a mia-train model's files nor a Hugging Face repo "
                         "(org/repo[@revision])")
    repo, _, revision = value.partition("@")
    params = {"repo": repo}
    if revision:
        params["revision"] = revision
    return _mia_resolved(params, repo.split("/")[-1], request)


# --- 6. a zoo id or nickname -------------------------------------------------------------------


def _zoo_entries() -> List[dict]:
    """The zoo's models, as the Models tab lists them (bioimage.io's server,
    else the legacy index; cached), fetched again when that list is stale.

    Raises:
        Exception: the list cannot be read.
    """
    from cellmap_flow.models import bioimage_catalog

    document = bioimage_catalog.list_bioimage_models()
    if document.get("stale"):
        try:
            document = bioimage_catalog.refresh_bioimage_models()
        except bioimage_catalog.ZooIndexError:
            pass  # the stale list it is
    return document["models"]


def _zoo_id(ref: str, request: _Request) -> Optional[Resolved]:
    shaped = bool(_NICKNAME.match(ref) or _DOI.match(ref))
    how = "a BioImage Model Zoo model"
    if not request.online:
        if not shaped:
            return None
        return _bioimage(ref, _bioimage_name(ref), how, request,
                         notes=["not checked (offline): taken to be a BioImage Model Zoo id or nickname"])
    # Anything one word long may be a zoo id; nothing else is.
    if not shaped and ("/" in ref or any(c.isspace() for c in ref)):
        return None
    try:
        entries = _zoo_entries()
    except Exception as e:
        if not shaped:
            return None
        return _bioimage(ref, _bioimage_name(ref), how, request,
                         notes=[f"could not read the zoo's model list to check it ({e}): taken to be a zoo model"])
    wanted = ref.lower()
    for listed in entries:
        if wanted in (str(listed.get(k) or "").lower() for k in ("id", "nickname", "key", "concept_doi")):
            name = listed.get("nickname") or _bioimage_name(str(listed.get("id") or ref))
            return _bioimage(ref, name, how, request, listed=listed)
    if shaped:
        raise ValueError(f"{ref!r} is not a model in the BioImage Model Zoo (by id, nickname or DOI)")
    return None


# --- 5 and 7. ONNX web exports ------------------------------------------------------------

def _onnx_folders(files: List[str]) -> List[str]:
    """The folders of a repo's file list that hold an ONNX web export: a ``manifest.json`` of their own."""
    return sorted({f.split("/")[0] for f in files if f.count("/") == 1 and f.endswith("/manifest.json")})


def _onnx_file(path: str, request: _Request) -> Resolved:
    """An ``.onnx`` file: its manifest says its geometry when it carries one
    (a model the browser finetuned); without, its voxel size is needed.

    Raises:
        ValueError: the file is not an ONNX model, or its manifest is not one.
    """
    from cellmap_flow.models.configs.onnx import read_manifest

    name = os.path.splitext(os.path.basename(path))[0]
    manifest = read_manifest(path)
    if manifest is not None:
        voxel = "x".join(str(v) for v in manifest["input_voxel_size"])
        notes = [f"its manifest says {', '.join(manifest['channels'])} at {voxel} nm"]
        if manifest["output"]:
            notes.append(f"its output is {manifest['output']}: add a SigmoidPostprocessor for probabilities")
        return _resolved("onnx", {"path": path}, name, "an ONNX model that carries its cellmap-flow manifest "
                         "(as one finetuned in the browser does)", request, notes=notes)
    params, needs = {"path": path}, []
    if request.voxel_size is not None:
        params["input_voxel_size"] = request.voxel_size
    else:
        needs.append("input_voxel_size")
    return _resolved(
        "onnx", params, name, "an ONNX model without a cellmap-flow manifest", request, needs=needs,
        notes=["its block sizes and channels are read from its graph's input and output shapes; give input_size, "
               "output_size and channels when those are not fixed"],
        takes_voxel_size=True,
    )


def _onnx_folder(repo, folder, revision, request, file=None, notes=()) -> Resolved:
    params = {"repo": repo, "folder": folder}
    if revision:
        params["revision"] = revision
    notes = list(notes)
    if file:
        params["file"] = file
    else:
        notes.append("serves its fp32 variant at the largest block, unless the entry gives file, or variant and "
                     "input_size")
    return _resolved("onnx", params, folder, f"an ONNX web export in {repo}, served with ONNX Runtime", request,
                     notes=notes)


def _onnx_checked(repo, folder, revision, request, file=None) -> Resolved:
    """A folder of ``repo``, checked online to hold a manifest.json, as _hf_checked checks a repo."""
    files, notes = _hub_files(repo, revision, request, "a folder of ONNX web exports")
    if files is None:
        return _onnx_folder(repo, folder, revision, request, file, notes=notes)
    if f"{folder}/manifest.json" not in files:
        folders = _onnx_folders(files)
        raise ValueError(f"{repo} has no ONNX web export {folder} (a folder with a manifest.json)"
                         + (f"; it has {', '.join(folders)}" if folders else ""))
    if file and f"{folder}/{file}" not in files:
        raise ValueError(f"{repo}/{folder} has no file {file}")
    return _onnx_folder(repo, folder, revision, request, file)


def _onnx_ref(ref: str, request: _Request) -> Optional[Resolved]:
    """``org/repo/folder[@revision]``, as the browser's model ids are (cellmap/onnx-web-models/setup_54)."""
    match = _ONNX_REF.match(ref)
    # A relative path that is not there (runs/a/model.ts) is the error's.
    if match is None or _DOI.match(ref) or _looks_like_path(ref):
        return None
    return _onnx_checked(match[1], match[2], match[3], request)


def _onnx_web_folder(ref: str, request: _Request) -> Optional[Resolved]:
    """A folder of ONNX_REPO by its bare name (``setup_54``): looked up online,
    after the zoo, which has the first claim on a one-word name."""
    if not request.online or not _FOLDER.match(ref):
        return None
    try:
        files = _hf_files(ONNX_REPO, None)
    except Exception:
        return None
    if f"{ref}/manifest.json" not in files:
        return None
    return _onnx_folder(ONNX_REPO, ref, None, request)


def _onnx_prefixed(value: str, request: _Request) -> Resolved:
    """``onnx:`` a path, ``org/repo/folder[@revision]``, or a folder of ONNX_REPO."""
    path = _expanded(value)
    if os.path.exists(path):
        if os.path.isdir(path):
            raise ValueError(f"onnx:{value}: {path} is a folder; give the .onnx file in it")
        return _onnx_file(path, request)
    match = _ONNX_REF.match(value)
    if match is not None:
        return _onnx_folder(match[1], match[2], match[3], request)
    if _FOLDER.match(value) and not value.lower().endswith(".onnx"):
        return _onnx_folder(ONNX_REPO, value, None, request)
    raise ValueError(f"onnx:{value}: there is no {path}, and it is not a folder of a repo of ONNX web exports "
                     f"(org/repo/folder, or a folder of {ONNX_REPO})")
