"""
Preflight check for the cellmap-flow environment.

Run as ``cellmap_flow doctor`` (``--core-only`` skips the finetune checks),
or ``python -m cellmap_flow.cli.doctor``. Reports what is installed, what is missing,
and the exact command to fix each gap -- so a broken finetune environment
surfaces up front rather than as a FileNotFoundError deep in an annotation
route after you have already loaded a dataset and started painting.
"""

import importlib
import importlib.util
import shutil
import sys
from pathlib import Path

import click

OK = "✓"
FAIL = "✗"
WARN = "!"

# The brush tool's id in google/neuroglancer's client (src/ui/voxel_annotations.ts
# registers it; the paint layer binds A to it). Neuroglancer's releases up to
# 2.41.2, the newest on PyPI, do not have it, and the briossant/neuroglancer
# fork this project pinned before has the tool under another id ("vox-brush"),
# which the paint layer's bindings no longer name: so its presence in the
# bundled client says that the painting tools -- and the S3 kvstore write
# support they depend on -- are built into the installed package, and are the
# ones the keys are bound to. Checking the version number would not work: the
# commit pinned below still carries the last release's version string.
NEUROGLANCER_PAINT_MARKER = '"paintBrush"'

# The google/neuroglancer commit pixi installs (pixi.toml, the finetune
# feature's pypi-dependencies), from after the voxel-editing tools were merged
# (#858) and before any release has them; tests/web/test_pins.py keeps the two
# the same, so a pip user who follows the doctor gets the client that deploys.
# The install builds the client with npm and a C++ extension with the compiler
# at hand.
NEUROGLANCER_COMMIT = "78255dd0457c4e5f4ba1c9bfc1b116aefc4dab01"
NEUROGLANCER_INSTALL = (
    f"pip install git+https://github.com/google/neuroglancer@{NEUROGLANCER_COMMIT}"
)

# MinIO stopped publishing prebuilt community server binaries: dl.min.io
# returns 410 Gone, and the minio/minio GitHub releases carry no assets.
# conda-forge still builds it from source, so it is the only practical source.
MINIO_INSTALL = "mamba install minio-server minio-client -c conda-forge"


class Result:
    def __init__(self, name, status, detail="", fix=""):
        self.name = name
        self.status = status  # "ok" | "fail" | "warn"
        self.detail = detail
        self.fix = fix


def _check_python():
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) < (3, 11):
        return Result(
            "python",
            "fail",
            f"{version} (need >= 3.11)",
            "mamba create -n cellmap-flow-finetune python=3.11",
        )
    return Result("python", "ok", version)


def _check_module(module, label=None, fix="", optional=False):
    label = label or module
    if importlib.util.find_spec(module) is None:
        return Result(label, "warn" if optional else "fail", "not installed", fix)
    try:
        importlib.import_module(module)
    except Exception as e:
        return Result(label, "fail", f"installed but failed to import: {e}", fix)

    # Prefer package metadata over __version__: Flask deprecated the attribute,
    # and submodules (google.genai) do not carry one at all.
    try:
        from importlib.metadata import version

        detail = version(label)
    except Exception:
        detail = ""
    return Result(label, "ok", detail)


def _check_torch_cuda():
    if importlib.util.find_spec("torch") is None:
        return Result("torch cuda", "fail", "torch not installed", 'pip install -e ".[finetune]"')
    import torch

    mps = getattr(torch.backends, "mps", None)
    if not torch.cuda.is_available() and mps is not None and mps.is_available():
        return Result("torch cuda", "ok", f"torch {torch.__version__}, no CUDA: Apple's GPU (MPS)")
    if not torch.cuda.is_available():
        return Result(
            "torch cuda",
            "warn",
            f"torch {torch.__version__} installed but CUDA unavailable -- training will use CPU",
            "Check the torch build matches the driver's CUDA version "
            "(pip wheels fall back to CPU silently when it does not).",
        )
    return Result(
        "torch cuda", "ok", f"torch {torch.__version__}, {torch.cuda.device_count()} device(s)"
    )


def _check_neuroglancer_paints():
    """Verify the installed neuroglancer actually has the voxel-annotation tools."""
    spec = importlib.util.find_spec("neuroglancer")
    if spec is None or not spec.origin:
        return Result("neuroglancer painting tools", "fail", "not installed", NEUROGLANCER_INSTALL)

    static_dir = Path(spec.origin).parent / "static" / "client"
    if not static_dir.is_dir():
        return Result(
            "neuroglancer painting tools",
            "fail",
            "no bundled client found -- cannot verify annotation support",
            NEUROGLANCER_INSTALL,
        )

    for js in static_dir.glob("*.js"):
        try:
            if NEUROGLANCER_PAINT_MARKER in js.read_text(errors="ignore"):
                return Result("neuroglancer painting tools", "ok", "present")
        except OSError:
            continue

    return Result(
        "neuroglancer painting tools",
        "fail",
        "a neuroglancer release without the painting tools is installed",
        NEUROGLANCER_INSTALL,
    )


def painting_unavailable():
    """One line for the dashboard's start when the installed neuroglancer
    cannot paint (_check_neuroglancer_paints), with the install line; None when
    it can. dashboard.app.create_and_run_app logs it, so a pip install, which
    has upstream neuroglancer, hears at start why the Draw tab has no brush."""
    result = _check_neuroglancer_paints()
    if result.status == "ok":
        return None
    return (
        f"Painting is unavailable: {result.detail}. To paint, install it: "
        f"{result.fix} (cellmap_flow doctor checks the rest of the environment)."
    )


def _check_binary(name, fix):
    path = shutil.which(name)
    if path is None:
        return Result(name, "fail", "not on PATH", fix)
    return Result(name, "ok", path)


def run_checks(include_finetune=True):
    results = [_check_python()]

    for module in ["torch", "zarr", "tensorstore", "neuroglancer", "flask"]:
        results.append(_check_module(module, fix="pip install -e ."))

    results.append(_check_torch_cuda())

    if not include_finetune:
        return results

    results.append(_check_neuroglancer_paints())

    for module in ["peft", "transformers", "accelerate"]:
        results.append(_check_module(module, fix='pip install -e ".[finetune]"'))

    results.append(
        _check_module(
            "google.genai", "google-genai", fix='pip install -e ".[finetune]"', optional=True
        )
    )

    results.append(_check_binary("minio", MINIO_INSTALL))
    results.append(_check_binary("mc", MINIO_INSTALL))

    return results


@click.command(name="doctor")
@click.option("--core-only", is_flag=True, help="Skip the finetune checks.")
def main(core_only):
    """Check the environment: what is installed, what is missing, and how to fix it."""
    sys.exit(report(run_checks(include_finetune=not core_only)))


def report(results) -> int:
    """Print ``results`` and the fixes they call for; 1 if any is blocking, else 0."""
    width = max(len(r.name) for r in results) + 2
    symbols = {"ok": OK, "fail": FAIL, "warn": WARN}

    print("\ncellmap-flow environment check\n")
    for r in results:
        print(f"  {symbols[r.status]} {r.name.ljust(width)} {r.detail}")

    problems = [r for r in results if r.status != "ok" and r.fix]
    if problems:
        print("\nTo fix:\n")
        seen = set()
        for r in problems:
            if r.fix not in seen:
                seen.add(r.fix)
                print(f"  {r.fix}")

    failures = [r for r in results if r.status == "fail"]
    if failures:
        print(f"\n{len(failures)} blocking problem(s).\n")
        return 1

    warnings = [r for r in results if r.status == "warn"]
    print(f"\nEnvironment OK{f' ({len(warnings)} warning(s))' if warnings else ''}.\n")
    return 0


if __name__ == "__main__":
    main()
