"""A training job's wait before its first step, made shorter.

A LoRA job imports ``peft``, which imports ``transformers``. From a pixi
environment on network storage that took 62 s of a job whose training took
two minutes (measured 2026-12-17: 64 s for ``import peft`` alone with the
files already cached by the node, 155 s without). Two things here take
some of it back:

- ``cache_packages_distributions``: about 21 s of it is one call,
  ``importlib.metadata.packages_distributions()``, which ``transformers``
  makes as it is imported. It maps every importable name to the package
  that provides it by asking the file system about each installed file,
  some 23,000 times. The answer only changes when a package is installed or
  removed, so it is kept in a small file and read from there.
- ``import_in_background``: the import is started as soon as the job knows
  it will need it, so it runs while the model is loaded instead of after.
"""

import functools
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
import site
import sys
import threading
from pathlib import Path

from cellmap_flow.finetune.json_files import write_json_atomically

logger = logging.getLogger(__name__)

# One small file for each environment it was asked in, as that environment was then.
CACHE_DIR = Path.home() / ".cellmap_flow" / "cache"


def _environment_key() -> str:
    """A name for this environment as it is now: the interpreter and each
    folder its packages are installed in (``site.getsitepackages``), with
    when that folder last changed. Installing or removing a package adds or
    removes its ``.dist-info`` folder there, which changes it, so an answer
    kept under an older key is not read again. Not every folder modules are
    found in: the first is the one the job was started in, which changes
    with every file written there."""
    folders = []
    for folder in site.getsitepackages():
        try:
            folders.append((folder, os.stat(folder).st_mtime_ns))
        except OSError:
            continue
    return hashlib.sha256(json.dumps([sys.version, folders]).encode()).hexdigest()[:16]


def cache_packages_distributions(cache_dir=None) -> None:
    """Make ``importlib.metadata.packages_distributions()`` answer from a
    file under ``cache_dir`` (``CACHE_DIR``) when this environment has been
    asked before, for the rest of this process.

    The first call in an environment, or after a package is installed or
    removed (``_environment_key``), asks as before and keeps the answer. A
    file that cannot be read or written is ignored: the call then costs what
    it always did. Calling this again changes nothing.
    """
    original = importlib.metadata.packages_distributions
    if getattr(original, "answers_from_file", False):
        return

    @functools.wraps(original)
    def packages_distributions():
        path = Path(cache_dir or CACHE_DIR) / f"packages_distributions_{_environment_key()}.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            pass
        found = {name: list(packages) for name, packages in original().items()}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomically(path, found)
        except OSError as e:
            logger.debug(f"Could not keep the package map in {path}: {e}")
        return found

    packages_distributions.answers_from_file = True
    importlib.metadata.packages_distributions = packages_distributions


def import_in_background(name: str) -> threading.Thread:
    """Start importing the module ``name`` on a thread of its own, and
    return the thread.

    The code that needs the module imports it as usual: if the thread is
    still at it, that import waits for it to finish, and if the thread
    failed, that import fails as it would have, with its own error. So
    nothing has to join the thread or ask it how it went.
    """

    def run():
        try:
            importlib.import_module(name)
        except Exception as e:  # the import that needs it says so, where it is needed
            logger.debug(f"Importing {name} ahead of its use failed: {e}")

    thread = threading.Thread(target=run, name=f"import {name}", daemon=True)
    thread.start()
    return thread
