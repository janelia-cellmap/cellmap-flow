"""A training job's shorter start (finetune/startup.py)."""

import importlib.metadata

from cellmap_flow.finetune import startup


def test_the_package_map_is_asked_for_once_in_an_environment(tmp_path, monkeypatch):
    """transformers asks for it as it is imported, 21 s from an environment
    on network storage: the answer is kept, and asked for again only once a
    package is installed or removed."""
    asked = []
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: asked.append(1) or {"torch": ["torch"]})
    environment = ["as installed"]
    monkeypatch.setattr(startup, "_environment_key", lambda: environment[0])

    startup.cache_packages_distributions(tmp_path)
    startup.cache_packages_distributions(tmp_path)  # a second call wraps nothing more
    assert importlib.metadata.packages_distributions() == {"torch": ["torch"]}
    assert importlib.metadata.packages_distributions() == {"torch": ["torch"]}
    assert len(asked) == 1

    environment[0] = "a package installed"
    importlib.metadata.packages_distributions()
    assert len(asked) == 2

    # A cache that cannot be written costs the call, and nothing else.
    monkeypatch.setattr(startup, "write_json_atomically", lambda *a: (_ for _ in ()).throw(OSError("read-only")))
    environment[0] = "another"
    assert importlib.metadata.packages_distributions() == {"torch": ["torch"]}


def test_a_module_imported_ahead_is_there_for_the_import_that_needs_it():
    """And one that cannot be imported fails where it is needed, not on the thread."""
    startup.import_in_background("colorsys").join()
    import colorsys  # noqa: F401

    startup.import_in_background("no_such_module_anywhere").join()
