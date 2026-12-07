"""``cellmap_flow envs``: list, install and check the environments models run in.

pixi and the environments' pythons are never run: subprocess.run is
replaced, and what it was asked to run is checked.
"""

import collections
import gc
import sys
import textwrap
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from cellmap_flow.cli import envs_cli
from cellmap_flow.cli.main import cli
from cellmap_flow.models.configs.base import ModelConfig
from pathlib import Path
from cellmap_flow.models import envs


def make_python(directory):
    """An environment's python in ``directory``, where this platform has it."""
    python = Path(envs.env_python(directory))
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("")

MANIFEST = """
[pypi-dependencies]
cellmap-flow = { path = ".", extras = ["finetune"] }

[environments]
cellpose4 = { features = [], no-default-feature = true }
dacapo = { features = [] }
"""


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A pixi.toml (dacapo installed, cellpose4 not), pixi at /opt/pixi, an
    aliases file, and subprocess.run recording what it is asked to run."""
    manifest = tmp_path / "pixi.toml"
    manifest.write_text(textwrap.dedent(MANIFEST))
    make_python(tmp_path / ".pixi" / "envs" / "dacapo")
    # What pixi writes once the whole environment is in.
    (tmp_path / ".pixi" / "envs" / "dacapo" / "conda-meta").mkdir()
    (tmp_path / ".pixi" / "envs" / "dacapo" / "conda-meta" / "pixi").write_text("{}")
    make_python(tmp_path / "conda")
    aliases = tmp_path / "envs.yaml"
    aliases.write_text(f"mine: {tmp_path / 'conda'}\n")
    monkeypatch.setenv("CELLMAP_FLOW_PIXI_MANIFEST", str(manifest))
    monkeypatch.setenv("CELLMAP_FLOW_ENVS_FILE", str(aliases))
    monkeypatch.setenv("PIXI_EXE", "/opt/pixi")
    ran = []
    monkeypatch.setattr(envs_cli.subprocess, "run", lambda argv: ran.append(argv) or SimpleNamespace(returncode=0))
    gc.collect()  # no type an earlier test defined
    return SimpleNamespace(root=tmp_path, manifest=manifest, ran=ran)


def _invoke(*args):
    return CliRunner().invoke(cli, ["envs", *args])


def test_list_says_where_each_is_and_which_types_default_to_it(setup):
    class CellposeTestModelConfig(ModelConfig):
        cli_name = "cellpose-test"
        default_env = "cellpose4"

    class NoSuchEnvModelConfig(ModelConfig):
        cli_name = "nowhere-test"
        default_env = "nowhere"

    class PerModelConfig(ModelConfig):
        cli_name = "per-model-test"

        @property
        def default_env(self):
            """``fly`` for a raw checkpoint. Else none."""

    result = _invoke()
    assert result.exit_code == 0, result.output
    assert _invoke("list").output == result.output
    rows = {line.split()[0]: line.split() for line in result.output.splitlines()[4:] if line.strip()}
    root = setup.root
    # The real cellpose type defaults to cellpose4 too.
    assert rows["cellpose4"] == ["cellpose4", "pixi", "no", "no", "cellpose,", "cellpose-test",
                                 str(root / ".pixi" / "envs" / "cellpose4")]
    assert rows["dacapo"] == ["dacapo", "pixi", "yes", "yes", "-", str(root / ".pixi" / "envs" / "dacapo")]
    assert rows["mine"] == ["mine", "alias", "yes", "unchecked", "-", str(root / "conda")]
    assert rows["nowhere"] == ["nowhere", "missing", "-", "-", "nowhere-test", "-"]
    assert "Decided per model:\n" in result.output and "  per-model-test: fly for a raw checkpoint\n" in result.output


def test_install_runs_pixi_on_the_lock_as_it_is(setup):
    result = _invoke("install", "cellpose4")
    assert result.exit_code == 0, result.output
    assert setup.ran == [["/opt/pixi", "install", "--frozen", "--manifest-path", str(setup.manifest), "-e", "cellpose4"]]


@pytest.mark.parametrize("name, python", [
    ("cellpose4", ["/opt/pixi", "run", "--frozen", "--manifest-path", "MANIFEST", "-e", "cellpose4", "python"]),
    ("mine", ["PYTHON"]),
    ("current", [sys.executable]),
])
def test_check_imports_cellmap_flow_in_the_env(setup, name, python):
    result = _invoke("check", name)
    assert result.exit_code == 0 and result.output.endswith(f"{name}: ok\n"), result.output
    python = [a.replace("MANIFEST", str(setup.manifest)).replace("PYTHON", envs.env_python(setup.root / "conda"))
              for a in python]
    assert setup.ran == [[*python, "-P", "-c", "import cellmap_flow; print(cellmap_flow.__file__)"]]
    assert ("not installed" in result.output) is (name == "cellpose4")



def test_a_pixi_env_whose_install_stopped_part_way_is_not_installed(setup):
    """pixi puts the conda packages in first, python with them, then the PyPI
    ones. An install that failed or was killed in between left a python, which
    alone counted as installed: the model was submitted, later Submits stopped
    asking, and the job finished the install itself, past its time to report a
    server. pixi's own file, written when all of it is in, is what counts; an
    alias's directory is the user's and needs only its python."""
    from cellmap_flow.models import envs

    half = setup.root / ".pixi" / "envs" / "cellpose4"
    make_python(half)
    (half / "conda-meta").mkdir()
    (half / "conda-meta" / "pixi_env_prefix").write_text(str(half))  # there once the conda packages are

    assert not envs.is_installed("cellpose4")
    assert envs.is_installed("dacapo") and envs.is_installed("mine")
    # An install that exits with 0 counts even from a pixi that writes no
    # file of its own (the fixture's writes nothing).
    assert _invoke("install", "cellpose4").exit_code == 0
    assert envs.is_installed("cellpose4")


@pytest.mark.posix
@pytest.mark.parametrize("terminal, foreground, answer, agreed", [
    (True, True, True, True), (True, True, False, False), (False, False, None, True), (True, False, None, True)])
def test_the_commands_ask_at_a_terminal_before_installing_a_models_env(terminal, foreground, answer, agreed,
                                                                       monkeypatch):
    """`yaml`, `infer` and `add --run` ask before their models' launches,
    as the Models tab's Submit does; with no terminal to answer (a
    Fileglancer app's run), they install it. Declined, the launch is refused.
    A command in the background of a shell (`cellmap_flow yaml cfg.yaml &`)
    has the terminal as its stdin and cannot read it: it was asked, and
    stopped at the question (SIGTTIN); it installs without asking too."""
    import os

    import click

    from cellmap_flow.cli.common import agree_to_install
    from cellmap_flow.jobs import launch
    from cellmap_flow.models import envs

    monkeypatch.setattr(launch, "_installs", collections.defaultdict(launch._EnvInstall))
    monkeypatch.setattr(envs, "to_install", lambda models: {"bioimageio": ["kind_seashell"]})
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: terminal, fileno=lambda: 0))
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp() + (0 if foreground else 1))
    asked = []
    monkeypatch.setattr(click, "confirm", lambda text, **kwargs: asked.append(text) or answer)
    agree_to_install([object()])
    assert launch.install_allowed("bioimageio") is agreed
    assert [("kind_seashell runs in the pixi environment 'bioimageio'" in text) for text in asked] == ([True] if foreground else [])
