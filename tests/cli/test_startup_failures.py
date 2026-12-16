"""What a person is told when starting goes wrong: each failure of
`cellmap_flow yaml` and `view` before any page exists ends the command's
output with its own plain lines, nothing is started, and the first-run
dialog starts filled in."""

import numpy as np
import pytest
import yaml
import zarr
from click.testing import CliRunner

from cellmap_flow.cli import yaml_cli
from cellmap_flow.cli.common import StartupProblem
from cellmap_flow.cli.main import cli
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.io.check import DatasetProblem, check_dataset
from cellmap_flow.jobs import lsf, settings
from cellmap_flow.jobs.launch import started_jobs


def _image(tmp_path):
    """A multiscale-less image three folders down, as a CellMap zarr has it:
    ``(the .zarr, the image inside it)``."""
    root = tmp_path / "volume.zarr"
    array = zarr.open_group(str(root / "recon-1" / "em"), mode="a").create_dataset(
        "fibsem-uint8", data=np.zeros((4, 4, 4), np.uint8))
    array.attrs.update(resolution=[8, 8, 8], offset=[0, 0, 0])
    return str(root), str(root / "recon-1" / "em" / "fibsem-uint8")


def _run_yaml(tmp_path, text):
    """`cellmap_flow yaml` on a config file holding ``text``, with whatever
    it would start recorded instead: ``(result, [what ran])``."""
    (tmp_path / "c.yaml").write_text(text)
    ran = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "SERVER_CONFIG_PATH", str(tmp_path / "server_config.yaml"))
        patch.setattr(yaml_cli, "run_multiple", lambda *args, **kwargs: ran.append(args))
        patch.setattr(yaml_cli, "install_cleanup_handlers", lambda: None)
        result = CliRunner().invoke(yaml_cli.main, [str(tmp_path / "c.yaml")])
    return result, ran


def test_each_config_file_mistake_stops_the_run_with_its_own_last_lines(tmp_path):
    """Before anything starts, and as a StartupProblem's lines rather than a
    traceback: a Fileglancer job's output is all its person sees."""
    root, image = _image(tmp_path)
    entry = "{type: script, script_path: %s}"
    # Under tmp_path so it is an absolute path on Windows too, where "/no/such" is not.
    missing = (tmp_path / "no_such_model.py").as_posix()
    cases = {
        "not YAML": "data_path: [unclosed\nmodels: {}\n",
        "no data_path": "charge_group: grp\n",
        "no such dataset": f"data_path: {tmp_path}/missing.zarr\ncharge_group: grp\n",
        "a folder above the image": f"data_path: {root}\ncharge_group: grp\n",
        "unknown model type": f"data_path: {image}\ncharge_group: grp\nmodels: {{m: {{type: nope}}}}\n",
        "missing model file": f"data_path: {image}\ncharge_group: grp\nmodels: {{m: {entry % missing}}}\n",
    }
    outputs = {}
    for case, text in cases.items():
        result, ran = _run_yaml(tmp_path, text)
        assert isinstance(result.exception, SystemExit) and result.exit_code == 1, (case, result.output)
        assert "Traceback" not in result.output, case
        assert ran == [] and started_jobs() == [], case
        outputs[case] = result.output
    assert len(set(outputs.values())) == len(cases), "each mistake is said in its own words"
    # What to give instead: the image found inside the folder, and the file that is missing.
    assert image in outputs["a folder above the image"]
    assert "no_such_model.py" in outputs["missing model file"]


def test_a_config_file_that_passes_the_checks_runs(tmp_path):
    _, image = _image(tmp_path)
    result, ran = _run_yaml(tmp_path, f"data_path: {image}\ncharge_group: grp\n")
    assert result.exit_code == 0 and len(ran) == 1, result.output


def test_a_dataset_is_told_apart_from_a_folder_above_it_and_one_that_is_not_there(tmp_path):
    root, image = _image(tmp_path)
    check_dataset(image)
    with pytest.raises(DatasetProblem) as above:
        check_dataset(root)
    with pytest.raises(DatasetProblem) as missing:
        check_dataset(str(tmp_path / "missing.zarr"))
    assert image in str(above.value) and image not in str(missing.value)


def test_browsing_to_a_folder_above_the_image_names_the_image(tmp_path, monkeypatch):
    """`cellmap_flow view`, the Fileglancer app's Browse a Dataset."""
    root, image = _image(tmp_path)
    monkeypatch.setattr("cellmap_flow.viewer.bootstrap.new_viewer", lambda *a, **k: pytest.fail("a viewer was made"))
    result = CliRunner().invoke(cli, ["view", "-d", root])
    assert result.exit_code == 1 and image in result.output and "Traceback" not in result.output


def test_an_error_nobody_foresaw_still_ends_in_plain_lines(tmp_path, monkeypatch):
    _, image = _image(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("a library's own words")

    monkeypatch.setattr("cellmap_flow.viewer.bootstrap.new_viewer", broken)
    monkeypatch.setattr("cellmap_flow.jobs.launch.install_cleanup_handlers", lambda: True)
    result = CliRunner().invoke(cli, ["view", "-d", image])
    assert isinstance(result.exception, SystemExit) and result.exit_code == StartupProblem.exit_code
    assert "a library's own words" in result.output


def test_an_extra_layer_that_cannot_be_opened_is_said_on_the_page(tmp_path):
    _, image = _image(tmp_path)
    layers = yaml_cli.build_extra_layers([
        {"name": "there", "path": image},
        {"name": "gone", "path": str(tmp_path / "missing.zarr")},
    ])
    assert list(layers) == ["there"]
    assert ["gone" in notice["title"] for notice in get_session().startup_notices] == [True]


def test_the_page_shows_what_went_wrong_while_starting(dashboard):
    get_session().notify("The model mito did not start.", "No GPU came free.")
    html = dashboard.get("/").get_data(as_text=True)
    assert "The model mito did not start." in html and "No GPU came free." in html


@pytest.mark.parametrize("project, charge_group", [("cellmap", "cellmap"), ("default", None), (None, None)])
def test_the_charge_group_is_the_one_this_processs_own_job_is_billed_to(monkeypatch, project, charge_group):
    """LSF calls a job submitted with no project "default": nobody's."""
    monkeypatch.delenv("LSB_PROJECT_NAME", raising=False)
    if project:
        monkeypatch.setenv("LSB_PROJECT_NAME", project)
    assert lsf.own_charge_group() == charge_group


def test_the_first_run_dialog_starts_with_the_values_the_dashboard_would_use(dashboard, monkeypatch):
    """It cannot be closed without Save, so someone who knows none of the
    settings must be able to press Save: the charge group of the job the
    dashboard runs in (as `cellmap_flow view` sets it) and the counts' defaults."""
    import re

    from cellmap_flow.dashboard.routes import index_page

    monkeypatch.setattr(index_page, "bsub_available", lambda: True)
    settings.launcher_settings().charge_group = "thelab"
    html = dashboard.get("/").get_data(as_text=True)

    def value(field):
        return re.search(rf'id="{field}"[^>]*\bvalue="([^"]*)"', html).group(1)

    assert value("modal_charge_group") == "thelab"
    assert value("modal_nb_workers") == str(settings.SERVER_CONFIG_DEFAULTS["nb_workers"])
    assert value("modal_nb_cores_worker") == str(settings.SERVER_CONFIG_DEFAULTS["nb_cores_worker"])


def test_a_config_file_without_a_charge_group_is_billed_where_its_own_job_is(tmp_path, monkeypatch):
    from cellmap_flow.config.yaml import load_config

    monkeypatch.setattr(settings, "SERVER_CONFIG_PATH", str(tmp_path / "none_saved.yaml"))
    monkeypatch.setattr(lsf, "available", lambda: True)
    monkeypatch.setenv("LSB_PROJECT_NAME", "thelab")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"data_path": "/x.zarr"}))
    assert load_config(str(tmp_path / "c.yaml"))["charge_group"] == "thelab"
