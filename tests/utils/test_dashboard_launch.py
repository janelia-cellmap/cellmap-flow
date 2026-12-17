"""The dashboard's model launcher (dashboard.services.launch): a model added
or ticked and submitted, the Models tab's Loaded models list with its ✕, the
exported config and the job logs. Its commands are in test_launch_command, its
layers in test_layer_sources_snapshot."""

import json
import shlex
import threading
import time
from types import SimpleNamespace

import neuroglancer
import pytest
import yaml
import zarr

from cellmap_flow.dashboard.services import launch
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.jobs import launch as jobs_launch
from cellmap_flow.jobs.spec import JobStartError
from cellmap_flow.models.bioimage_catalog import bioimage_entry
from cellmap_flow.models.registry import build_model
from cellmap_flow.pipeline_spec import PipelineSpec
from cellmap_flow.process_chain import process_chain


class _Job:
    def __init__(self, name):
        self.model_name, self.host, self.killed = name, f"http://{name}:1", False

    def kill(self):
        self.killed = True


class _InlineThread:
    def __init__(self, target, args=(), daemon=None):
        self._target, self._args = target, args

    def start(self):
        self._target(*self._args)


def _up(command, job_name, **_):
    """start_hosts for a job whose server came up: recorded among the jobs, as start_hosts records them."""
    job = _Job(job_name)
    get_session().jobs = get_session().jobs + [job]
    return job


def _wait_until(condition, timeout=10.0):
    import time

    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("resample", [True, False])
def test_the_resample_box_reaches_the_servers_and_the_exported_config(viewer, dashboard, monkeypatch,
                                                                     placeholder_cellmap_folders, resample):
    """The Models tab's box is the session's setting: the servers it submits
    get --resample, and Export Config keeps it for `cellmap_flow yaml`."""
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    process_chain().input_norms, process_chain().postprocess = [], []
    session = get_session()
    session.jobs, session.dataset_path = [], "/data/raw.zarr"
    session.model_catalog = {"catalog": {"mito": "/models/mito"}}

    response = dashboard.post("/api/models", json={"selected_models": ["mito"], "resample": resample})
    assert response.status_code == 200 and session.resample is resample
    assert len(commands) == 1 and ("--resample" in commands[0].split()) is resample
    exported = yaml.safe_load(dashboard.get("/api/export-config").data)
    assert exported.get("resample", False) is resample


@pytest.mark.parametrize("cluster", [True, False])
def test_the_exported_config_has_cluster_settings_only_where_there_is_a_cluster(dashboard, monkeypatch, cluster):
    """A Mac (no bsub) exported queue: gpu_h100, the site's default, which
    nothing there read; without a cluster they are left out, and said so."""
    from cellmap_flow.jobs import lsf

    monkeypatch.setattr(lsf, "available", lambda: cluster)
    session = get_session()
    session.dataset_path, session.queue, session.charge_group = "/data/raw.zarr", "gpu_h100", "my_lab"
    text = dashboard.get("/api/export-config").data.decode()
    exported = yaml.safe_load(text)
    assert ("queue" in exported and "charge_group" in exported) is cluster
    assert ("no cluster" in text) is not cluster
    assert exported["data_path"] == "/data/raw.zarr"


def test_add_builds_a_pasted_models_entry_and_runs_it_in_its_environment(viewer, dashboard, monkeypatch, tmp_path):
    """POST /api/models/add: what the Models tab's Add sends once resolve's
    needs are filled in."""
    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    from cellmap_flow.dashboard.routes import model_resolve

    monkeypatch.setattr(model_resolve, "threading", launch.threading, raising=False)
    import threading as _threading

    monkeypatch.setattr(_threading, "Thread", lambda target, args=(), daemon=None: _InlineThread(target, args))
    process_chain().input_norms, process_chain().postprocess = [], []
    session = get_session()
    session.jobs, session.dataset_path = [], "/data/raw.zarr"

    answer = dashboard.post("/api/models/add", json={"entry": {"type": "script", "script_path": str(script), "name": "mine"}})
    assert answer.status_code == 200 and answer.get_json()["name"] == "mine"
    assert [m.name for m in session.models_config] == ["mine"]
    assert len(commands) == 1 and "serve" in commands[0] and script.name in commands[0]

    session.jobs = [_Job("mine")]
    assert dashboard.post("/api/models/add", json={"entry": {"type": "script", "script_path": str(script),
                                                             "name": "mine"}}).status_code == 409
    bad = dashboard.post("/api/models/add", json={"entry": {"type": "nope", "name": "x"}})
    assert bad.status_code == 400 and "nope" in bad.get_json()["error"]

    # A model whose pixi environment is not installed yet starts nothing and
    # is asked about, as a Submit's is; sent again agreeing, it starts.
    import collections

    from cellmap_flow.models import envs

    monkeypatch.setattr(envs, "to_install", lambda models: {"fly": [m.name for m in models]})
    monkeypatch.setattr(jobs_launch, "_installs", collections.defaultdict(jobs_launch._EnvInstall))
    other = {"entry": {"type": "script", "script_path": str(script), "name": "other"}}
    asked = dashboard.post("/api/models/add", json=other)
    assert asked.status_code == 409 and asked.get_json()["needs_install"] == [{"env": "fly", "models": ["other"]}]
    assert len(commands) == 1
    assert dashboard.post("/api/models/add", json={**other, "install_envs": ["fly"]}).status_code == 200
    assert len(commands) == 2


# What an onnx export's manifest declares (cellmap/onnx-web-models).
DECLARED = [{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255},
            {"name": "LambdaNormalizer", "expression": "2*x-1"}]


CHANNEL = [{"name": "ChannelSelector", "channel": 1}]


@pytest.mark.parametrize("chain, expected", [
    pytest.param([], DECLARED, id="no input normalization"),
    pytest.param(CHANNEL, CHANNEL + DECLARED, id="a channel picked"),
    pytest.param([{"name": "LambdaNormalizer", "expression": "x/255"}], None, id="the user's"),
])
def test_a_model_started_without_input_normalization_sets_the_one_it_declares(dashboard, monkeypatch, tmp_path,
                                                                              chain, expected):
    """Its start sets them, as the chain's setter sets a chain, before its
    layer is drawn, so the layer is drawn through them; the postprocessing
    stays. A chain that has input normalizers is the user's, and is left as
    it is; a raw channel picked is no normalization, and is kept in front of
    them. The page reads the chain back, and whose declaration it is, from
    the Loaded models list."""
    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    model = build_model({"type": "script", "script_path": str(script)}, "mine")
    model.declared_input_norm = lambda data_range=None: DECLARED  # as an onnx model's manifest declares them
    drawn_through = []
    monkeypatch.setattr(launch, "run_model",
                        lambda config, st_data: drawn_through.append(PipelineSpec.from_url_blob(st_data)[0]))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = get_session()
    postprocess = [{"name": "SigmoidPostprocessor"}]
    session.set_pipeline(PipelineSpec(chain, postprocess))
    session.jobs, session.dataset_path, session.models_config = [], "/data/raw.zarr", [model]

    assert dashboard.post("/api/models", json={"selected_models": ["mine"]}).status_code == 200
    expected = expected or chain
    assert session.pipeline_spec == PipelineSpec(expected, postprocess)
    assert drawn_through == [PipelineSpec(expected, postprocess)]
    session.jobs = [_Job("mine")]
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert loaded["pipeline"] == {"input_norm": expected, "postprocess": postprocess}
    assert loaded["input_norm_from"] == (None if expected == chain else "mine")


def test_a_model_added_without_input_normalization_sets_the_one_it_declares_too(dashboard, monkeypatch, tmp_path):
    """The Models tab's Add (POST /api/models/add) starts a model as Submit
    does: with no input normalization set, the chain takes the one the model
    declares before its layer is drawn."""
    from cellmap_flow.models import registry

    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    built = registry.build_model

    def declaring(entry, name):
        model = built(entry, name)
        model.declared_input_norm = lambda data_range=None: DECLARED
        return model

    monkeypatch.setattr(registry, "build_model", declaring)
    drawn_through = []
    monkeypatch.setattr(launch, "run_model",
                        lambda config, st_data: drawn_through.append(PipelineSpec.from_url_blob(st_data)[0]))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    import threading as _threading

    monkeypatch.setattr(_threading, "Thread", lambda target, args=(), daemon=None: _InlineThread(target, args))
    session = get_session()
    postprocess = [{"name": "SigmoidPostprocessor"}]
    session.set_pipeline(PipelineSpec([], postprocess))
    session.jobs, session.dataset_path = [], "/data/raw.zarr"

    answer = dashboard.post("/api/models/add", json={"entry": {"type": "script", "script_path": str(script), "name": "mine"}})
    assert answer.status_code == 200
    assert session.pipeline_spec == PipelineSpec(DECLARED, postprocess)
    assert drawn_through == [PipelineSpec(DECLARED, postprocess)]


# What cellmap-models' newer exports declare in metadata.json
# (cellmap/mito-aff-unetiso-setup-53), and uint8 raw scaled onto it: the
# CellMap convention's chain, which a CellMap model declaring none gets.
MIN_MAX = {"method": "min_max", "min": -1.0, "max": 1.0}
SIGNED = [{"name": "MinMaxNormalizer", "min_value": 0.0, "max_value": 255.0, "invert": False},
          {"name": "LambdaNormalizer", "expression": "x*2-1"}]


@pytest.mark.parametrize("metadata, declared", [
    ({"framework": "torch", "input_normalization": MIN_MAX}, True),
    ({"framework": "torch"}, False),  # cellmap/mito-aff-unet-setup-16's: nothing declared
], ids=["declared in metadata.json", "the CellMap convention"])
def test_a_hugging_face_model_started_without_input_normalization_sets_minus_one_to_one(dashboard, monkeypatch,
                                                                                       metadata, declared):
    """A cellmap-models export's metadata.json declares the range the model
    reads, [-1, 1]; a CellMap model that declares none was trained on it too,
    by convention. Either's start sets the raw scaled onto it before its
    layer is drawn, and the page is told which of the two it was."""
    from cellmap_flow.dashboard.routes import model_advice
    from cellmap_flow.models.configs.huggingface import HuggingFaceModelConfig

    monkeypatch.setattr(HuggingFaceModelConfig, "_load_metadata", lambda self: metadata)
    monkeypatch.setattr(model_advice, "raw_dtype_and_range", lambda path: ("uint8", (0.0, 255.0)))
    drawn_through = []
    monkeypatch.setattr(launch, "run_model",
                        lambda config, st_data: drawn_through.append(PipelineSpec.from_url_blob(st_data)[0]))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = get_session()
    postprocess = [{"name": "SigmoidPostprocessor"}]
    session.set_pipeline(PipelineSpec([], postprocess))
    session.jobs, session.dataset_path, session.models_config = [], "/data/raw.zarr", []

    answer = dashboard.post("/api/models", json={"selected_hf_models": ["cellmap/mito-aff-unetiso-setup-53"]})
    assert answer.status_code == 200
    assert session.pipeline_spec == PipelineSpec(SIGNED, postprocess)
    assert drawn_through == [PipelineSpec(SIGNED, postprocess)]
    (name,) = [model.name for model in session.models_config]
    session.jobs = [_Job(name)]
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert (loaded["input_norm_from"], loaded["input_norm_declared"]) == (name, declared)


# What cellmap/mito-aff-unetiso-setup-53's metadata.json says follows the
# model (as 54's, 56's, 61's and 67's do): a sigmoid, not in the export.
DECLARING = "cellmap/mito-aff-unetiso-setup-53"
SIGMOID_AFTER = {"framework": "torch", "input_normalization": MIN_MAX,
                 "inference_output_activation": {"name": "sigmoid", "apply_after_model": True, "dim": None}}


SIGMOID = [{"name": "SigmoidPostprocessor"}]


@pytest.fixture
def hf_starts(dashboard, monkeypatch):
    """A session with no models and Hugging Face repos to start, none
    downloaded: DECLARING's metadata declares its sigmoid after it, any
    other repo's says nothing. Gives the session."""
    from cellmap_flow.dashboard.routes import model_advice
    from cellmap_flow.models.configs.huggingface import HuggingFaceModelConfig

    monkeypatch.setattr(HuggingFaceModelConfig, "_load_metadata",
                        lambda self: SIGMOID_AFTER if self.repo == DECLARING else {})
    monkeypatch.setattr(model_advice, "raw_dtype_and_range", lambda path: ("uint8", (0.0, 255.0)))
    monkeypatch.setattr(launch, "_show", lambda job, st_data: None)
    session = get_session()
    session.jobs, session.dataset_path, session.models_config = [], "/data/raw.zarr", []
    return session


@pytest.mark.parametrize("chain, served, expected, declared", [
    pytest.param([], "unbounded", SIGMOID, True, id="no postprocessing"),
    pytest.param([{"name": "ThresholdPostprocessor", "threshold": 0.3}], "unbounded", None, False, id="the user's"),
    pytest.param([], "unit", [], False, id="its network ends in the sigmoid"),
])
def test_a_cellmap_export_that_declares_its_sigmoid_after_it_gets_it_once_its_server_is_up(dashboard, monkeypatch,
                                                                                          hf_starts, chain, served,
                                                                                          expected, declared):
    """A step a cellmap-models export's metadata.json declares is applied
    after the model (inference_output_activation, apply_after_model true) is
    set without asking on a chain with no postprocessing, once its server
    says what its output is, and the page is told it came from the model's
    metadata. A chain with steps is left alone, and so is an export whose
    network ends in the sigmoid already, whatever its metadata says: a
    second one would flatten it."""
    from cellmap_flow.dashboard.routes import pipeline

    monkeypatch.setattr(jobs_launch, "start_hosts", _up)
    monkeypatch.setattr(pipeline, "fetch_model_info", lambda host: {"output_class": served})
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = hf_starts
    session.set_pipeline(PipelineSpec([], chain))

    answer = dashboard.post("/api/models", json={"selected_hf_models": [DECLARING]})
    assert answer.status_code == 200
    expected = chain if expected is None else expected
    assert session.pipeline_spec == PipelineSpec(SIGNED, expected)
    (name,) = [model.name for model in session.models_config]
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert (loaded["postprocess_from"], loaded["postprocess_declared"]) == ((name, True) if declared else (None, None))


@pytest.mark.parametrize("other, expected", [
    pytest.param("unit", [], id="the other's network ends in a sigmoid"),
    pytest.param("unbounded", SIGMOID, id="the other's output is logits too"),
    pytest.param(None, SIGMOID, id="the other's start raises"),
])
def test_a_declared_sigmoid_waits_for_the_models_submitted_with_it(dashboard, monkeypatch, hf_starts, other, expected):
    """setup 53's declared sigmoid, submitted with a model whose network ends
    in one (the MIA team's affinity model), would show that one through a
    second, which the chain then kept. What the starts set waits until
    every model started has its server, and is set only when it shows each
    of them right. A start that raises (not a JobStartError) still decides
    for the models that waited on it, or 53 stayed raw logits."""
    from cellmap_flow.dashboard.routes import pipeline

    served = {"http://mito_aff_unetiso_setup_53:1": "unbounded", "http://aff:1": other}
    monkeypatch.setattr(pipeline, "fetch_model_info", lambda host: {"output_class": served[host]})
    # Each start ends when the test says, the declaring model's first.
    up = {"mito_aff_unetiso_setup_53": threading.Event(), "aff": threading.Event()}

    def start_hosts(command, job_name, **kwargs):
        up[job_name].wait(10)
        if job_name == "aff" and other is None:
            raise RuntimeError("no such file")
        return _up(command, job_name)

    monkeypatch.setattr(jobs_launch, "start_hosts", start_hosts)
    session = hf_starts

    assert dashboard.post("/api/models", json={"selected_hf_models": [DECLARING, "cellmap/aff"]}).status_code == 200
    up["mito_aff_unetiso_setup_53"].set()
    _wait_until(lambda: not launch.launching("mito_aff_unetiso_setup_53"))
    assert session.pipeline_spec.postprocess == ()
    up["aff"].set()
    _wait_until(lambda: not launch.launching())
    assert list(session.pipeline_spec.postprocess) == expected


def test_a_later_start_leaves_the_chain_the_user_applied_over_the_models_running(dashboard, monkeypatch, hf_starts):
    """setup 53 runs through its declared sigmoid; the user Applies a chain
    with no postprocessing, to look at its logits. A model started after
    that does not bring 53's sigmoid back: the chain Applied is the last
    word on the models that were running."""
    from cellmap_flow.dashboard.routes import pipeline

    monkeypatch.setattr(jobs_launch, "start_hosts", _up)
    # The second model's server does not say what its output is.
    monkeypatch.setattr(pipeline, "fetch_model_info",
                        lambda host: {"output_class": "unbounded"} if "setup_53" in host else {})
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = hf_starts

    assert dashboard.post("/api/models", json={"selected_hf_models": [DECLARING]}).status_code == 200
    assert list(session.pipeline_spec.postprocess) == SIGMOID
    assert dashboard.put("/api/pipeline", json={"input_norm": SIGNED, "postprocess": []}).status_code == 200
    assert dashboard.post("/api/models", json={"selected_hf_models": [DECLARING, "cellmap/aff"]}).status_code == 200
    assert {job.model_name for job in session.jobs} == {"mito_aff_unetiso_setup_53", "aff"}
    assert session.pipeline_spec.postprocess == ()


@pytest.mark.parametrize("how, reset", [
    pytest.param("removed", True, id="its model was removed first"),
    pytest.param("unticked", True, id="its model is stopped by this Submit"),
    pytest.param("kept", False, id="its model keeps running"),
])
def test_a_submit_resets_the_postprocessing_applied_over_models_that_are_all_gone(dashboard, monkeypatch, hf_starts,
                                                                                 how, reset):
    """The chain Applied over an affinity model, its DefaultPostprocessor
    clipping to [0, 1], stayed when that model was stopped and a semantic
    model submitted, whose 0-255 output it clipped to 0-1. A Submit that
    leaves none of the models running before it clears the postprocessing
    the dashboard set for them, so the start sets what the new model
    declares or needs; while one of them keeps running, the chain stays."""
    from cellmap_flow.dashboard.routes import pipeline

    monkeypatch.setattr(jobs_launch, "start_hosts", _up)
    # The second model's server does not say what its output is: its start sets nothing.
    monkeypatch.setattr(pipeline, "fetch_model_info",
                        lambda host: {"output_class": "unbounded"} if "setup_53" in host else {})
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = hf_starts
    applied = [{"name": "DefaultPostprocessor", "clip_min": 0.0, "clip_max": 1.0, "bias": 0.0, "multiplier": 255.0}]

    assert dashboard.post("/api/models", json={"selected_hf_models": [DECLARING]}).status_code == 200
    assert dashboard.put("/api/pipeline", json={"input_norm": SIGNED, "postprocess": applied}).status_code == 200
    if how == "removed":
        launch.remove_model("mito_aff_unetiso_setup_53")
    submitted = [DECLARING, "cellmap/aff"] if how == "kept" else ["cellmap/aff"]
    assert dashboard.post("/api/models", json={"selected_hf_models": submitted}).status_code == 200
    assert session.pipeline_spec == PipelineSpec(SIGNED, [] if reset else applied)


def test_two_organizations_repos_of_one_name_are_both_started(dashboard, monkeypatch, hf_starts):
    """cellmap/setup-53 and ai-hhmi/setup-53 ticked together were both named
    setup_53, and the second silently dropped. The second is named with its
    organization, and the first keeps the name it always had."""
    started = []
    monkeypatch.setattr(launch, "run_model", lambda config, st_data: started.append((config.name, config.repo)))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = hf_starts

    repos = ["cellmap/setup-53", "ai-hhmi/setup-53"]
    assert dashboard.post("/api/models", json={"selected_hf_models": repos}).status_code == 200
    assert started == [("setup_53", "cellmap/setup-53"), ("ai_hhmi_setup_53", "ai-hhmi/setup-53")]
    # Ticked again in the other order, each is still the model it was started as.
    session.jobs = [_Job(name) for name, _ in started]
    assert dashboard.post("/api/models", json={"selected_hf_models": repos[::-1]}).status_code == 200
    assert len(started) == 2


def test_submit_runs_a_model_at_the_voxel_size_typed_beside_it(viewer, dashboard, monkeypatch):
    """POST /api/models' run_voxel_sizes: a ticked Hugging Face model's server
    builds it at the voxel size typed in its row, which the listing gives
    that row back while it runs; a blank one starts it again at its own."""
    from cellmap_flow.models import hf_catalog
    from cellmap_flow.models.configs.huggingface import HuggingFaceModelConfig

    repo = "cellmap/mito-aff-unet-setup-16"
    monkeypatch.setattr(HuggingFaceModelConfig, "_load_metadata", lambda self: {})
    monkeypatch.setattr(hf_catalog, "list_huggingface_models", lambda: {repo: {"input_voxel_size": [16] * 3}})
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    process_chain().input_norms, process_chain().postprocess = [], []
    session = get_session()
    session.jobs, session.dataset_path, session.models_config = [], "/data/raw.zarr", []

    def served():
        """The model entry the last server was started with."""
        argv = shlex.split(commands[-1])
        return json.loads(argv[argv.index("--model") + 1])

    answer = dashboard.post("/api/models", json={"selected_hf_models": [repo], "run_voxel_sizes": {repo: "32,16,16"}})
    assert answer.status_code == 200 and served()["run_voxel_size"] == [32, 16, 16]
    running = _Job("mito_aff_unet_setup_16")
    session.jobs = [running]
    assert dashboard.get("/api/huggingface-models").get_json()[repo]["run_voxel_size"] == [32, 16, 16]

    answer = dashboard.post("/api/models", json={"selected_hf_models": [repo], "run_voxel_sizes": {repo: ""}})
    assert answer.status_code == 200 and running.killed
    assert len(commands) == 2 and "run_voxel_size" not in served()


def test_a_model_that_runs_at_the_raws_own_voxel_size_says_so_before_its_server_is_up(dashboard, monkeypatch,
                                                                                    ome_pyramid):
    """A model whose metadata says native_voxel_size (a mia-train model's
    export) runs at the raw's finest level, as its server runs it: the
    config the dashboard keeps answers at it (the Finetune tab's sizes,
    before its server is up), its server is started at it, and ticked again
    it is not started again for that."""
    from cellmap_flow.models.configs.huggingface import HuggingFaceModelConfig

    repo = "cellmap/native"
    monkeypatch.setattr(HuggingFaceModelConfig, "_load_metadata", lambda self: {
        "framework": "torch", "native_voxel_size": True, "in_channels": 1, "out_channels": 1,
        "input_voxel_size": [8] * 3, "output_voxel_size": [8] * 3, "input_shape": [8] * 3, "output_shape": [8] * 3})
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    session = get_session()
    session.jobs, session.dataset_path, session.models_config = [], ome_pyramid(levels=((4, 0), (8, 2))), []

    # Real threads: reading the raw's levels starts some of its own.
    assert dashboard.post("/api/models", json={"selected_hf_models": [repo]}).status_code == 200
    _wait_until(lambda: not launch.launching())
    (config,) = session.models_config
    assert config.declared_geometry()["input_voxel_size"] == [4, 4, 4]
    argv = shlex.split(commands[-1])
    assert json.loads(argv[argv.index("--model") + 1])["run_voxel_size"] == [4, 4, 4]
    session.jobs = [_Job(config.name)]
    assert dashboard.post("/api/models", json={"selected_hf_models": [repo]}).status_code == 200
    assert len(commands) == 1


def test_submit_refuses_another_voxel_size_for_a_model_that_reads_its_input_itself(dashboard, monkeypatch, tmp_path):
    """A script with its own process_chunk (a TensorFlow model's) is refused
    before anything starts: from its server, the page showed nothing."""
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    script = tmp_path / "tf.py"
    script.write_text("def process_chunk(idi, roi):\n    return None\n")
    session = get_session()
    session.jobs, session.dataset_path = [], "/data/raw.zarr"
    session.models_config = [build_model({"type": "script", "script_path": str(script)}, "tf")]

    answer = dashboard.post("/api/models", json={"selected_models": ["tf"], "run_voxel_sizes": {"tf": "32"}})
    assert answer.status_code == 400 and "tf" in answer.get_json()["error"] and commands == []
    assert session.models_config[0].run_voxel_size is None


def test_job_logs_keep_a_job_that_failed_to_start_until_it_is_started_again(dashboard, monkeypatch):
    """Its log, the one being read, vanished from the page when it died."""
    from cellmap_flow.jobs import launch as jobs_launch

    class Job:
        job_id, host = "78", None

        def __init__(self, name):
            self.model_name = name

        def get_status(self):
            return None

        def peek(self):
            return "ValueError: give voxel_size"

    monkeypatch.setattr(jobs_launch, "_starting", set())
    monkeypatch.setattr(jobs_launch, "_failed", {})
    get_session().jobs = []
    failing = Job("impartial_shrimp")
    with pytest.raises(JobStartError), jobs_launch._while_starting(failing):
        raise JobStartError("ended (failed) without reporting a server address")
    (job,) = dashboard.get("/api/job-logs").get_json()["jobs"]
    assert (job["model_name"], job["status"], job["log"]) == (
        "impartial_shrimp", "failed to start", "ValueError: give voxel_size")

    with jobs_launch._while_starting(Job("impartial_shrimp")):
        (job,) = dashboard.get("/api/job-logs").get_json()["jobs"]
        assert job["status"] == "starting"
    assert jobs_launch.failed_starts() == []


def _finetune_jobs_model(monkeypatch, status):
    """A finetune job serving mito_finetuned_1 (add_finetuned_layer's job and
    layer), the job ``status`` (a JobStatus), in the session's job manager.
    Its LSF job is a _Job, killed by a cancel."""
    from cellmap_flow.dashboard import finetune_layers
    from cellmap_flow.finetune.job_manager.manager import FinetuneJobManager

    monkeypatch.setattr(finetune_layers, "fetch_model_info", lambda url: {})
    monkeypatch.setattr(finetune_layers, "prediction_layer",
                        lambda *a, **k: neuroglancer.ImageLayer(source="zarr://http://gpu1:9000/x"))
    lsf_job = _Job("finetune_mito")
    lsf_job.job_id = "4242"
    training = SimpleNamespace(inference_server_url="http://gpu1:9000", lsf_job=lsf_job, model_name="mito",
                               finetuned_model_name=None, params={}, status=status, job_id="ft-1",
                               output_dir="/runs/mito_1", cancel_requested=False)
    finetune_layers.add_finetuned_layer(training, "mito_finetuned_1")
    training.finetuned_model_name = "mito_finetuned_1"
    get_session().finetune_job_manager = FinetuneJobManager()
    get_session().finetune_job_manager.jobs["ft-1"] = training
    return training


def test_the_loaded_models_say_where_each_came_from_and_whether_it_can_be_removed(viewer, dashboard, monkeypatch,
                                                                                 tmp_path):
    """One model from each place the Models tab picks them, a finetune's, and
    one still starting; with what the tab's rows know each by, to untick them."""
    from cellmap_flow.finetune.job_manager.state import JobStatus
    from cellmap_flow.models.models_config import CellposeModelConfig, HuggingFaceModelConfig

    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    session = get_session()
    session.model_catalog = {"Mito": {"mito": "/models/mito"}, "Nuclei": {"nuc": "/models/nuc"}}
    session.models_config = [
        HuggingFaceModelConfig(repo="cellmap/fly_organelles_run08_438000", name="fly_organelles_run08_438000"),
        build_model(bioimage_entry("affable-shark", [8, 8, 8], "affable_shark")),
        CellposeModelConfig(pretrained_model="cpsam_v2", voxel_size=[64, 64, 64], output="probability",
                            name="cellpose_sam_v2_probability"),
        build_model({"type": "script", "script_path": str(script)}, "mine"),
    ]
    session.jobs = [_Job(name) for name in ("mito", "fly_organelles_run08_438000", "affable_shark",
                                            "cellpose_sam_v2_probability", "mine")]
    _finetune_jobs_model(monkeypatch, JobStatus.WAITING_FOR_RESTART)
    release = threading.Event()
    launch._launch("nuc", release.wait, 5)
    try:
        models = {m["name"]: m for m in dashboard.get("/api/models/loaded").get_json()["models"]}
    finally:
        release.set()
    assert {name: (m["source"], m["detail"], m["status"], m["removable"]) for name, m in models.items()} == {
        "mito": ("catalog", "Mito", "running", True),
        "fly_organelles_run08_438000": ("huggingface", "cellmap/fly_organelles_run08_438000", "running", True),
        "affable_shark": ("bioimage", "affable-shark", "running", True),
        "cellpose_sam_v2_probability": ("cellpose", "cpsam_v2, probability", "running", True),
        "mine": ("added", "script", "running", True),
        "mito_finetuned_1": ("finetuned", "from mito", "running", True),
        "nuc": ("catalog", "Nuclei", "starting", True),
    }
    assert list(models) == ["mito", "fly_organelles_run08_438000", "affable_shark", "cellpose_sam_v2_probability",
                            "mine", "mito_finetuned_1", "nuc"]
    assert models["fly_organelles_run08_438000"]["hf_id"] == "cellmap/fly_organelles_run08_438000"
    assert models["affable_shark"]["zoo_id"] == "affable-shark"
    assert models["cellpose_sam_v2_probability"]["cellpose"] == {"model": "cpsam_v2", "output": "probability",
                                                                  "do_3d": False}
    assert "Finetune tab" in models["mito_finetuned_1"]["note"]
    assert all(m["note"] is None and m["confirm"] is None for name, m in models.items() if name != "mito_finetuned_1")
    assert {m["source"] for m in models.values()} == set(launch.SOURCES)  # the keys models-tab.js labels


def test_removing_a_finetune_jobs_model_cancels_the_job(viewer, dashboard, monkeypatch):
    """Its server is the training job itself. Its ✕ was disabled while the
    job was alive, with a note to Cancel it on the Finetune tab; it asks
    first now (``confirm``), then cancels the job as that Cancel does."""
    from cellmap_flow.finetune.job_manager.state import JobStatus

    training = _finetune_jobs_model(monkeypatch, JobStatus.WAITING_FOR_RESTART)
    entry = dashboard.get("/api/models/loaded").get_json()["models"][0]
    assert entry["name"] == "mito_finetuned_1" and entry["removable"] and entry["confirm"]

    assert dashboard.post("/api/models/remove", json={"name": "mito_finetuned_1"}).status_code == 200
    assert training.lsf_job.killed and training.status == JobStatus.CANCELLED
    assert get_session().jobs == [] and "mito_finetuned_1" not in [layer.name for layer in viewer.state.layers]


def _deleted_in_the_browser(viewer, *names):
    """``names`` deleted as the person deletes a layer in neuroglancer's top
    bar: the browser sends the state without them, under a generation of its
    own (neuroglancer's server.SetStateHandler)."""
    state, generation = viewer.shared_state.raw_state_and_generation
    layers = [layer for layer in state["layers"] if layer["name"] not in names]
    viewer.set_state({**state, "layers": layers}, f"client/{len(layers)}", existing_generation=generation)


def test_a_model_whose_layer_is_deleted_in_the_viewer_is_stopped_and_not_drawn_again(
        viewer, dashboard, monkeypatch, ome_pyramid):
    """As its ✕ stops it, and the Loaded models list is told which, to untick
    its rows; a redraw through a new chain draws the others and leaves the
    deleted raw out too. A layer the dashboard takes away itself, or one the
    person renames, stops nothing."""
    import cellmap_flow.dashboard.routes.pipeline as pipeline

    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    monkeypatch.setattr(pipeline, "fetch_model_info", lambda host: {"output_voxel_size": [16] * 3, "output_class": "unit"})
    session = get_session()
    session.dataset_path = ome_pyramid()
    mito, nuc, sam = _Job("mito"), _Job("nuc"), _Job("sam")
    session.jobs = [mito, nuc, sam]
    with viewer.txn() as s:
        s.layers["data"] = neuroglancer.ImageLayer(source="zarr://http://raw/x")
        for job in session.jobs:
            s.layers[job.model_name] = neuroglancer.ImageLayer(source=f"zarr://{job.host}/{job.model_name}")
    launch.watch_layer_deletes(viewer)

    _deleted_in_the_browser(viewer, "mito", "data")
    assert mito.killed and not nuc.killed and session.jobs == [nuc, sam]
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert [m["name"] for m in loaded["models"]] == ["nuc", "sam"]
    assert [(d["number"], d["name"]) for d in loaded["deleted_in_viewer"]] == [(1, "mito")]

    renormalized = {"input_norm": [{"name": "LambdaNormalizer", "expression": "x*2-1"}], "postprocess": []}
    assert dashboard.put("/api/pipeline", json=renormalized).status_code == 200
    assert [layer.name for layer in viewer.state.layers] == ["nuc", "sam"]

    with viewer.txn() as s:  # the dashboard's own
        del s.layers["sam"]
    state, generation = viewer.shared_state.raw_state_and_generation
    renamed = [dict(layer, name="nuclei") for layer in state["layers"]]
    viewer.set_state({**state, "layers": renamed}, "client/renamed", existing_generation=generation)
    assert not nuc.killed and not sam.killed and session.jobs == [nuc, sam]
    assert len(dashboard.get("/api/models/loaded").get_json()["deleted_in_viewer"]) == 1


def test_a_finetune_jobs_model_deleted_in_the_viewer_leaves_its_job_running(viewer, dashboard, monkeypatch):
    """Its ✕ cancels the job, after asking; a deleted layer cannot ask, so the
    model is only forgotten here and the job left to the Finetune tab."""
    from cellmap_flow.finetune.job_manager.state import JobStatus

    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    training = _finetune_jobs_model(monkeypatch, JobStatus.WAITING_FOR_RESTART)
    launch.watch_layer_deletes(viewer)

    _deleted_in_the_browser(viewer, "mito_finetuned_1")
    assert not training.lsf_job.killed and training.status == JobStatus.WAITING_FOR_RESTART
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert loaded["models"] == [] and [d["name"] for d in loaded["deleted_in_viewer"]] == ["mito_finetuned_1"]


def test_remove_stops_that_model_alone_and_leaves_the_others_and_unsubmitted_ticks_alone(
        viewer, dashboard, monkeypatch, placeholder_cellmap_folders):
    """On the page nuc is ticked and sam unticked, neither submitted: the ✕
    of mito sends mito's name alone, so neither of them changes."""
    launched = []
    monkeypatch.setattr(launch, "run_model", lambda config, st: launched.append(config.name))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    process_chain().input_norms, process_chain().postprocess = [], []
    session = get_session()
    session.model_catalog = {"catalog": {"mito": "/models/mito", "sam": "/models/sam", "nuc": "/models/nuc"}}
    mito, sam = _Job("mito"), _Job("sam")
    session.jobs = [mito, sam]
    with viewer.txn() as s:
        for name in ("mito", "sam"):
            s.layers[name] = neuroglancer.ImageLayer(source=f"zarr://http://{name}/x")

    answer = dashboard.post("/api/models/remove", json={"name": "mito", "selected_models": ["nuc"]})
    assert answer.status_code == 200
    assert answer.get_json()["removed"] == "mito"
    assert [m["name"] for m in answer.get_json()["models"]] == ["sam"]
    assert mito.killed and not sam.killed and launched == []
    assert session.jobs == [sam] and [layer.name for layer in viewer.state.layers] == ["sam"]

    # Ticked again and submitted, it is started again.
    launch.update_run_models(["mito", "sam"])
    assert launched == ["mito"]

    assert dashboard.post("/api/models/remove", json={"name": "ghost"}).status_code == 404
    assert dashboard.post("/api/models/remove", json={"name": " "}).status_code == 400
    assert not sam.killed


def test_opening_another_dataset_shows_each_running_model_on_it_as_its_server_switches(
        dashboard, monkeypatch, ome_pyramid):
    """No job is started and no model loaded again: each server is asked to
    open the dataset, with its token, and each that has is drawn on the new
    viewer over it. One that cannot is not drawn, and the Loaded models list
    says why, and that Submit starts it again there."""
    from neuroglancer.viewer_base import ViewerBase

    from cellmap_flow.dashboard.services import datasets
    from cellmap_flow.serving import client
    from cellmap_flow.serving.protocol import DATA_KEY, split_dataset_url

    monkeypatch.setattr(neuroglancer, "Viewer", ViewerBase)
    old, new = ome_pyramid(name="old.zarr"), ome_pyramid(name="new.zarr")
    asked = []

    def switch_dataset(url, path, token):
        asked.append((url, path, token))
        if url == "http://nuc:1":
            return {"success": False, "error": "it could not read new.zarr"}
        return {"success": True, "path": path, "model_info": {"output_voxel_size": [8] * 3, "output_class": "unit"}}

    monkeypatch.setattr(client, "switch_dataset", switch_dataset)
    switches, switch_all = [], datasets.switch_all
    monkeypatch.setattr(datasets, "switch_all", lambda path, viewer: switches.append(switch_all(path, viewer)))
    session = get_session()
    session.dataset_path, session.jobs = old, [_Job(name) for name in ("mito", "er", "nuc")]
    for job in session.jobs:
        job.control_token = f"{job.model_name}-token"

    assert dashboard.post("/api/set-data", json={"dataset_path": new}).status_code == 200
    for switch in switches:
        switch.join(10)

    assert sorted(asked) == sorted((job.host, new, job.control_token) for job in session.jobs)
    layers = session.viewer.state.layers
    assert {layer.name for layer in layers} == {"new raw", "mito", "er"}
    for name in ("mito", "er"):
        (source,) = layers[name].to_json()["source"]
        blob = split_dataset_url(source["url"] if isinstance(source, dict) else source)
        assert PipelineSpec.from_url_blob(blob)[1][DATA_KEY] == new
    (nuc,) = [m for m in dashboard.get("/api/models/loaded").get_json()["models"] if m["name"] == "nuc"]
    assert nuc["status"] == "not on this volume" and "it could not read new.zarr" in nuc["note"]


def test_a_model_running_at_its_datas_own_voxel_size_is_not_switched_to_data_of_another(dashboard, monkeypatch,
                                                                                      ome_pyramid):
    """Started on 4 nm data, it runs at 4 nm. Its server is not asked to open
    data whose finest is 8 nm, where it would go on running at 4 nm: the
    Loaded models list says why, and Submit starts it again, at 8 nm. Data
    of the same finest voxel size it is switched to."""
    from cellmap_flow.dashboard.services import datasets
    from cellmap_flow.models.configs.huggingface import HuggingFaceModelConfig
    from cellmap_flow.serving import client

    repo = "cellmap/native"
    monkeypatch.setattr(HuggingFaceModelConfig, "_load_metadata", lambda self: {
        "framework": "torch", "native_voxel_size": True, "in_channels": 1, "out_channels": 1,
        "input_voxel_size": [8] * 3, "output_voxel_size": [8] * 3, "input_shape": [8] * 3, "output_shape": [8] * 3})
    commands, asked = [], []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    monkeypatch.setattr(client, "switch_dataset", lambda url, path, token: asked.append(path) or {"success": True})
    fine, fine_too, coarse = (ome_pyramid(levels=levels, name=name) for name, levels in (
        ("fine.zarr", ((4, 0), (8, 2))), ("fine_too.zarr", ((4, 0),)), ("coarse.zarr", ((8, 0),))))
    session = get_session()
    session.jobs, session.dataset_path, session.models_config = [], fine, []
    assert dashboard.post("/api/models", json={"selected_hf_models": [repo]}).status_code == 200
    _wait_until(lambda: not launch.launching())
    (config,) = session.models_config
    job = _Job(config.name)
    job.dataset_path, session.jobs = fine, [job]

    assert datasets.switch_job(job, fine_too) is None and asked == [fine_too]
    assert "8.0, 8.0, 8.0] nm" in datasets.switch_job(job, coarse) and asked == [fine_too]

    session.dataset_path = coarse
    assert dashboard.post("/api/models", json={"selected_hf_models": [repo]}).status_code == 200
    _wait_until(lambda: not launch.launching())
    argv = shlex.split(commands[-1])
    assert len(commands) == 2 and json.loads(argv[argv.index("--model") + 1])["run_voxel_size"] == [8, 8, 8]


def test_a_switch_that_went_unanswered_is_asked_again_for_the_dataset_the_job_was_on(viewer, monkeypatch):
    """The server may finish a switch the dashboard gave up waiting for, so
    re-opening the dataset the job was on asks it rather than assume it is
    still there."""
    from cellmap_flow.dashboard.services import datasets
    from cellmap_flow.serving import client

    answers = [{"success": False, "error": "timed out", "unanswered": True}, {"success": True}]
    asked = []
    monkeypatch.setattr(client, "switch_dataset", lambda url, path, token: asked.append(path) or answers.pop(0))
    job = _Job("mine")
    job.dataset_path = "/data/a.zarr"

    assert datasets.switch_job(job, "/data/b.zarr") == "timed out"
    assert datasets.switch_job(job, "/data/a.zarr") is None
    assert asked == ["/data/b.zarr", "/data/a.zarr"] and job.dataset_path == "/data/a.zarr"


def test_submit_starts_again_a_model_whose_server_serves_another_dataset(viewer, monkeypatch, tmp_path):
    """Its server could not switch (one from before switching, or started
    without a token): Submit is the way to bring it back on this dataset."""
    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    started = []
    monkeypatch.setattr(launch, "run_model", lambda config, st: started.append(config.name))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    session = get_session()
    session.models_config = [build_model({"type": "script", "script_path": str(script)}, "mine")]
    here, elsewhere = _Job("mine"), _Job("mine")
    here.dataset_path = session.dataset_path = "/data/raw.zarr"
    elsewhere.dataset_path = "/data/old.zarr"

    session.jobs = [here]
    launch.update_run_models(["mine"])
    assert started == [] and not here.killed
    session.jobs = [elsewhere]
    launch.update_run_models(["mine"])
    assert started == ["mine"] and elsewhere.killed


def test_export_config_leaves_out_a_model_taken_off(viewer, dashboard):
    """The ✕ takes the model's config with it: a config exported after it,
    loaded with `cellmap_flow yaml`, starts only the models that were kept."""
    from cellmap_flow.models.models_config import HuggingFaceModelConfig

    session = get_session()
    session.dataset_path = "/data/raw.zarr"
    session.models_config = [HuggingFaceModelConfig(repo=f"cellmap/{name}", name=name) for name in ("mito", "nuc")]
    session.jobs = [_Job("mito"), _Job("nuc")]

    def exported():
        return [m["name"] for m in yaml.safe_load(dashboard.get("/api/export-config").data)["models"]]

    assert exported() == ["mito", "nuc"]
    assert dashboard.post("/api/models/remove", json={"name": "mito"}).status_code == 200
    assert exported() == ["nuc"]


def test_a_model_added_by_reference_and_ticked_again_is_started_again_from_its_config(viewer, monkeypatch, tmp_path):
    """No catalog entry names it, so its ticked box did nothing once it had
    been stopped: removed, or unticked and submitted."""
    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    started = []
    monkeypatch.setattr(launch, "run_model", lambda config, st: started.append(config.name))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    process_chain().input_norms, process_chain().postprocess = [], []
    session = get_session()
    session.model_catalog = {"catalog": {"mito": "/models/mito"}}
    session.models_config = [build_model({"type": "script", "script_path": str(script)}, "mine")]
    session.jobs = []

    launch.update_run_models(["mine"])
    assert started == ["mine"]
    session.jobs = [_Job("mine")]
    launch.update_run_models(["mine"])  # running already: not started twice
    assert started == ["mine"]

    # Removed with its ✕, it is out of the session's models (Export Config
    # leaves it out), and its row, ticked again, still starts it.
    launch.remove_model("mine")
    assert session.models_config == [] and session.jobs == []
    launch.update_run_models(["mine"])
    assert started == ["mine", "mine"]
    assert [mc.name for mc in session.models_config] == ["mine"]


def test_two_submits_at_once_start_a_model_once(viewer, monkeypatch, tmp_path):
    """Two Submits a second apart (the button pressed again while the first's
    answer was slow to come back) each found the model not started yet, and
    each submitted a GPU job for it: both decided before either launched,
    while the first set the chain's input normalization from the raw."""
    from cellmap_flow.dashboard.routes import pipeline

    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    started, release = [], threading.Event()
    monkeypatch.setattr(launch, "run_model", lambda config, st: (started.append(config.name), release.wait(10)))
    monkeypatch.setattr(pipeline, "set_declared_input_norm", lambda configs: time.sleep(0.3))
    session = get_session()
    session.models_config = [build_model({"type": "script", "script_path": str(script)}, "mine")]
    session.jobs = []

    submits = [threading.Thread(target=launch.update_run_models, args=(["mine"],)) for _ in range(2)]
    try:
        for submit in submits:
            submit.start()
        for submit in submits:
            submit.join(10)
        time.sleep(0.2)  # a second launch thread, had there been one, has run by now
        assert started == ["mine"]
    finally:
        release.set()


def test_a_models_scale_picks_the_level_its_server_reads(viewer, monkeypatch, tmp_path):
    """A config with `scale` launched from the Models tab was served at the
    session's path, the scale ignored; the CLIs applied it. Every launcher
    now reads the level the scale names (serving.launch.launch)."""
    commands = []
    monkeypatch.setattr(jobs_launch, "start_hosts", lambda command, *args, **kwargs: commands.append(command))
    monkeypatch.setattr(launch.threading, "Thread", _InlineThread)
    group = tmp_path / "raw.zarr"
    zarr.open_group(str(group), mode="w").create_dataset("s1", shape=(4, 4, 4), dtype="u1")
    script = tmp_path / "m.py"
    script.write_text("x = 1\n")
    session = get_session()
    session.dataset_path, session.jobs = str(group), []
    session.models_config = [build_model({"type": "script", "script_path": str(script), "scale": "s1"}, "mine")]

    launch.update_run_models(["mine"])

    (argv,) = [shlex.split(c) for c in commands]
    assert argv[argv.index("-d") + 1] == str(group / "s1")
