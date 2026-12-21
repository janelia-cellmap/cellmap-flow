"""Which model to start from, in server mode (finetune/rank.py, session/volume.py
carry_paint, dashboard/routes/finetune/rank_routes.py), as the browser's
web/test/unit/finetune-rank.test.ts tests it there: the score needs both
object and background paint right, read at the model's own cut-off and
forgiving a binary model the strokes' edges; a binary model answers its
best channel by name and index, an affinity model neither; a model running is read
through its server and any other started for its score alone; the raw is
stretched when that scores clearly better; each row gives its threshold
and input window, what the other normalizations matched and the sigmoid
its layer needs; Use this model and Fit to Paint set the normalization and
the sigmoid in one chain set, Fit to Paint for the model seeding the paint
without a new volume; the paint is carried onto another model's grid; the
channel picked is shown, on the model's layer and its finetunes'. The
candidates are the Models tab's, in its groups, from the lists it cached
(none fetched), a zoo model's with the entry its Submit starts it from,
which is scored served from the zoo's environment; a model added by
reference is resolved as Add a model resolves it, and listed after.
"""

import json
import math
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from cellmap_flow.dashboard.routes.finetune import rank_routes, view_labels
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.finetune import rank
from cellmap_flow.finetune.session.volume import carry_paint
from cellmap_flow.pipeline_spec import PipelineSpec
from cellmap_flow.portable.rank import best_try, needed_postprocess, norm_tries, score_row
from cellmap_flow.serving.probe import UNBOUNDED

# uint8 raw scaled onto [-1, 1]: the CellMap convention's input normalization.
SIGNED = [{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255},
          {"name": "LambdaNormalizer", "expression": "x*2-1"}]


def _stripes(edge, called, forgive_edges, high=3.0, low=-3.0):
    """The score of a 1x4x10 block painted object in x < ``edge`` and
    background past it, by logits ``high`` in x < ``called`` and ``low`` past it."""
    labels = np.where(np.arange(10) < edge, 2, 1)[None, None].repeat(4, axis=1)
    logits = np.where(np.arange(10) < called, high, low)[None, None, None].repeat(4, axis=2).astype("f4")
    tallies = rank.empty_tallies(1)
    rank.tally(tallies, (labels > 1)[None], (labels > 0)[None], logits, rank.paint_edges(labels) if forgive_edges else None)
    return rank.rank_score(tallies, ["nuc"], False)


def test_the_score_needs_both_classes_right_read_at_the_models_cut_off_and_forgives_the_strokes_edges():
    right, all_background = _stripes(1, 1, False), _stripes(1, 0, False)
    assert right["matches"] == 1
    # Nine voxels in ten are background, all called right, and the object
    # missed: no match, however much of the paint is background (the plain
    # mean of the two shares gave it half).
    assert all_background["matches"] == all_background["matches_at_zero"] == 0
    assert all_background["loss"] > right["loss"]
    # Half the objects found, the background all right: the two shares' geometric mean.
    assert math.isclose(_stripes(4, 2, False)["matches"], math.sqrt(0.5))
    # Objects at -1, background at -3: none called object at 0, all at its cut-off.
    shifted = _stripes(5, 5, False, high=-1.0)
    assert (shifted["matches_at_zero"], shifted["matches"]) == (0, 1)
    assert -3 <= shifted["cutoff"] < -1 and _stripes(5, 5, False)["cutoff"] == 0
    # A boundary a voxel off counts against it only on the strokes' edge.
    assert _stripes(5, 6, False)["matches"] < 1
    assert _stripes(5, 6, True)["matches"] == 1 and _stripes(5, 6, True)["scored_voxels"] == 32


def test_a_binary_model_answers_its_best_channel_by_index_and_an_affinity_model_none():
    # Three channels, the paint fitted by the second alone: its index is the
    # training form's Channel (select_channel), which Use this model sets.
    labels = np.where(np.arange(10) < 5, 2, 1)[None, None].repeat(4, axis=1)
    fits = np.where(np.arange(10) < 5, 3.0, -3.0)[None, None].repeat(4, axis=1)
    logits = np.stack([-fits, fits, np.full_like(fits, -3.0)]).astype("f4")
    tallies = rank.empty_tallies(3)
    rank.tally(tallies, np.repeat((labels > 1)[None], 3, axis=0), np.repeat((labels > 0)[None], 3, axis=0), logits)
    binary = rank.rank_score(tallies, ["all_mem", "mito", "er"], False)
    assert (binary["channel"], binary["channel_index"], binary["matches"]) == ("mito", 1, 1)
    # Every channel's match, the best first, to say why that one.
    assert [(c["channel"], c["channel_index"]) for c in binary["channel_matches"]][0] == ("mito", 1)
    assert len(binary["channel_matches"]) == 3
    # One channel alone, in place of the best: what a finetune's before and
    # after are read on, the same score as that channel's among them all.
    all_mem = rank.rank_score(tallies, ["all_mem", "mito", "er"], False, only=0)
    assert (all_mem["channel"], all_mem["channel_index"]) == ("all_mem", 0)
    assert all_mem["matches"] == next(c["matches"] for c in binary["channel_matches"] if c["channel_index"] == 0)
    assert rank.rank_score(tallies, ["all_mem", "mito", "er"], False, only=7) is None
    affinity = rank.rank_score(tallies, ["z", "y", "x"], True)
    assert (affinity["channel"], affinity["channel_index"]) == (None, None)


def test_only_a_narrow_raw_stretches_the_normalizer():
    norm = [{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}, {"name": "LambdaNormalizer", "expression": "x*2-1"}]
    assert rank.windowed(norm, 100, 140) == [dict(norm[0], min_value=100.0, max_value=140.0), norm[1]]
    assert rank.windowed(norm, 0, 200) is None
    assert rank.windowed(norm[1:], 100, 140) is None


def test_the_row_keeps_a_clearly_better_stretch_and_gives_the_threshold_and_input_window():
    norm = [{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}]
    base = {"matches": 0.6, "cutoff": 0.0}
    # Two points better is not enough: the model's own range, at its own boundary.
    close = score_row(base, {"matches": 0.62, "cutoff": 1.0}, norm, (100, 120))
    assert (close["matches"], close["window"], close["threshold"], close["input_window"]) == (0.6, None, 0.5, [0.0, 255.0])
    # Four are: the stretched raw's range, at the stretched score's cut-off as a probability.
    clear = score_row(base, {"matches": 0.64, "cutoff": 1.0}, norm, (100, 120))
    assert (clear["matches"], clear["matches_without_window"], clear["window"]) == (0.64, 0.6, [100.0, 120.0])
    assert (clear["threshold"], clear["input_window"]) == (round(1 / (1 + math.exp(-1)), 3), [100.0, 120.0])
    assert score_row(base, None, [], None)["input_window"] is None
    assert score_row(None, None, norm, None) is None
    # The steps it was read through, stretched when the stretch is kept.
    assert (close["input_norm"], clear["input_norm"]) == (norm, [dict(norm[0], min_value=100.0, max_value=120.0)])


def test_a_model_is_tried_through_its_own_normalization_and_the_sessions():
    own = SIGNED
    # The session's chain as the page keeps it, in strings: the same steps, tried once.
    same = [{"name": "MinMaxNormalizer", "min_value": "0", "max_value": "255"}, {"name": "LambdaNormalizer", "expression": "x*2-1"}]
    assert [t["from"] for t in norm_tries(own, "convention", same)] == ["convention"]
    assert [t["from"] for t in norm_tries(own, "declared", own[:1])] == ["declared", "session"]
    # An assumption comes after the session's, so it loses a tie to it.
    assert [t["from"] for t in norm_tries(own, "assumed", own[:1])] == ["session", "assumed"]
    assert norm_tries([], "convention", []) == [{"input_norm": [], "from": "none"}]
    # Each is read on the raw channel the session's chain picks (it read
    # channel 0), and that pick alone is no normalization of the session's.
    channel = [{"name": "ChannelSelector", "channel": "1"}]
    assert norm_tries(own, "declared", channel) == [{"input_norm": channel + own, "from": "declared"}]
    # The better is kept, the model's own among equals.
    assert best_try([{"matches": 0.5}, {"matches": 0.9}]) == 1
    assert best_try([{"matches": 0.7}, {"matches": 0.7}]) == 0
    assert best_try([None, None]) is None


def _volume(path, voxel, shape, chunks):
    zarr.open_group(str(path), mode="w").require_group("annotation").create_dataset(
        "s0", shape=shape, chunks=chunks, dtype="u1", fill_value=0)
    return {"zarr_path": str(path), "output_voxel_size": [voxel] * 3, "dataset_offset_nm": [voxel / 2] * 3}


@pytest.mark.parametrize("finer", [True, False], ids=["onto-a-finer-grid", "onto-a-coarser-grid"])
def test_paint_is_carried_onto_another_models_grid(tmp_path, finer):
    if finer:
        old = _volume(tmp_path / "old.zarr", 32, (4,) * 3, (4,) * 3)
        new = _volume(tmp_path / "new.zarr", 16, (8,) * 3, (4,) * 3)
        zarr.open(old["zarr_path"])["annotation/s0"][1, 1, 1] = 2
        expected = {"painted": 8, "source": 1, "conflicts": 0, "chunks": 1}
    else:
        # Chunks of 3 old voxels: new voxel 1 takes old voxels 2 and 3, in two chunks.
        old = _volume(tmp_path / "old.zarr", 16, (8,) * 3, (3,) * 3)
        new = _volume(tmp_path / "new.zarr", 32, (4,) * 3, (2,) * 3)
        labels = zarr.open(old["zarr_path"])["annotation/s0"]
        labels[2, 2, 2] = labels[3, 3, 3] = 2
        labels[6, 6, 6], labels[7, 7, 7] = 2, 1  # object against background in new voxel 3
        expected = {"painted": 1, "source": 4, "conflicts": 1, "chunks": 1}

    assert carry_paint(old, new) == expected
    carried = zarr.open(new["zarr_path"])["annotation/s0"][:]
    if finer:
        assert (carried[2:4, 2:4, 2:4] == 2).all() and carried.sum() == 16
    else:
        assert carried[1, 1, 1] == 2 and carried.sum() == 2


def _model(name):
    """A model config that declares no input normalization (ModelConfig.declared_input_norm), which ranking asks,
    and no affinity offsets or class ids (ModelConfig.declared_affinity_offsets, declared_class_ids), which the
    model advice asks."""
    return SimpleNamespace(name=name, declared_input_norm=lambda data_range=None: None,
                           declared_affinity_offsets=lambda: None, declared_class_ids=lambda: None)


def _serve_model(config=None):
    """The session with "model" (``config``, else ``_model``'s) running on http://gpu:8000."""
    session = get_session()
    session.models_config = [config or _model("model")]
    session.jobs = [SimpleNamespace(model_name="model", host="http://gpu:8000")]
    return session


@pytest.fixture
def painted(tmp_path, monkeypatch):
    """The session's volume, a 16^3 grid painted object (2) at 2..6 and
    background (1) at 10..14 on each axis, and a model "model" whose logits
    are ``painted.logits`` (or ``painted.stretched``, read with the raw
    stretched to 100..120): +4 in that object, -4 elsewhere, until a test
    sets them."""
    path = tmp_path / "vol-1.zarr"
    labels = zarr.open_group(str(path), mode="w").require_group("annotation").create_dataset(
        "s0", shape=(16,) * 3, chunks=(8,) * 3, dtype="u1", fill_value=0)
    labels[2:6, 2:6, 2:6] = 2
    labels[10:14, 10:14, 10:14] = 1
    session = get_session()
    session.dataset_path = str(tmp_path / "raw.zarr")
    session.annotation_volumes["vol-1"] = {
        "zarr_path": str(path), "corrections_dir": str(tmp_path), "model_name": "model",
        "output_voxel_size": [16] * 3, "dataset_offset_nm": [8.0] * 3,
    }
    logits = np.full((1, 16, 16, 16), -4.0, "f4")
    logits[:, 2:6, 2:6, 2:6] = 4.0
    fake = SimpleNamespace(logits=logits, stretched=None, reads=[])

    def read_prediction(host, name, volume, lo, hi, info, postprocess=(), input_norm=None):
        fake.reads.append((host, input_norm))
        stretched = any(step.get("min_value") == 100.0 for step in input_norm or [])
        out = fake.stretched if stretched and fake.stretched is not None else fake.logits
        return out[(slice(None),) + tuple(slice(a, b) for a, b in zip(lo, hi))], lo, hi

    monkeypatch.setattr(view_labels, "read_prediction", read_prediction)
    monkeypatch.setattr(rank_routes, "sync_annotation_volume_from_minio", lambda volume_id: None)
    monkeypatch.setattr(rank_routes, "fetch_model_info", lambda host: {"channels": ["nuc"], "output_class": UNBOUNDED})
    monkeypatch.setattr(rank_routes, "autodetect_output_type", lambda config, output_type, offsets: ("binary", None))
    monkeypatch.setattr(rank_routes, "_raw_window", lambda volume, boxes: None)
    return fake


@pytest.mark.parametrize("running", [True, False], ids=["read-through-its-server", "started-for-its-score"])
def test_a_model_is_scored_on_the_paint(dashboard, painted, monkeypatch, running):
    started, killed = [], []
    if running:
        _serve_model()
    else:
        def start_hosts(command, job_name, queue, **kwargs):
            job = SimpleNamespace(model_name=job_name, host="http://gpu:9000", queue=queue,
                                  kill=lambda: killed.append(job_name))
            started.append(job)
            return job

        monkeypatch.setattr("cellmap_flow.models.registry.build_model", lambda entry, name: _model(name))
        monkeypatch.setattr("cellmap_flow.serving.launch.server_command", lambda config, path, resample: "serve")
        monkeypatch.setattr("cellmap_flow.jobs.launch.start_hosts", start_hosts)

    # The queues the Finetune tab ticks, where one not running starts.
    body = dashboard.post("/api/finetune/rank/score", json={
        "name": "model", "entry": {"type": "cellmap", "folder_path": "/m", "name": "model"},
        "queue": ["gpu_a100", "gpu_rtx6000"]}).get_json()

    assert body["success"], body
    assert [job.queue for job in started] == ([] if running else [["gpu_a100", "gpu_rtx6000"]])
    assert (body["matches"], body["cutoff"], body["channel"], body["window"]) == (1, 0, "nuc", None)
    assert (body["object_voxels"], body["background_voxels"]) == (64, 64)
    assert {host for host, _ in painted.reads} == {"http://gpu:8000" if running else "http://gpu:9000"}
    assert killed == ([] if running else ["model"]) and ("note" in body) != running


def test_a_finetunes_before_and_after_are_the_rankings_score_of_each_model_as_it_is_served(dashboard, painted, monkeypatch):
    """The Training Status card's before and after (as_served): the model a
    finetune started from and the one it made, each scored on the same paint
    by the ranking's own score, through the session's input normalization
    alone, with nothing started or remembered."""
    session = _serve_model()
    session.models_config.append(_model("model_finetuned_1"))
    session.jobs.append(SimpleNamespace(model_name="model_finetuned_1", host="http://gpu:8001"))
    monkeypatch.setattr("cellmap_flow.jobs.launch.start_hosts", lambda *args, **kwargs: pytest.fail("a model was started"))
    # The model it started from finds half of the painted object (z 2..3 of 2..5).
    before = painted.logits.copy()
    before[:, 4:6] = -4.0
    after = painted.logits

    def read_prediction(host, name, volume, lo, hi, info, postprocess=(), input_norm=None):
        painted.reads.append((host, input_norm))
        out = before if name == "model" else after
        return out[(slice(None),) + tuple(slice(a, b) for a, b in zip(lo, hi))], lo, hi

    monkeypatch.setattr(view_labels, "read_prediction", read_prediction)
    ranked = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()
    session.rank_fits.clear()
    painted.reads.clear()

    scores = [dashboard.post("/api/finetune/rank/score", json={"name": name, "as_served": True, "select_channel": 0}).get_json()
              for name in ("model", "model_finetuned_1")]

    assert all(s["success"] for s in scores), scores
    # The same function as the ranking's row of that model, on the same paint.
    assert {k: scores[0][k] for k in ("objects_found", "background_right", "cutoff")} == {
        k: ranked[k] for k in ("objects_found", "background_right", "cutoff")}
    assert scores[0]["objects_found"] < scores[1]["objects_found"] == 1
    assert [(s["object_voxels"], s["background_voxels"]) for s in scores] == [(64, 64)] * 2
    # Each read as served (the session's normalization) under its two painted chunks, and nothing remembered of it.
    assert painted.reads == [("http://gpu:8000", None)] * 2 + [("http://gpu:8001", None)] * 2
    assert session.rank_fits == {}
    # A model that is not running has no score, and is not started for one.
    stopped = dashboard.post("/api/finetune/rank/score", json={"name": "gone", "as_served": True})
    assert stopped.status_code == 400 and not stopped.get_json()["success"]


def test_an_affinity_models_row_shows_what_was_scored_and_the_advice_cuts_its_objects_there(dashboard, painted, monkeypatch):
    """An affinity model's row gives its layer the sigmoid and the threshold
    fitted to the paint, as a binary model's does: its score called a
    painted pair joined above that cut-off. Its objects stay one click away:
    over the row, the model advice offers the chain into a segmentation
    without the threshold (which left the watershed 0s and 1s, and no
    objects), joining neighbours above the same cut-off."""
    from cellmap_flow.dashboard.routes import model_advice

    config = _model("model")
    config.to_dict = lambda: {"channels_names": ["aff_z", "aff_y", "aff_x"]}
    session = _serve_model(config)
    monkeypatch.setattr(rank_routes, "fetch_model_info", lambda host: {"channels": ["aff_z", "aff_y", "aff_x"], "output_class": UNBOUNDED})
    monkeypatch.setattr(rank_routes, "autodetect_output_type",
                        lambda config, output_type, offsets: ("affinities", "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"))
    # The painted pairs joined at -1 over the rest at -4: a cut-off under
    # the model's own fits them.
    painted.logits = np.repeat(np.where(painted.logits > 0, -1.0, -4.0).astype("f4"), 3, axis=0)

    body = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()

    assert body["success"], body
    assert body["channel"] is None and 0 < body["threshold"] < 0.5
    ranked = [{"name": "SigmoidPostprocessor"}, {"name": "ThresholdPostprocessor", "threshold": body["threshold"]}]
    assert body["postprocess"] == ranked

    session.set_pipeline(PipelineSpec((), ranked))
    monkeypatch.setattr(model_advice, "_fetch_probe", lambda host: {"available": True, "output_class": UNBOUNDED, "output_channels": 3})
    monkeypatch.setattr(model_advice, "raw_dtype_and_range", lambda path: ("uint8", (0.0, 255.0)))
    (advice,) = dashboard.get("/api/model_advice").get_json()["models"]
    review = advice["postprocess_review"]
    assert review["level"] == "optional"
    assert review["suggest"] == ["SigmoidPostprocessor", "DefaultPostprocessor", "AffinityPostprocessor"]
    assert review["params"]["AffinityPostprocessor"]["bias"] == body["threshold"]


@pytest.mark.parametrize("own_from", ["convention", "assumed"])
def test_a_model_is_read_through_its_own_input_normalization_when_the_session_has_none(dashboard, painted, monkeypatch,
                                                                                         own_from):
    """fly_organelles, ranked with no input normalization set, read raw 0 to
    255 and matched 51%, nucleus its best channel for paint of mitochondria.
    A model is read through what its start sets (its kind's convention, say),
    and the session's too when that is another, the better kept. A start
    sets nothing for fly_organelles' /nrs copies, which declare nothing and
    are not CellMap's by their folder; they were ranked on raw values ("Input
    none"), and are read through the model advice's assumption instead."""
    session = _serve_model()
    if own_from == "convention":
        monkeypatch.setattr("cellmap_flow.dashboard.routes.pipeline.start_input_norm",
                            lambda config, dtype, range_: (SIGNED, False))
    monkeypatch.setattr("cellmap_flow.dashboard.routes.model_advice.raw_dtype_and_range", lambda path: ("uint8", (0.0, 255.0)))
    # It sees the objects only through [-1, 1], its own steps.
    original = view_labels.read_prediction

    def read(host, name, volume, lo, hi, info, postprocess=(), input_norm=None):
        out, plo, phi = original(host, name, volume, lo, hi, info, postprocess, input_norm)
        signed = [(s["name"], s.get("expression")) for s in input_norm or []] == [
            ("MinMaxNormalizer", None), ("LambdaNormalizer", "x*2-1")]
        return (out if signed else np.full_like(out, -4.0)), plo, phi

    monkeypatch.setattr(view_labels, "read_prediction", read)

    body = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()
    assert body["success"], body
    assert (body["matches"], body["input_norm_from"]) == (1, own_from)
    assert [(s["name"], s.get("expression")) for s in body["input_norm"]] == [
        ("MinMaxNormalizer", None), ("LambdaNormalizer", "x*2-1")]
    assert all(steps == body["input_norm"] for _, steps in painted.reads), "the session's none is not tried"

    # With the session's chain as something else that sees nothing, its own
    # is still kept, and the row says what the other matched.
    session.set_pipeline(PipelineSpec([{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}], ()))
    body = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()
    assert (body["matches"], body["input_norm_from"]) == (1, own_from)
    assert body["input_norm_others"] == [{"from": "session", "matches": 0}]


def test_a_narrow_raw_is_stretched_when_that_scores_clearly_better(dashboard, painted, monkeypatch):
    session = _serve_model()
    session.set_pipeline(PipelineSpec([{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}], ()))
    monkeypatch.setattr(rank_routes, "_raw_window", lambda volume, boxes: (100.0, 120.0))
    # As normalized it sees nothing; with the raw stretched, the objects.
    painted.stretched, painted.logits = painted.logits, np.full_like(painted.logits, -4.0)

    body = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()

    assert body["success"], body
    assert (body["matches"], body["matches_without_window"], body["window"]) == (1, 0, [100.0, 120.0])
    assert (body["threshold"], body["input_window"]) == (0.5, [100.0, 120.0])
    assert painted.reads[-1][1][0] == {"name": "MinMaxNormalizer", "min_value": 100.0, "max_value": 120.0}


def test_fit_to_paint_sets_the_input_normalization_and_postprocessing_of_the_model_seeding_without_a_new_volume(dashboard, painted, monkeypatch):
    session = _serve_model()
    session.set_pipeline(PipelineSpec([{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}], ()))
    monkeypatch.setattr(rank_routes, "_raw_window", lambda volume, boxes: (100.0, 120.0))
    # The chain set, without a raw to redraw the viewer from.
    chains = []
    monkeypatch.setattr("cellmap_flow.dashboard.routes.pipeline._set_chain_and_redraw",
                        lambda spec, url: (chains.append(spec), session.set_pipeline(spec)))
    # As normalized it sees nothing; with the raw stretched, the objects at -1
    # over the rest at -4, so a cut-off under the model's own fits them.
    painted.stretched = np.where(painted.logits > 0, -1.0, -4.0).astype("f4")
    painted.logits = np.full_like(painted.logits, -4.0)
    volumes = dict(session.annotation_volumes)

    scored = dashboard.post("/api/finetune/rank/score", json={"name": "model"}).get_json()
    fitted = dashboard.post("/api/finetune/rank/input-norm", json={
        "input_norm": scored["input_norm"], "postprocess": scored["postprocess"]}).get_json()

    assert scored["success"] and fitted["success"], (scored, fitted)
    assert scored["cutoff"] < 0 and scored["threshold"] == round(1 / (1 + math.exp(-scored["cutoff"])), 3)
    assert scored["window"] == scored["input_window"] == [100.0, 120.0]
    stretched = {"name": "MinMaxNormalizer", "min_value": 100.0, "max_value": 120.0}
    assert fitted["input_norm"] == scored["input_norm"] == [stretched]
    # The sigmoid its logits need and the threshold fitted to the paint, set
    # with the normalization in one chain set.
    shown = [{"name": "SigmoidPostprocessor"}, {"name": "ThresholdPostprocessor", "threshold": scored["threshold"]}]
    assert fitted["postprocess"] == scored["postprocess"] == shown and len(chains) == 1
    assert session.pipeline_spec.to_json_data() == {"input_norm": [stretched], "postprocess": shown}
    assert session.annotation_volumes == volumes and rank_routes.session_store().session_volume()[0] == "vol-1"
    # The model advice counts the steps fitted as matching: it suggested the
    # model's own back over them, whose Apply undid the ranking. The
    # Processing tab is told the postprocessing was fitted to the paint.
    from cellmap_flow.dashboard.routes import model_advice

    monkeypatch.setattr(model_advice, "_fetch_probe", lambda host: {"available": False})
    (advice,) = dashboard.get("/api/model_advice").get_json()["models"]
    assert advice["input_norm_matches"] and advice["input_norm_fitted"]
    loaded = dashboard.get("/api/models/loaded").get_json()
    assert (loaded["postprocess_from"], loaded["postprocess_fitted"]) == ("model", True)
    # Steps the dashboard has no op for change nothing.
    for body in ({"input_norm": [{"name": "NoSuchNormalizer"}]},
                 {"input_norm": [], "postprocess": [{"name": "NoSuchPostprocessor"}]}):
        assert not dashboard.post("/api/finetune/rank/input-norm", json=body).get_json()["success"]
    assert session.pipeline_spec.to_json_data() == {"input_norm": [stretched], "postprocess": shown}


def _no_fetch(*args):
    raise AssertionError(f"fetched {args}: the ranking lists what the Models tab cached")


# The zoo's models as bioimage.io's server lists them: one cellmap-flow knows
# the training voxel size of, one whose description declares it, one with
# neither, which its server would refuse with its voxel size blank.
SHRIMP, SHARK, CHIPMUNK = ({"alias": alias, "manifest": {
    "id": alias, "name": name, "type": "model", "description": description, "tags": tags,
    "inputs": [{"axes": axes}]}} for alias, name, description, tags, axes in (
        ("impartial-shrimp", "Neuron Segmentation in EM", "Membranes in electron microscopy",
         ["electron-microscopy", "3d"], "bczyx"),
        ("affable-shark", "Nuclei", "Fluorescence nuclei", ["fluorescence"], [
            {"type": "batch"}, {"type": "space", "id": "y", "scale": 0.25, "unit": "micrometer"},
            {"type": "space", "id": "x", "scale": 0.25, "unit": "micrometer"}]),
        ("determined-chipmunk", "EM3DBoundaryEnhancer", "Boundaries in EM", ["electron-microscopy", "3d"], "bczyx")))


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """``cached.hf(models)`` and ``cached.zoo(listing)`` cache those lists as
    the Models tab's Refresh does; until then nothing is cached, and nothing
    may be fetched. The zoo's impartial-shrimp was trained at 40x4x4 nm."""
    from cellmap_flow.models import bioimage_catalog, hf_catalog

    hf_file = tmp_path / "hugging_face" / "models_cache.json"
    monkeypatch.setattr(hf_catalog, "HF_CACHE_FILE", str(hf_file))
    monkeypatch.setattr(hf_catalog, "_fetch_huggingface_models", _no_fetch)
    monkeypatch.setattr(bioimage_catalog, "BIOIMAGE_CACHE_FILE", str(tmp_path / "bioimage" / "models_cache.json"))
    monkeypatch.setattr(bioimage_catalog, "_fetch_index", _no_fetch)
    trained = {"impartial-shrimp": {"voxel_size": [40, 4, 4], "trained_on": "CREMI", "confidence": "high", "source": "paper"}}
    monkeypatch.setattr(bioimage_catalog, "trained_at",
                        lambda model: trained.get(model if isinstance(model, str) else model.get("key")))

    def hf(models):
        hf_file.parent.mkdir()
        hf_file.write_text(json.dumps(models))

    def zoo(listing):
        with monkeypatch.context() as fetching:
            fetching.setattr(bioimage_catalog, "_fetch_index", lambda url: listing)
            bioimage_catalog.refresh_bioimage_models()

    return SimpleNamespace(hf=hf, zoo=zoo)


def test_the_candidates_are_the_models_tabs_in_its_groups_from_the_lists_it_cached(dashboard, painted, cached):
    from cellmap_flow.models.configs.cellpose import CellposeModelConfig

    session = _serve_model()
    # Cellpose predicts flows, which the ranking does not score.
    session.models_config.append(CellposeModelConfig(voxel_size=8, name="cells"))
    session.model_catalog = {"mito": {"mito_16nm": "/models/mito"}}

    # Nothing cached: nothing is fetched, and the answer says so.
    body = dashboard.get("/api/finetune/rank/candidates").get_json()
    assert [c["name"] for c in body["candidates"]] == ["model", "mito_16nm"]
    assert (body["hf_cached"], body["zoo_cached"]) == (False, False)

    copy = {"formats": ["TorchScript", "torch.export"], "finetune_modes": ["lora", "full"], "size_mb": 56.0,
            "browser_copy": "cellmap/onnx-web-models/setup_56", "variants": [{"variant": "fp32", "file_mb": 42.91}]}
    cached.hf({"org/nuc-model": {"channels_names": ["nuc"], "output_voxel_size": [8, 8, 8], **copy},
               # A 2D export: its metadata says spatial_dims 3, its input is one slice deep.
               "org/mito-2d": {"spatial_dims": 3, "input_shape": [1, 556, 556]},
               # A 3D export whose input shape has batch and channel first.
               "org/fly": {"spatial_dims": 3, "input_shape": [1, 1, 178, 178, 178]}})
    cached.zoo([SHRIMP, SHARK, CHIPMUNK])
    body = dashboard.get("/api/finetune/rank/candidates").get_json()

    assert body["volume"] == {"id": "vol-1", "model_name": "model", "painted_chunks": 2}
    assert (body["hf_cached"], body["zoo_cached"]) == (True, True)
    rows = {c["name"]: c for c in body["candidates"]}
    assert [(n, c["group"], c["ticked"], c["volume_model"]) for n, c in rows.items()] == [
        ("model", "Running", True, True), ("mito_16nm", "mito", False, False),
        ("nuc_model", "Hugging Face", False, False), ("mito_2d", "Hugging Face", False, False),
        ("fly", "Hugging Face", False, False), ("impartial_shrimp", "BioImage Zoo", False, False), ("affable_shark", "BioImage Zoo", False, False),
        ("determined_chipmunk", "BioImage Zoo", False, False)]
    # Its dims are what the filter's "2d" finds; the zoo's EM tag what its "EM only" does.
    assert [(rows[n]["dims"], rows[n]["em"]) for n in ("mito_2d", "fly", "nuc_model", "impartial_shrimp", "affable_shark")] == [
        (2, True), (3, True), (None, True), (3, True), (2, False)]
    assert rows["mito_16nm"]["entry"] == {"type": "cellmap", "folder_path": "/models/mito", "name": "mito_16nm"}
    assert rows["nuc_model"]["entry"] == {"type": "huggingface", "repo": "org/nuc-model", "name": "nuc_model"}
    # What its row shows of it, as the Models tab's list cached it.
    assert {key: rows["nuc_model"][key] for key in copy} == copy
    # The Models tab's list names it as it is ranked and run, and says the
    # same of what it finds: one model reads the same on both tabs.
    from cellmap_flow.dashboard.routes.models import _listed
    from cellmap_flow.models.hf_catalog import cached_huggingface_models

    said = {"name": "nuc_model", "channels": ["nuc"], "output_type": "binary", "voxel_size_nm": [8, 8, 8]}
    listed = _listed(cached_huggingface_models())["org/nuc-model"]
    assert {key: listed[key] for key in said} == {key: rows["nuc_model"][key] for key in said} == said
    # Each zoo model with the entry the Models tab's Submit starts it from,
    # its voxel size blank: the one it was trained at, or its description's
    # left to its server; with neither, none, and why.
    assert rows["impartial_shrimp"]["entry"] == {
        "type": "bioimage", "model": "impartial-shrimp", "voxel_size": [40, 4, 4], "name": "impartial_shrimp"}
    assert rows["affable_shark"]["entry"] == {"type": "bioimage", "model": "affable-shark", "name": "affable_shark"}
    assert "entry" not in rows["determined_chipmunk"] and rows["determined_chipmunk"]["needs"] == ["voxel_size"]


def test_a_model_listed_twice_is_the_copy_that_finetunes_in_more_ways(dashboard, painted, cached, monkeypatch):
    """fly_organelles' copies under /nrs/cellmap/models/saalfeldlab have no
    model.pt2 and train in full alone; their Hugging Face copies take LoRA
    too. The ranking showed the catalog's, and Use this model started it."""
    from cellmap_flow.models import hf_catalog

    session = _serve_model()
    session.model_catalog = {"saalfeldlab": {"fly_organelles_run08_438000": "/nrs/fly08", "setup_16": "/nrs/setup16"}}
    monkeypatch.setattr(hf_catalog, "folder_facts", lambda folder: {"formats": ["TorchScript"], "finetune_modes": ["full"]})
    cached.hf({"cellmap/fly_organelles_run08_438000": {"formats": ["TorchScript", "torch.export"], "finetune_modes": ["lora", "full"]},
               "cellmap/setup_16": {"formats": ["TorchScript"], "finetune_modes": ["full"]}})
    rows = {c["name"]: c for c in dashboard.get("/api/finetune/rank/candidates").get_json()["candidates"]}

    fly = rows["fly_organelles_run08_438000"]
    assert (fly["group"], fly["finetune_modes"]) == ("Hugging Face", ["lora", "full"])
    assert fly["entry"] == {"type": "huggingface", "repo": "cellmap/fly_organelles_run08_438000", "name": "fly_organelles_run08_438000"}
    # A copy that finetunes in no more ways leaves the first listed.
    assert rows["setup_16"]["entry"] == {"type": "cellmap", "folder_path": "/nrs/setup16", "name": "setup_16"}


def test_a_zoo_model_listed_is_scored_served_from_its_own_environment(dashboard, painted, cached, monkeypatch, tmp_path):
    from tests.utils.test_bioimage_zoo import MANIFEST
    from tests.utils.test_cellpose_list import pixi_manifest, served_entry

    manifest = pixi_manifest(tmp_path, monkeypatch, MANIFEST)
    monkeypatch.setenv("CELLMAP_FLOW_ENVS_FILE", str(tmp_path / "no-aliases.yaml"))
    commands, killed = [], []

    def start_hosts(command, job_name, **kwargs):
        commands.append(command)
        return SimpleNamespace(model_name=job_name, host="http://gpu:9000", kill=lambda: killed.append(job_name))

    monkeypatch.setattr("cellmap_flow.jobs.launch.start_hosts", start_hosts)
    cached.zoo([SHRIMP])
    (row,) = [c for c in dashboard.get("/api/finetune/rank/candidates").get_json()["candidates"]
              if c["group"] == "BioImage Zoo"]

    body = dashboard.post("/api/finetune/rank/score", json={"name": row["name"], "entry": row["entry"]}).get_json()

    assert body["success"], body
    (command,) = commands
    argv, entry = served_entry(command)
    assert argv[:7] == ["/opt/pixi", "run", "--frozen", "--manifest-path", str(manifest), "-e", "bioimageio"]
    assert entry == row["entry"] and killed == ["impartial_shrimp"]


def test_a_model_added_by_reference_is_resolved_as_add_a_model_resolves_it_and_listed_after(dashboard, painted, tmp_path):
    from tests.utils.onnx_helpers import HEAD

    ref = str(tmp_path / "plain.onnx")
    shutil.copy(HEAD, ref)

    # An ONNX model without its manifest says no voxel size: it is asked for,
    # and nothing is added.
    refused = dashboard.post("/api/finetune/rank/add", json={"ref": ref})
    assert refused.status_code == 400 and refused.get_json()["needs"] == ["input_voxel_size"]
    listed = dashboard.get("/api/finetune/rank/candidates").get_json()["candidates"]
    assert "plain" not in {c["name"] for c in listed}

    added = dashboard.post("/api/finetune/rank/add", json={"ref": ref, "voxel_size": "8"}).get_json()

    assert added["success"], added
    candidate = added["candidate"]
    assert (candidate["name"], candidate["group"], candidate["ticked"], candidate["served"]) == ("plain", "Added", True, False)
    assert candidate["entry"] == {"type": "onnx", "path": ref, "input_voxel_size": [8, 8, 8], "name": "plain"}
    listed = dashboard.get("/api/finetune/rank/candidates").get_json()["candidates"]
    assert [c for c in listed if c["name"] == "plain"] == [candidate]
    # A Cellpose model predicts flows, which the ranking does not score.
    assert dashboard.post("/api/finetune/rank/add", json={"ref": "cpsam", "voxel_size": "8"}).status_code == 400


def test_use_this_model_starts_it_and_carries_the_paint_to_a_volume_of_its_own(dashboard, painted, monkeypatch, viewer, tmp_path):
    from cellmap_flow.dashboard.routes.finetune import annotation_core
    from cellmap_flow.dashboard.routes.finetune.overlay import add_annotation_layer
    from cellmap_flow.dashboard.services import launch
    from cellmap_flow.models import geometry_cache

    session, launched = get_session(), []
    session.set_pipeline(PipelineSpec([{"name": "MinMaxNormalizer", "min_value": 0, "max_value": 255}], ()))
    add_annotation_layer(viewer, "annotation_vol-1", "http://minio/vol-1.zarr/annotation")

    def make_volume(name, config, geometry, corrections_dir):
        session.annotation_volumes["vol-2"] = dict(_volume(tmp_path / "vol-2.zarr", 32, (8,) * 3, (4,) * 3),
                                                   model_name=name, corrections_dir=corrections_dir)
        return "vol-2", str(tmp_path / "vol-2.zarr"), "http://minio/vol-2.zarr", None

    monkeypatch.setattr(annotation_core, "make_volume", make_volume)
    monkeypatch.setattr(annotation_core, "ensure_minio_serving", lambda *a, **k: None)
    # Its server answers with its sizes once it is up, the second time it is
    # asked; the model is never built in the dashboard for them (it died
    # doing that for jrc_mus-livers).
    answers = iter([None, {"read_shape": 1}])
    monkeypatch.setattr(geometry_cache, "model_geometry_config", lambda name: next(answers))
    monkeypatch.setattr(geometry_cache, "load_cached_geometry", lambda config: None)
    monkeypatch.setattr(geometry_cache, "build_here", lambda config: pytest.fail("built in the dashboard"))
    monkeypatch.setattr(rank_routes.time, "sleep", lambda seconds: None)
    # The chain set and the channel shown when the model is started, without a raw to redraw the viewer from;
    # its start goes on until its server answers.
    monkeypatch.setattr(launch, "_launch", lambda name, target, *args, daemon=False: launched.append(
        (name, session.pipeline_spec.to_json_data(), session.shown_channel(name))))
    monkeypatch.setattr(launch, "launching", lambda name: name == "mito_16nm")
    # The redraw a chain set makes, and the channel the layers it builds open on.
    redrawn = []
    monkeypatch.setattr("cellmap_flow.dashboard.routes.pipeline._set_chain_and_redraw",
                        lambda spec, url: (session.set_pipeline(spec), redrawn.append(session.shown_channel("mito_16nm"))))
    monkeypatch.setattr("cellmap_flow.models.registry.build_model", lambda entry, name: _model(name))

    stretched, sigmoid = {"name": "MinMaxNormalizer", "min_value": 100.0, "max_value": 120.0}, {"name": "SigmoidPostprocessor"}
    body = dashboard.post("/api/finetune/rank/use", json={
        "name": "mito_16nm", "input_norm": [stretched], "postprocess": [sigmoid], "select_channel": 2,
        "entry": {"type": "cellmap", "folder_path": "/models/mito", "name": "mito_16nm"}}).get_json()

    assert body["success"], body
    assert (body["volume_id"], body["from_volume"]) == ("vol-2", "vol-1")
    assert (body["input_norm"], body["postprocess"]) == ([stretched], [sigmoid])
    # 4^3 object and 4^3 background voxels of 16 nm, 2^3 each at 32 nm.
    assert (body["painted_voxels"], body["source_voxels"], body["conflicts"]) == (16, 128, 0)
    # Served through both, its layer opening on the channel the paint matched
    # (not Neuroglancer's middle one, until the page's pick arrived).
    assert launched == [("mito_16nm", {"input_norm": [stretched], "postprocess": [sigmoid]}, 2)]
    # The channel was picked before the chain's redraw, which rebuilds the
    # layer of a model running already.
    assert redrawn == [2]
    assert [c.name for c in session.models_config][-1] == "mito_16nm"
    assert [layer.name for layer in viewer.state.layers] == ["annotation_vol-2"]


def test_the_postprocessing_a_models_layer_needs_to_show_a_good_prediction():
    """A model's layer shows a good prediction through the sigmoid its
    output needs and, from the ranking, the threshold fitted to the paint:
    logits get both (an affinity model's logits the sigmoid too, which
    they were not given), an output that has a sigmoid loses a second one,
    and a chain of the user's, a watershed, is left as it is."""
    sigmoid = {"name": "SigmoidPostprocessor"}

    def threshold(t):
        return {"name": "ThresholdPostprocessor", "threshold": t}

    assert needed_postprocess("unbounded", [], 0.731) == [sigmoid, threshold(0.731)]
    assert needed_postprocess("unbounded", [threshold(0.0)], 0.731) == [sigmoid, threshold(0.731)]
    assert needed_postprocess("unbounded", []) == [sigmoid]
    assert needed_postprocess("unbounded", [threshold(0.0)]) is None
    assert needed_postprocess("unit", [sigmoid, threshold(0.5)]) == [threshold(0.5)]
    assert needed_postprocess("signed_unit", [sigmoid], 0.75) == [threshold(0.5)]
    assert needed_postprocess("unit", [threshold(0.5)], 0.5) is None
    watershed = [sigmoid, {"name": "DefaultPostprocessor"}, {"name": "AffinityPostprocessor"}]
    assert needed_postprocess("unbounded", watershed, 0.731) is None
    assert needed_postprocess("unit", watershed) == watershed[1:]


@pytest.mark.parametrize("start", [pytest.param("falls back", id="waits-while-its-job-falls-back-through-the-queues"),
                                   pytest.param("fails", id="gives-up-when-its-start-fails")])
def test_use_this_model_waits_for_the_models_start_not_three_minutes(monkeypatch, start):
    """setup_54_2d's job sat 180 s on gpu_h100 and fell back to gpu_h200 at
    the second Use this model gave up waiting for its sizes. Here its start
    falls back for 400 s and then answers, or fails at 100 s."""
    from cellmap_flow.dashboard.services import launch
    from cellmap_flow.models import geometry_cache

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(rank_routes, "time", SimpleNamespace(time=lambda: clock.now,
                                                             sleep=lambda s: setattr(clock, "now", clock.now + s)))
    sizes = SimpleNamespace(read_shape=[16, 8896, 8896])
    monkeypatch.setattr(geometry_cache, "known_geometry",
                        lambda name, config: sizes if start == "falls back" and clock.now >= 400 else None)
    monkeypatch.setattr(launch, "launching", lambda name: clock.now < (400 if start == "falls back" else 100))
    monkeypatch.setattr(launch, "running_names", lambda: {"setup_54_2d"} if launch.launching("setup_54_2d") else set())
    monkeypatch.setattr(launch, "start_error", lambda name: "No GPU queue accepted setup_54_2d")

    if start == "falls back":
        assert rank_routes._served_geometry("setup_54_2d", None) is sizes
    else:
        with pytest.raises(RuntimeError, match="No GPU queue accepted"):
            rank_routes._served_geometry("setup_54_2d", None)
        assert clock.now < rank_routes.SERVER_WAIT_SECONDS, "not after waiting out the 3 minutes"


def test_the_channel_picked_is_shown_now_and_by_the_layers_of_the_model_and_its_finetunes_built_after(
        dashboard, viewer, monkeypatch, make_job):
    """fly_organelles' layer opened on all_mem, the first of its eight
    channels, while the paint and the training were for mito."""
    from cellmap_flow.dashboard import finetune_layers
    from cellmap_flow.dashboard.routes.finetune import channel as channel_routes
    from cellmap_flow.viewer.layers import prediction_layer

    info = {"output_channels": 8, "has_channel": True,
            "channels": ["all_mem", "organelle", "mito", "er", "nucleus", "pm", "vs", "ld"]}
    monkeypatch.setattr(channel_routes, "fetch_model_info", lambda host: info)
    monkeypatch.setattr(finetune_layers, "fetch_model_info", lambda host: info)
    session = get_session()
    session.jobs = [SimpleNamespace(model_name="m", host="http://gpu:8000")]
    with viewer.txn() as s:
        s.layers["m"] = prediction_layer("m", "http://gpu:8000", "blob", dataset_path=None, postprocess=[], info=info)

    def position(name):
        return viewer.state.layers[name].to_json().get("localPosition")

    body = dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": 2}).get_json()
    assert body == {"success": True, "shown": True} and position("m") == [2]
    # A threshold (Use this model's) makes its channels labels: the
    # segmentation layer opens on the pick too, and moves to the next.
    from cellmap_flow.post.postprocessors import ThresholdPostprocessor

    layer = prediction_layer("m", "http://gpu:8000", "blob", dataset_path=None, postprocess=[ThresholdPostprocessor()], info=info,
                             channel=get_session().shown_channel("m"))
    assert (layer.type, layer.to_json().get("localPosition")) == ("segmentation", [2])
    with viewer.txn() as s:
        s.layers["m"] = layer
    assert dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": 1}).get_json()["shown"]
    assert position("m") == [1]
    dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": 2})
    # A finetune of it opens on the same channel.
    finetune_layers.add_finetuned_layer(make_job(inference_server_url="http://gpu:9000"), "m_finetuned_1")
    assert position("m_finetuned_1") == [2]
    # Another pick for it moves its running finetune's layer at once too, as the browser's does.
    session.jobs = [*session.jobs, SimpleNamespace(model_name="m_finetuned_1", host="http://gpu:9000")]
    dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": 3})
    assert position("m_finetuned_1") == [3]
    # A pick forgotten is not shown again; a channel that is no index is refused.
    assert dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": None}).get_json() == {
        "success": True, "shown": False}
    assert session.shown_channel("m_finetuned_1") is None
    assert dashboard.post("/api/finetune/channel", json={"model_name": "m", "select_channel": "mito"}).status_code == 400
