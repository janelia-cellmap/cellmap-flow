"""The inference server (serving.chunkmirage_server): the rules behind what each layer URL is served.

chunkmirage reads the raw data around each chunk, caches, queues chunks for
the device and serves the zarr. cellmap-flow adds the model on the layer's
own chain, the chunk grid and the dashboard's routes, which these test. A
served chunk is checked against ``Inferencer.process_chunk`` on the chunk's
region, the computation a blockwise worker does for a block.
"""

import json
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from funlib.geometry import Roi
from starlette.testclient import TestClient

from cellmap_flow.io.raw import RawInput, open_raw
from cellmap_flow.models.models_config import ScriptModelConfig
from cellmap_flow.norm.input_normalize import LambdaNormalizer
from cellmap_flow.pipeline_spec import PipelineSpec
from cellmap_flow.post.postprocessors import (
    LabelPostprocessor,
    MortonSegmentationRelabeling,
    PostProcessor,
    SimpleBlockwiseMerger,
    ThresholdPostprocessor,
)
from cellmap_flow.process_chain import process_chain
from cellmap_flow.serving import chunkmirage_ops
from cellmap_flow.serving.chunkmirage_ops import chunk_roi
from cellmap_flow.serving.chunkmirage_server import ChunkmirageServer
from cellmap_flow.serving.protocol import ARGS_KEY, DATASET_CONTROL_PATH, FORMAT
from cellmap_flow.serving.restart_token import TOKEN_HEADER
from tests.utils.serving_helpers import (
    COARSER_MODEL,
    IDENTITY_MODEL,
    SERVED_CASES,
    get_json,
    layer,
    read_chunk,
    write_raw,
    write_script,
)


def _server(path, script, **kwargs):
    """A server for the script model over the data at ``path``, and a client on it."""
    server = ChunkmirageServer(path, ScriptModelConfig(script_path=script), **kwargs)
    return server, TestClient(server.app)


def _computed(server, index, posts=(), norms=()):
    """Chunk ``index`` computed outside chunkmirage: the server's Inferencer on
    the chunk's region, read from the level the server reads, through the
    chain -- what a blockwise worker writes for the block."""
    served = server.served
    roi = chunk_roi(index, served.block, served.output_voxel_size, served.origin)
    out = server.inferencer.process_chunk(
        RawInput(server.raw), roi, input_norms=list(norms), postprocess=list(posts), grid_origin=served.origin
    )
    return out[None] if served.has_channel and out.ndim == 3 else out


# --- the voxels ----------------------------------------------------------------

CHAINS = [(case, chain) for case, (_, _, chains, _) in SERVED_CASES.items() for chain in ["plain", *chains]]


@pytest.mark.parametrize("case, chain", [pytest.param(case, chain, id=f"{case}-{chain}") for case, chain in CHAINS])
def test_each_model_and_chain_serves_the_models_output_for_the_chunks_region(tmp_path, raw_zarr, ome_pyramid,
                                                                             case, chain):
    """The identity, a model without a channel axis, one writing coarser
    voxels than it reads, one with context, and a level read as if it were at
    the model's voxel size; each plain and through a chain."""
    script, raw, chains, index = SERVED_CASES[case]
    server, client = _server(raw(SimpleNamespace(raw_zarr=raw_zarr, ome_pyramid=ome_pyramid)),
                             write_script(tmp_path, script))
    posts = chains.get(chain, [])

    got = read_chunk(client, layer(posts=posts), index)
    expected = _computed(server, index, posts)

    assert got.dtype == expected.dtype and got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)


def test_a_chunk_the_data_ends_in_is_computed_whole_and_cropped(tmp_path):
    """10 voxels in 4-voxel chunks: the last chunk holds 2, but the model
    still gets the 4 (and its context) it always did."""
    data = (np.arange(10**3) % 251).astype(np.uint8).reshape((10,) * 3)
    crop = SERVED_CASES["corner_at_-4nm"][0]
    server, client = _server(write_raw(tmp_path, data), write_script(tmp_path, crop))

    got = read_chunk(client, layer(), (2, 2, 1))

    assert got.shape == (1, 2, 2, 4)
    np.testing.assert_array_equal(got, _computed(server, (2, 2, 1))[:, :2, :2, :4])


# Each output voxel the mean of the model's whole input, as a model attending
# over all of it depends on all of it: two of its blocks disagree where they
# meet. 16^3 in and out, served in 8^3 chunks with 4 voxels of overlap a side.
WINDOW_MEAN_MODEL = """
input_voxel_size = Coordinate(8, 8, 8)
output_voxel_size = Coordinate(8, 8, 8)
read_shape = Coordinate(16, 16, 16) * input_voxel_size
write_shape = read_shape
output_channels = 1
block_shape = np.array((16, 16, 16, 1))
overlap = 4
block_phase = "$phase"
blend = "$blend"
calls = []


class WindowMean(torch.nn.Module):
    def forward(self, x):
        calls.append(tuple(x.shape[-3:]))
        return x.mean(dim=(2, 3, 4), keepdim=True).expand_as(x)


model = WindowMean()
"""


@pytest.mark.parametrize("phase, blend", [("centred", "tent"), ("corner", "tent"), ("corner", "ramp")])
def test_a_model_with_an_overlap_is_served_as_the_blend_of_its_overlapping_blocks(tmp_path, phase, blend):
    """Data rising 5 a voxel along x: an 8-voxel chunk computed alone would
    step by 40 at every face. Served with an overlap, each 16^3 block is run
    once, and two chunks side by side rise without a step half that size
    anywhere, their face included. (The tent leaves 1 / (overlap + 1) of a
    step where a block's overlap ends: a third of 40 with this overlap of 4,
    a 65th with a model's 64.)"""
    from chunkmirage.ops import Op

    if phase != "centred" and not hasattr(Op, "block_phase"):
        pytest.skip("this chunkmirage has no block_phase")
    data = np.broadcast_to((np.arange(48) * 5).astype(np.uint8), (24, 24, 48)).copy()
    script = WINDOW_MEAN_MODEL.replace("$phase", phase).replace("$blend", blend)
    server, client = _server(write_raw(tmp_path, data), write_script(tmp_path, script))
    calls = server.inferencer.model_config.config.calls

    both = np.concatenate([read_chunk(client, layer(), (1, 1, x))[0] for x in (2, 3)], axis=-1).astype(float)
    runs = len(calls)
    read_chunk(client, layer(), (1, 1, 2))

    assert server.served.block == (8, 8, 8)
    assert set(calls) == {(16, 16, 16)} and len(calls) == runs
    assert np.abs(np.diff(both, axis=-1)).max() < 20


def test_an_overlap_models_cache_is_held_to_half_the_memory_the_job_may_use(monkeypatch):
    """512 blocks of 12 float32 channels of 256^3 would be 412 GB: on a job
    allowed 160 GB the cache is 80 GB, and with room to spare all 512."""
    from cellmap_flow.models.geometry import ModelGeometry
    from cellmap_flow.serving import chunkmirage_server

    geometry = ModelGeometry((8, 8, 8), (8, 8, 8), (2048,) * 3, (2048,) * 3, 12, overlap=64)
    monkeypatch.setattr(chunkmirage_server, "memory_limit_bytes", lambda: 160 * 10**9)
    assert chunkmirage_server.prediction_cache_bytes(geometry, np.float32) == 80 * 10**9
    monkeypatch.setattr(chunkmirage_server, "memory_limit_bytes", lambda: 10**13)
    assert chunkmirage_server.prediction_cache_bytes(geometry, np.uint8) == 512 * 12 * 256**3


def test_the_memory_a_server_may_use_is_what_lsf_gave_its_job(monkeypatch):
    """Janelia's LSF kills a job past its memory but leaves the job's cgroup
    unlimited, so the cgroup alone said the node's 2 TB: an overlapping
    model's server sized a 103 GB cache in a 61 GB job and was killed
    (TERM_MEMLIMIT)."""
    from cellmap_flow.models.geometry import ModelGeometry
    from cellmap_flow.serving import chunkmirage_server

    monkeypatch.setattr(chunkmirage_server, "_cgroup_memory_limit_bytes", lambda: None)
    monkeypatch.delenv("LSB_SUB_RES_REQ", raising=False)
    monkeypatch.setenv(
        "LSB_EFFECTIVE_RSRCREQ",
        "select[((ngpus>0)) && (type == local)] order[-slots] rusage[mem=61440.00,ngpus_physical=1.00] span[hosts=1]",
    )
    assert chunkmirage_server.memory_limit_bytes() == 61440 << 20

    geometry = ModelGeometry((8, 8, 8), (8, 8, 8), (2048,) * 3, (2048,) * 3, 12, overlap=64)
    assert chunkmirage_server.prediction_cache_bytes(geometry, np.uint8) == (61440 << 20) // 2


def test_a_server_on_a_chunkmirage_without_block_phase_refuses_a_model_declaring_one(tmp_path, monkeypatch):
    """An environment not installed again since cellmap-flow took chunkmirage
    0.1.0a7 still has an older one, which ignores an op's block_phase and
    blend: the model's blocks were laid centred and weighted by the tent,
    silently. A model declaring neither is still served there."""
    from cellmap_flow.serving import chunkmirage_server

    class OldOp:  # an Op with an overlap and no block_phase or blend, as 0.1.0a5's
        overlap = 0

    monkeypatch.setattr(chunkmirage_server, "Op", OldOp)
    raw = write_raw(tmp_path, np.zeros((24, 24, 48), dtype=np.uint8))
    for phase, blend in [("corner", "tent"), ("centred", "ramp")]:
        script = WINDOW_MEAN_MODEL.replace("$phase", phase).replace("$blend", blend)
        with pytest.raises(ValueError, match="chunkmirage"):
            _server(raw, write_script(tmp_path, script))
    # The op itself is the installed chunkmirage's, so only the refusal is
    # tried on the old one: the defaults pass it.
    default = WINDOW_MEAN_MODEL.replace("$phase", "centred").replace("$blend", "tent")
    server, _ = _server(raw, write_script(tmp_path, default))
    assert server.served.block == (8, 8, 8)


def test_the_served_array_covers_the_data_rounded_up_and_its_chunks_start_at_the_raw_corner(tmp_path, ome_pyramid):
    """11 voxels of 8 nm from -4 nm (Janelia's corner, which OME metadata
    carries; a legacy offset is snapped onto the voxel grid) end at 84 nm:
    5.5 voxels of 16 nm, so 6. Chunk (1, 1, 1) of 4 output voxels starts
    64 nm from the corner and holds the 2 voxels inside the data."""
    server, client = _server(ome_pyramid(((8.0, 0.0),), shape=(11, 11, 11)), write_script(tmp_path, COARSER_MODEL))

    assert get_json(client, f"/{layer()}/{FORMAT}/s0/.zarray")["shape"] == [2, 6, 6, 6]
    assert chunk_roi((1, 1, 1), server.served.block, (16, 16, 16), server.served.origin) == Roi(
        (60,) * 3, (64,) * 3
    )
    assert read_chunk(client, layer(), (1, 1, 1)).shape == (2, 2, 2, 2)


def test_a_data_path_with_dot_dot_in_it_is_served(tmp_path):
    """``serve -d ../data.zarr/raw``: tensorstore refuses ".." in a path, which
    the reader resolves before handing it over; the server did not, and failed
    to start on a path the reader had just opened."""
    write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8))
    path = os.path.join(str(tmp_path), "raw.zarr", os.pardir, "raw.zarr", "raw")
    _, client = _server(path, write_script(tmp_path, IDENTITY_MODEL))
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 10)


OWN_PROCESS_CHUNK = """
input_voxel_size = Coordinate(8, 8, 8)
output_voxel_size = Coordinate(8, 8, 8)
read_shape = Coordinate(6, 6, 6) * input_voxel_size
write_shape = Coordinate(4, 4, 4) * output_voxel_size
output_channels = 2
block_shape = np.array((4, 4, 4, 2))


class Crop(torch.nn.Module):  # the shapes the warmup checks; process_chunk is what serves
    def forward(self, x):
        return x[:, :, 1:-1, 1:-1, 1:-1].repeat(1, 2, 1, 1, 1)


model = Crop()


def process_chunk(idi, roi):
    context = (read_shape - write_shape) / 2
    data = idi.to_ndarray_ts(roi.grow(context, context)).astype(np.float32)
    inner = data[1:-1, 1:-1, 1:-1]
    # The neighbour on each side too, so a read in the wrong place shows.
    return np.stack([inner, data[2:, :-2, 1:-1] - data[:-2, 2:, 1:-1]])
"""


def test_a_config_reading_its_own_input_reads_the_same_voxels(tmp_path):
    """Cellpose, the BioImage zoo and model scripts read their input
    themselves, from the chunk grown by their context: the block chunkmirage
    read for the chunk (chunkmirage_ops.BlockInput) gives them the voxels a
    RawInput does."""
    server, client = _server(write_raw(tmp_path, (np.arange(12**3) % 251).astype(np.uint8).reshape((12,) * 3)),
                             write_script(tmp_path, OWN_PROCESS_CHUNK))
    for index in [(0, 0, 0), (1, 2, 0), (2, 2, 2)]:
        np.testing.assert_array_equal(read_chunk(client, layer(), index), _computed(server, index))


def test_ids_that_depend_on_the_chunk_are_keyed_on_its_index_on_the_served_grid(tmp_path):
    """Morton keys each chunk's ids on its index on the served grid, which
    starts at the data's corner, as blockwise keys them (test_blockwise_processor)."""
    data = np.zeros((16,) * 3, np.uint8)
    data[1:3, 1:3, 1:3] = data[9:12, 5:7, 13:15] = 200
    server, client = _server(write_raw(tmp_path, data), write_script(tmp_path, IDENTITY_MODEL))
    posts = [ThresholdPostprocessor(threshold=100), LabelPostprocessor(), MortonSegmentationRelabeling()]
    for index in [(0, 0, 0), (2, 1, 3)]:
        got = read_chunk(client, layer(posts=posts), index)
        assert got.dtype == np.uint64 and got.max() > 0
        np.testing.assert_array_equal(got, _computed(server, index, posts))


# --- each layer's chain ---------------------------------------------------------


class Plus(PostProcessor):
    def _process(self, data):
        return data + 1


def test_each_layer_is_served_with_the_chain_in_its_own_url(tmp_path):
    """Two layers on one server (two tabs, or the old URL still loading after
    a Submit) each get their own normalization and dtype, and nothing of
    theirs leaks into the process's chain; a URL without a chain (in-process
    callers, --server-check) gets the process's."""
    chain = process_chain()
    chain.input_norms, chain.postprocess = [], [Plus()]  # the process's own chain
    server, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL))
    doubled, tripled = layer([LambdaNormalizer("x * 2")]), layer([LambdaNormalizer("x * 3")])
    thresholded = layer(posts=[ThresholdPostprocessor(threshold=0.5)])
    for name in ("plain", doubled, tripled, thresholded):  # each resolved in turn
        get_json(client, f"/{name}/{FORMAT}/.zattrs")

    assert np.all(read_chunk(client, doubled, (0, 0, 0)) == 20)
    assert np.all(read_chunk(client, tripled, (0, 0, 0)) == 30)
    assert get_json(client, f"/{thresholded}/{FORMAT}/s0/.zarray")["dtype"] == "|u1"
    assert np.all(read_chunk(client, thresholded, (0, 0, 0)) == 1)
    assert np.all(read_chunk(client, "plain", (0, 0, 0)) == 11)
    assert chain.input_norms == [] and [type(p) for p in chain.postprocess] == [Plus], "nothing leaks into it"


def test_a_step_that_holds_pythons_lock_is_computed_in_worker_processes(monkeypatch):
    """The affinity watershed keeps Python's lock, so a server's threads ran
    it one chunk at a time. With workers its chunks are computed in other
    processes, each the chunk the server's own process computes, ids and
    all; with none, in the server's own."""
    from cellmap_flow.serving import post_pool

    step = {"name": "AffinityPostprocessor", "bias": 0.5, "neighborhood": "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"}
    post = PipelineSpec((), (step,)).build()[1][0]
    assert post.separate_process
    affinities = np.zeros((3, 8, 8, 8), np.float32)
    affinities[:, 1:4, 1:4, 1:4] = affinities[:, 5:7, 5:7, 5:7] = 0.9
    kwargs = {"chunk_corner": (1, 2, 3), "chunk_num_voxels": 512}
    here = post(affinities, **kwargs)
    assert len(np.unique(here)) > 2  # objects, and background

    monkeypatch.setattr(post_pool, "_executor", None)
    monkeypatch.setenv(post_pool.WORKERS_ENV, "2")
    # A step defined outside cellmap_flow (a plugin's; here this file's) is
    # one no worker could build: it is computed here, and starts none.
    post_pool.warm({"name": "Plus"})
    assert np.all(post_pool.run({"name": "Plus"}, Plus(), np.zeros(3)) == 1)
    assert post_pool._executor is None
    try:
        np.testing.assert_array_equal(post_pool.run(step, post, affinities, **kwargs), here)
        assert post_pool._executor is not None
    finally:
        post_pool._executor.shutdown()
    monkeypatch.setattr(post_pool, "_executor", None)
    monkeypatch.setenv(post_pool.WORKERS_ENV, "0")
    np.testing.assert_array_equal(post_pool.run(step, post, affinities, **kwargs), here)
    assert post_pool._executor is None


def test_an_affinity_layer_is_served_through_the_workers_queue(tmp_path):
    """A step that runs in the workers is an op with slots, so its chunks
    wait in chunkmirage's queue, where one nobody waits for any more is
    dropped; the layer is served as any other."""
    from cellmap_flow.post.postprocessors import AffinityPostprocessor

    server, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL))
    name = layer(posts=[AffinityPostprocessor(bias=0.5, neighborhood="[[1, 0, 0]]")])
    (op,) = chunkmirage_ops.layer_ops(server.served.name, [], [{"name": "AffinityPostprocessor"}])[1:2]
    assert isinstance(op, chunkmirage_ops.WorkerPostprocessOp) and op.slots >= 1

    assert get_json(client, f"/{name}/{FORMAT}/s0/.zarray")["dtype"] == "<u8"
    assert read_chunk(client, name, (0, 0, 0)).any(), "one object: every affinity is above the bias"


def test_the_viewer_asks_for_as_many_chunks_at_once_as_the_browser_sends():
    """Six a model server, so nothing waits in the browser's line behind a
    view's chunks: a layer an Apply has just drawn asks for its own next."""
    import neuroglancer

    from cellmap_flow.viewer.layers import limit_downloads, prediction_url

    state = neuroglancer.ViewerState()
    state.layers["data"] = neuroglancer.ImageLayer(source="zarr://http://files/raw.zarr")
    limit_downloads(state)
    assert state.concurrent_downloads == 6
    for model, host in (("mito", "http://10.0.0.1:1"), ("er", "http://10.0.0.2:2"), ("er2", "http://10.0.0.2:2")):
        state.layers[model] = neuroglancer.ImageLayer(source=prediction_url(host, model, "blob"))
    limit_downloads(state)
    assert state.concurrent_downloads == 12


def test_merged_ids_go_to_the_dashboard_without_holding_up_chunks(tmp_path, monkeypatch):
    """The POST ran inside the chunk request with no timeout, and the refresh
    time was set only once it returned: a slow dashboard held up the chunk,
    every request meanwhile posted too, and one that was gone failed it."""
    posted, release = [], threading.Event()

    def slow_post(url, json, timeout):
        posted.append((url, timeout))
        release.wait(5)

    monkeypatch.setattr(requests, "post", slow_post)
    _, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL))
    blob = PipelineSpec.from_steps([], [SimpleBlockwiseMerger()]).to_url_blob(dashboard_url="http://dashboard/")
    merged = f"m{ARGS_KEY}{blob}{ARGS_KEY}"
    for index in [(0, 0, 0), (1, 0, 0)]:
        read_chunk(client, merged, index)
    release.set()
    deadline = time.monotonic() + 5
    while not posted and time.monotonic() < deadline:
        time.sleep(0.01)
    assert posted == [("http://dashboard/update/equivalences", chunkmirage_ops.EQUIVALENCES_TIMEOUT_SECONDS)]


# --- the model's output is kept ------------------------------------------------

COUNTING_MODEL = IDENTITY_MODEL.replace("""class Identity(torch.nn.Module):
    def forward(self, x):
        return x""", """class Identity(torch.nn.Module):
    calls = 0

    def forward(self, x):
        Identity.calls += 1
        return x""")


def _forwards(server):
    return type(server.inferencer.model_config.config.model).calls


def test_the_models_output_is_kept_for_revisits_and_postprocessing_changes(tmp_path):
    server, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, COUNTING_MODEL))
    start = _forwards(server)

    read_chunk(client, layer(), (0, 0, 0))
    read_chunk(client, layer(), (0, 0, 0))  # panned back
    read_chunk(client, layer(posts=[ThresholdPostprocessor(threshold=5)]), (0, 0, 0))  # Output tab changed

    assert _forwards(server) - start == 1


def test_after_new_weights_a_new_layer_is_computed_anew(tmp_path):
    """A finetune iteration names its layer anew and updates the weights in
    place; nothing the old weights made is served under the new name."""
    server, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, COUNTING_MODEL))
    read_chunk(client, layer(model="model_iteration_1"), (0, 0, 0))
    start = _forwards(server)

    server.weights_changed()
    read_chunk(client, layer(model="model_iteration_2"), (0, 0, 0))

    assert _forwards(server) - start == 1


# --- switching datasets ----------------------------------------------------------

TOKEN = "the-launchers-token"


def _switch(client, path, token=TOKEN):
    return client.post(DATASET_CONTROL_PATH, json={"path": path}, headers={TOKEN_HEADER: token} if token else {})


def test_a_server_switched_to_a_dataset_serves_it_as_one_started_there(tmp_path):
    """Started on A and switched to B: a layer naming B gets what a server
    started on B serves, placement and voxels (B's corner is elsewhere, and
    the model reads context around each chunk), and so does a layer naming
    none; one naming A still loads, A having been current before. Switched
    on to C, A is closed and refused."""
    a = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8), name="a")
    b = write_raw(tmp_path, (np.arange(12**3) % 251).astype(np.uint8).reshape((12,) * 3), offset=(16, 8, 0), name="b")
    c = write_raw(tmp_path, np.full((8,) * 3, 30, np.uint8), name="c")
    script = write_script(tmp_path, SERVED_CASES["corner_at_-4nm"][0])
    server, client = _server(a, script, control_token=TOKEN)
    _, started_on_b = _server(b, script)
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 10)

    answer = _switch(client, b)

    assert answer.status_code == 200, answer.text
    assert answer.json() == {"success": True, "path": b, "model_info": get_json(client, "/__control__/model_info")}
    for name in (layer(data=b), layer()):
        for meta in (".zattrs", "s0/.zarray"):
            assert get_json(client, f"/{name}/{FORMAT}/{meta}") == get_json(started_on_b, f"/{name}/{FORMAT}/{meta}")
        for index in [(0, 0, 0), (1, 2, 1)]:
            np.testing.assert_array_equal(read_chunk(client, name, index), read_chunk(started_on_b, name, index))
    assert np.all(read_chunk(client, layer(data=a), (0, 0, 0)) == 10)

    assert _switch(client, c).status_code == 200
    assert client.get(f"/{layer(data=a)}/{FORMAT}/s0/.zarray").status_code == 400
    np.testing.assert_array_equal(read_chunk(client, layer(data=b), (1, 2, 1)),
                                  read_chunk(started_on_b, layer(data=b), (1, 2, 1)))
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 30)


def test_a_layer_request_neither_inspects_nor_remembers_the_path_it_names(tmp_path, monkeypatch):
    """A layer's request carries no token. A scaled model's server finds the
    dataset it serves under the path the dashboard names it by (before the
    scale) without looking at the path, and a path that is not open is
    refused and forgotten."""
    from cellmap_flow.serving import chunkmirage_server

    a = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8), name="a")
    config = ScriptModelConfig(script_path=write_script(tmp_path, IDENTITY_MODEL), scale="a")
    server = ChunkmirageServer(a, config)
    client = TestClient(server.app)
    monkeypatch.setattr(chunkmirage_server, "resolve_data_path", lambda *args: pytest.fail("the path was inspected"))
    known = dict(server._keys)

    assert np.all(read_chunk(client, layer(data=os.path.dirname(a)), (0, 0, 0)) == 10)
    assert client.get(f"/{layer(data=str(tmp_path / 'nothing.zarr'))}/{FORMAT}/s0/.zarray").status_code == 400
    assert server._keys == known


def test_a_server_run_at_its_datas_own_voxel_size_refuses_data_of_another(tmp_path, monkeypatch):
    """A model its server (not the dashboard) set to the finest voxel size
    of the data it started on, as an unconverted mia model's and a finetune
    job's are: the server itself refuses data whose finest is another."""
    a = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8), name="a")
    same = write_raw(tmp_path, np.full((8,) * 3, 20, np.uint8), name="same")
    finer = write_raw(tmp_path, np.full((8,) * 3, 30, np.uint8), resolution=(4, 4, 4), name="finer")
    server, client = _server(a, write_script(tmp_path, IDENTITY_MODEL), control_token=TOKEN)
    monkeypatch.setattr(server._model_config, "follows_native_voxel_size", lambda: True, raising=False)
    monkeypatch.setattr(server._model_config, "adopted_native_voxel_size", [8.0, 8.0, 8.0], raising=False)

    refused = _switch(client, finer)
    assert refused.status_code == 400 and "[4.0, 4.0, 4.0] nm" in refused.json()["error"]
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 10)
    assert _switch(client, same).status_code == 200


def test_only_the_launchers_token_switches_datasets(tmp_path, monkeypatch):
    """``cellmap_flow serve`` reads the token from the file the launcher names
    in the job's environment; a server without one has the route turned off.
    A dataset that cannot be opened is refused, and the server goes on
    serving the one it had."""
    from click.testing import CliRunner

    from cellmap_flow.cli.main import cli
    from cellmap_flow.serving.restart_token import CONTROL_TOKEN_FILE_ENV, write_token_file

    a = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8), name="a")
    b = write_raw(tmp_path, np.full((8,) * 3, 20, np.uint8), name="b")
    script = write_script(tmp_path, IDENTITY_MODEL)
    token = write_token_file(tmp_path / "token")
    monkeypatch.setenv(CONTROL_TOKEN_FILE_ENV, str(tmp_path / "token"))
    served = []
    monkeypatch.setattr(ChunkmirageServer, "run", lambda self, **kwargs: served.append(self))
    entry = json.dumps({"type": "script", "script_path": script})
    result = CliRunner().invoke(cli, ["serve", "--model", entry, "-d", a])
    assert result.exit_code == 0, result.output + repr(result.exception)
    client = TestClient(served[0].app)
    _, without_token = _server(a, script)

    assert _switch(without_token, b, token).status_code == 501
    assert _switch(client, b, None).status_code == 401
    assert _switch(client, b, "guess").status_code == 401
    refused = _switch(client, str(tmp_path / "nothing.zarr"), token)
    assert refused.status_code == 400 and refused.json()["success"] is False and refused.json()["error"]
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 10)
    assert _switch(client, b, token).status_code == 200
    assert np.all(read_chunk(client, layer(), (0, 0, 0)) == 20)


def test_new_weights_reach_every_open_dataset(tmp_path):
    """A finetune iteration on a server holding two datasets: nothing the old
    weights made is served on either."""
    a = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8), name="a")
    b = write_raw(tmp_path, np.full((8,) * 3, 20, np.uint8), name="b")
    server, client = _server(a, write_script(tmp_path, COUNTING_MODEL), control_token=TOKEN)
    assert _switch(client, b).status_code == 200
    for data in (a, b):
        read_chunk(client, layer(model="model_iteration_1", data=data), (0, 0, 0))
    start = _forwards(server)

    server.weights_changed()
    for data in (a, b):
        read_chunk(client, layer(model="model_iteration_2", data=data), (0, 0, 0))

    assert _forwards(server) - start == 2


# --- the dashboard's routes, and running ----------------------------------------


def test_only_the_job_managers_token_restarts_training(tmp_path):
    asked = []
    path, script = write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL)
    _, closed = _server(path, script)
    _, client = _server(path, script, restart_callback=lambda p: asked.append(p) or True, control_token="secret")

    assert closed.post("/__control__/restart", json={}).status_code == 501
    assert client.post("/__control__/restart", json={"lr": 1}, headers={TOKEN_HEADER: "guess"}).status_code == 401
    assert client.post("/__control__/restart", json={"lr": 1}, headers={TOKEN_HEADER: "secret"}).status_code == 200
    assert asked == [{"lr": 1}]


def test_the_datasets_api_is_shut(tmp_path):
    """Anyone who can reach a node could otherwise serve any file this user can read."""
    _, client = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL))
    response = client.post("/api/datasets", json={"name": "x", "spec": {"source": "/etc"}})
    assert response.status_code == 401


def test_the_address_is_announced_once_the_server_takes_requests(tmp_path, monkeypatch, capsys):
    """The launcher hands the dashboard the address the ready file and the
    printed marker give, so both must come only once the port answers."""
    ready = tmp_path / "server.ready"
    monkeypatch.setenv("CELLMAP_FLOW_READY_FILE", str(ready))
    server, _ = _server(write_raw(tmp_path, np.full((8,) * 3, 10, np.uint8)), write_script(tmp_path, IDENTITY_MODEL))
    thread = threading.Thread(target=server.run, kwargs={"port": 0}, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 30
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.05)
        url = json.loads(ready.read_text())["url"]
        # Announced, so it answers at once.
        info = requests.get(f"http://127.0.0.1:{server.port}/__control__/model_info", timeout=5).json()
        assert url.endswith(f":{server.port}") and info["engine"] == "chunkmirage"
        assert f"CELLMAP_FLOW_SERVER_IP({url})CELLMAP_FLOW_SERVER_IP" in capsys.readouterr().out
    finally:
        server.stop()
        thread.join(10)


# flag: (served scale and translation (z, y, x nm; the translation is voxel 0's
#        centre), served shape, model_info's effective_output_voxel_size,
#        input_resampled_from and input_relabelled_from)
RESAMPLE_OR_RELABEL = {
    # 16x4x4 nm data resampled to the model's 8 nm from its corner, (-8, -2, -2).
    "--resample": ([8.0, 8.0, 8.0], [-4.0, 2.0, 2.0], [1, 32, 8, 8], [8, 8, 8], [16, 4, 4], None),
    # With --no-resample, read voxel for voxel as if at 8 nm: the output really
    # is at 16x4x4, and is served where it really lies.
    "--no-resample": ([16.0, 4.0, 4.0], [0.0, 0.0, 0.0], [1, 16, 16, 16], [16, 4, 4], None, [16, 4, 4]),
}
RESAMPLE_OR_RELABEL[""] = RESAMPLE_OR_RELABEL["--resample"]  # the default


@pytest.mark.parametrize("flag", RESAMPLE_OR_RELABEL)
def test_cellmap_flow_serve_resample_serves_the_model_its_own_voxel_size(ome_pyramid, model_script, monkeypatch, flag):
    """From the command line a launcher runs to the chunks: a resampled input
    is at the model's voxel size and placed from the data's corner; a
    relabelled one is served where its level really lies, and model_info
    tells the two apart (the dashboard warns about the second)."""
    from click.testing import CliRunner

    from cellmap_flow.cli.main import cli

    path = ome_pyramid((((16, 4, 4), 0),))  # 16^3 voxels from (-8, -2, -2) nm, each its z index + 1
    served = []
    monkeypatch.setattr(ChunkmirageServer, "run", lambda self, **kwargs: served.append(self))
    entry = json.dumps({"type": "script", "script_path": model_script()})
    result = CliRunner().invoke(cli, ["serve", "--model", entry, "-d", path, *flag.split()])
    assert result.exit_code == 0, result.output + repr(result.exception)

    (server,) = served
    client = TestClient(server.app)
    scale, translation, shape, effective, resampled_from, relabelled_from = RESAMPLE_OR_RELABEL[flag]
    multiscale = get_json(client, f"/plain/{FORMAT}/.zattrs")["multiscales"][0]
    transforms = {t["type"]: t for t in multiscale["datasets"][0]["coordinateTransformations"]}
    assert transforms["scale"]["scale"][1:] == scale
    # A translation of 0 may be left out.
    assert transforms.get("translation", {}).get("translation", [0.0] * 4)[1:] == translation
    assert get_json(client, f"/plain/{FORMAT}/s0/.zarray")["shape"] == shape
    info = get_json(client, "/__control__/model_info")
    assert (info["effective_output_voxel_size"], info["input_resampled_from"], info["input_relabelled_from"]) == (
        effective, resampled_from, relabelled_from)
    # Each chunk is the model (the identity) on the input read the same way.
    reader = RawInput(open_raw(path, (8, 8, 8), resample=flag != "--no-resample"), input_norms=[])
    for index in [(0, 0, 0), (0, 1, 1)]:
        corner = server.served.origin + 32 * np.array(index)
        expected = reader.to_ndarray_ts(Roi(tuple(corner), (32, 32, 32)))
        assert np.array_equal(read_chunk(client, "plain", index)[0], expected), index
