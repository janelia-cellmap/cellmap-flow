"""The normalizers and postprocessors, one by one.

Each op reaches an inference server as its to_dict() inside a layer URL, so
it must rebuild from it; the rest are fixes to what individual ops computed,
and the whitelist that Lambda expressions from URLs are held to. What the ops
the browser ports (labels, affinities, Morton ids, the merger, the norms)
compute for fixed inputs is in web/test/fixtures, which test_fixtures_fresh
checks against this code.
"""

import threading
import time

import numpy as np
import pytest

from cellmap_flow.norm.input_normalize import (
    EuclideanDistance,
    InputNormalizer,
    LambdaNormalizer,
    MinMaxNormalizer,
    get_normalizations,
)
from cellmap_flow.post.postprocessors import (
    AffinityPostprocessor,
    ChannelSelection,
    DefaultPostprocessor,
    FillHolesPostprocessor,
    LambdaPostprocessor,
    MortonSegmentationRelabeling,
    SimpleBlockwiseMerger,
    get_postprocessors,
)
from cellmap_flow.norm.safe_expression import compile_expression

MASK = np.zeros((8, 8, 8), np.uint8)
MASK[2:6, 2:6, 2:6] = 1


@pytest.mark.parametrize(
    "op, data",
    [
        pytest.param(AffinityPostprocessor(bias=0.5), None, id="AffinityPostprocessor"),
        pytest.param(MortonSegmentationRelabeling(channel=1), None, id="MortonSegmentationRelabeling"),
        pytest.param(SimpleBlockwiseMerger(face_erosion_iterations=1), None, id="SimpleBlockwiseMerger"),
        pytest.param(ChannelSelection(channels="0,2"), np.random.default_rng(0).random((3, 6, 6, 6)).astype(np.float32), id="ChannelSelection"),
        pytest.param(EuclideanDistance(anisotropy=4, black_border=False, activation=None), MASK, id="EuclideanDistance"),
        pytest.param(DefaultPostprocessor(clip_min=0.0, clip_max=1.0), np.linspace(-1, 2, 64, dtype=np.float32), id="DefaultPostprocessor"),
        pytest.param(MinMaxNormalizer(min_value=10, max_value=200, invert=True), None, id="MinMaxNormalizer"),
    ],
)
def test_every_op_rebuilds_from_its_own_to_dict(op, data):
    build = get_normalizations if isinstance(op, InputNormalizer) else get_postprocessors
    (rebuilt,) = build([op.to_dict()])
    assert type(rebuilt) is type(op) and rebuilt.to_dict() == op.to_dict()
    if data is not None:
        np.testing.assert_allclose(rebuilt(data), op(data))


def test_every_step_is_listed_with_a_plain_name_and_what_it_does():
    """The Processing tab shows a step by its display name and description,
    and a parameter by its label; the class name stays what identifies it."""
    from cellmap_flow.dashboard.routes.index_page import chain_items
    from cellmap_flow.norm.input_normalize import get_input_normalizers
    from cellmap_flow.post.postprocessors import PostProcessor, get_postprocessors_list

    ours = {
        cls.__name__ for base in (InputNormalizer, PostProcessor) for cls in base.__subclasses__()
        if cls.__module__.startswith("cellmap_flow.")  # not a step another test defined for itself
    }
    listed = [op for op in get_input_normalizers() + get_postprocessors_list() if op["name"] in ours]
    assert {op["name"] for op in listed} == ours
    for op in listed:
        assert op["display_name"] and op["display_name"] != op["name"], op["name"]
        assert op["description"], op["name"]
        assert set(op["param_labels"]) <= set(op["params"]), op["name"]

    # A row carries the texts beside the identifier, which a rebuilt step still answers to.
    (row,) = [r for r in chain_items(get_postprocessors_list(), [ChannelSelection(channels="0,2")]) if r["checked"]]
    assert row["name"] == "ChannelSelection" == ChannelSelection(channels="0,2").to_dict()["name"]
    assert row["display_name"] != row["name"] and row["description"] and "channels" in row["param_labels"]


def test_euclidean_distance_honours_its_parameters():
    mask = np.zeros((9, 9, 9), np.uint8)
    mask[2:7, 2:7, 2:7] = 1
    assert EuclideanDistance(activation=None, black_border=False)(mask).max() == pytest.approx(150.0)  # 3 voxels in at 50
    assert EuclideanDistance(activation="tanh")(mask).max() <= 1.0
    signed = EuclideanDistance(type="sdf", activation=None)(mask)
    assert signed.min() < 0 < signed.max()


@pytest.mark.parametrize("shape", [pytest.param((6, 6, 6), id="zyx"), pytest.param((2, 6, 6, 6), id="with-channels")])
def test_fill_holes_fills_what_a_blob_encloses(shape):
    logits = np.full(shape, -1.0, np.float32)
    logits[..., 1:5, 1:5, 1:5] = 1.0
    logits[..., 2, 2, 2] = -1.0  # an enclosed hole
    expected = np.zeros(shape, np.uint8)
    expected[..., 1:5, 1:5, 1:5] = 1
    np.testing.assert_array_equal(FillHolesPostprocessor(threshold="0")(logits), expected)


@pytest.mark.parametrize("output_class, chain, names, level", [
    pytest.param("unbounded", ["SigmoidPostprocessor", "AffinityPostprocessor"], {"model_name": "aff"}, "ok",
                 id="probabilities"),
    pytest.param("unit", ["AffinityPostprocessor"], {"model_name": "aff"}, "ok", id="a-model-giving-probabilities"),
    pytest.param("unbounded", ["AffinityPostprocessor"], {"model_name": "aff"}, "warn", id="logits"),
    pytest.param("unbounded", ["AffinityPostprocessor"], {"channels_names": "affinities"}, "warn",
                 id="logits-from-a-model-whose-one-channel-name-is-a-string"),
])
def test_the_model_advice_agrees_with_what_affinities_accept(output_class, chain, names, level):
    from cellmap_flow.serving import probe

    output_class = {"unbounded": probe.UNBOUNDED, "unit": probe.UNIT}[output_class]
    assert probe.review_postprocess(output_class, chain, out_channels=3, **names)["level"] == level


@pytest.mark.parametrize("chain, channels, suggested", [
    pytest.param(["DefaultPostprocessor", "AffinityPostprocessor"], 12, [{"name": "ArgmaxPostprocessor", "threshold": 127.5}],
                 id="class channels: their argmax instead"),
    pytest.param(["DefaultPostprocessor"], 1, [], id="one channel: the chain without it"),
])
def test_the_model_advice_warns_of_a_default_postprocessor_on_a_uint8_models_output(chain, channels, suggested):
    """A semantic model's uint8 output, a probability x 255, shown through
    the chain left from an affinity model: DefaultPostprocessor clipped the
    0-255 to 0-1 and the picture was noise, while the advice said "no
    activation needed" and offered nothing. It warns of the step, and
    suggests the chain without it, or the argmax of several classes."""
    from cellmap_flow.serving import probe

    review = probe.review_postprocess(probe.BYTE_UNIT, chain, out_channels=channels, model_name="lmd-vitl-p8-cellmap-lvd")
    assert review["level"] == "warn" and "clips" in review["message"]
    assert [{"name": name, **review["params"].get(name, {})} for name in review["suggest"]] == suggested

    # The ids the model declares its classes have are the argmax's, when
    # there is one for each channel; else the channels are numbered from 1.
    for declared, ids in (list(range(1, channels + 1)), True), ([50, 51], False):
        params = probe.review_postprocess(probe.BYTE_UNIT, chain, out_channels=channels,
                                          class_ids=declared)["params"].get("ArgmaxPostprocessor", {})
        assert params.get("ids") == (",".join(map(str, declared)) if ids and channels > 1 else None)


def test_a_2d_affinity_models_slice_gives_its_objects_at_the_cut_off_fitted_to_the_paint():
    """setup_53_2d and setup_54_2d have three channels (z, y, x), and the
    browser serves them a slice a block, which has no neighbour along z:
    their z channel is the model's guess at one, here "apart" everywhere.
    Two 4x4 squares whose neighbours' affinities are faint, 0.12 along y
    and x inside each and 0.0025 elsewhere, which a ranking fits at 0.076.
    Over the row the ranking sets, the sigmoid and that threshold, the
    advice offers the chain into a segmentation joining neighbours above
    0.076, which finds the two squares; at the 0.5 it offers without a fit,
    none. With the threshold ahead of the watershed they were none too, and
    the chain the advice gives without it finds them."""
    from cellmap_flow.pipeline_spec import PipelineSpec
    from cellmap_flow.serving import probe

    objects = np.zeros((1, 12, 12), int)
    objects[0, 1:5, 1:5], objects[0, 6:10, 6:10] = 1, 2
    logits = np.full((3, 1, 12, 12), -6.0, np.float32)
    logits[1, :, :-1][(objects[:, :-1] == objects[:, 1:]) & (objects[:, 1:] > 0)] = -2.0
    logits[2, :, :, :-1][(objects[..., :-1] == objects[..., 1:]) & (objects[..., 1:] > 0)] = -2.0

    def segmented(steps):
        data = logits
        for step in PipelineSpec((), steps).build()[1]:
            data = step(data, chunk_corner=(0, 0, 0), chunk_num_voxels=objects.size)
        return len(np.unique(data[data > 0]))

    def applied(review):
        return [{"name": name, **review["params"].get(name, {})} for name in review["suggest"]]

    model = {"out_channels": 3, "model_name": "mito_aff_setup54_2d"}
    ranked = ["SigmoidPostprocessor", "ThresholdPostprocessor"]
    offered = probe.review_postprocess(probe.UNBOUNDED, ranked, threshold=0.076, **model)
    assert offered["level"] == "optional"
    assert offered["suggest"] == ["SigmoidPostprocessor", "DefaultPostprocessor", "AffinityPostprocessor"]
    assert offered["params"]["AffinityPostprocessor"]["bias"] == 0.076 and segmented(applied(offered)) == 2
    assert segmented(applied(probe.review_postprocess(probe.UNBOUNDED, ranked, **model))) == 0
    thresholded = [*ranked, "AffinityPostprocessor"]
    assert segmented([{"name": name} for name in thresholded]) == 0
    warned = probe.review_postprocess(probe.UNBOUNDED, thresholded, threshold=0.076, **model)
    assert warned["level"] == "warn" and segmented(applied(warned)) == 2


def test_the_merger_survives_concurrent_chunks():
    """The server runs one merger from every request thread: iterating
    keys_to_skip while another thread added to it raised "Set changed size
    during iteration". The set yields slowly so the threads interleave."""

    class SlowSet(set):
        def __iter__(self):
            for item in super().__iter__():
                time.sleep(0.001)
                yield item

    merger = SimpleBlockwiseMerger()
    merger.keys_to_skip = SlowSet()
    errors = []

    def serve(corner):
        try:
            merger(np.ones((1, 4, 4, 4), np.uint64), chunk_corner=corner)
        except Exception as e:  # noqa: BLE001 - any failure fails the test
            errors.append(e)

    for _ in range(3):  # neighbouring chunks, so every call matches faces
        threads = [threading.Thread(target=serve, args=((z, y, 0),)) for z in range(4) for y in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert not errors, errors[0]
    assert len(merger.keys_to_skip) > 0


# --- Lambda expressions, which arrive in layer URLs -------------------------------

X = np.array([[-1.0, 0.25], [0.75, 2.0]], dtype=np.float32)


@pytest.mark.parametrize(
    "expression, expected",
    [
        pytest.param("x*2-1", X * 2 - 1, id="affine"),
        pytest.param("np.clip(x, 0, 1)", np.clip(X, 0, 1), id="clip"),
        pytest.param("(x > 0.5).astype(np.uint8)", (X > 0.5).astype(np.uint8), id="threshold-to-uint8"),
        pytest.param("x.astype('uint8')", X.astype("uint8"), id="astype-string"),
        pytest.param("np.where(x > 0, x, 0)", np.where(X > 0, X, 0), id="where"),
        pytest.param("x[..., 0]", X[..., 0], id="index"),
        pytest.param("x ** 2 + -x", X**2 - X, id="power-and-negation"),
        pytest.param("abs(x) / np.max(abs(x))", np.abs(X) / np.abs(X).max(), id="abs-and-max"),
        pytest.param("x if x.ndim == 2 else x * 0", X, id="conditional"),
        pytest.param("np.clip(x, a_min=0, a_max=None)", np.clip(X, 0, None), id="keyword-arguments"),
        pytest.param("np.max(x, axis=0, keepdims=True)", np.max(X, axis=0, keepdims=True), id="reduction-keywords"),
        pytest.param("np.full_like(x, 3, np.uint8)", np.full_like(X, 3, np.uint8), id="full-like-with-a-dtype"),
        pytest.param("np.stack([x, x])", np.stack([X, X]), id="a-literal-list"),
    ],
)
def test_numpy_math_on_x_is_allowed(expression, expected):
    np.testing.assert_array_equal(compile_expression(expression)(X), expected)
    for op in (LambdaNormalizer, LambdaPostprocessor):
        np.testing.assert_array_equal(op(expression)(X), expected)


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param("__import__('os').system('true')", id="import"),
        pytest.param("open('/etc/passwd').read()", id="open-a-file"),
        pytest.param("x.__class__.__mro__", id="dunder-attribute"),
        pytest.param("().__class__.__bases__[0].__subclasses__()", id="subclasses-escape"),
        pytest.param("np.load('/tmp/anything.npy', allow_pickle=True)", id="np-load-pickle"),
        pytest.param("getattr(x, 'shape')", id="getattr"),
        pytest.param("exec('1')", id="exec"),
        pytest.param("(lambda: 1)()", id="lambda"),
        pytest.param("[y for y in x]", id="comprehension"),
        pytest.param("{**{}}", id="dict-unpacking"),
        pytest.param("x ** 10**10", id="huge-power"),
        pytest.param("x ** x", id="power-of-x"),
        pytest.param("x.astype('U1000')", id="huge-string-dtype"),
        pytest.param("np.concatenate([x] * 10**5)", id="repeated-list"),
        pytest.param("np.stack((x,) * 10**4)", id="repeated-tuple"),
        pytest.param("np.full_like(x, 0, shape=(10**5, 10**5))", id="shape-keyword"),
        pytest.param("np.zeros_like(x, None, None, True, (10**5, 10**5))", id="positional-shape"),
        pytest.param("np.max(x, out=x)", id="other-keyword"),
        pytest.param("x = 1", id="assignment"),
        pytest.param("x" * 600, id="too-long"),
    ],
)
def test_anything_else_is_refused_before_it_runs(expression):
    """Anything reaching builtins, dunders or unbounded work would let a URL
    run code on, or stall, an inference server."""
    with pytest.raises(ValueError):
        compile_expression(expression)
    for op in (LambdaNormalizer, LambdaPostprocessor):
        with pytest.raises(ValueError):
            op(expression)
