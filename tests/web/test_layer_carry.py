"""What the user set on a layer survives its redraw, in both viewers.

Every path that draws a layer again in place of one of the same name (a
Submit, a model's server coming up, a finetune's next iteration, a mark
drawn) builds the layer anew, and neuroglancer showed it as built: the
user's additive blending, opacity or segment colouring were back at their
defaults. cellmap_flow.viewer.layers.replace_layer keeps them in the Python
dashboard and web/src/viewer/state.ts's replaceLayers in the browser's, by
one rule (carried_layer_json, carriedLayer), over one list of the
properties that belong to a source's data: the browser reads
SOURCE_BOUND_LAYER_KEYS from the Python's, exported (web/build/export_data.py,
kept fresh by tests/web/test_python_data_fresh.py). The rule's cases are
the vitest suite's (web/test/unit/viewer-state.test.ts), and the Python
dashboard's redraws keep the user's settings at the route
(tests/utils/test_pipeline_route.py).
"""

import neuroglancer

from cellmap_flow.viewer.layers import replace_layer


def test_replace_layer_keeps_the_users_settings_and_hands_a_layer_over():
    state = neuroglancer.ViewerState()
    state.layers["data"] = neuroglancer.ImageLayer(source="zarr://http://x/raw")
    state.layers["m-ft1"] = neuroglancer.ImageLayer(source="zarr://http://h/ft1", shader="s", blend="additive", opacity=0.4)
    state.layers["m-ft1"].visible = False
    state.layers["z"] = neuroglancer.ImageLayer(source="zarr://http://h/z")

    replace_layer(state.layers, "m-ft2", neuroglancer.ImageLayer(source="zarr://http://h/ft2", shader="new"), replacing="m-ft1")
    assert [layer.name for layer in state.layers] == ["data", "m-ft2", "z"], "in the old one's place, the old one gone"
    ft2 = state.layers["m-ft2"]
    assert (ft2.blend, ft2.opacity, ft2.visible, ft2.shader) == ("additive", 0.4, False, "new")

    replace_layer(state.layers, "data", neuroglancer.ImageLayer(source="zarr://http://x/raw", shader="raw2"))
    assert [layer.name for layer in state.layers] == ["data", "m-ft2", "z"] and state.layers["data"].visible


def test_the_raw_layer_is_named_for_its_dataset():
    """As the browser's rawLayerName names it (web/test/unit/viewer-layers.test.ts)."""
    from cellmap_flow.viewer.layers import raw_layer_name

    assert raw_layer_name("s3://bucket/jrc_jurkat-1/jrc_jurkat-1.zarr/recon-1/em/fibsem-uint8") == "jrc_jurkat-1 raw"
    assert raw_layer_name("/nrs/data/x.n5/em/") == "x raw"
    assert raw_layer_name(r"D:\data\jrc_x.zarr\recon-1\em") == "jrc_x raw"  # as Windows writes a path
    assert raw_layer_name("gs://bucket/em/fibsem-uint8") == "fibsem-uint8 raw"
    assert raw_layer_name("/data/raw.zarr/s0") == "raw"
    assert raw_layer_name("") == "data"


def test_a_prediction_starts_additive_and_a_finetunes_first_layer_looks_like_its_base():
    from cellmap_flow.viewer.layers import carried_layer_json, layer_like, unused_prediction_color

    new = {"type": "image", "source": "ft", "shader": 'color(default="green")', "blend": "additive"}
    # The user's blending wins over the one a redrawn layer starts with.
    assert carried_layer_json({"type": "image", "source": "ft", "blend": "default"}, new)["blend"] == "default"
    base = {"type": "image", "name": "mito", "shader": 'color(default="red")', "blend": "default", "opacity": 0.3,
            "shaderControls": {"normalized": {"range": [0.2, 0.9]}, "color": "#ff0000"}}
    assert layer_like(base, new) == {**new, "blend": "default", "opacity": 0.3,
                                     "shaderControls": {"normalized": {"range": [0.2, 0.9]}}}
    assert unused_prediction_color([base, new]) == "blue"
    # Two segmentations (a chain ending in labels) colour their segments from different seeds.
    assert layer_like({"type": "segmentation"}, {"type": "segmentation", "source": "ft"})["colorSeed"] == 1
