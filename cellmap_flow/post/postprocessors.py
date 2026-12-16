# The segmentation libraries (and neuroglancer, scipy.ndimage) are imported
# inside the steps that use them: importing this module is how every chain
# is read, including in processes that never run a segmentation step, and
# together they took seconds to load. The instance segmenters themselves
# live in post.segment, shared with the Finetune tab's seeding, which
# imports them the same way.
import ast
import logging
import numbers
import re
import threading

import numpy as np

from cellmap_flow.norm.input_normalize import SerializableInterface, deserialize_list, op_listing
from cellmap_flow.norm.safe_expression import compile_expression
from cellmap_flow.post import segment

logger = logging.getLogger(__name__)


class PostProcessor(SerializableInterface):
    """Base class for post-processing methods."""

    # True on a step that keeps Python's lock while it works and has no state
    # of its own: a model server runs it in a worker process, so the chunks
    # of a view are computed on every core rather than one at a time
    # (serving/post_pool.py). The worker builds its own copy from the step's
    # parameters, so a step that learns from the chunks it sees (a blockwise
    # merger) must leave it False.
    separate_process = False

    def __init__(self):
        # Explicit empty __init__ so the GUI doesn't introspect *args/**kwargs
        # for subclasses that don't define their own signature.
        pass

    @property
    def is_segmentation(self):
        return None

    def problem_with(self, model_config, channels=None):
        """Why this step cannot run on ``model_config``'s output, or None when it can.

        Checked by the dashboard before it applies a chain: a step that
        fails on every chunk does so inside the model's server, where the
        page shows only an empty layer. ``channels`` is how many channels
        reach the step when a step ahead of it sets the count (a
        ChannelSelection), else None: the model's output, all of it.
        """
        return None


class SigmoidPostprocessor(PostProcessor):
    """Apply sigmoid activation to convert logits to probabilities."""

    browser = True

    display_name = "Scores to 0–1"
    description = (
        "Squeezes the model's raw scores into the range 0 to 1 (a sigmoid)."
    )

    def _process(self, data):
        return 1.0 / (1.0 + np.exp(-data.astype(np.float32)))

    @property
    def dtype(self):
        return np.float32


class DefaultPostprocessor(PostProcessor):
    browser = True
    display_name = "Scale to 0–255"
    description = (
        "Clips to a range, then adds and multiplies to give whole numbers from 0 to 255: as it is set, −1 to 1 becomes 0 to 255."
    )
    param_labels = {
        "clip_min": "Lowest value kept",
        "clip_max": "Highest value kept",
        "bias": "Then add",
        "multiplier": "Then multiply by",
    }

    def __init__(
        self,
        clip_min: float = -1.0,
        clip_max: float = 1.0,
        bias: float = 1.0,
        multiplier: float = 127.5,
    ):
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.bias = float(bias)
        self.multiplier = float(multiplier)

    def _process(self, data):
        data = data.clip(self.clip_min, self.clip_max)
        data = (data + self.bias) * self.multiplier
        return data.astype(np.uint8)

    @property
    def dtype(self):
        return np.uint8

    @property
    def is_segmentation(self):
        return False


class ThresholdPostprocessor(PostProcessor):
    browser = True
    display_name = "Threshold"
    description = (
        "Makes a mask: 1 where the value is above the cut-off, 0 everywhere else."
    )
    param_labels = {
        "threshold": "Cut-off",
    }

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)

    def _process(self, data):
        data = (data.astype(np.float32) > self.threshold).astype(np.uint8)
        return data

    @property
    def dtype(self):
        return np.uint8

    @property
    def is_segmentation(self):
        return True


_NO_VALUE = ("", "none", "null")
_LARGEST_UINT32 = 2**32 - 1


def argmax_dtype(channels, ids=None):
    """The dtype of ArgmaxPostprocessor's ids.

    With ``ids``, the smallest of uint8, uint16 and uint32 that holds the
    largest of them. Without, the ids are 1 to ``channels``: uint8 while
    every id, 0 to ``channels``, fits in it, else uint16. ``None``, a count
    the caller does not know (a chain read without its model), is taken to
    fit uint8, which it does unless the model has over 255 channels.
    """
    if ids is not None:
        largest = max(ids)
        return np.uint8 if largest <= 255 else np.uint16 if largest <= 65535 else np.uint32
    return np.uint16 if channels is not None and channels + 1 > 256 else np.uint8


def _argmax_ids(value):
    """ArgmaxPostprocessor's ``ids``: None for none (absent, "", "None", or
    a list of none), else a list of whole numbers from 0 to uint32's
    largest, from a list, one number, or the form's "50,51,37" or
    "50 51 37"."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in _NO_VALUE:
            return None
        parts = [part for part in re.split(r"[\s,]+", value.strip()) if part]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    ids = []
    for part in parts:
        if isinstance(part, str) and re.fullmatch(r"\d+", part):
            label = int(part)
        elif isinstance(part, numbers.Real) and not isinstance(part, bool) and float(part).is_integer():
            label = int(part)
        else:
            label = None
        if label is None or not 0 <= label <= _LARGEST_UINT32:
            raise ValueError(
                f"ArgmaxPostprocessor.ids: {value!r} is not a list of label ids, whole numbers from 0 to {_LARGEST_UINT32}"
            )
        ids.append(label)
    return ids or None


class ArgmaxPostprocessor(PostProcessor):
    """One channel of label ids from a model's channels of scores: each
    voxel's id is the index of its highest-scoring channel, plus 1, or that
    channel's id in ``ids``.

    For a model whose channels are classes that exclude each other (one
    softmax over them), or independent sigmoids that do not overlap; a
    ChannelSelection ahead of it chooses the channels that compete, and the
    ids count in its order. Id 0 is background: with ``threshold``, a voxel
    whose highest score is below it. Without one, every voxel is its best
    channel's. A tie goes to the lowest channel, as numpy's argmax gives it.
    A NaN never wins, ranking below every number, -inf too, and a voxel that
    is NaN in every channel is background, threshold or not. Each voxel's id
    is its own, so a chunk needs nothing from its neighbours.

    ``ids`` gives each channel it is given, in order, the id its voxels get
    (a model's classes as a dataset numbers them: "50,51,37"); an id of 0
    makes that channel background too. There must be one per channel. The
    ids are uint8 for up to 255 channels, else uint16, or with ``ids`` the
    smallest of uint8, uint16 and uint32 that holds them (argmax_dtype).
    """

    browser = True
    display_name = "Pick the strongest channel"
    description = (
        "For a model with one channel per class: gives each voxel the number of its highest-scoring channel."
    )
    param_labels = {
        "threshold": "Cut-off: a voxel whose best score is below it is background (None for no cut-off)",
        "ids": "Number for each channel, in order, e.g. 50,51,37 (None for 1, 2, 3, …)",
    }

    def __init__(self, threshold: float | None = None, ids: str | list[int] | None = None):
        # The dashboard's form shows no threshold as "None", and an emptied
        # field sends "": either is none. The same for ids.
        if isinstance(threshold, str) and threshold.strip().lower() in _NO_VALUE:
            threshold = None
        self.threshold = None if threshold is None else float(threshold)
        self.ids = _argmax_ids(ids)

    def _process(self, data):
        if data.ndim == 3:
            # A model served with no channel axis: its one channel, as the
            # browser reads every block, and its ids with no axis either.
            return self._process(data[np.newaxis])[0]
        if data.ndim != 4:
            raise ValueError(
                "ArgmaxPostprocessor picks between a model's channels: it needs (c, z, y, x) "
                f"or (z, y, x) data, got shape {data.shape}"
            )
        if self.ids is not None and len(self.ids) != data.shape[0]:
            raise ValueError(self._count_problem(data.shape[0]))
        nan = np.isnan(data) if np.issubdtype(data.dtype, np.floating) else None
        if nan is not None and nan.any():
            # Taken as -inf, a NaN would still win against a real -inf by
            # coming first, so the winner is the lowest channel holding the
            # largest number.
            scores = np.where(nan, -np.inf, data)
            best = scores.max(axis=0)
            winner = np.argmax(~nan & (scores == best), axis=0)
            background = nan.all(axis=0)
        else:
            winner = data.argmax(axis=0)
            best = None if self.threshold is None else data.max(axis=0)
            background = np.zeros(winner.shape, dtype=bool)
        if self.threshold is not None:
            # In float64, as the browser compares, on any numpy: float32
            # scores against a float scalar compare in float32 (numpy 2's
            # NEP 50 and numpy 1's value-based casting alike), rounding the
            # threshold, and a score at it could fall on the other side.
            background |= best.astype(np.float64) < self.threshold
        labels_dtype = argmax_dtype(data.shape[0], self.ids)
        if self.ids is None:
            labels = (winner + 1).astype(labels_dtype)
        else:
            labels = np.asarray(self.ids, dtype=labels_dtype)[winner]
        labels[background] = 0
        return labels[np.newaxis]

    def problem_with(self, model_config, channels=None):
        """With ``ids``, a count of them that is not that of the channels
        reaching it, when that is known: set by a step ahead of it, else the
        model's output channels as its running server or the geometry cache
        knows them (geometry_cache.known_geometry; the model is not built)."""
        if self.ids is None:
            return None
        name = getattr(model_config, "name", "the model")
        if channels is None:
            from cellmap_flow.models.geometry_cache import known_geometry

            try:
                channels = getattr(known_geometry(name, model_config), "output_channels", None)
            except Exception as e:
                logger.debug(f"Could not tell how many channels {name} has: {e}")
        if channels is None or int(channels) == len(self.ids):
            return None
        return f"{name}: {self._count_problem(int(channels))}"

    def _count_problem(self, channels):
        return (
            f"ArgmaxPostprocessor has {len(self.ids)} ids for {channels} channels: give one id per "
            "channel it is given (after any ChannelSelection)"
        )

    def output_info(self, dtype, channels):
        # Without ids its dtype depends on how many channels it is given, so
        # there is no fixed ``dtype`` to declare (process() would cast every
        # chunk to it).
        return argmax_dtype(channels, self.ids), 1, True


class FillHolesPostprocessor(PostProcessor):
    """Threshold, then fill the background holes each foreground blob encloses.

    For compact single-instance organelles (a nucleus, say) that never have
    interior gaps; not for structures with a real lumen. It runs per chunk
    with no halo, so a hole that touches the chunk's boundary is not enclosed
    within the chunk and stays unfilled.
    """

    display_name = "Threshold and fill holes"
    description = (
        "Makes a mask of everything above the cut-off, then fills the holes that an object fully encloses."
    )
    param_labels = {
        "threshold": "Cut-off",
    }

    def __init__(self, threshold: float = 0.0):
        self.threshold = float(threshold)

    def _process(self, data):
        import fastmorph

        binary = data.astype(np.float32) > self.threshold
        if binary.ndim == 3:
            filled = fastmorph.fill_holes(binary, remove_enclosed=True)
        elif binary.ndim == 4:
            # fastmorph.fill_holes takes at most 3-D input.
            filled = np.stack(
                [fastmorph.fill_holes(channel, remove_enclosed=True) for channel in binary]
            )
        else:
            raise ValueError(
                f"FillHolesPostprocessor expects (z, y, x) or (c, z, y, x) data, "
                f"got shape {data.shape}"
            )
        return filled.astype(np.uint8)

    @property
    def dtype(self):
        return np.uint8

    @property
    def is_segmentation(self):
        return True


class LabelPostprocessor(PostProcessor):
    """An id per connected object of one channel's nonzero voxels (``segment.connected_components``).

    ``connectivity``: 1 faces (the default), 2 faces and edges, 3 all
    neighbours. ``min_size``: objects of fewer voxels become background.
    ``per_slice``: each z slice labelled on its own, in 2D. The other
    channels pass through, as uint32.
    """

    browser = True
    display_name = "Separate objects"
    description = (
        "Gives each connected blob of a mask its own number, so each shows in its own colour."
    )
    param_labels = {
        "channel": "Channel (0 is the first)",
        "connectivity": "Voxels are connected by: 1 faces, 2 faces and edges, 3 corners too",
        "min_size": "Smallest object kept, in voxels",
        "per_slice": "Each z slice on its own, in 2D (True or False)",
    }

    def __init__(self, channel: int = 0, connectivity: int = 1, min_size: int = 0, per_slice: bool = False):
        self.channel = int(channel)
        self.connectivity = segment.as_connectivity(connectivity)
        self.min_size = int(min_size)
        self.per_slice = segment.as_bool(per_slice)

    def _process(self, data, chunk_corner, chunk_num_voxels):
        # Into a new uint32 array: writing the labels back into the model's
        # own (often uint8) array wrapped every id above 255, and the declared
        # uint8 dtype wrapped them again on the way out.
        labels = segment.connected_components(
            data[self.channel], self.connectivity, self.min_size, self.per_slice
        )
        out = data.astype(np.uint32)
        out[self.channel] = labels
        return out

    @property
    def dtype(self):
        return np.uint32

    @property
    def is_segmentation(self):
        return True


class MortonSegmentationRelabeling(PostProcessor):
    browser = True
    display_name = "Unique numbers across blocks"
    description = (
        "Shifts the object numbers of each block the image is computed in, so objects in different blocks never share a number."
    )
    param_labels = {
        "channel": "Channel (0 is the first)",
    }

    def __init__(self, channel: int = 0):
        use_exact = "True"
        self.channel = int(channel)
        self.num_previous_segments = 0
        self.use_exact = use_exact == "True"

    def _process(self, data, chunk_corner, chunk_num_voxels):
        import pymorton

        data = data.astype(np.uint64 if self.use_exact else np.uint16)
        to_process = data[self.channel]
        # A Python int, whatever the caller passes (the Inferencer passes a
        # plain int), so the product cannot overflow before it is cast.
        unique_increment = int(chunk_num_voxels) * pymorton.interleave(*chunk_corner)
        if not self.use_exact:
            mixed = (unique_increment * 2654435761) & 0xFFFFFFFF
            mixed ^= mixed >> 16
            unique_increment = mixed & 0xFFFF

        to_process[to_process > 0] += to_process.dtype.type(unique_increment)
        data[self.channel] = to_process
        return data

    @property
    def dtype(self):
        return np.uint64 if self.use_exact else np.uint16

    @property
    def is_segmentation(self):
        return True


class AffinityPostprocessor(PostProcessor):
    """Objects from affinities by mutex watershed (``segment.mutex_watershed``).

    ``bias``: the affinity above which neighbours join, and below which a
    fragment's mean makes it background; 0.5 by default, the midpoint of the
    probabilities a sigmoid gives (with 0 every edge joined and one object
    came out). ``neighborhood``: the offset each channel compares, as the
    model was trained with. Ids are offset by the chunk's Morton index, so
    they are unique across chunks.
    """

    browser = True
    display_name = "Objects from affinities"
    description = (
        "For a model that predicts whether neighbouring voxels belong together (affinities): groups the voxels into separate objects."
    )
    param_labels = {
        "bias": "Affinity above which neighbours join",
        "neighborhood": "Offset each channel compares, as the model was trained",
    }
    # mwatershed keeps Python's lock: four 128-voxel chunks took 17 s on four
    # threads, 4.3 s each as one alone does.
    separate_process = True

    def __init__(
        self,
        bias: float = 0.5,
        neighborhood: str = """[
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [3, 0, 0],
                [0, 3, 0],
                [0, 0, 3],
                [9, 0, 0],
                [0, 9, 0],
                [0, 0, 9],
            ]""",
    ):
        use_exact = "True"
        self.bias = float(bias)
        self.neighborhood = ast.literal_eval(neighborhood)
        self.use_exact = use_exact == "True"
        self.num_previous_segments = 0

    def _process(self, data, chunk_num_voxels, chunk_corner):
        import pymorton

        # Integer input is the 0-255 that DefaultPostprocessor produces (the
        # usual chain), so scale it back to [0, 1] exactly as before. Float
        # input is already an affinity in [0, 1] (e.g. straight after a
        # SigmoidPostprocessor); dividing that by 255 as well left every edge
        # near zero and the watershed merged everything.
        if np.issubdtype(data.dtype, np.integer) or data.dtype == np.bool_:
            data = data / 255.0
        # Cut to the channels inside the call, not on self.neighborhood:
        # truncating the attribute made every later call use the first
        # chunk's channel count.
        segmentation = segment.mutex_watershed(data, self.neighborhood, self.bias)
        unique_increment = chunk_num_voxels * pymorton.interleave(*chunk_corner)
        if not self.use_exact:
            unique_increment = np.random.randint(0, 256) * 256

        # numpy has no common integer type for uint64 and int64, so
        # ``np.result_type(np.uint64, np.int64)`` is float64 -- an in-place add of a
        # numpy *signed* scalar into a uint64 array therefore raises
        # UFuncOutputCastingError. np.random.randint gives a numpy int64, and a
        # caller may pass chunk_num_voxels as one, so cast explicitly to keep
        # the add in uint64. (A plain Python int would also work under NEP 50's
        # weak promotion, which is why this never reproduced with literal values.)
        segmentation[segmentation > 0] += np.uint64(unique_increment)
        segmentation = segmentation.astype(np.uint64 if self.use_exact else np.uint16)
        # insert empty dimension
        return np.expand_dims(segmentation, axis=0)

    @property
    def dtype(self):
        return np.uint64 if self.use_exact else np.uint16

    @property
    def is_segmentation(self):
        return True

    @property
    def num_channels(self):
        return 1


class SimpleBlockwiseMerger(PostProcessor):
    browser = True
    display_name = "Join objects across blocks"
    description = (
        "Joins objects that touch across the borders of the blocks the image is computed in, so an object keeps one colour."
    )
    param_labels = {
        "channel": "Channel (0 is the first)",
        "face_erosion_iterations": "Shrink objects at a block's border by this many voxels before matching",
    }

    # NOTE: Need to be careful since this can be called in parallel and some things may change size during loops etc.
    def __init__(
        self,
        channel: int = 0,
        face_erosion_iterations: int = 0,
    ):
        import neuroglancer

        use_exact = "True"
        self.channel = int(channel)
        self.face_erosion_iterations = int(face_erosion_iterations)
        self.use_exact = use_exact == "True"
        self.equivalences = neuroglancer.equivalence_map.EquivalenceMap()
        self.chunk_slice_position_to_coords_id_dict = {}
        # -1: for start and 1 for end
        self.slices = {
            (-1, 0, 0): (0, slice(None), slice(None)),
            (1, 0, 0): (-1, slice(None), slice(None)),
            (0, -1, 0): (slice(None), 0, slice(None)),
            (0, 1, 0): (slice(None), -1, slice(None)),
            (0, 0, -1): (slice(None), slice(None), 0),
            (0, 0, 1): (slice(None), slice(None), -1),
        }
        self.keys_to_skip = set()
        # The server calls one instance from several request threads at
        # once; this guards the dict, the set and the equivalence map they
        # all share.
        self._lock = threading.Lock()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def equivalences_json(self):
        """The equivalences so far, read while no other chunk is adding to them."""
        with self._lock:
            return self.equivalences.to_json()

    def _process(self, data, chunk_corner):
        import fastmorph

        segmentation = data[self.channel]
        faces = {}
        for slice_reference, slice in self.slices.items():
            slice_data = segmentation[slice]
            if self.face_erosion_iterations > 0:
                slice_data = fastmorph.erode(
                    slice_data, iterations=self.face_erosion_iterations
                )
            coord_0, coord_1 = np.where(slice_data > 0)
            segmented_ids = slice_data[coord_0, coord_1]
            faces[(chunk_corner, slice_reference)] = dict(
                zip(
                    zip(coord_0, coord_1),
                    segmented_ids,
                )
            )
        with self._lock:
            self.chunk_slice_position_to_coords_id_dict.update(faces)
            for key in self.keys_to_skip:
                self.chunk_slice_position_to_coords_id_dict.pop(key, None)
            self.calculate_equivalences()
        return data.astype(np.uint64 if self.use_exact else np.uint16)

    def calculate_equivalences(self):
        chunk_slice_position_to_coords_id_dict = (
            self.chunk_slice_position_to_coords_id_dict.copy()
        )
        for (
            current_slice_key,
            coords_id_dict1,
        ) in chunk_slice_position_to_coords_id_dict.items():
            if current_slice_key in self.keys_to_skip:
                continue
            chunk_corner = np.array(current_slice_key[0])
            slice = np.array(current_slice_key[1])
            neighboring_slice_key = (tuple(chunk_corner + slice), tuple(-1 * slice))
            if coords_id_dict2 := chunk_slice_position_to_coords_id_dict.get(
                neighboring_slice_key
            ):
                if neighboring_slice_key in self.keys_to_skip:
                    continue
                coords_id_dict2 = chunk_slice_position_to_coords_id_dict[
                    neighboring_slice_key
                ]
                for position, id1 in coords_id_dict1.items():
                    if id2 := coords_id_dict2.get(position):
                        self.equivalences.union(id1, id2)
                self.keys_to_skip.add(current_slice_key)
                self.keys_to_skip.add(neighboring_slice_key)

    @property
    def dtype(self):
        return np.uint64 if self.use_exact else np.uint16

    @property
    def is_segmentation(self):
        return True


def _masks_device():
    """Where CellposeMasksPostprocessor follows a chunk's flows: CUDA when
    there is one, else the CPU.

    Not Apple's GPU, though the model serves there: the flow following is
    some 200 small steps, and on MPS each waited behind the model's forward
    on another chunk, so a chunk's masks took 40-72 s instead of about 1 s.
    On the CPU they take about as long as alone on that GPU (0.1-0.5 s a
    slice), and the model never holds them up.
    """
    import torch

    from cellmap_flow.utils.device import best_device

    device = best_device()
    return device if device.type == "cuda" else torch.device("cpu")


class CellposeMasksPostprocessor(PostProcessor):
    """Cellpose's masks, made from a Cellpose model's flows output.

    Cellpose turns its three output channels into objects by following each
    pixel's flow to where the flows converge. Run here, on a server with
    ``output: flows`` (channels flow_y, flow_x and cell, the probability),
    its thresholds can be changed from the dashboard and the layer redrawn,
    where ``output: masks`` fixes them when the server starts. Put it first
    in the chain, on the flows as served. It needs Cellpose, which a
    Cellpose model's server has.

    From a 2D model's flows each slice is segmented on its own, as Cellpose
    segments a 2D image; ``stitch_threshold`` above 0 joins a slice's object
    to the next slice's one it overlaps by that IoU (Cellpose's stitch3D),
    else each slice's ids follow the previous slice's. From a 3D model's
    (``do_3d``: flow_z, flow_y, flow_x and cell) the chunk is segmented in
    3D, following the 3D flows, as Cellpose's do_3D does; ``flow_threshold``
    and ``stitch_threshold`` mean nothing there. Ids are unique within the
    chunk: follow with MortonSegmentationRelabeling for ids unique across
    chunks.

    Args:
        flow_threshold: how far an object's flows may be from those its
            shape implies before it is dropped (Cellpose's; 0 keeps all).
        cellprob_threshold: the cell probability, as a logit, over which a
            pixel is followed (Cellpose's; 0 is a probability of 0.5).
        min_size: objects of fewer voxels are removed (per slice; after
            stitching when stitched; in 3D, per 3D object).
        stitch_threshold: IoU joining objects across slices; 0 is off.
        niter: flow-following steps (Cellpose's default, 200).
    """

    # It follows the flows on a CUDA GPU (the CPU elsewhere: _masks_device): a
    # server runs one chunk's at a time (chunkmirage_ops.DevicePostprocessOp).
    # Six at once each took 4 s instead of 0.8, and the nearest chunks came
    # no sooner than the rest.
    uses_device = True

    display_name = "Cellpose objects"
    description = (
        "Turns a Cellpose model's flows into separate objects; the model must run with Output: Flows + probability."
    )
    param_labels = {
        "flow_threshold": "Flow error above which an object is dropped (0 keeps all)",
        "cellprob_threshold": "Cell probability cut-off, as Cellpose counts it (0 is 50%)",
        "min_size": "Smallest object kept, in voxels",
        "stitch_threshold": "Overlap that joins objects in neighbouring slices (0 is off)",
        "niter": "Flow-following steps",
    }

    def __init__(self, flow_threshold: float = 0.4, cellprob_threshold: float = 0.0, min_size: int = 15,
                 stitch_threshold: float = 0.0, niter: int = 200):
        self.flow_threshold = float(flow_threshold)
        self.cellprob_threshold = float(cellprob_threshold)
        self.min_size = int(min_size)
        self.stitch_threshold = float(stitch_threshold)
        self.niter = int(niter)

    def problem_with(self, model_config, channels=None):
        """None for a Cellpose model (or a finetune of one) served with ``output: flows``."""
        base = getattr(model_config, "base_model_config", None) or model_config
        name = getattr(model_config, "name", "the model")
        if getattr(type(base), "cli_name", None) != "cellpose":
            return f"{name} is not a Cellpose model: CellposeMasksPostprocessor needs Cellpose's flows"
        if getattr(base, "output", None) != "flows":
            return (f"{name} serves Cellpose's {getattr(base, 'output', '?')}, not its flows: run it with "
                    "Output: Flows + probability (output: flows) for CellposeMasksPostprocessor, or Output: Masks for masks without it")
        return None

    def _process(self, data):
        try:
            from cellpose import dynamics, utils
        except ImportError as e:
            raise RuntimeError(
                "CellposeMasksPostprocessor needs Cellpose, which this server's environment does not have: "
                "use it on a Cellpose model's server (output: flows)"
            ) from e
        if data.ndim != 4 or data.shape[0] not in (3, 4):
            raise ValueError(
                "CellposeMasksPostprocessor needs a Cellpose flows output, 3 channels (flow_y, flow_x, cell) "
                f"or in 3D 4 (flow_z, flow_y, flow_x, cell), first in the chain; got shape {data.shape}"
            )
        flows = np.asarray(data[:-1], dtype=np.float32)
        probability = np.clip(np.asarray(data[-1], dtype=np.float64), 1e-7, 1 - 1e-7)
        cellprob = np.log(probability / (1 - probability)).astype(np.float32)
        device = _masks_device()
        if data.shape[0] == 4:
            masks = dynamics.resize_and_compute_masks(
                flows, cellprob, niter=self.niter, cellprob_threshold=self.cellprob_threshold,
                flow_threshold=self.flow_threshold, do_3D=True, min_size=self.min_size,
                max_size_fraction=0.4, device=device,
            )
            return np.asarray(masks, dtype=np.uint32).reshape(data.shape[1:])[np.newaxis]
        stitch = self.stitch_threshold > 0 and data.shape[1] > 1
        masks = np.zeros(data.shape[1:], dtype=np.uint32)
        offset = 0
        for z in range(data.shape[1]):
            slice_masks = dynamics.resize_and_compute_masks(
                flows[:, z], cellprob[z], niter=self.niter, cellprob_threshold=self.cellprob_threshold,
                flow_threshold=self.flow_threshold, min_size=-1 if stitch else self.min_size,
                max_size_fraction=0.4, device=device,
            ).astype(np.uint32)
            if not stitch:
                slice_masks[slice_masks > 0] += offset
                offset = max(offset, int(slice_masks.max()))
            masks[z] = slice_masks
        if stitch:
            masks = utils.stitch3D(masks, stitch_threshold=self.stitch_threshold).astype(np.uint32)
            if self.min_size > 0:
                masks = utils.fill_holes_and_remove_small_masks(masks, min_size=self.min_size).astype(np.uint32)
        return masks[np.newaxis]

    @property
    def dtype(self):
        return np.uint32

    @property
    def is_segmentation(self):
        return True

    @property
    def num_channels(self):
        # Three channels in, one out: without it the server went on declaring
        # the flows' three, and the viewer read each chunk as three channels.
        return 1


class ChannelSelection(PostProcessor):
    browser = True
    display_name = "Keep channels"
    description = (
        "Keeps only the channels you list of the model's output, in that order."
    )
    param_labels = {
        "channels": "Channels to keep, e.g. 0,2 (0 is the first)",
    }

    def __init__(self, channels: str = "0"):
        # "0,2" from the dashboard form; YAML may also give 2 or [0, 2].
        if isinstance(channels, str):
            channels = channels.split(",")
        elif not isinstance(channels, (list, tuple)):
            channels = [channels]
        self.channels = [int(channel) for channel in channels]

    def _process(self, data):
        data = data[self.channels, :, :, :]
        return data

    @property
    def num_channels(self):
        return len(self.channels)


class LambdaPostprocessor(PostProcessor):
    browser = True
    display_name = "Formula"
    description = (
        "Applies a formula you type to every voxel of the model's output, with x for the output: x*255 turns 0–1 into 0–255."
    )
    param_labels = {
        "expression": "Formula (x is the model's output)",
    }

    def __init__(self, expression: str):
        self.expression = expression
        self._lambda = compile_expression(expression)

    def _process(self, data) -> np.ndarray:
        return self._lambda(data.astype(np.float32))

    @property
    def dtype(self):
        return np.float32


# The order the dashboard lists the postprocessors in (the Processing tab,
# and the browser mode's page, which is rendered from the same list):
# the steps that map values first, then the ones that make a segmentation,
# then the ones that work on a segmentation's ids, the relabelling next to
# last and the merger last, since a chain reads top to bottom and that is the
# order they are applied in. A postprocessor not named here lists after these,
# in definition order.
LISTING_ORDER = [
    "SigmoidPostprocessor",
    "DefaultPostprocessor",
    "ThresholdPostprocessor",
    "ChannelSelection",
    "LambdaPostprocessor",
    "ArgmaxPostprocessor",
    "FillHolesPostprocessor",
    "LabelPostprocessor",
    "AffinityPostprocessor",
    "CellposeMasksPostprocessor",
    "MortonSegmentationRelabeling",
    "SimpleBlockwiseMerger",
]


def get_postprocessors_list() -> list[dict]:
    """The postprocessors' registry entries (input_normalize.op_listing), in LISTING_ORDER."""
    return op_listing(sorted(
        PostProcessor.__subclasses__(),
        key=lambda cls: (
            LISTING_ORDER.index(cls.__name__) if cls.__name__ in LISTING_ORDER else len(LISTING_ORDER)
        ),
    ))


def get_postprocessors(elms) -> list[PostProcessor]:
    """Get postprocessors from either dict or list format."""
    return deserialize_list(elms, PostProcessor)
