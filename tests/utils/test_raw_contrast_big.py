"""The raw layer's contrast for a volume with no level small enough to read whole."""

import numpy as np

from cellmap_flow.viewer.raw import _auto_contrast_range


def test_a_large_single_level_volume_gets_its_contrast_from_its_data(raw_zarr):
    """16-bit data that fills a fraction of its type's range opened black:
    with no small level to sample, the range was the whole of 0-65535."""
    data = np.full((210, 210, 210), 300, np.uint16)  # over the 8 million voxels read whole
    data[80:130, 80:130, 80:130] = np.random.default_rng(0).integers(200, 1200, (50, 50, 50), dtype=np.uint16)
    low, high = _auto_contrast_range([raw_zarr(data=data)], normalize=False)
    assert 200 <= low < high <= 1200
