"""Raster helpers that need rasterio (kept apart from the numpy-only utils)."""
import numpy as np

from utils.image_utils import bands_to_rgb, stretch_params


def raster_stretch_params(src, max_side: int = 2048):
    """Per-channel (lo, hi) stretch for an open rasterio dataset, or ``None`` for uint8 rasters.

    Estimated ONCE per raster from a decimated read (<= ``max_side`` px on the long side, which
    uses internal overviews when present), so building the training patches and running
    inference derive the identical 8-bit mapping from the same file.
    """
    if src.count == 0 or src.dtypes[0] == "uint8":
        return None
    n = min(3, src.count)
    scale = max(src.width, src.height) / float(max_side)
    if scale > 1.0:
        out_shape = (n, max(1, int(round(src.height / scale))), max(1, int(round(src.width / scale))))
        data = src.read(list(range(1, n + 1)), out_shape=out_shape)
    else:
        data = src.read(list(range(1, n + 1)))
    nodata = src.nodata
    rgb = bands_to_rgb(data)
    if nodata is not None and np.isfinite(nodata):
        rgb = np.where(rgb == nodata, 0, rgb)  # treated as invalid by stretch_params
    return stretch_params(rgb)
