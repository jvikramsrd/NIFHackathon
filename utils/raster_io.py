"""Raster helpers that need rasterio (kept apart from the numpy-only utils)."""
import cv2
import numpy as np
from rasterio.enums import MaskFlags
from rasterio.windows import Window

from utils.image_utils import bands_to_rgb, stretch_params, to_uint8


def _row_windows(src, rows: int = 1024):
    """Full-width windows aligned to the file's blocks (a block is never decoded twice)."""
    block = max(1, src.block_shapes[0][0])
    step = max(1, -(-rows // block)) * block
    for r in range(0, src.height, step):
        yield Window(0, r, src.width, min(step, src.height - r))


def read_rgb_uint8(src, stretch, out: np.ndarray) -> np.ndarray:
    """Fill ``out`` (H, W, 3) with the 8-bit RGB image, strip by strip.

    A 16-bit or float orthophoto is therefore never held in memory at its original depth.
    """
    bands = list(range(1, min(src.count, 3) + 1))
    for win in _row_windows(src):
        rgb = bands_to_rgb(src.read(bands, window=win))
        out[win.row_off:win.row_off + win.height] = to_uint8(rgb, stretch)
    return out


def clear_nodata_collar(src, labels: np.ndarray) -> None:
    """Set class 0 (in place) where the raster declares no data (nodata value, alpha, mask band).

    Only areas connected to the image border are cleared: an over-exposed roof that happens to
    have the nodata colour must not become a hole.
    """
    if all(MaskFlags.all_valid in flags for flags in src.mask_flag_enums):
        return
    empty = np.zeros(labels.shape, dtype=np.uint8)
    for win in _row_windows(src):
        empty[win.row_off:win.row_off + win.height] = src.dataset_mask(window=win) == 0
    if not empty.any():
        return
    n, comp = cv2.connectedComponents(empty, connectivity=4)
    collar = np.zeros(n, dtype=bool)
    for edge in (comp[0], comp[-1], comp[:, 0], comp[:, -1]):
        collar[edge] = True
    collar[0] = False  # component 0 is the valid image
    labels[collar[comp]] = 0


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
