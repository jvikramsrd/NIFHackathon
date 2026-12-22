"""Shrink large GeoTIFFs so they can be uploaded and processed.

Output: 8-bit RGB, JPEG (or lossless DEFLATE) compressed, georeferenced, optionally at a
coarser resolution or split into pieces. The image is read and written block by block, so
memory stays small even for multi-gigabyte orthomosaics. Needs only numpy and rasterio.
"""
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from utils.image_utils import bands_to_rgb, to_uint8

METERS_PER_DEGREE_LAT = 110_574.0
METERS_PER_DEGREE_LON = 111_320.0  # at the equator; scaled by cos(latitude)
_BLOCK = 1024  # output block processed at a time (a multiple of the 512 px TIFF tile)


def pixel_size_m(transform, crs, height: int) -> Optional[Tuple[float, float]]:
    """Ground size of one pixel in metres ``(x, y)``, or ``None`` without a CRS."""
    if crs is None:
        return None
    px = math.hypot(transform.a, transform.d)
    py = math.hypot(transform.b, transform.e)
    if crs.is_geographic:
        latitude = transform.f + transform.e * height / 2.0
        return (px * METERS_PER_DEGREE_LON * math.cos(math.radians(latitude)), py * METERS_PER_DEGREE_LAT)
    try:
        factor = float(crs.linear_units_factor[1])  # e.g. feet -> metres
    except Exception:
        factor = 1.0
    return px * factor, py * factor


def plan_size(
    width: int,
    height: int,
    pixel_m: Optional[Tuple[float, float]] = None,
    resolution_m: Optional[float] = None,
    max_megapixels: Optional[float] = None,
) -> Tuple[int, int]:
    """Output ``(width, height)``: apply the target resolution, then the size limit.

    Never upsamples. The result is at most ``max_megapixels`` (rounding is downwards).
    """
    out_w, out_h = float(width), float(height)
    if resolution_m:
        if pixel_m is None:
            raise ValueError("the image has no CRS, so a resolution in metres cannot be applied")
        out_w /= max(1.0, resolution_m / pixel_m[0])
        out_h /= max(1.0, resolution_m / pixel_m[1])
    if max_megapixels and out_w * out_h > max_megapixels * 1e6:
        shrink = math.sqrt(out_w * out_h / (max_megapixels * 1e6))
        out_w, out_h = out_w / shrink, out_h / shrink
    return max(1, int(out_w)), max(1, int(out_h))


def split_grid(width: int, height: int, max_megapixels: float) -> List[Tuple[int, int, int, int]]:
    """``(col, row, width, height)`` pieces of at most ``max_megapixels`` covering the image."""
    side = max(16, int(math.sqrt(max_megapixels * 1e6)))
    side -= side % 16  # JPEG blocks
    return [
        (col, row, min(side, width - col), min(side, height - row))
        for row in range(0, height, side)
        for col in range(0, width, side)
    ]


def _write_piece(src, out_path, piece, scale, stretch, bands, lossless, quality) -> None:
    """Write output pixels ``piece`` (col, row, w, h); ``scale`` = source pixels per output pixel."""
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    col0, row0, width, height = piece
    sx, sy = scale
    profile = dict(
        driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=src.crs,
        transform=src.transform * Affine.scale(sx, sy) * Affine.translation(col0, row0),
        BIGTIFF="IF_SAFER",
    )
    if width >= 512 and height >= 512:
        profile.update(tiled=True, blockxsize=512, blockysize=512)
    if lossless:
        profile.update(compress="deflate", predictor=2)
    else:
        profile.update(compress="jpeg", photometric="ycbcr", jpeg_quality=int(quality))
    resampling = Resampling.average if sx > 1 or sy > 1 else Resampling.nearest

    with rasterio.open(out_path, "w", **profile) as dst:
        for row in range(0, height, _BLOCK):
            for col in range(0, width, _BLOCK):
                bw, bh = min(_BLOCK, width - col), min(_BLOCK, height - row)
                x, y = (col0 + col) * sx, (row0 + row) * sy
                window = Window(x, y, min(bw * sx, src.width - x), min(bh * sy, src.height - y))
                data = src.read(bands, window=window, out_shape=(len(bands), bh, bw), resampling=resampling)
                rgb = to_uint8(bands_to_rgb(data), stretch)
                valid = src.dataset_mask(window=window, out_shape=(bh, bw))  # nodata / alpha
                rgb = np.where(valid[..., None] == 0, 0, rgb).astype(np.uint8)
                dst.write(np.moveaxis(rgb, -1, 0), window=Window(col, row, bw, bh))


def compress_geotiff(
    source,
    destination,
    resolution_m: Optional[float] = None,
    max_megapixels: Optional[float] = None,
    split: bool = False,
    lossless: bool = False,
    quality: int = 85,
) -> List[dict]:
    """Compress ``source`` into ``destination``; returns one info dict per file written.

    resolution_m    target ground resolution in metres per pixel (never upsamples)
    max_megapixels  size limit per output file: the image is downsampled to fit, or, with
                    ``split=True``, cut into several files at the same resolution
    lossless        DEFLATE instead of JPEG (larger, exact 8-bit values)
    """
    import rasterio
    from rasterio.enums import ColorInterp

    from utils.raster_io import raster_stretch_params

    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("the destination must differ from the source")
    if split and not max_megapixels:
        raise ValueError("split needs max_megapixels")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source) as src:
        ground = pixel_size_m(src.transform, src.crs, src.height)
        width, height = plan_size(
            src.width, src.height, ground, resolution_m, None if split else max_megapixels
        )
        scale = (src.width / width, src.height / height)
        stretch = raster_stretch_params(src)
        bands = [i for i, c in enumerate(src.colorinterp, 1) if c != ColorInterp.alpha][:3] or [1]
        if split:
            pieces = split_grid(width, height, max_megapixels)
        else:
            pieces = [(0, 0, width, height)]

        written = []
        for piece in pieces:
            col, row, w, h = piece
            path = destination
            if len(pieces) > 1:
                path = destination.with_name(f"{destination.stem}_r{row:06d}_c{col:06d}{destination.suffix}")
            _write_piece(src, path, piece, scale, stretch, bands, lossless, quality)
            written.append({
                "path": str(path),
                "width": w,
                "height": h,
                "pixel_m": None if ground is None else (ground[0] * scale[0], ground[1] * scale[1]),
                "bytes": path.stat().st_size,
            })
    return written
