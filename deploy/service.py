"""Handling of one web request, independent of the UI library so it can be tested.

Uploads are untrusted: only real TIFF files are opened (GDAL would otherwise happily open a
VRT "disguised" as .tif, which can reference other files on the server), image size is capped
and every job works in its own temporary folder.
"""
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

import config as CFG
from utils.counter import format_markdown
from utils.image_utils import bands_to_rgb, to_uint8

TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")  # classic TIFF and BigTIFF
JOB_PREFIX = "geointel_job_"


class InputError(ValueError):
    """A problem with the user's upload; the message is safe to show to them."""


def max_megapixels() -> float:
    """Largest image the models process; bigger uploads are downsampled to this."""
    return float(os.environ.get("GEOINTEL_MAX_MEGAPIXELS", "25"))


def max_input_megapixels() -> float:
    """Largest image accepted at all (bounds the time spent downsampling)."""
    return float(os.environ.get("GEOINTEL_MAX_INPUT_MEGAPIXELS", "1000"))


def check_upload(path, limit_mp: Optional[float] = None) -> Tuple[int, int]:
    """Validate an uploaded file; returns ``(width, height)``. ``limit_mp`` is the hard cap."""
    import rasterio

    p = Path(path)
    if not p.is_file():
        raise InputError("No file received.")
    with p.open("rb") as fh:
        if fh.read(4) not in TIFF_MAGIC:
            raise InputError("This is not a TIFF file. Upload a GeoTIFF (.tif / .tiff).")
    try:
        with rasterio.open(p, driver="GTiff") as src:
            width, height, count = src.width, src.height, src.count
    except Exception as exc:  # rasterio raises several types for broken files
        raise InputError("The TIFF file could not be read (it may be damaged).") from exc
    if count < 1:
        raise InputError("The image has no bands.")
    limit = max_input_megapixels() if limit_mp is None else limit_mp
    megapixels = width * height / 1e6
    if megapixels > limit:
        raise InputError(
            f"Image is {width}x{height} ({megapixels:.1f} MP); this deployment accepts up to "
            f"{limit:g} MP. Shrink it first with tools/compress_geotiff.py (see DEPLOY.md)."
        )
    return width, height


def safe_stem(name) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(str(name)).stem).strip("_")
    return stem[:60] or "raster"


def purge_old_jobs(max_age_s: int = 3600, root: Optional[str] = None) -> None:
    """Delete job folders older than ``max_age_s`` so the disk does not fill up."""
    cutoff = time.time() - max_age_s
    for folder in Path(root or tempfile.gettempdir()).glob(f"{JOB_PREFIX}*"):
        try:
            if folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


def read_preview(raster_path, mask_path, max_side: int = 1024):
    """Downsampled ``(rgb uint8, class mask)`` of the input and its segmentation."""
    import rasterio

    from utils.raster_io import raster_stretch_params

    with rasterio.open(raster_path) as src:
        scale = max(1.0, max(src.width, src.height) / float(max_side))
        out_w, out_h = max(1, int(src.width / scale)), max(1, int(src.height / scale))
        n = min(3, src.count)
        data = src.read(list(range(1, n + 1)), out_shape=(n, out_h, out_w))
        rgb = to_uint8(bands_to_rgb(data), raster_stretch_params(src))
    with rasterio.open(mask_path) as src:
        mask = src.read(1, out_shape=(out_h, out_w))  # nearest-neighbour by default
    return np.ascontiguousarray(rgb), mask


def overlay(rgb: np.ndarray, mask: np.ndarray, colors) -> np.ndarray:
    """Blend the class colours (class 0 = background stays untouched) over the image."""
    out = rgb.astype(np.float32)
    for class_id, color in enumerate(colors):
        if class_id == 0:
            continue
        selected = mask == class_id
        out[selected] = 0.5 * out[selected] + 0.5 * np.asarray(color, dtype=np.float32)
    return out.astype(np.uint8)


def run_job(run_pipeline: Callable[[str, str], Optional[dict]], upload_path, limit_mp: Optional[float] = None):
    """Run one upload end to end -> ``(preview image, zip path, markdown summary)``.

    ``run_pipeline`` returns the detection summary (shown as the counter), or ``None``.

    Images larger than ``limit_mp`` (default ``max_megapixels()``) are downsampled first,
    block by block; the georeferencing is kept, so the output vectors stay in place.
    """
    width, height = check_upload(upload_path)
    limit = max_megapixels() if limit_mp is None else limit_mp
    purge_old_jobs()
    work = Path(tempfile.mkdtemp(prefix=JOB_PREFIX))
    stem = safe_stem(upload_path)
    raster = work / f"{stem}.tif"
    shutil.copyfile(upload_path, raster)
    note = ""
    if width * height / 1e6 > limit:
        from utils.compress import compress_geotiff

        reduced = work / "reduced.tif"
        info = compress_geotiff(raster, reduced, max_megapixels=limit, lossless=True)[0]
        os.replace(reduced, raster)
        ground = info["pixel_m"]
        note = (
            f"**Downsampled** from {width}x{height} to {info['width']}x{info['height']}"
            + (f" ({ground[0] * 100:.0f} cm per pixel)" if ground else "")
            + " to fit this deployment. Small features may be lost; for full detail split the "
            "image with `tools/compress_geotiff.py --split`.\n\n"
        )
    results = work / "results"
    detected = run_pipeline(str(raster), str(results))

    rgb, mask = read_preview(raster, results / f"{stem}_segmask.tif")
    preview = overlay(rgb, mask, CFG.STAGE1["class_colors"])
    archive = shutil.make_archive(str(work / f"{stem}_results"), "zip", results)

    shares = "\n".join(
        f"| {name} | {100.0 * float((mask == i).mean()):.1f}% |"
        for i, name in enumerate(CFG.STAGE1["class_names"])
    )
    files = ", ".join(sorted(f.name for f in results.iterdir()))
    counter = f"{format_markdown(detected)}\n\n" if detected else ""
    summary = f"{counter}{note}| Class | Share of image |\n|---|---|\n{shares}\n\nFiles in the zip: {files}"
    return preview, archive, summary
