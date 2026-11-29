"""
data/preprocessing.py  —  SVAMITVA dataset edition
════════════════════════════════════════════════════
Handles the exact layout found in cg/ and pb/:

  dataset/cg/  or  dataset/pb/
    ├── VILLAGE_NAME_ORTHO.tif     ← one or more ortho rasters
    ├── VILLAGE_NAME_3857.ecw      ← auto-converted to GeoTIFF at runtime
    ├── VILLAGE_NAME.tif.pyrx      ← pyramid overview    → SKIPPED
    ├── Built_Up_Area_type.shp     ← buildings (shared across all TIFs)
    ├── Road.shp                   ← roads
    ├── Water_Body.shp             ← waterbodies
    ├── Utility.shp                ← infrastructure points
    └── *.shp.*.lock               ← ArcGIS lock files   → IGNORED

Key behaviours:
  • SHPs are SHARED — one set annotates ALL rasters in the folder
  • An ECW is skipped when a TIF of the same ortho is in the folder (TIF preferred)
  • .pyrx, .lock, .aux, .sbx, .sbn, .cpg, .dbf, .prj, .shx ignored
  • Spaces and special chars in filenames handled via pathlib
  • A raster whose processing fails is logged, counted as failed and NOT recorded in the
    resume checkpoint, so the next run retries it
  • Overlapping layers are painted building > road > water (see ``_PAINT_PRIORITY``)

Entry points: ``preprocess_dataset_root`` (used by run_pipeline.py) and
``python -m data.preprocessing``.
"""

import argparse
import gc
import json
import os
import re
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from shapely.geometry import box as shapely_box

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import rasterio.enums
import rasterio.errors
import rasterio.features
import rasterio.transform
import rasterio.warp
import rasterio.windows
from tqdm import tqdm
from utils.image_utils import bands_to_rgb, to_uint8
from utils.raster_io import raster_stretch_params
from utils.tiling import tile_starts
from utils.core import get_logger

log = get_logger(__name__)


def _imwrite(path, image) -> None:
    """``cv2.imwrite`` that raises instead of silently returning False (disk full, bad path,
    read-only folder), so the raster is not recorded as preprocessed with missing files."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"cv2.imwrite failed for {path}")


warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# DEFLATE / COMPRESSED-TIF SUPPORT
# ─────────────────────────────────────────────────────────────────────────────

def _configure_runtime() -> None:
    # Limit GDAL threads to avoid massive contention when running 10+ worker processes.
    os.environ.setdefault("GDAL_NUM_THREADS", "2")
    os.environ.setdefault("GDAL_TIFF_INTERNAL_MASK", "YES")
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("VSI_CACHE", "TRUE")
    os.environ.setdefault("VSI_CACHE_SIZE", str(128 * 1024 * 1024))
    try:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        from utils.ecw_compat import ensure_ecw_driver
        ensure_ecw_driver()
    except Exception as _ecw_err:
        log.debug("[ECW] ensure_ecw_driver skipped at import: %s", _ecw_err)


# Apply once at import time so every rasterio.open() call benefits.
_configure_runtime()


def normalise_dbf_value(value) -> str:
    """Normalize noisy DBF categorical values for stable config-map lookup."""
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def find_attribute_column(gdf, candidates) -> Optional[str]:
    """Return the actual GeoDataFrame column matching any candidate name."""
    if gdf is None or not hasattr(gdf, "columns"):
        return None
    if isinstance(candidates, (str, bytes)):
        candidates = [candidates]

    cols = list(gdf.columns)
    if not cols:
        return None

    for candidate in candidates:
        if candidate in gdf.columns:
            return str(candidate)

    lower_map = {str(col).lower(): str(col) for col in cols}
    for candidate in candidates:
        match = lower_map.get(str(candidate).lower())
        if match is not None:
            return match

    norm_map = {normalise_dbf_value(col): str(col) for col in cols}
    for candidate in candidates:
        match = norm_map.get(normalise_dbf_value(candidate))
        if match is not None:
            return match
    return None


_FLOAT_INT_RE = re.compile(r"^\s*(\d+)\.0+\s*$")
_NEGATIVE_NUMBER_RE = re.compile(r"^\s*-\s*\d")
_PLAIN_INT_RE = re.compile(r"^\s*(\d+)\s*$")
_NUMERIC_TOKEN_RE = re.compile(r"^[0-9_]+$")


def canonical_mapped_label(raw_value, value_map: dict, default=None):
    """Map a raw DBF value to a canonical class label.

    1. Float-coded / zero-padded integers ('14.0', '01') become '14' / '1'; negative numbers
       (nodata sentinels such as '-1') are never mapped.
    2. Exact match on the normalised value (case / punctuation insensitive).
    3. Otherwise a *token-boundary* match: a map key (>= 3 chars, not numeric) must appear
       in the value as whole '_'-separated tokens (e.g. 'rcc_roof' -> 'rcc'); the longest
       such key wins. Numeric codes are never fuzzy-matched, so '13' is not read as '1',
       and short strings do not match as substrings of long keys.
    Anything else returns ``default``.
    """
    text = "" if raw_value is None else str(raw_value)
    if _NEGATIVE_NUMBER_RE.match(text):
        return default  # '-1' / '-999' are nodata sentinels, never the class '1'
    m = _FLOAT_INT_RE.match(text) or _PLAIN_INT_RE.match(text)
    if m:
        text = str(int(m.group(1)))  # '14.0' -> '14', '01' -> '1'
    raw = normalise_dbf_value(text)
    if not raw:
        return default

    for key, label in value_map.items():
        if normalise_dbf_value(key) == raw:
            return label

    if _NUMERIC_TOKEN_RE.match(raw):
        return default

    padded = f"_{raw}_"
    best_len, best_label = 0, default
    for key, label in value_map.items():
        key_norm = normalise_dbf_value(key)
        if len(key_norm) < 3 or _NUMERIC_TOKEN_RE.match(key_norm):
            continue
        if f"_{key_norm}_" in padded and len(key_norm) > best_len:
            best_len, best_label = len(key_norm), label
    return best_label


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# Only these extensions are treated as rasters
RASTER_EXTS = {".tif", ".tiff", ".ecw", ".img", ".vrt", ".jp2"}


# ─────────────────────────────────────────────────────────────────────────────
# YOLO LABEL FORMATTER  (used by the infrastructure tile extractor)
# ─────────────────────────────────────────────────────────────────────────────


def _format_yolo_label(
    cid: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    use_obb: bool = False,
) -> str:
    """Return regular YOLO or YOLO-OBB label text for an axis-aligned box."""

    if not use_obb:
        return f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

    x1 = max(0.0, min(1.0, cx - bw / 2.0))
    y1 = max(0.0, min(1.0, cy - bh / 2.0))
    x2 = max(0.0, min(1.0, cx + bw / 2.0))
    y2 = y1
    x3 = x2
    y3 = max(0.0, min(1.0, cy + bh / 2.0))
    x4 = x1
    y4 = y3
    return (
        f"{cid} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f} "
        f"{x3:.6f} {y3:.6f} {x4:.6f} {y4:.6f}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 DATA EXTRACTION  (building crops for 2A, infrastructure tiles for 2B)
# ─────────────────────────────────────────────────────────────────────────────


def _extract_crops_streaming(
    raster_path: Path,
    built_up_shp: Optional[Path],
    roof_col,
    roof_type_map: dict,
    out_dir: str,
    crop_size: int,
    min_px: int,
) -> int:
    if built_up_shp is None or not built_up_shp.exists():
        return 0

    import geopandas as gpd

    gdf = gpd.read_file(str(built_up_shp))

    saved = 0
    import re

    stem = re.sub(r"[^\w]", "_", raster_path.stem)[:50]
    folder_name = re.sub(r"[^\w]", "_", raster_path.parent.name)[:30]

    from pathlib import Path

    import cv2
    import numpy as np
    import rasterio

    with rasterio.open(str(raster_path)) as src:
        crs = src.crs
        H, W = src.height, src.width
        stretch = raster_stretch_params(src)  # per-raster 8-bit mapping (None for uint8)

        if crs is None:
            log.warning("      %s: raster has no CRS - assuming the shapefile matches it", raster_path.name)
        elif gdf.crs and gdf.crs != crs:
            try:
                gdf = gdf.to_crs(crs)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot reproject {built_up_shp.name} from {gdf.crs} to {crs}: {exc}"
                ) from exc
        elif not gdf.crs:
            log.warning("      %s has no CRS - assuming it matches the raster", built_up_shp.name)

        # gdf.iterrows builds a fresh Series per row — slow on 10K+ buildings.
        # Pull the columns we need into native arrays once, then iterate.
        geoms_arr = gdf.geometry.values
        roof_candidates = list(roof_col) if isinstance(roof_col, (list, tuple)) else [roof_col]
        roof_candidates.extend(["Roof_type", "roof_type", "type", "Type"])
        actual_roof_col = find_attribute_column(gdf, roof_candidates)
        if actual_roof_col:
            types_arr = gdf[actual_roof_col].astype(object).values
        else:
            log.warning(
                "      [WARN crops] No rooftop type column found in %s; "
                "writing crops as Other", built_up_shp.name
            )
            types_arr = np.full(len(gdf), "other", dtype=object)

        # Pre-resolve the label for every distinct raw type once. The
        # original code re-ran the dict + substring fallback per row.
        label_cache: dict = {}
        unmapped_roof: dict = {}

        def _label_for(raw) -> str:
            key = "" if raw is None else str(raw)
            if key in label_cache:
                return label_cache[key]
            lbl = canonical_mapped_label(key, roof_type_map, default=None)
            if lbl is None:
                unmapped_roof[key] = unmapped_roof.get(key, 0) + 1
                lbl = "Other"
            label_cache[key] = lbl
            return lbl

        # GDAL Dataset is not thread-safe, so reads stay on the main thread.
        # The encode+write step (cv2.imwrite) releases the GIL, so we
        # background it onto a small thread pool to overlap with the next
        # tile's read.
        from concurrent.futures import ThreadPoolExecutor
        from tqdm import tqdm

        pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        futures = []
        n_failed = 0
        label_dir_cache: dict = {}

        try:
            for idx in range(len(geoms_arr)):
                geom = geoms_arr[idx]
                if geom is None or geom.is_empty:
                    continue

                raw_type = types_arr[idx] if idx < len(types_arr) else "other"
                label = _label_for(raw_type)
                label_dir = label_dir_cache.get(label)
                if label_dir is None:
                    label_dir = Path(out_dir) / label
                    label_dir.mkdir(parents=True, exist_ok=True)
                    label_dir_cache[label] = label_dir

                try:
                    minx, miny, maxx, maxy = geom.bounds
                    r1, c1 = src.index(minx, maxy)
                    r2, c2 = src.index(maxx, miny)
                    if r1 > r2:
                        r1, r2 = r2, r1
                    if c1 > c2:
                        c1, c2 = c2, c1
                    r1, r2 = max(0, min(r1, r2)), min(H, max(r1, r2))
                    c1, c2 = max(0, min(c1, c2)), min(W, max(c1, c2))
                    if r2 - r1 < min_px or c2 - c1 < min_px:
                        continue

                    win = rasterio.windows.Window(c1, r1, c2 - c1, r2 - r1)
                    n_b = src.count
                    if n_b >= 3:
                        crop = src.read([1, 2, 3], window=win).transpose(1, 2, 0)
                    else:
                        band = src.read(1, window=win)
                        crop = np.stack([band] * 3, axis=-1)

                    if crop.dtype != np.uint8:
                        crop = to_uint8(crop, stretch)

                    crop = cv2.resize(
                        crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA
                    )
                    out_p = str(label_dir / f"{folder_name}_bldg{idx:06d}_{stem}.png")
                    bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                    futures.append(pool.submit(cv2.imwrite, out_p, bgr))
                    saved += 1
                except Exception as exc:
                    n_failed += 1
                    log.debug("crop %d of %s failed: %s", idx, raster_path.name, exc)

            # Drain the write queue.
            for f in futures:
                try:
                    if not f.result():
                        n_failed += 1
                        saved -= 1
                except Exception:
                    n_failed += 1
                    saved -= 1
        finally:
            pool.shutdown(wait=True)

        if n_failed:
            log.warning("      %d building crop(s) of %s could not be written", n_failed, raster_path.name)
        if unmapped_roof:
            top = sorted(unmapped_roof.items(), key=lambda kv: -kv[1])[:5]
            log.warning(
                "      %s: %d roof-type value(s) are not in ROOF_TYPE_MAP and were labelled 'Other' "
                "(top: %s)", built_up_shp.name, sum(unmapped_roof.values()), top,
            )

    return saved


def _extract_infra_streaming(
    raster_path: Path,
    utility_shps: List[Path],
    infra_col,
    infra_type_map: dict,
    class_names: List[str],
    out_img_dir: str,
    out_label_dir: str,
    tile_size: int,
    buffer_px: int = 20,
    class_buffer_px: Optional[Dict[str, int]] = None,
    neg_tile_ratio: float = 0.0,
    use_obb: bool = False,
) -> int:
    """
    Generate YOLO labels for infrastructure by reading only the tiles that
    contain annotated features — never loads the full raster.

    Improvements over original:
      • Class-specific bounding box sizes (driven by ``class_buffer_px`` arg;
        config currently sets transformer=100, overhead_tank=80, well=40)
      • Tiles centered on objects instead of grid-snapped (no edge cropping)
      • Negative tile sampling to reduce false positive rate
    """
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    cls_to_id = {c.lower(): i for i, c in enumerate(class_names)}
    id_to_name = {i: c.lower() for i, c in enumerate(class_names)}
    total = 0

    # Per-raster prefix prevents label collisions when multiple TIFs share the
    # same YOLO_DIR — without it, two rasters with an object at the same pixel
    # offset would overwrite each other's tiles silently.
    folder_name = re.sub(r"[^\w]", "_", raster_path.parent.name)[:30]
    safe_prefix = f"{folder_name}_" + re.sub(r"[^\w]", "_", raster_path.stem)[:40]

    with rasterio.open(str(raster_path)) as src:
        crs = src.crs
        geo_transform = src.transform
        H, W = src.height, src.width

    from collections import defaultdict

    # Collect all infra objects with their pixel coordinates
    infra_objects: List[Tuple[int, int, int]] = []  # (class_id, px_col, px_row)

    # Inverse transform is constant for this raster — hoist out of the loop.
    inv_t = ~geo_transform
    # Pre-resolve every raw type to a class id once. ``infra_type_map`` lookups
    # ran per row before, including the substring fallback.
    _cid_cache: dict = {}
    unmapped_infra: dict = {}

    def _cid_for(raw: str) -> int:
        if raw in _cid_cache:
            return _cid_cache[raw]
        cls_name = canonical_mapped_label(raw, infra_type_map, default=None)
        cid = cls_to_id.get(str(cls_name).lower(), -1) if cls_name else -1
        if cid < 0 and raw:
            unmapped_infra[raw] = unmapped_infra.get(raw, 0) + 1
        _cid_cache[raw] = cid
        return cid

    for shp_path in utility_shps:
        try:
            gdf = gpd.read_file(str(shp_path))
        except Exception:
            continue

        if crs is not None and gdf.crs and gdf.crs != crs:
            try:
                gdf = gdf.to_crs(crs)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot reproject {shp_path.name} from {gdf.crs} to {crs}: {exc}"
                ) from exc

        # iterrows materialises a Series per row; use the underlying arrays.
        geoms_arr = gdf.geometry.values
        infra_candidates = list(infra_col) if isinstance(infra_col, (list, tuple)) else [infra_col]
        infra_candidates.extend(
            ["Utility_Ty", "utility_type", "Utility_Type", "type", "Type", "name", "Name"]
        )
        actual_infra_col = find_attribute_column(gdf, infra_candidates)
        if actual_infra_col:
            raws = gdf[actual_infra_col].astype(object).fillna("").values
        else:
            log.warning(
                "      [WARN infra] No infrastructure type column found in %s; "
                "columns=%s", shp_path.name, list(gdf.columns)
            )
            raws = np.full(len(gdf), "", dtype=object)

        for k in range(len(geoms_arr)):
            raw = str(raws[k] or "").lower().strip()
            cid = _cid_for(raw)
            if cid < 0:
                continue

            geom = geoms_arr[k]
            if geom is None or geom.is_empty:
                continue

            try:
                pt = geom.centroid
                pc_f, pr_f = inv_t * (pt.x, pt.y)
                pr, pc = int(pr_f), int(pc_f)
                if pr < 0 or pr >= H or pc < 0 or pc >= W:
                    continue
                infra_objects.append((cid, int(pc), int(pr)))
                total += 1
            except Exception:
                continue

    if unmapped_infra:
        top = sorted(unmapped_infra.items(), key=lambda kv: -kv[1])[:5]
        log.warning(
            "      %d utility feature(s) have a type that is not in INFRA_TYPE_MAP and were "
            "skipped (top: %s)", sum(unmapped_infra.values()), top,
        )

    if not infra_objects:
        log.info("      No infrastructure features found")
        return 0

    # ── Group objects into CENTERED tiles ──────────────────────────────────
    # Instead of grid-snapping, center each tile on the object cluster.
    # Objects close together share a tile; isolated ones get their own.
    tile_contents: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    half = tile_size // 2

    for cid, pc, pr in infra_objects:
        # Center tile on this object
        tr = max(0, min(pr - half, H - tile_size))
        tc = max(0, min(pc - half, W - tile_size))
        # Snap to nearest existing tile if close (within half tile)
        merged = False
        for etr, etc in list(tile_contents.keys()):
            # Merge only into a tile that really contains the object: the origin of a tile
            # clamped at the raster edge can be up to half a tile away from the object's
            # ideal origin yet not cover it.
            if (
                abs(tr - etr) < half and abs(tc - etc) < half
                and etr <= pr < etr + tile_size and etc <= pc < etc + tile_size
            ):
                tile_contents[(etr, etc)].append((cid, pc, pr))
                merged = True
                break
        if not merged:
            tile_contents[(tr, tc)] = [(cid, pc, pr)]

    # ── Write positive tiles with class-specific bounding boxes ───────────
    # GDAL Dataset isn't thread-safe, so reads stay sequential; the encode+
    # write step (cv2.imwrite + text-file write) releases the GIL, so it's
    # safe to background it onto a small thread pool.
    from concurrent.futures import ThreadPoolExecutor as _Pool

    write_pool = _Pool(max_workers=min(8, os.cpu_count() or 4))
    write_futures = []

    def _write_tile(img_path, bgr, lbl_path, label_text):
        _imwrite(img_path, bgr)
        Path(lbl_path).write_text(label_text)

    objs_arr = np.asarray(infra_objects, dtype=np.int64)  # columns: class_id, px_col, px_row

    try:
        with rasterio.open(str(raster_path)) as src:
            n_b = src.count
            stretch = raster_stretch_params(src)  # per-raster 8-bit mapping (None for uint8)
            for (tr, tc), _own_pts in tile_contents.items():
                r2, c2 = min(tr + tile_size, H), min(tc + tile_size, W)
                ph, pw = r2 - tr, c2 - tc
                if ph <= 0 or pw <= 0:
                    continue
                # Label EVERY object whose centre lies inside this tile, not only the ones
                # that were merged into it: a visible but unlabelled object would be a
                # false-negative training target.
                inside = (
                    (objs_arr[:, 1] >= tc) & (objs_arr[:, 1] < tc + pw)
                    & (objs_arr[:, 2] >= tr) & (objs_arr[:, 2] < tr + ph)
                )
                pts = [(int(_k), int(_pc), int(_pr)) for _k, _pc, _pr in objs_arr[inside]]

                try:
                    win = rasterio.windows.Window(tc, tr, pw, ph)  # type: ignore
                    if n_b >= 3:
                        tile = src.read([1, 2, 3], window=win).transpose(1, 2, 0)
                    else:
                        band = src.read(1, window=win)
                        tile = np.stack([band] * 3, axis=-1)
                    if tile.dtype != np.uint8:
                        tile = to_uint8(tile, stretch)
                except Exception:
                    continue

                if tile is None or tile.size == 0 or 0 in tile.shape:
                    continue

                name = f"{safe_prefix}_infra_{tr:06d}_{tc:06d}"
                lines = []
                for cid, pc, pr in pts:
                    cls_name_lower = id_to_name.get(cid, "")
                    if class_buffer_px and cls_name_lower in class_buffer_px:
                        buf = class_buffer_px[cls_name_lower]
                    else:
                        buf = buffer_px

                    # Fixed-size box around the centroid, clipped to the tile.
                    bx1 = max(0.0, (pc - buf - tc) / pw)
                    bx2 = min(1.0, (pc + buf - tc) / pw)
                    by1 = max(0.0, (pr - buf - tr) / ph)
                    by2 = min(1.0, (pr + buf - tr) / ph)
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    lines.append(
                        _format_yolo_label(
                            cid, (bx1 + bx2) / 2.0, (by1 + by2) / 2.0, bx2 - bx1, by2 - by1,
                            use_obb=use_obb,
                        )
                    )

                bgr = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
                write_futures.append(write_pool.submit(
                    _write_tile,
                    str(Path(out_img_dir) / f"{name}.png"),
                    bgr,
                    str(Path(out_label_dir) / f"{name}.txt"),
                    "\n".join(lines),
                ))

            # ── Negative tile sampling ────────────────────────────────────
            if neg_tile_ratio > 0:
                import random

                # Deterministic per raster: same negatives on every run.
                random = random.Random(zlib.crc32(safe_prefix.encode("utf-8")))
                n_neg = max(1, int(len(tile_contents) * neg_tile_ratio))
                occupied = set(tile_contents.keys())
                neg_count = 0
                attempts = 0
                max_attempts = n_neg * 10

                while neg_count < n_neg and attempts < max_attempts:
                    attempts += 1
                    rand_r = random.randint(0, max(0, H - tile_size))
                    rand_c = random.randint(0, max(0, W - tile_size))

                    too_close = any(
                        abs(rand_r - etr) < tile_size and abs(rand_c - etc) < tile_size
                        for etr, etc in occupied
                    )
                    if too_close:
                        continue

                    r2, c2 = min(rand_r + tile_size, H), min(rand_c + tile_size, W)
                    ph, pw = r2 - rand_r, c2 - rand_c
                    if ph <= 0 or pw <= 0:
                        continue

                    try:
                        win = rasterio.windows.Window(rand_c, rand_r, pw, ph)
                        if n_b >= 3:
                            tile = src.read([1, 2, 3], window=win).transpose(1, 2, 0)
                        else:
                            band = src.read(1, window=win)
                            tile = np.stack([band] * 3, axis=-1)
                        if tile.dtype != np.uint8:
                            tile = to_uint8(tile, stretch)
                    except Exception:
                        continue

                    if tile.max() < 10:
                        continue

                    name = f"{safe_prefix}_infra_neg_{rand_r:06d}_{rand_c:06d}"
                    bgr = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
                    write_futures.append(write_pool.submit(
                        _write_tile,
                        str(Path(out_img_dir) / f"{name}.png"),
                        bgr,
                        str(Path(out_label_dir) / f"{name}.txt"),
                        "",
                    ))
                    neg_count += 1

                if neg_count > 0:
                    log.info(f"      Negative tiles: {neg_count} (no-infra background)")

        # Drain queued writes before we return; a failed write must surface (the raster is
        # then not recorded as done) instead of silently leaving tiles without images/labels.
        for f in write_futures:
            f.result()
    finally:
        write_pool.shutdown(wait=True)

    log.info(
        f"      Infrastructure objects: {total}  |  Positive tiles: {len(tile_contents)}"
    )
    return total


# ─────────────────────────────────────────────────────────────────────────────
# RECURSIVE DATASET-ROOT PREPROCESSING  (migrated from data_prep_and_rasterization.py)
# ─────────────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = ROOT / "dataset"
DEFAULT_PATCH_DIR = DEFAULT_DATA_ROOT / "patches"
DEFAULT_MASK_DIR = DEFAULT_DATA_ROOT / "patch_masks"

RASTER_EXTS = {".tif", ".tiff", ".ecw", ".img", ".vrt", ".jp2"}
IGNORED_DIRS = {
    ".git", ".idea", ".pytest_cache", "__pycache__",
    "build", "dist", "logs", "outputs",
    "venv", ".venv", "env", "wandb",
    "patches", "patch_masks", "masks", "yolo_infra", "building_crops", "checkpoints",
}
IGNORED_FILE_SUFFIXES = {
    ".aux", ".aux.xml", ".cpg", ".dbf", ".prj",
    ".sbn", ".sbx", ".shx", ".xml", ".ovr", ".rrd", ".pyrx",
}

DEFAULT_ROLE_MAP: dict[str, int] = {
    "built_up_area_type": 1,
    "built_up_area_typ": 1,
    "building": 1,
    "buildings": 1,
    "road": 2,
    "road_centre_line": 2,
    "road_center_line": 2,
    "water_body": 3,
    "water_body_line": 3,
    "waterbody_point": 3,
    "waterbody": 3,
}


@dataclass(slots=True)
class ProcessingUnit:
    folder: Path
    rasters: list[Path]
    shapefiles: list[Path]


@dataclass(slots=True)
class VectorLayer:
    class_id: int
    name: str
    geometries: tuple
    spatial_index: object | None


def _normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _resolve_role_map(role_map: Mapping[str, object] | None) -> dict[str, int]:
    resolved = dict(DEFAULT_ROLE_MAP)
    if not role_map:
        return resolved
    for key, value in role_map.items():
        class_id = value[0] if isinstance(value, (tuple, list)) else value
        try:
            resolved[_normalize_name(key)] = int(class_id)
        except Exception:
            continue
    return resolved


def _is_noise_file(path: Path) -> bool:
    lower = path.name.lower()
    if lower.startswith("."):
        return True
    if any(lower.endswith(sfx) for sfx in IGNORED_FILE_SUFFIXES):
        return True
    if ".shp." in lower and lower.endswith(".lock"):
        return True
    return False


_CRS_SUFFIX_RE = re.compile(r"[_\-]?(?:epsg[_\-]?)?(?:3857|4326|3395|326\d{2}|327\d{2})$")


def _ortho_key(path: Path) -> str:
    """Stem without a trailing CRS code, e.g. ``VILLAGE_3857`` -> ``village``."""
    return _CRS_SUFFIX_RE.sub("", path.stem.lower())


def _drop_duplicate_ecw(rasters: list[Path]) -> list[Path]:
    """Skip an .ecw when a non-ECW raster of the same ortho (same stem up to a CRS suffix)
    is in the same folder: processing both would write the same imagery twice under
    different names and leak it across the raster-level train/val split."""
    groups: dict[str, list[Path]] = {}
    for p in rasters:
        groups.setdefault(_ortho_key(p), []).append(p)
    kept: list[Path] = []
    for group in groups.values():
        non_ecw = [p for p in group if p.suffix.lower() != ".ecw"]
        if non_ecw and len(non_ecw) < len(group):
            skipped = [p.name for p in group if p.suffix.lower() == ".ecw"]
            log.info("Skipping duplicate ECW %s (same ortho as %s)", skipped, [p.name for p in non_ecw])
            kept.extend(non_ecw)
        else:
            kept.extend(group)
    return sorted(kept)


def discover_processing_units(root: Path) -> list[ProcessingUnit]:
    root = Path(root)
    units: list[ProcessingUnit] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".")]
        current = Path(dirpath)
        rasters: list[Path] = []
        shapefiles: list[Path] = []
        for filename in filenames:
            path = current / filename
            if _is_noise_file(path):
                continue
            suffix = path.suffix.lower()
            if suffix in RASTER_EXTS:
                rasters.append(path)
            elif suffix == ".shp":
                shapefiles.append(path)
        if rasters:
            units.append(
                ProcessingUnit(
                    folder=current,
                    rasters=_drop_duplicate_ecw(rasters),
                    shapefiles=sorted(shapefiles),
                )
            )
    return units


def _safe_prefix(path: Path) -> str:
    """Unique-per-raster filename prefix: ``<parent folder>_<stem>``.

    Including the folder prevents two rasters with the same stem (e.g. ``ortho.tif``
    in different villages) from overwriting each other's patches.
    """
    stem = re.sub(r"[^\w]+", "_", path.stem)[:50].strip("_")
    folder = re.sub(r"[^\w]+", "_", path.parent.name)[:30].strip("_")
    return "_".join(x for x in (folder, stem) if x) or "raster"


_LINE_TYPES = {"LineString", "MultiLineString", "LinearRing"}
_POINT_TYPES = {"Point", "MultiPoint"}


def _load_vector_layer(
    shp_path: Path,
    target_crs,
    class_id: int,
    pixel_size: float | None = None,
    line_buffer_px: float = 0.0,
    point_buffer_px: float = 0.0,
) -> VectorLayer | None:
    """Load a shapefile as a rasterisable layer.

    Lines and points would otherwise burn as 1-pixel labels (a real road/stream is tens
    of pixels wide), so when ``pixel_size`` (CRS units per pixel) is given they are
    buffered by ``line_buffer_px`` / ``point_buffer_px`` pixels.
    """
    if class_id <= 0:
        return None
    try:
        gdf = gpd.read_file(str(shp_path))
    except Exception:
        return None
    if len(gdf) == 0:
        return None
    if gdf.crs is None:
        raise ValueError(f"Shapefile has no CRS: {shp_path}")
    if target_crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)
    if len(gdf) == 0:
        return None
    geometries = []
    for geom in gdf.geometry.values:
        if geom is None or geom.is_empty:
            geometries.append(None)
            continue
        if pixel_size:
            if geom.geom_type in _LINE_TYPES and line_buffer_px > 0:
                geom = geom.buffer(line_buffer_px * pixel_size)
            elif geom.geom_type in _POINT_TYPES and point_buffer_px > 0:
                geom = geom.buffer(point_buffer_px * pixel_size)
        if not geom.is_valid:
            try:
                geom = geom.buffer(0)
            except Exception:
                geometries.append(None)
                continue
        if geom is None or geom.is_empty:
            geometries.append(None)
            continue
        geometries.append(geom)
    if not geometries:
        return None
    spatial_index = None
    try:
        # Built from the FINAL geometries (after validity fixes and line/point buffering) so
        # that a buffered feature whose centre-line lies just outside a tile is still found.
        spatial_index = gpd.GeoSeries(list(geometries)).sindex
    except Exception:
        pass
    return VectorLayer(
        class_id=class_id,
        name=shp_path.stem,
        geometries=tuple(geometries),
        spatial_index=spatial_index,
    )


def _iter_tile_windows(width: int, height: int, patch_size: int, stride: int) -> Iterable[rasterio.windows.Window]:
    """Training windows: every window lies fully inside the raster (the last row/column is
    flush with the far edge), so there are no mostly-black padded tail windows. Only a
    raster smaller than one patch yields a (boundless, zero-padded) window."""
    patch_size = int(patch_size)
    stride = max(1, int(stride))
    for row in tile_starts(height, patch_size, stride):
        for col in tile_starts(width, patch_size, stride):
            yield rasterio.windows.Window(col_off=col, row_off=row, width=patch_size, height=patch_size)


def _read_rgb_window(
    src: rasterio.io.DatasetReader, window: rasterio.windows.Window, stretch=None
) -> np.ndarray:
    """One window as uint8 RGB. ``stretch`` is the per-raster mapping from
    ``raster_stretch_params`` (None for uint8 rasters), so every window of a 12-bit / float
    raster is scaled identically (and identically to inference)."""
    band_count = min(3, src.count)
    indexes = list(range(1, band_count + 1))
    data = src.read(indexes=indexes, window=window, boundless=True, fill_value=0)
    return to_uint8(bands_to_rgb(data), stretch)


def _query_indices(layer: VectorLayer, tile_box):
    if layer.spatial_index is None:
        return range(len(layer.geometries))
    try:
        return layer.spatial_index.query(tile_box, predicate="intersects")
    except Exception:
        try:
            return layer.spatial_index.intersection(tile_box.bounds)
        except Exception:
            return range(len(layer.geometries))


# Overlap priority when layers of different classes cover the same pixel. Layers are burned
# lowest priority first, so the LAST painted class wins: building > road/bridge/rail > water.
# (A bridge over water is road; a house over a road polygon is a house.) This is independent
# of shapefile filenames.
_PAINT_PRIORITY = {3: 0, 2: 1, 1: 2}


def _rasterize_window(
    src_transform,
    layers: Sequence[VectorLayer],
    window: rasterio.windows.Window,
    patch_size: int,
) -> np.ndarray:
    mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
    tile_transform = rasterio.windows.transform(window, src_transform)
    tile_box = shapely_box(*rasterio.windows.bounds(window, src_transform))
    for layer in sorted(layers, key=lambda l: _PAINT_PRIORITY.get(l.class_id, -1)):
        shapes = []
        for idx in _query_indices(layer, tile_box):
            geom = layer.geometries[int(idx)]
            if geom is None or geom.is_empty:
                continue
            try:
                if not geom.intersects(tile_box):
                    continue
            except Exception:
                pass
            shapes.append((geom, layer.class_id))
        if not shapes:
            continue
        burned = rasterio.features.rasterize(
            shapes,
            out_shape=(patch_size, patch_size),
            transform=tile_transform,
            fill=0,
            dtype=np.uint8,
            merge_alg=rasterio.enums.MergeAlg.replace,
        )
        mask = np.where(burned > 0, burned, mask)
    return mask


def _load_checkpoint(checkpoint_path: Path) -> dict:
    if not checkpoint_path.exists():
        return {}
    try:
        return json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_checkpoint(checkpoint_path: Path, payload: dict) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(checkpoint_path)


def _raster_checkpoint_key(raster_path: Path, root: Path) -> str:
    try:
        return str(raster_path.relative_to(root).as_posix())
    except Exception:
        return raster_path.name


def _keep_background_tile(name: str, keep_fraction: float = 0.10) -> bool:
    """Deterministically keep ~``keep_fraction`` of pure-background tiles.

    Hash-based (not RNG-based) so repeated / resumed / parallel runs make the same
    decision for the same tile, independent of processing order.
    """
    return (zlib.crc32(name.encode("utf-8")) % 10_000) < int(keep_fraction * 10_000)


def _role_seg_id(role_map: Mapping[str, object] | None, shp_path: Path, role_key: str) -> int:
    if not role_map:
        return -1
    raw = role_map.get(shp_path.stem.lower())
    if raw is None:
        raw = role_map.get(role_key)
    if isinstance(raw, (tuple, list)):
        raw = raw[0]
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def process_raster(
    raster_path: Path,
    shapefiles: Sequence[Path],
    output_root: Path,
    role_map: Mapping[str, object] | None = None,
    patch_size: int = 512,
    overlap: float = 0.20,
    extract_stage2: bool = True,
    min_fg_ratio: float = 0.003,
    line_buffer_px: float = 3.0,
    point_buffer_px: float = 6.0,
) -> dict:
    """Write Stage-1 patches/masks for one raster and (optionally) the Stage-2A
    crops and Stage-2B YOLO tiles.

    Errors in any step propagate to the caller so the raster is NOT recorded as
    complete in the resume checkpoint.
    """
    resolved_roles = _resolve_role_map(role_map)
    stride = max(1, patch_size - int(round(patch_size * overlap)))
    images_dir = output_root / "patches"
    masks_dir = output_root / "patch_masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped_background = 0
    layer_cache: list[VectorLayer] = []
    built_up_shp = None
    utility_shps: list[Path] = []
    prefix = _safe_prefix(raster_path)

    with rasterio.open(str(raster_path)) as src:
        target_crs = src.crs
        _t = src.transform
        # CRS units per pixel (geometric mean, valid for any CRS / non-square pixels).
        pixel_size = float(abs(_t.a * _t.e - _t.b * _t.d) ** 0.5) or None
        for shp_path in shapefiles:
            role_key = _normalize_name(shp_path.stem)
            seg_id = _role_seg_id(role_map, shp_path, role_key)

            if seg_id == 1 or "built_up" in role_key:
                built_up_shp = shp_path
            if seg_id == 0 and "utility" in role_key:
                utility_shps.append(shp_path)

            class_id = resolved_roles.get(role_key)
            if class_id is None or class_id <= 0:
                continue
            layer = _load_vector_layer(
                shp_path, target_crs, class_id,
                pixel_size=pixel_size,
                line_buffer_px=line_buffer_px,
                point_buffer_px=point_buffer_px,
            )
            if layer is not None:
                layer_cache.append(layer)

        if layer_cache:
            src_transform = src.transform
            stretch = raster_stretch_params(src)  # None for uint8 rasters

            def _process_single_window(window, image):
                mask = _rasterize_window(src_transform, layer_cache, window, patch_size)
                row = int(window.row_off)
                col = int(window.col_off)
                name = f"{prefix}_{row:06d}_{col:06d}.png"
                # Near-empty tiles (foreground < min_fg_ratio, incl. completely empty ones)
                # are kept only for a deterministic ~10 % so the model still sees plain
                # background without it dominating the training set.
                fg_ratio = np.count_nonzero(mask) / mask.size
                if fg_ratio < min_fg_ratio and not _keep_background_tile(name):
                    return 0
                _imwrite(images_dir / name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                _imwrite(masks_dir / name, mask)
                return 1

            import concurrent.futures

            # Bound the thread pool: many raster processes run side by side.
            with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) // 4)) as pool:
                futures: set = set()

                def _collect(done_set):
                    nonlocal saved, skipped_background
                    for d in done_set:
                        if d.result() == 0:
                            skipped_background += 1
                        else:
                            saved += 1

                with tqdm(desc=f"    {raster_path.name[:20]} patches", leave=False) as pbar:
                    for window in _iter_tile_windows(src.width, src.height, patch_size, stride):
                        image = _read_rgb_window(src, window, stretch)
                        futures.add(pool.submit(_process_single_window, window, image))
                        # Bound memory usage by blocking if the queue gets too large.
                        while len(futures) > 50:
                            done, futures = concurrent.futures.wait(
                                futures, return_when=concurrent.futures.FIRST_COMPLETED
                            )
                            _collect(done)
                            pbar.update(len(done))
                    done = set(futures)
                    for f in concurrent.futures.as_completed(done):
                        pass
                    _collect(done)
                    pbar.update(len(done))

    n_crops = 0
    n_infra = 0
    if extract_stage2:
        import config as CFG

        if built_up_shp is not None:
            raw = CFG.SHP_LAYER_ROLES.get(built_up_shp.stem.lower(), (1, "type"))
            role_col = raw[1] if isinstance(raw, tuple) else "type"
            # Explicit roof columns first (Roof_type, bldg_type, ...): the generic 'type'
            # column of the layer role map is only the last resort.
            roof_col = [*CFG.STAGE2A.get("shp_roof_cols", ()), role_col]
            n_crops = _extract_crops_streaming(
                raster_path=raster_path,
                built_up_shp=built_up_shp,
                roof_col=roof_col,
                roof_type_map=CFG.ROOF_TYPE_MAP,
                out_dir=str(output_root / "building_crops"),
                crop_size=int(CFG.STAGE2A.get("crop_size", 160)),
                min_px=int(CFG.STAGE2A.get("min_crop_px", 16)),
            )
        if utility_shps:
            raw = CFG.SHP_LAYER_ROLES.get("utility", (0, "utility_type"))
            infra_col = raw[1] if isinstance(raw, tuple) else "utility_type"
            n_infra = _extract_infra_streaming(
                raster_path=raster_path,
                utility_shps=utility_shps,
                infra_col=infra_col,
                infra_type_map=CFG.INFRA_TYPE_MAP,
                class_names=CFG.STAGE2B.get("class_names", ["transformer", "well", "overhead_tank"]),
                # Flat layout; train.write_yolo_yaml() splits it into train/ and val/.
                out_img_dir=str(output_root / "yolo_infra" / "images"),
                out_label_dir=str(output_root / "yolo_infra" / "labels"),
                tile_size=int(CFG.STAGE2B.get("img_size", 640)),
                buffer_px=int(CFG.STAGE2B.get("buffer_px", 20)),
                class_buffer_px=dict(CFG.STAGE2B.get("class_buffer_px", {})),
                neg_tile_ratio=float(CFG.STAGE2B.get("neg_tile_ratio", 0.0)),
                use_obb=bool(CFG.STAGE2B.get("use_obb", False)),
            )

    gc.collect()
    return {
        "raster": str(raster_path),
        "saved": saved,
        "skipped_background": skipped_background,
        "layers": len(layer_cache),
        "crops": n_crops,
        "infra": n_infra,
    }


# Bump whenever the content written by process_raster changes, so rasters preprocessed by an
# older version are regenerated instead of being skipped by the resume checkpoint.
PREPROCESS_VERSION = 3  # 3: per-raster 8-bit stretch for 12/16-bit and float rasters


def preprocess_dataset_root(
    data_root: str | Path,
    output_root: str | Path | None = None,
    patch_size: int = 512,
    overlap: float = 0.20,
    role_map: Mapping[str, object] | None = None,
    resume: bool = True,
    checkpoint_name: str = ".preprocess_checkpoint.json",
    min_fg_ratio: float = 0.003,
    line_buffer_px: float = 3.0,
    point_buffer_px: float = 6.0,
) -> dict:
    _configure_runtime()
    data_root = Path(data_root)
    output_root = Path(output_root) if output_root is not None else DEFAULT_DATA_ROOT
    checkpoint_path = output_root / checkpoint_name
    state = _load_checkpoint(checkpoint_path) if resume else {}
    stale = [k for k, v in state.items() if not isinstance(v, dict) or v.get("version") != PREPROCESS_VERSION]
    if stale:
        log.warning(
            "%d raster(s) in %s were preprocessed by an older version and will be regenerated. "
            "Delete the old patches/, patch_masks/, building_crops/ and yolo_infra/ folders first, "
            "otherwise stale files from the previous windowing/labelling stay in the dataset.",
            len(stale), checkpoint_path,
        )
    units = discover_processing_units(data_root)
    if not units:
        return {
            "root": str(data_root),
            "rasters": 0,
            "failed": 0,
            "patches": 0,
            "skipped_background": 0,
            "checkpoint": str(checkpoint_path),
        }
    total_rasters = 0
    total_failed = 0
    total_patches = 0
    total_skipped_background = 0
    total_crops = 0
    total_infra = 0
    import concurrent.futures

    tasks = []
    for unit in units:
        for raster_path in unit.rasters:
            total_rasters += 1
            key = _raster_checkpoint_key(raster_path, data_root)
            meta = {
                "size": raster_path.stat().st_size,
                "mtime_ns": raster_path.stat().st_mtime_ns,
                "patch_size": int(patch_size),
                "overlap": float(overlap),
                "min_fg_ratio": float(min_fg_ratio),
                "line_buffer_px": float(line_buffer_px),
                "point_buffer_px": float(point_buffer_px),
                "version": PREPROCESS_VERSION,
            }
            if resume and state.get(key) == meta:
                continue
            tasks.append((raster_path, unit.shapefiles, key, meta))

    if tasks:
        # Each raster process also runs its own (bounded) thread pool.
        max_workers = max(1, min(8, (os.cpu_count() or 4) // 2))
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(
                    process_raster,
                    raster_path=t[0],
                    shapefiles=t[1],
                    output_root=output_root,
                    role_map=role_map,
                    patch_size=patch_size,
                    overlap=overlap,
                    min_fg_ratio=min_fg_ratio,
                    line_buffer_px=line_buffer_px,
                    point_buffer_px=point_buffer_px,
                ): t for t in tasks
            }
            
            from tqdm import tqdm
            for future in tqdm(
                concurrent.futures.as_completed(future_to_task),
                total=len(future_to_task),
                desc="Processing Rasters",
                unit="raster"
            ):
                t = future_to_task[future]
                key, meta = t[2], t[3]
                try:
                    result = future.result()
                    total_patches += int(result.get("saved", 0))
                    total_skipped_background += int(result.get("skipped_background", 0))
                    total_crops += int(result.get("crops", 0))
                    total_infra += int(result.get("infra", 0))
                    state[key] = meta
                except Exception as exc:
                    log.error(f"Raster {t[0].name} generated an exception: {exc}")
                    total_failed += 1

    if resume:
        _save_checkpoint(checkpoint_path, state)
    return {
        "root": str(data_root),
        "rasters": total_rasters,
        "failed": total_failed,
        "patches": total_patches,
        "skipped_background": total_skipped_background,
        "crops": total_crops,
        "infra": total_infra,
        "checkpoint": str(checkpoint_path),
    }


def build_preprocess_parser() -> argparse.ArgumentParser:
    import argparse
    parser = argparse.ArgumentParser(description="Recursive SVAMITVA preprocessing")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Alias for --no-resume")
    return parser


def preprocess_main(argv: Sequence[str] | None = None) -> int:
    args = build_preprocess_parser().parse_args(argv)
    no_resume = args.no_resume or args.clean
    # Without the layer-role map, utility layers are never collected (no Stage 2B data) and
    # bridge/railway layers are ignored; use the project map, as run_pipeline.py does.
    import config as _CFG

    summary = preprocess_dataset_root(
        data_root=args.data_root,
        output_root=args.output_root,
        patch_size=args.patch_size,
        overlap=args.overlap,
        role_map=_CFG.SHP_LAYER_ROLES,
        resume=not no_resume,
        min_fg_ratio=float(_CFG.STAGE1.get("min_fg_ratio", 0.003)),
        line_buffer_px=float(_CFG.STAGE1.get("line_buffer_px", 3.0)),
        point_buffer_px=float(_CFG.STAGE1.get("point_buffer_px", 6.0)),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(preprocess_main())
