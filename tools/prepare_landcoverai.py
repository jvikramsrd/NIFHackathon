#!/usr/bin/env python
"""Turn the public LandCover.ai dataset into Stage-1 training patches.

    wget https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip
    unzip landcover.ai.v1.zip -d landcoverai
    python tools/prepare_landcoverai.py --source landcoverai
    python train.py --stage 1 --epochs 10

LandCover.ai is licensed CC BY-NC-SA 4.0 (non-commercial). Its imagery is 25-50 cm per pixel,
much coarser than ~5 cm drone orthophotos, so expect a model trained on it to do noticeably
worse on drone data.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# LandCover.ai ids: 1 building, 2 woodland, 3 water, 4 road
# This project:     0 background, 1 building, 2 road, 3 water
CLASS_MAP = {0: 0, 1: 1, 2: 0, 3: 3, 4: 2}


def remap(mask: np.ndarray) -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint8)
    for source, target in CLASS_MAP.items():
        lut[source] = target
    return lut[mask]


def convert(source: Path, out: Path, patch_size: int = 512, overlap: int = 102) -> int:
    """Write ``out/patches`` and ``out/patch_masks``; returns the number of patches."""
    import cv2
    import rasterio

    from data.preprocessing import _imwrite, _iter_tile_windows, _keep_background_tile, _read_rgb_window
    from utils.raster_io import raster_stretch_params

    images = sorted((source / "images").glob("*.tif"))
    if not images:
        raise SystemExit(f"no *.tif files in {source / 'images'}")
    image_dir, mask_dir = out / "patches", out / "patch_masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for image_path in images:
        mask_path = source / "masks" / image_path.name
        if not mask_path.exists():
            print(f"skipping {image_path.name}: no mask")
            continue
        with rasterio.open(image_path) as src, rasterio.open(mask_path) as msk:
            stretch = raster_stretch_params(src)
            for window in _iter_tile_windows(src.width, src.height, patch_size, patch_size - overlap):
                mask = remap(msk.read(1, window=window, boundless=True, fill_value=0))
                name = f"{image_path.stem}_{int(window.row_off):06d}_{int(window.col_off):06d}.png"
                if np.count_nonzero(mask) / mask.size < 0.003 and not _keep_background_tile(name):
                    continue
                rgb = _read_rgb_window(src, window, stretch)
                _imwrite(image_dir / name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                _imwrite(mask_dir / name, mask)
                written += 1
        print(f"{image_path.name}: {written} patches so far")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="folder containing images/ and masks/")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "dataset")
    args = ap.parse_args()
    print(f"wrote {convert(args.source, args.out)} patches to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
