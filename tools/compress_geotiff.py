#!/usr/bin/env python
"""Shrink large GeoTIFFs on your own computer before uploading them.

    pip install numpy rasterio

    python tools/compress_geotiff.py village.tif                     # one file, at most 25 MP
    python tools/compress_geotiff.py village.tif --resolution 0.25   # 25 cm per pixel
    python tools/compress_geotiff.py village.tif --split             # keep detail, several files
    python tools/compress_geotiff.py folder_of_tifs --out small/

The result stays georeferenced, so the shapefiles made from it line up with the original.
JPEG is lossy; use --lossless to keep exact 8-bit values.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def inputs(path: Path) -> list:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    return [path]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="a .tif file or a folder of them")
    ap.add_argument("--out", type=Path, help="output folder (default: next to the input)")
    ap.add_argument("--resolution", type=float, help="target metres per pixel (never upsamples)")
    ap.add_argument("--max-megapixels", type=float, default=25.0,
                    help="largest size per output file (default 25, the web app's limit; 0 = no limit)")
    ap.add_argument("--split", action="store_true", help="split into several files instead of downsampling")
    ap.add_argument("--lossless", action="store_true", help="DEFLATE instead of JPEG")
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality 1-95 (default 85)")
    args = ap.parse_args(argv)

    from utils.compress import compress_geotiff

    files = inputs(args.input)
    if not files:
        print(f"no .tif files in {args.input}", file=sys.stderr)
        return 1
    failed = 0
    for source in files:
        folder = args.out or source.parent
        try:
            written = compress_geotiff(
                source, folder / f"{source.stem}_web.tif",
                resolution_m=args.resolution,
                max_megapixels=args.max_megapixels or None,
                split=args.split,
                lossless=args.lossless,
                quality=args.quality,
            )
        except Exception as exc:
            print(f"{source.name}: failed - {exc}", file=sys.stderr)
            failed += 1
            continue
        total = sum(w["bytes"] for w in written)
        ground = written[0]["pixel_m"]
        print(
            f"{source.name}: {source.stat().st_size / 1e6:.1f} MB -> {total / 1e6:.1f} MB in "
            f"{len(written)} file(s)" + (f", {ground[0] * 100:.1f} cm per pixel" if ground else "")
        )
        for w in written:
            print(f"    {w['path']}  ({w['width']}x{w['height']})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
