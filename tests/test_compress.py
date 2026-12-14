"""Tests for the GeoTIFF compressor (planning is pure python; file tests need rasterio)."""
import math

import numpy as np
import pytest

from utils.compress import plan_size, split_grid


def test_plan_size_respects_resolution_and_limit_without_upsampling():
    assert plan_size(4000, 3000) == (4000, 3000)
    assert plan_size(4000, 3000, (0.05, 0.05), resolution_m=0.25) == (800, 600)
    assert plan_size(4000, 3000, (0.5, 0.5), resolution_m=0.25) == (4000, 3000)  # never upsample
    w, h = plan_size(100_000, 80_000, max_megapixels=25)
    assert w * h <= 25e6 and w * h > 24e6 and abs(w / h - 1.25) < 0.01
    with pytest.raises(ValueError):
        plan_size(100, 100, None, resolution_m=1.0)


def test_split_grid_covers_the_image_exactly_once():
    for width, height in [(1, 1), (5000, 5000), (12_345, 6_789)]:
        pieces = split_grid(width, height, 25)
        covered = np.zeros((height, width), np.uint8)
        for col, row, w, h in pieces:
            assert w * h <= 25e6
            covered[row:row + h, col:col + w] += 1
        assert covered.min() == covered.max() == 1


def _ortho(path, width=3000, height=2000, dtype="uint8", bands=3, crs="EPSG:32643", pixel=0.05):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    yy, xx = np.mgrid[0:height, 0:width]
    top = 200 if dtype == "uint8" else 3000  # 12-bit values in a 16-bit file
    data = np.stack([(xx * top // width + 1), (yy * top // height + 1), np.full((height, width), top // 2)])
    data = data[:bands].astype(dtype)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=bands, dtype=dtype,
                       crs=crs, transform=from_origin(500_000, 2_000_000, pixel, pixel)) as dst:
        dst.write(data)


def test_compression_shrinks_the_file_and_keeps_the_georeferencing(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from utils.compress import compress_geotiff

    source, small = tmp_path / "big.tif", tmp_path / "small.tif"
    _ortho(source)
    info = compress_geotiff(source, small, resolution_m=0.25)[0]
    assert info["width"] == 600 and info["height"] == 400 and info["bytes"] < source.stat().st_size / 20
    with rasterio.open(source) as a, rasterio.open(small) as b:
        assert b.crs == a.crs and b.count == 3 and b.dtypes[0] == "uint8"
        assert all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(a.bounds, b.bounds))
        assert math.isclose(b.transform.a, 0.25)
        # the content survives: red still increases left -> right, green top -> bottom
        data = b.read()
        assert data[0, 200, -10] > data[0, 200, 10] + 100 and data[1, -10, 300] > data[1, 10, 300] + 100


def test_split_keeps_full_resolution_and_places_every_piece(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from utils.compress import compress_geotiff

    source = tmp_path / "big.tif"
    _ortho(source, width=2600, height=1300)
    pieces = compress_geotiff(source, tmp_path / "out" / "p.tif", max_megapixels=1.0, split=True, lossless=True)
    assert len(pieces) == 6
    with rasterio.open(source) as src:
        full = src.read()
        for piece in pieces:
            with rasterio.open(piece["path"]) as part:
                col, row = (int(round(v)) for v in ~src.transform * (part.transform.c, part.transform.f))
                assert np.array_equal(part.read(), full[:, row:row + part.height, col:col + part.width])


def test_16_bit_input_becomes_usable_8_bit_and_source_is_never_overwritten(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from utils.compress import compress_geotiff

    source = tmp_path / "ortho16.tif"
    _ortho(source, width=800, height=600, dtype="uint16")
    compress_geotiff(source, tmp_path / "out.tif")
    with rasterio.open(tmp_path / "out.tif") as out:
        assert out.dtypes[0] == "uint8" and 90 < out.read(1).mean() < 165
    with pytest.raises(ValueError):
        compress_geotiff(source, source)


def test_web_job_downsamples_oversized_uploads_before_processing(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("torch")
    from deploy.service import run_job

    upload = tmp_path / "village.tif"
    _ortho(upload, width=600, height=400)
    seen = {}

    def fake_pipeline(raster, out_dir):
        from pathlib import Path

        with rasterio.open(raster) as src:
            seen["size"], profile = (src.width, src.height), src.profile
        profile.update(count=1, compress="deflate", photometric="minisblack")
        Path(out_dir).mkdir()
        with rasterio.open(Path(out_dir) / "village_segmask.tif", "w", **profile) as dst:
            dst.write(np.ones((1, seen["size"][1], seen["size"][0]), np.uint8))

    preview, _, summary = run_job(fake_pipeline, str(upload), limit_mp=0.06)
    assert seen["size"][0] * seen["size"][1] <= 60_000 < 600 * 400
    assert "Downsampled" in summary and preview.shape[1] == seen["size"][0]
