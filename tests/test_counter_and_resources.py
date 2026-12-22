"""Detection counter and the low-memory / low-end-PC code paths."""
import json
import math

import numpy as np
import pytest

for _m in ("torch", "rasterio", "geopandas", "cv2"):
    pytest.importorskip(_m)

import geopandas as gpd  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import Polygon, box  # noqa: E402

from utils import counter, resources  # noqa: E402

CLASSES = ["background", "building", "road", "waterbody"]
INFRA = ["transformer", "overhead_tank", "well"]


def _summary(**kw):
    layers = {"building": gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10)], crs="EPSG:32643")}
    return counter.build_summary("img", CLASSES, layers, infra_names=INFRA, **kw)


# ── counter ──────────────────────────────────────────────────────────────────

def test_counts_every_type_and_total():
    dets = [{"class_name": "well", "conf": 0.5}, {"class_name": "well", "conf": 0.7}]
    s = _summary(roof_preds={0: "RCC", 1: "Tin"}, detections=dets)
    assert s["counts"] == {"building": 2, "road": 0, "waterbody": 0, "transformer": 0, "overhead_tank": 0, "well": 2}
    assert s["total"] == 4  # roof types describe the buildings, they are not extra objects
    assert s["roof_types"] == {"RCC": 1, "Tin": 1}
    assert s["area_m2"]["building"] == 200.0 and s["confidence"] == {"well": 0.6}
    assert s["not_checked"] == []


def test_stages_without_a_model_are_not_reported_as_zero():
    s = _summary()
    assert "transformer" not in s["counts"]
    assert s["not_checked"] == ["roof types", "infrastructure"]
    assert "Not checked" in counter.format_text(s) and "Not checked" in counter.format_markdown(s)


def test_area_is_in_real_square_metres():
    square = gpd.GeoDataFrame(geometry=[box(500000, 3300000, 500100, 3300100)], crs="EPSG:32643")
    assert counter.area_m2(square) == pytest.approx(10_000)
    for crs in ("EPSG:4326", "EPSG:3857"):  # degrees / distorted metres
        assert counter.area_m2(square.to_crs(crs)) == pytest.approx(10_000, rel=0.01)
    feet = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)], crs="EPSG:2263")
    assert counter.area_m2(feet) == pytest.approx(929.03, rel=1e-3)
    assert counter.area_m2(gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)])) is None


def test_log_line_round_trips_and_other_lines_are_ignored():
    s = _summary(roof_preds={0: "RCC", 1: "RCC"}, detections=[])
    line = "2026-01-01 00:00:00,000 - INFO - " + counter.to_line(s)
    assert counter.parse_line(line) == {**s["counts"], "roof:RCC": 2}
    assert counter.parse_line("Stage 1 done") is None


def test_batch_totals_and_files(tmp_path):
    a, b = _summary(detections=[]), _summary()
    b["area_m2"]["building"] = None
    m = counter.merge_summaries([a, b])
    assert m["counts"]["building"] == 4 and m["total"] == 4 and m["area_m2"]["building"] is None
    counter.write_summary(m, tmp_path, "batch")
    assert json.loads((tmp_path / "batch_counts.json").read_text(encoding="utf-8")) == m
    assert (tmp_path / "batch_counts.csv").read_text().splitlines()[-1] == "Total objects,4,,"


# ── resources ────────────────────────────────────────────────────────────────

def test_batches_are_small_on_cpu_and_never_exceed_the_config():
    cpu = torch.device("cpu")
    assert resources.pick_batch_size("seg", 12, cpu) == 1
    assert resources.pick_batch_size("clf", 2, cpu) == 2


def test_batches_follow_free_gpu_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    for free_gb, expected in ((15, 12), (4, 6), (0.3, 1)):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, f=free_gb: (int(f * 1e9), 0))
        assert resources.pick_batch_size("seg", 12, torch.device("cuda")) == expected


def test_gpu_out_of_memory_halves_the_batch_and_keeps_the_order():
    calls = []

    def fn(items):
        calls.append(len(items))
        if len(items) > 2:
            raise torch.cuda.OutOfMemoryError("too big")
        return [i * 10 for i in items]

    assert resources.run_halving(fn, [1, 2, 3, 4, 5]) == [10, 20, 30, 40, 50]
    assert max(calls[1:]) < 5

    def always(items):
        raise torch.cuda.OutOfMemoryError("too big")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        resources.run_halving(always, [1, 2])


def test_large_images_go_to_a_file_instead_of_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: 1000)
    img = resources.allocate_image((40, 50, 3), tmp_path)
    img[:] = 7
    assert img.shape == (40, 50, 3) and (tmp_path / "image.u8").stat().st_size == 6000
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: 10**9)
    (tmp_path / "ram").mkdir()
    resources.allocate_image((40, 50, 3), tmp_path / "ram")
    assert not any((tmp_path / "ram").iterdir())


def test_only_black_or_white_tiles_are_blank():
    flat = np.zeros((8, 8, 3), np.uint8)
    assert resources.is_blank(flat) and resources.is_blank(flat + 255)
    assert not resources.is_blank(flat + 90)  # calm water
    flat[5, 5] = 200
    assert not resources.is_blank(flat)


# ── inference ────────────────────────────────────────────────────────────────

class _Spy(torch.nn.Module):
    def __init__(self, nan_in_half=False):
        super().__init__()
        self.tiles, self.nan_in_half = 0, nan_in_half

    def forward(self, x):
        self.tiles += len(x)
        out = torch.zeros(len(x), 4, *x.shape[2:])
        out[:, 1] = 5.0
        if self.nan_in_half and torch.is_autocast_enabled("cpu"):
            out[:] = float("nan")
        return out


def test_blank_tiles_are_skipped_and_become_background():
    from utils.inference import sliding_window_segment

    img = np.zeros((64, 256, 3), np.uint8)
    img[:, 192:] = np.random.default_rng(0).integers(50, 200, (64, 64, 3))
    spy = _Spy()
    labels = sliding_window_segment(spy, img, 64, 0, 4, device=torch.device("cpu"), skip_blank=True)
    assert spy.tiles == 1 and (labels[:, :192] == 0).all() and (labels[:, 192:] == 1).all()


def test_half_precision_overflow_is_recomputed_in_full_precision():
    from utils.inference import sliding_window_segment

    img = np.full((64, 64, 3), 90, np.uint8)
    labels = sliding_window_segment(_Spy(True), img, 64, 0, 4, device=torch.device("cpu"), amp_dtype=torch.bfloat16)
    assert (labels == 1).all()


# ── raster reading ───────────────────────────────────────────────────────────

def _write(path, data, **kw):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2], count=data.shape[0],
                       dtype=data.dtype, crs="EPSG:32643", transform=from_origin(0, 100, 0.05, 0.05), **kw) as dst:
        dst.write(data)


@pytest.mark.parametrize("dtype,bands,tiled", [("uint8", 4, False), ("uint16", 3, True), ("float32", 1, True)])
def test_strip_reading_equals_reading_the_whole_image(tmp_path, dtype, bands, tiled):
    from utils.image_utils import bands_to_rgb, to_uint8
    from utils.raster_io import raster_stretch_params, read_rgb_uint8

    data = np.random.default_rng(1).integers(0, 250, (bands, 2300, 130)).astype(dtype)
    _write(tmp_path / "a.tif", data, **({"tiled": True, "blockxsize": 256, "blockysize": 256} if tiled else {}))
    with rasterio.open(tmp_path / "a.tif") as src:
        stretch = raster_stretch_params(src)
        whole = to_uint8(bands_to_rgb(src.read(list(range(1, min(bands, 3) + 1)))), stretch)
        assert np.array_equal(read_rgb_uint8(src, stretch, np.empty((2300, 130, 3), np.uint8)), whole)


def test_nodata_collar_is_cleared_but_white_roofs_are_not(tmp_path):
    from utils.raster_io import clear_nodata_collar

    data = np.full((3, 60, 60), 100, np.uint8)
    data[:, :, :10] = 255          # collar
    data[:, 30:40, 30:40] = 255    # over-exposed roof
    for nodata, collar_label in ((255, 0), (None, 1)):
        _write(tmp_path / "n.tif", data, nodata=nodata)
        labels = np.ones((60, 60), np.uint8)
        with rasterio.open(tmp_path / "n.tif") as src:
            clear_nodata_collar(src, labels)
        assert (labels[:, :10] == collar_label).all() and (labels[:, 10:] == 1).all()


def test_oriented_boxes_are_placed_correctly_on_rotated_rasters(tmp_path):
    from affine import Affine
    from utils.postprocess import detections_to_shapefile

    T = Affine.translation(500000, 3300000) * Affine.rotation(30) * Affine.scale(0.1, -0.1)
    det = {"class_id": 0, "class_name": "well", "conf": 0.9, "bbox_xyxy": [10, 20, 30, 30],
           "obb_xywhr": [20, 25, 20, 10, 0.0]}
    got = detections_to_shapefile([det], T, "EPSG:32643", str(tmp_path / "d.shp")).geometry.iloc[0]
    want = Polygon([T * p for p in ((10, 20), (30, 20), (30, 30), (10, 30))])
    assert got.symmetric_difference(want).area < 1e-6 and math.isclose(got.area, 2.0, rel_tol=1e-6)


# ── whole pipeline ───────────────────────────────────────────────────────────

def test_pipeline_counts_match_its_files_and_stale_layers_are_removed(tmp_path, monkeypatch):
    for m in ("segmentation_models_pytorch", "timm", "albumentations", "skimage"):
        pytest.importorskip(m)
    import inference.pipeline as P

    class Detector:
        def predict_batch(self, images):
            return [[{"class_id": 2, "class_name": "well", "conf": 0.8, "bbox_xyxy": [5.0, 5.0, 25.0, 25.0]}]
                    for _ in images]

    labels = np.zeros((400, 400), np.uint8)
    labels[20:60, 20:60] = labels[100:150, 100:150] = 1
    labels[300:320] = 2
    pipe = object.__new__(P.GeoIntelPipeline)
    pipe.device, pipe.seg, pipe.seg_tf = torch.device("cpu"), type("S", (), {"model": None}), None
    pipe.clf, pipe.clf_tf = None, None
    pipe.detector = Detector()
    monkeypatch.setattr(P, "sliding_window_segment", lambda **kw: labels.copy())
    _write(tmp_path / "v.tif", np.full((3, 400, 400), 90, np.uint8))
    out = tmp_path / "out"

    s = pipe.run(str(tmp_path / "v.tif"), str(out))
    assert s["counts"]["building"] == len(gpd.read_file(out / "v_building.shp")) == 2
    assert s["counts"]["road"] == 1 and s["counts"]["waterbody"] == 0 and s["counts"]["well"] == 1
    assert s["total"] == 4 and s["not_checked"] == ["roof types"]
    assert (out / "v_counts.csv").exists() and (out / "v_counts.json").exists()
    assert not list(out.glob(".geointel_tmp_*"))

    labels[:] = 0  # second run into the same folder: nothing there any more
    (out / "keep_me.shp").write_text("user file")
    assert pipe.run(str(tmp_path / "v.tif"), str(out))["counts"]["building"] == 0
    assert not (out / "v_building.shp").exists() and (out / "keep_me.shp").exists()


def test_shrinking_keeps_the_ground_position(tmp_path):
    from inference.pipeline import GeoIntelPipeline

    _write(tmp_path / "v.tif", np.full((3, 400, 600), 90, np.uint8))
    assert GeoIntelPipeline._shrink(tmp_path / "v.tif", tmp_path, 1.0) == tmp_path / "v.tif"
    small = GeoIntelPipeline._shrink(tmp_path / "v.tif", tmp_path, 0.06)
    with rasterio.open(tmp_path / "v.tif") as a, rasterio.open(small) as b:
        assert b.width * b.height <= 60_000 and np.allclose(a.bounds, b.bounds)
