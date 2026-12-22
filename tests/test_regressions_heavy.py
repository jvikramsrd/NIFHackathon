"""Regression tests for the math / data-prep review fixes. They need the heavy dependencies
(torch, rasterio, geopandas, cv2, albumentations, scikit-image) and skip when one is missing."""
import math
import re

import numpy as np
import pytest


def _need(*modules):
    """Skip the test when any optional dependency is missing."""
    for m in modules:
        pytest.importorskip(m)


TRAIN_DEPS = ("torch", "segmentation_models_pytorch", "timm", "albumentations", "cv2")


# ── split_dataset: exact, spread-out validation rasters ──────────────────────

def _write_split_dataset(tmp_path, n_rasters):
    cv2 = pytest.importorskip("cv2")
    img_dir, mask_dir = tmp_path / "img", tmp_path / "mask"
    img_dir.mkdir()
    mask_dir.mkdir()
    img = np.zeros((16, 16, 3), np.uint8)
    for r in range(n_rasters):
        fg = int(256 * (r + 1) / (n_rasters + 1))  # raster r has an increasing foreground ratio
        mask = np.zeros(256, np.uint8)
        mask[:fg] = 1
        for t in range(3):
            name = f"vill{r:02d}_ortho_{t * 410:06d}_000000.png"
            cv2.imwrite(str(img_dir / name), img)
            cv2.imwrite(str(mask_dir / name), mask.reshape(16, 16))
    return img_dir, mask_dir


@pytest.mark.parametrize("n_rasters", [5, 11, 13, 19, 23])
def test_split_dataset_holds_out_exactly_the_requested_number_of_rasters(tmp_path, n_rasters):
    _need("albumentations", "cv2", "torch")
    from data.dataset import split_dataset
    from utils.splits import n_val_groups

    img_dir, mask_dir = _write_split_dataset(tmp_path, n_rasters)
    train_ds, val_ds = split_dataset(str(img_dir), str(mask_dir), 0.15, 7, 4, 16)
    val_rasters = {p.stem.split("_ortho")[0] for p in val_ds.img_paths}
    train_rasters = {p.stem.split("_ortho")[0] for p in train_ds.img_paths}
    assert len(val_rasters) == n_val_groups(n_rasters, 0.15)
    assert val_rasters.isdisjoint(train_rasters)
    assert len(val_rasters) + len(train_rasters) == n_rasters


# ── label matching ───────────────────────────────────────────────────────────

def test_canonical_mapped_label_exact_numeric_and_token_matching():
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import config as CFG
    from data.preprocessing import canonical_mapped_label as f

    roof, infra = CFG.ROOF_TYPE_MAP, CFG.INFRA_TYPE_MAP
    assert f("Pucca RCC Slab", roof) == "RCC" and f("RCC Roof", roof) == "RCC"
    assert f("1.0", roof) == "RCC" and f("4.0", roof) == "Other"
    assert f("14", infra) == "well" and f("14.0", infra) == "well" and f("11.0", infra) == "transformer"
    # Unmapped codes are NOT guessed from substrings.
    for raw in ("13", "12", "100", "10", "pucca", "e", "t", "", None, float("nan")):
        assert f(raw, infra, default=None) is None, raw
    assert f("13", roof, default=None) is None and f("pucca", roof, default=None) is None
    # Nodata sentinels / signed numbers are never classes; zero-padded codes are normalised.
    assert f("-1", roof, default=None) is None and f("-1", infra, default=None) is None
    assert f("01", roof) == "RCC" and f("02", roof) == "Tiled"
    assert f("Hand Pump 2", infra) == "well" and f("Transformer-3", infra) == "transformer"


# ── ECW / TIF duplicates ─────────────────────────────────────────────────────

def test_discover_processing_units_skips_ecw_twin_of_a_tif(tmp_path):
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    from data.preprocessing import discover_processing_units

    for name in ("V.tif", "V_3857.ecw", "W_3857.ecw", "Z.tif"):
        (tmp_path / name).write_bytes(b"x")
    units = discover_processing_units(tmp_path)
    assert len(units) == 1
    assert [p.name for p in units[0].rasters] == ["V.tif", "W_3857.ecw", "Z.tif"]


# ── rasterization: priority, line buffering, windows ─────────────────────────

def _layer(cls, geoms):
    from data.preprocessing import VectorLayer

    return VectorLayer(class_id=cls, name=f"l{cls}", geometries=tuple(geoms), spatial_index=None)


def test_overlapping_layers_follow_building_road_water_priority_in_any_file_order():
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import rasterio.windows
    from rasterio.transform import from_origin
    from shapely.geometry import box
    from data.preprocessing import _rasterize_window

    tf = from_origin(0, 100, 1, 1)
    building = _layer(1, [box(10, 10, 20, 20)])
    water = _layer(3, [box(0, 0, 30, 30)])
    road = _layer(2, [box(15, 15, 40, 40)])
    win = rasterio.windows.Window(0, 0, 100, 100)
    import itertools

    for order in itertools.permutations([building, water, road]):
        m = _rasterize_window(tf, list(order), win, 100)
        assert m[100 - 18, 17] == 1  # building over water AND road
        assert m[100 - 26, 25] == 2  # road over water (a bridge over water is road)
        assert m[100 - 6, 5] == 3    # water only


def test_line_layers_are_buffered_to_a_visible_width(tmp_path):
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import geopandas as gpd
    import rasterio.windows
    from rasterio.transform import from_origin
    from shapely.geometry import LineString
    from data.preprocessing import _load_vector_layer, _rasterize_window

    shp = tmp_path / "road_centre_line.shp"
    gpd.GeoDataFrame({"id": [1]}, geometry=[LineString([(10, 50), (80, 50)])], crs="EPSG:3857").to_file(shp)
    win = rasterio.windows.Window(0, 0, 100, 100)
    tf = from_origin(0, 100, 1, 1)
    thin = _rasterize_window(tf, [_load_vector_layer(shp, "EPSG:3857", 2)], win, 100)
    wide = _rasterize_window(tf, [_load_vector_layer(shp, "EPSG:3857", 2, pixel_size=1.0, line_buffer_px=3.0)], win, 100)
    assert np.count_nonzero(thin[:, 40]) <= 2
    assert 5 <= np.count_nonzero(wide[:, 40]) <= 7


def test_training_windows_lie_inside_the_raster():
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    from data.preprocessing import _iter_tile_windows

    for size in (3000, 513, 1000):
        wins = list(_iter_tile_windows(size, size, 512, 410))
        assert all(w.col_off + 512 <= size and w.row_off + 512 <= size for w in wins)
        cover = np.zeros(size, bool)
        for w in wins:
            cover[int(w.row_off):int(w.row_off) + 512] = True
        assert cover.all()
    small = list(_iter_tile_windows(300, 400, 512, 410))
    assert len(small) == 1 and small[0].col_off == 0 and small[0].row_off == 0


# ── crop contrast ────────────────────────────────────────────────────────────

def test_luminance_contrast_keeps_roof_colour_and_normalises_exposure():
    _need("albumentations", "cv2", "torch")
    from data.dataset import stretch_crop_contrast as st

    rng = np.random.default_rng(0)
    tex = rng.normal(0, 25, (64, 64, 1))

    def crop(rgb):
        return np.clip(np.array(rgb)[None, None, :] + tex, 0, 255).astype(np.uint8)

    terracotta, grey, tin = (st(crop(c)) for c in ((185, 95, 65), (140, 140, 140), (70, 110, 170)))
    assert np.abs(terracotta.astype(int) - grey.astype(int)).mean() > 20  # colour survives
    assert np.abs(tin.astype(int) - grey.astype(int)).mean() > 20
    per_channel = [st(crop(c), mode="per_channel") for c in ((185, 95, 65), (140, 140, 140))]
    assert np.abs(per_channel[0].astype(int) - per_channel[1].astype(int)).mean() < 3  # old behaviour
    base = crop((140, 140, 140))
    brighter = np.clip(base.astype(int) + 40, 0, 255).astype(np.uint8)
    assert np.abs(st(base).astype(int) - st(brighter).astype(int)).mean() < 1  # exposure removed
    flat = np.tile(np.array([200, 100, 50], np.uint8), (16, 16, 1))
    assert tuple(st(flat)[0, 0]) == (210, 110, 60)  # no saturation of flat coloured roofs
    assert (st(np.full((8, 8, 3), 100, np.uint8)) == 127).all()
    with pytest.raises(ValueError):
        st(base, mode="nope")


# ── polygon thresholds are pixels, not CRS units ─────────────────────────────

def test_polygon_filters_scale_with_pixel_size(tmp_path):
    _need("rasterio", "geopandas", "cv2", "torch")
    import geopandas as gpd
    from rasterio.transform import from_origin
    from utils.postprocess import mask_to_shapefile

    mask = np.zeros((400, 400), np.uint8)
    mask[50:70, 50:70] = 1    # 20x20 px = 400 px  -> kept (threshold 80 px)
    mask[200:205, 200:205] = 1  # 5x5 px = 25 px    -> dropped
    for pixel in (0.05, 1.0, 1e-5):  # 5 cm, 1 m, degrees-like pixel
        out = tmp_path / f"px{pixel}"
        mask_to_shapefile(mask, from_origin(0, 400 * pixel, pixel, pixel), "EPSG:3857",
                          ["background", "building", "road", "waterbody"], str(out), "t")
        gdf = gpd.read_file(out / "t_building.shp")
        assert len(gdf) == 1
        assert gdf.geometry.iloc[0].area == pytest.approx(400 * pixel ** 2, rel=0.2)


# ── post-processing ──────────────────────────────────────────────────────────

def test_clean_mask_never_lets_road_closing_overwrite_a_building():
    _need("cv2", "torch")
    import config as CFG
    from utils.postprocess import clean_segmentation_mask

    mask = np.zeros((200, 200), np.uint8)
    mask[58:68, 0:50] = 2       # road, left of a building
    mask[58:68, 63:200] = 2     # road, right of it (13 px gap < the road closing kernel)
    mask[55:70, 50:63] = 1      # the building: 13x15 = 195 px
    out = clean_segmentation_mask(mask, dict(CFG.STAGE1))
    assert (out[58:68, 50:63] == 1).all()


def test_separate_touching_buildings_splits_blobs_and_never_deletes_buildings():
    _need("skimage", "scipy", "cv2", "torch")
    import scipy.ndimage as scipy_ndi
    from utils.postprocess import separate_touching_buildings

    for height in (300, 6000):  # result must not depend on the raster size
        m = np.zeros((height, 400), np.uint8)
        yy, xx = np.mgrid[0:height, 0:400]
        for cx in (100, 130):   # two overlapping discs of radius 20 -> one touching blob
            m[((yy - 60) ** 2 + (xx - cx) ** 2) <= 400] = 1
        m[250:256, 300:306] = 1  # a small isolated building must survive
        out = separate_touching_buildings(m)
        _, n = scipy_ndi.label(out)
        assert n == 3, (height, n)


def test_elongated_single_buildings_are_not_cut_into_pieces():
    _need("skimage", "scipy", "cv2", "torch")
    import scipy.ndimage as scipy_ndi
    from utils.postprocess import separate_touching_buildings

    shapes = {"rect 20x120": (20, 120), "rect 100x160": (100, 160), "rect 60x200": (60, 200)}
    for name, (h, w) in shapes.items():
        m = np.zeros((h + 60, w + 60), np.uint8)
        m[30:30 + h, 30:30 + w] = 1
        out = separate_touching_buildings(m)
        assert scipy_ndi.label(out)[1] == 1 and out.sum() == m.sum(), name
    ell = np.zeros((200, 200), np.uint8)  # an L-shaped single building
    ell[20:120, 20:50] = 1
    ell[90:120, 20:150] = 1
    assert scipy_ndi.label(separate_touching_buildings(ell))[1] == 1
    # two buildings joined by a narrow neck ARE separated
    nk = np.zeros((120, 260), np.uint8)
    nk[30:90, 20:100] = 1
    nk[30:90, 150:230] = 1
    nk[57:63, 100:150] = 1
    assert scipy_ndi.label(separate_touching_buildings(nk))[1] == 2


# ── Stage 2B labelling ───────────────────────────────────────────────────────

def test_every_object_inside_a_tile_is_labelled_and_boxes_are_clipped(tmp_path):
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import Point
    import config as CFG
    from data.preprocessing import _extract_infra_streaming

    size = 3000
    raster = tmp_path / "ortho.tif"
    with rasterio.open(raster, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=from_origin(0, size, 1, 1)) as dst:
        dst.write(np.full((3, size, size), 120, np.uint8))
    pts = [
        (1000, 1000, "transformer"), (1300, 1000, "well"), (1450, 1000, "overhead_tank"), (5, 2990, "well"),
        # Near the bottom edge the tile origin is clamped: an object must never be merged into a
        # tile that does not actually contain it (these three used to lose the last object).
        (2000, 2000, "well"), (2000, 2400, "well"), (2000, 2990, "transformer"),
    ]
    shp = tmp_path / "Utility.shp"
    gpd.GeoDataFrame(
        {"Utility_Ty": [t for _, _, t in pts]},
        geometry=[Point(c + 0.5, size - (r + 0.5)) for c, r, _ in pts], crs="EPSG:3857",
    ).to_file(shp)

    img_dir, lbl_dir = tmp_path / "images", tmp_path / "labels"
    _extract_infra_streaming(
        raster, [shp], "Utility_Ty", CFG.INFRA_TYPE_MAP, list(CFG.STAGE2B["class_names"]),
        str(img_dir), str(lbl_dir), 768, buffer_px=20, class_buffer_px={}, neg_tile_ratio=0.0, use_obb=False,
    )
    label_files = sorted(lbl_dir.glob("*.txt"))
    assert label_files
    labelled = set()
    for lf in label_files:
        tr, tc = (int(v) for v in re.search(r"_infra_(\d{6})_(\d{6})$", lf.stem).groups())
        inside = [i for i, (c, r, _) in enumerate(pts) if tc <= c < tc + 768 and tr <= r < tr + 768]
        lines = [ln.split() for ln in lf.read_text().splitlines() if ln.strip()]
        assert len(lines) == len(inside), (lf.name, inside)  # no visible-but-unlabelled object
        for ln in lines:
            assert all(0.0 <= float(v) <= 1.0 for v in ln[1:])
        labelled.update(inside)
    assert labelled == set(range(len(pts)))
    # The tile built around the first object also contains the 2nd (and 3rd): they share labels.
    assert any(len(lf.read_text().splitlines()) >= 2 for lf in label_files)


# ── losses and layers ────────────────────────────────────────────────────────

def test_focal_term_vanishes_for_confident_correct_pixels_even_with_label_smoothing():
    _need("torch", "segmentation_models_pytorch", "timm")
    import torch
    from models import TriLoss

    loss_fn = TriLoss(3, focal_weight=1.0, lovasz_weight=0.0, boundary_weight=0.0, dice_weight=0.0,
                      label_smoothing=0.1)
    targets = torch.zeros(1, 8, 8, dtype=torch.long)
    logits = torch.zeros(1, 3, 8, 8)
    logits[:, 0] = 25.0  # essentially certain and correct
    assert loss_fn(logits, targets).item() < 1e-6


def test_gem_pooling_keeps_gradients_for_negative_features():
    _need("torch", "segmentation_models_pytorch", "timm")
    import torch
    from models import GeMPooling

    x = (-torch.rand(2, 4, 5, 5) - 0.1).requires_grad_(True)
    out = GeMPooling()(x)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad.abs().sum() > 0


# ── training loop ────────────────────────────────────────────────────────────

def _tiny_model():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, x):
            return self.fc(x)

        def loss(self, logits, labels):
            return torch.nn.functional.cross_entropy(logits, labels)

    torch.manual_seed(0)
    return Tiny()


def test_non_finite_gradients_skip_the_step_and_leave_weights_and_ema_untouched():
    _need(*TRAIN_DEPS)
    import torch
    from train import ModelEMA, train_epoch

    model = _tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    ema = ModelEMA(model, 0.9)
    bad = (torch.full((2, 4), float("inf")), torch.tensor([0, 1]))
    loss = train_epoch(model, [bad], opt, sched, torch.device("cpu"), ema=ema, grad_accum=1)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert ema.updates == 0
    assert math.isnan(loss)  # no usable batch: NaN, not a misleading perfect 0.0


def test_skipped_step_does_not_leave_non_finite_batchnorm_statistics():
    _need(*TRAIN_DEPS)
    import torch
    from train import ModelEMA, train_epoch

    class WithBN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)
            self.bn = torch.nn.BatchNorm1d(3)

        def forward(self, x):
            return self.bn(self.fc(x))

        def loss(self, logits, labels):
            return torch.nn.functional.cross_entropy(logits, labels)

    torch.manual_seed(0)
    model = WithBN()
    ema = ModelEMA(model, 0.9)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    bad = (torch.full((4, 4), float("inf")), torch.tensor([0, 1, 2, 0]))
    train_epoch(model, [bad], opt, sched, torch.device("cpu"), ema=ema, grad_accum=1)
    assert torch.isfinite(model.bn.running_mean).all() and torch.isfinite(model.bn.running_var).all()


def test_ema_can_deepcopy_the_real_models_built_from_the_read_only_config():
    # config.STAGE1 / STAGE2A are mappingproxy objects, which copy.deepcopy cannot copy; the
    # models must not keep a reference to them.
    _need(*TRAIN_DEPS)
    from types import MappingProxyType
    import config as CFG
    from models import RooftopClassifier, Stage1Module
    from train import ModelEMA

    s1 = MappingProxyType({**CFG.STAGE1, "arch": "Unet", "encoder": "resnet18", "encoder_weights": None})
    s2 = MappingProxyType({**CFG.STAGE2A, "arch": "resnet18", "pretrained": False})
    ModelEMA(Stage1Module(s1, pretrained=False), 0.99)
    ModelEMA(RooftopClassifier(s2, pretrained=False), 0.99)


def test_short_final_accumulation_window_is_scaled_by_its_own_size():
    _need(*TRAIN_DEPS)
    import torch
    from train import train_epoch

    g = torch.Generator().manual_seed(1)
    batches = [(torch.randn(3, 4, generator=g), torch.tensor([0, 1, 2])) for _ in range(3)]

    # Reference: window 1 = batches 0+1 (each scaled 1/2), window 2 = batch 2 alone (scale 1).
    ref = _tiny_model()
    ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1)
    for window in ([0, 1], [2]):
        ref_opt.zero_grad()
        for i in window:
            (ref.loss(ref(batches[i][0]), batches[i][1]) / len(window)).backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
        ref_opt.step()

    model = _tiny_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    train_epoch(model, batches, opt, sched, torch.device("cpu"), grad_accum=2)
    for a, b in zip(ref.parameters(), model.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_classification_validation_reports_macro_f1_and_ignores_absent_classes():
    _need(*TRAIN_DEPS)
    import torch
    from train import val_epoch_cls

    class Fixed(torch.nn.Module):
        def forward(self, x):
            logits = torch.full((x.shape[0], 3), -5.0)
            logits[:, 0] = 5.0  # always predicts class 0
            return logits

        def loss(self, logits, labels):
            return torch.nn.functional.cross_entropy(logits, labels)

    x, y = torch.zeros(4, 1), torch.tensor([0, 0, 0, 1])
    _, m = val_epoch_cls(Fixed(), [(x, y)], torch.device("cpu"), dict(device_type="cpu", enabled=False), 3)
    assert m["acc"] == pytest.approx(0.75)
    assert m["per_class_recall"] == [1.0, 0.0, None]
    assert m["macro_f1"] == pytest.approx((2 * 3 / 7 + 0.0) / 2)  # class 2 is absent -> excluded
    assert m["balanced_acc"] == pytest.approx(0.5)


# ── CRF tiling, output safety, resume ────────────────────────────────────────

@pytest.mark.parametrize("size", [(200, 300), (1500, 900), (2900, 3100)])
def test_crf_tile_blending_reproduces_the_input_when_the_crf_is_the_identity(monkeypatch, size):
    _need("cv2", "torch", "tqdm")
    import sys
    import types

    pkg, mod = types.ModuleType("pydensecrf"), types.ModuleType("pydensecrf.densecrf")
    pkg.densecrf = mod
    monkeypatch.setitem(sys.modules, "pydensecrf", pkg)
    monkeypatch.setitem(sys.modules, "pydensecrf.densecrf", mod)
    import utils.postprocess as pp

    monkeypatch.setattr(pp, "_process_crf_tile", lambda t: (t[1], t[-2], t[-1], t[1].shape[1], t[1].shape[2]))
    monkeypatch.setattr(pp._CFG, "CRF_WORKERS", 1, raising=False)  # serial: no worker processes
    rng = np.random.default_rng(0)
    h, w = size
    prob = rng.random((3, h, w)).astype(np.float32)
    prob /= prob.sum(0, keepdims=True)
    out = pp.apply_dense_crf(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), prob.copy())
    assert np.abs(out - prob).max() < 1e-5  # every pixel (incl. raster borders) has a sane weight


def test_failed_image_write_raises_instead_of_returning_false(tmp_path):
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import cv2
    from data.preprocessing import _imwrite

    img = np.zeros((4, 4, 3), np.uint8)
    _imwrite(tmp_path / "ok.png", img)
    assert (tmp_path / "ok.png").exists()
    with pytest.raises((OSError, cv2.error)):
        _imwrite(tmp_path / "missing_dir" / "x.png", img)


def test_resume_state_round_trips_model_optimizer_scheduler_and_ema(tmp_path):
    _need(*TRAIN_DEPS)
    import torch
    from train import ModelEMA, _load_resume, _save_resume, train_epoch

    def build():
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
        return model, opt, sched, ModelEMA(model, 0.9)

    model, opt, sched, ema = build()
    g = torch.Generator().manual_seed(2)
    batches = [(torch.randn(3, 4, generator=g), torch.tensor([0, 1, 2])) for _ in range(4)]
    train_epoch(model, batches, opt, sched, torch.device("cpu"), ema=ema, grad_accum=2)
    path = tmp_path / "last.pth"
    _save_resume(path, 3, (0.5, 0.6), model, opt, sched, ema, None)

    model2, opt2, sched2, ema2 = build()
    epoch, best = _load_resume(path, model2, opt2, sched2, ema2, None, torch.device("cpu"))
    assert epoch == 3 and tuple(best) == (0.5, 0.6)
    for a, b in zip(model.state_dict().values(), model2.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(ema.module.state_dict().values(), ema2.module.state_dict().values()):
        assert torch.equal(a, b)
    assert ema2.updates == ema.updates > 0
    assert sched2.last_epoch == sched.last_epoch
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()


# ── per-raster 8-bit stretch ─────────────────────────────────────────────────

def test_training_windows_use_the_same_per_raster_stretch_as_inference(tmp_path):
    _need("rasterio", "geopandas", "cv2", "tqdm", "torch")
    import rasterio
    import rasterio.windows
    from rasterio.transform import from_origin
    from data.preprocessing import _read_rgb_window
    from utils.image_utils import bands_to_rgb, to_uint8
    from utils.raster_io import raster_stretch_params

    rng = np.random.default_rng(0)
    data = np.clip(rng.normal(1800, 600, (3, 3000, 2000)), 1, 4095).astype(np.uint16)  # 12-bit ortho
    path = tmp_path / "ortho12.tif"
    with rasterio.open(path, "w", driver="GTiff", height=3000, width=2000, count=3, dtype="uint16",
                       crs="EPSG:3857", transform=from_origin(0, 3000, 1, 1)) as dst:
        dst.write(data)
    with rasterio.open(path) as src:
        stretch = raster_stretch_params(src)
        assert stretch is not None and stretch.shape == (3, 2)
        win = rasterio.windows.Window(100, 200, 512, 512)
        window = _read_rgb_window(src, win, stretch)
    inference_view = to_uint8(bands_to_rgb(data), stretch)[200:712, 100:612]
    assert (window == inference_view).all()           # training patch == inference tile
    assert 90 < window.mean() < 165                    # and it is not nearly black

    u8_path = tmp_path / "ortho8.tif"
    with rasterio.open(u8_path, "w", driver="GTiff", height=64, width=64, count=3, dtype="uint8") as dst:
        dst.write(np.full((3, 64, 64), 7, np.uint8))
    with rasterio.open(u8_path) as src:
        assert raster_stretch_params(src) is None      # 8-bit rasters are used as they are


# ── CPU inference precision ──────────────────────────────────────────────────

def test_cpu_inference_runs_in_float32_by_default():
    """bfloat16 is emulated on most CPUs: one 512 px tile took 210 s instead of 0.8 s."""
    _need("cv2", "torch", "tqdm")
    import torch
    from utils.inference import sliding_window_segment

    seen = []

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 1)

        def forward(self, x):
            out = self.conv(x)
            seen.append(out.dtype)
            return out

    image = np.zeros((64, 64, 3), np.uint8)
    for kwargs in ({}, {"amp_dtype": torch.float32}):
        sliding_window_segment(Spy(), image, 64, 0, 4, device=torch.device("cpu"), **kwargs)
    assert seen == [torch.float32, torch.float32]
