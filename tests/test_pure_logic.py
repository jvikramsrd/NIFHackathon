"""Tests for the dependency-free helpers (numpy only): tiling, splits, detection merging,
segmentation metrics. These run anywhere, with or without torch / rasterio installed."""
import random

import numpy as np
import pytest

from utils.detections import merge_detections, nms_numpy
from utils.metrics import SegmentationMetrics
from utils.splits import choose_val_groups, n_val_groups, stratified_pick
from utils.tiling import BandAccumulator, tile_starts


# ── tile_starts ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tile,stride", [(512, 410), (768, 512), (64, 40), (100, 100)])
def test_tile_starts_cover_every_pixel_with_inside_tiles(tile, stride):
    for length in list(range(1, 1500, 13)) + [5000, 12345]:
        starts = tile_starts(length, tile, stride)
        assert starts == sorted(set(starts))
        if length <= tile:
            assert starts == [0]
            continue
        assert starts[0] == 0 and starts[-1] == length - tile  # flush with the far edge
        covered = np.zeros(length, bool)
        for s in starts:
            assert 0 <= s and s + tile <= length  # no tile hangs over the edge
            covered[s:s + tile] = True
        assert covered.all()
        assert all(1 <= b - a <= stride for a, b in zip(starts, starts[1:]))


# ── BandAccumulator == full-volume accumulation ──────────────────────────────

def _gauss(p):
    ax = np.linspace(-(p - 1) / 2, (p - 1) / 2, p)
    g = np.exp(-0.5 * (ax / (p / 6)) ** 2)
    return np.outer(g, g).astype(np.float32)


def test_band_accumulator_matches_full_accumulation():
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = int(rng.integers(8, 40))
        stride = p - int(rng.integers(0, p))
        h, w, c = int(rng.integers(1, 120)), int(rng.integers(1, 120)), int(rng.integers(2, 5))
        acc = BandAccumulator(c, h, w, p)
        full = np.zeros((c, h, w), np.float32)
        cnt = np.zeros((h, w), np.float32)
        win = _gauss(p)
        for r in tile_starts(h, p, stride):
            for col in tile_starts(w, p, stride):
                ph, pw = min(p, h - r), min(p, w - col)
                probs = rng.random((c, p, p)).astype(np.float32)
                probs /= probs.sum(0, keepdims=True)
                acc.add_tile(r, col, probs[:, :ph, :pw], win[:ph, :pw])
                full[:, r:r + ph, col:col + pw] += probs[:, :ph, :pw] * win[:ph, :pw]
                cnt[r:r + ph, col:col + pw] += win[:ph, :pw]
        expected = (full / np.maximum(cnt, 1e-6)).argmax(0)
        assert (acc.finish() != expected).mean() <= 1e-3


def test_band_accumulator_rejects_out_of_order_tiles_and_labels_gaps_zero():
    p = np.zeros((3, 10, 20), np.float32)
    p[2] = 1
    w = np.ones((10, 20), np.float32)
    acc = BandAccumulator(3, 100, 20, 10)
    acc.add_tile(0, 0, p, w)
    acc.add_tile(50, 0, p, w)
    labels = acc.finish()
    assert (labels[:10] == 2).all() and (labels[10:50] == 0).all() and (labels[50:60] == 2).all()
    acc2 = BandAccumulator(3, 100, 20, 10)
    acc2.add_tile(30, 0, p, w)
    with pytest.raises(ValueError):
        acc2.add_tile(5, 0, p, w)


# ── validation-raster selection ──────────────────────────────────────────────

def test_stratified_pick_returns_exact_count_spread_over_ranking():
    for n in range(2, 80):
        for frac in (0.1, 0.15, 0.2, 0.3):
            n_val = n_val_groups(n, frac)
            assert 1 <= n_val <= n - 1
            for seed in range(4):
                pick = stratified_pick(list(range(n)), n_val, random.Random(seed))
                assert len(pick) == len(set(pick)) == n_val  # exactly n_val, all distinct
                bounds = [(j * n) // n_val for j in range(n_val + 1)]
                assert all(bounds[j] <= pick[j] < bounds[j + 1] for j in range(n_val))


def test_stratified_pick_is_not_confined_to_the_densest_rasters():
    # Regression: with 13 rasters the old allocation always chose the single densest one.
    picks = {tuple(stratified_pick(list(range(13)), n_val_groups(13, 0.15), random.Random(s))) for s in range(60)}
    chosen = {i for pk in picks for i in pk}
    assert len(chosen) > 6 and min(chosen) < 4
    assert all(len(pk) == 2 for pk in picks)


def test_n_val_groups_edge_cases():
    assert n_val_groups(0, 0.15) == 0 and n_val_groups(1, 0.15) == 0
    assert n_val_groups(2, 0.15) == 1 and n_val_groups(3, 0.9) == 2


def test_choose_val_groups_covers_all_classes_when_possible():
    groups = {f"r{i}": {0, 1} for i in range(10)}
    groups["r3"] = {0, 1, 2}
    groups["r7"] = {2}
    for seed in range(20):
        val, ok = choose_val_groups(list(groups), 2, groups, seed)
        assert ok and len(val) == 2
        val_classes = set().union(*[groups[g] for g in val])
        train_classes = set().union(*[groups[g] for g in groups if g not in val])
        assert val_classes >= {0, 1, 2} and train_classes >= {0, 1, 2}
    _, ok = choose_val_groups(["a", "b", "c"], 1, {"a": {0}, "b": {1}, "c": {2}}, 0)
    assert ok is False


# ── detection merging ────────────────────────────────────────────────────────

def _det(box, conf, cls=0, edge=False):
    return {"class_id": cls, "class_name": "x", "bbox_xyxy": list(box), "conf": conf,
            "touches_tile_edge": edge}


def _merge(dets, **kw):
    return merge_detections([dict(d) for d in dets], **kw)


def test_merge_removes_duplicates_across_tiles():
    dets = [_det([100, 100, 200, 200], .9), _det([102, 101, 201, 203], .6),
            _det([101, 100, 199, 200], .7, 1), _det([900, 900, 940, 940], .5, 2)]
    assert len(_merge(dets, iou_thresh=0.5, agnostic=False)) == 3
    assert len(_merge(dets, iou_thresh=0.5, agnostic=True)) == 2


def test_clipped_fragments_of_a_whole_detection_are_dropped():
    full = _det([1000, 1000, 1200, 1200], .8)
    fragment = _det([1120, 1000, 1200, 1200], .3, 0, edge=True)  # only 40 % visible: IoU 0.4 < 0.6
    out = _merge([full, fragment], iou_thresh=0.6, agnostic=False)
    assert len(out) == 1 and out[0]["conf"] == .8
    # A clipped box nobody else explains is kept (and loses its internal flag).
    only = _merge([fragment], iou_thresh=0.6, agnostic=False)
    assert len(only) == 1 and "touches_tile_edge" not in only[0]
    # An adjacent, different object that merely touches the full box is not a fragment.
    neighbour = _det([1190, 1000, 1390, 1200], .5, 0, edge=True)
    assert len(_merge([full, neighbour], iou_thresh=0.6, agnostic=False)) == 2
    # A fragment of another class survives class-aware merging, not agnostic merging.
    other_cls = _det([1120, 1000, 1200, 1200], .3, 1, edge=True)
    assert len(_merge([full, other_cls], iou_thresh=0.6, agnostic=False)) == 2
    assert len(_merge([full, other_cls], iou_thresh=0.6, agnostic=True)) == 1


def test_nms_numpy_matches_brute_force():
    rng = np.random.default_rng(0)

    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        i = ix * iy
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

    for _ in range(40):
        n = int(rng.integers(1, 40))
        xy = rng.random((n, 2)) * 100
        boxes = np.hstack([xy, xy + rng.random((n, 2)) * 40 + 5])
        scores = rng.random(n)
        thr = float(rng.uniform(.2, .8))
        ref = []
        for i in np.argsort(-scores, kind="stable"):
            if all(iou(boxes[i], boxes[j]) <= thr for j in ref):
                ref.append(int(i))
        assert nms_numpy(boxes, scores, thr) == ref


# ── segmentation metrics ─────────────────────────────────────────────────────

def test_absent_classes_are_excluded_from_mean_iou_but_false_positives_count():
    rng = np.random.default_rng(0)
    target = rng.integers(0, 3, (2, 20, 20))
    m = SegmentationMetrics(4, ["bg", "b", "r", "w"])
    m.update(target.copy(), target)  # perfect, class 3 absent everywhere
    r = m.compute()
    assert r["mean_iou"] == pytest.approx(1.0)
    assert r["class_present"] == [True, True, True, False] and np.isnan(r["class_iou"][3])

    pred = target.copy()
    pred[0, 0, 0] = 3  # one false-positive pixel of the absent class
    m2 = SegmentationMetrics(4, ["bg", "b", "r", "w"])
    m2.update(pred, target)
    r2 = m2.compute()
    assert r2["class_iou"][3] == 0.0 and r2["mean_iou"] < 0.7
    assert "n/a" in m.summary()
    assert SegmentationMetrics(4, ["a", "b", "c", "d"]).compute()["mean_iou"] == 0.0


# ── cosine blending window ───────────────────────────────────────────────────

def test_cosine_window_is_symmetric_for_any_overlap_and_clamped():
    from utils.window import cosine_window, cosine_window_1d

    for size, overlap in [(1024, 128), (512, 100), (512, 256), (512, 300), (512, 512), (512, 600), (64, 0), (64, -5)]:
        w = cosine_window_1d(size, overlap)
        assert w.shape == (size,) and np.allclose(w, w[::-1]) and w.min() >= 0 and w.max() <= 1 + 1e-6
        win = cosine_window(size, overlap)
        assert win.shape == (size, size) and np.allclose(win, win.T) and np.allclose(win, win[::-1, ::-1])
    # the live configuration is unchanged by the refactor
    ramp = (np.cos(np.pi * np.arange(128) / 128) + 1) / 2
    old = np.ones(1024, np.float32)
    old[:128], old[-128:] = ramp[::-1], ramp
    assert np.allclose(old ** 2, cosine_window_1d(1024, 128))


# ── 8-bit conversion of 12-bit / float rasters ───────────────────────────────

def test_per_raster_stretch_keeps_high_bit_depth_images_usable_and_windows_consistent():
    from utils.image_utils import stretch_params, to_uint8

    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(1800, 600, (256, 256, 3)), 1, 4095).astype(np.uint16)  # 12-bit sensor in uint16
    assert to_uint8(img).mean() < 30                       # fixed 16-bit scaling: nearly black
    params = stretch_params(img)
    full = to_uint8(img, params)
    assert 90 < full.mean() < 165                          # per-raster percentile stretch
    # Any window scaled with the SAME params equals the matching slice of the whole image.
    assert (to_uint8(img[10:110, 50:200], params) == full[10:110, 50:200]).all()
    # Black nodata borders neither shift the range much nor survive as non-black.
    bordered = img.copy()
    bordered[:60] = 0
    p2 = stretch_params(bordered)
    assert np.abs(p2 - params).max() < 60 and (to_uint8(bordered, p2)[:60] == 0).all()
    # chunked conversion (more than 1024 rows) is exact
    big = rng.integers(1, 4000, (2100, 8, 3)).astype(np.uint16)
    pb = stretch_params(big)
    ref = np.clip((big.astype(np.float32) - pb[:, 0]) * (255 / (pb[:, 1] - pb[:, 0])), 0, 255).astype(np.uint8)
    assert (to_uint8(big, pb) == ref).all()
    # degenerate inputs
    flat = np.full((8, 8, 3), 500, np.uint16)
    pf = stretch_params(flat)
    assert (pf[:, 1] > pf[:, 0]).all() and to_uint8(flat, pf).dtype == np.uint8
    u8 = np.full((5, 5, 3), 9, np.uint8)
    assert to_uint8(u8, params) is u8                      # uint8 is never re-scaled


def test_bands_to_rgb_layouts_match_between_training_and_inference():
    from utils.image_utils import bands_to_rgb

    rng = np.random.default_rng(1)
    one = rng.integers(0, 255, (1, 6, 7), dtype=np.uint8)
    assert bands_to_rgb(one).shape == (6, 7, 3) and (bands_to_rgb(one)[..., 2] == one[0]).all()
    two = rng.integers(0, 255, (2, 6, 7), dtype=np.uint8)
    r2 = bands_to_rgb(two)
    assert (r2[..., 0] == two[0]).all() and (r2[..., 1] == two[1]).all() and (r2[..., 2] == two[0]).all()
    four = rng.integers(0, 255, (4, 6, 7), dtype=np.uint8)
    assert (bands_to_rgb(four) == np.moveaxis(four[:3], 0, -1)).all()
