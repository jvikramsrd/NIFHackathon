import numpy as np
import pytest

torch = pytest.importorskip("torch")  # every test here needs the torch stack


def test_trilos_all_terms_finite_and_differentiable():
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    from models import TriLoss

    loss_fn = TriLoss(num_classes=3, class_weights=[0.2, 2.0, 3.0], label_smoothing=0.05)
    logits = torch.randn(2, 3, 32, 32, requires_grad=True)
    targets = torch.zeros(2, 32, 32, dtype=torch.long)
    targets[:, 4:20, 4:20] = 1
    targets[:, 22:30, 2:30] = 2

    loss = loss_fn(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_trilos_honours_every_weight():
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    from models import TriLoss

    logits = torch.randn(1, 2, 16, 16)
    targets = torch.zeros(1, 16, 16, dtype=torch.long)
    targets[:, 4:12, 4:12] = 1
    only = {}
    for term in ("focal_weight", "lovasz_weight", "boundary_weight", "dice_weight"):
        kw = dict(focal_weight=0.0, lovasz_weight=0.0, boundary_weight=0.0, dice_weight=0.0)
        kw[term] = 1.0
        only[term] = TriLoss(2, **kw)(logits, targets).item()
    assert all(v > 0 for v in only.values()), only


def test_lovasz_is_zero_for_perfect_prediction():
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    from models import lovasz_softmax

    targets = torch.zeros(1, 8, 8, dtype=torch.long)
    targets[:, :4] = 1
    probs = torch.nn.functional.one_hot(targets, 2).permute(0, 3, 1, 2).float()
    assert lovasz_softmax(probs, targets).item() == pytest.approx(0.0, abs=1e-5)


def test_merge_detections_removes_duplicates_across_tiles():
    from utils.detections import merge_detections

    dets = [
        {"class_id": 0, "class_name": "transformer", "bbox_xyxy": [100, 100, 200, 200], "conf": 0.9},
        {"class_id": 0, "class_name": "transformer", "bbox_xyxy": [102, 101, 201, 203], "conf": 0.6},
        {"class_id": 1, "class_name": "overhead_tank", "bbox_xyxy": [101, 100, 199, 200], "conf": 0.7},
        {"class_id": 2, "class_name": "well", "bbox_xyxy": [900, 900, 940, 940], "conf": 0.5},
    ]
    kept = merge_detections(dets, iou_thresh=0.5, agnostic=False)
    assert len(kept) == 3  # duplicate transformer removed; other class kept
    assert max(d["conf"] for d in kept if d["class_id"] == 0) == 0.9
    assert len(merge_detections(dets, iou_thresh=0.5, agnostic=True)) == 2


def test_tile_starts_cover_whole_image():
    from utils.tiling import tile_starts as _tile_starts

    starts = _tile_starts(2000, 768, 512)
    assert starts[0] == 0 and starts[-1] == 2000 - 768
    assert _tile_starts(500, 768, 512) == [0]


class _FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _FakeBoxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = _FakeTensor(xyxy), _FakeTensor(cls), _FakeTensor(conf)

    def __len__(self):
        return len(self.xyxy.a)


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes
        self.obb = None


def test_detector_predict_handles_multiple_boxes_and_thresholds():
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    from models import InfrastructureDetector

    det = InfrastructureDetector.__new__(InfrastructureDetector)
    det.cfg = {"class_conf_thresh": {"transformer": 0.2, "well": 0.1}, "iou_thresh": 0.6}
    det.class_names = ["transformer", "well"]

    class _Model:
        def predict(self, *a, **k):
            return [_FakeResult(_FakeBoxes(
                [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50], [60, 60, 70, 70]],
                [0, 0, 1, 0],
                [0.9, 0.1, 0.5, 0.8],
            ))]

    det.model = _Model()
    out = det.predict(np.zeros((8, 8, 3), np.uint8))
    assert [d["class_name"] for d in out] == ["transformer", "well", "transformer"]  # 0.1 transformer dropped
    assert out[1]["bbox_xyxy"] == [40.0, 40.0, 50.0, 50.0]


def test_clf_train_transforms_include_fog_and_sunflare():
    pytest.importorskip("albumentations")
    pytest.importorskip("cv2")
    from data.dataset import get_clf_train_transforms

    tf = get_clf_train_transforms(224)

    def names(t):
        out = []
        for x in getattr(t, "transforms", []):
            out.append(type(x).__name__)
            out.extend(names(x))
        return out

    n = names(tf)
    assert "RandomFog" in n and "RandomSunFlare" in n


def test_split_clf_dataset_groups_by_raster_not_building(tmp_path):
    pytest.importorskip("albumentations")
    cv2 = pytest.importorskip("cv2")
    from data.dataset import split_clf_dataset

    classes = ["RCC", "Tiled"]
    for c in classes:
        (tmp_path / c).mkdir()
    img = np.zeros((16, 16, 3), np.uint8)
    # 5 rasters x 6 buildings, same building indices in every raster
    for r in range(5):
        for b in range(6):
            cls = classes[b % 2]
            cv2.imwrite(str(tmp_path / cls / f"village{r}_bldg{b:06d}_ortho.png"), img)

    train_ds, val_ds = split_clf_dataset(str(tmp_path), classes, val_fraction=0.2, seed=1, crop_size=16)

    def rasters(ds):
        return {p.stem.split("_bldg")[0] for p, _ in ds.samples}

    assert rasters(train_ds).isdisjoint(rasters(val_ds))
    assert len(val_ds) > 0 and len(train_ds) > 0


def test_write_yolo_yaml_splits_by_raster(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    pytest.importorskip("albumentations")
    import config as CFG
    import train

    yolo = tmp_path / "yolo_infra"
    (yolo / "images").mkdir(parents=True)
    (yolo / "labels").mkdir()
    img = np.zeros((8, 8, 3), np.uint8)
    for r in range(4):
        for t in range(3):
            name = f"vill{r}_ortho_infra_{t:06d}_000000"
            cv2.imwrite(str(yolo / "images" / f"{name}.png"), img)
            (yolo / "labels" / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1")
    monkeypatch.setattr(CFG, "YOLO_DIR", yolo)

    yaml_path = train.write_yolo_yaml(val_fraction=0.25, seed=0)
    import yaml
    data = yaml.safe_load(open(yaml_path))
    assert data["nc"] == len(CFG.STAGE2B["class_names"])

    def rasters(split):
        return {p.name.split("_ortho")[0] for p in (yolo / split / "images").glob("*.png")}

    assert rasters("train") and rasters("val")
    assert rasters("train").isdisjoint(rasters("val"))
    assert len(list((yolo / "val" / "labels").glob("*.txt"))) == len(list((yolo / "val" / "images").glob("*.png")))


def test_obb_label_format_has_four_points():
    pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    pytest.importorskip("cv2")
    pytest.importorskip("tqdm")
    from data.preprocessing import _format_yolo_label

    label = _format_yolo_label(1, 0.5, 0.5, 0.2, 0.4, use_obb=True)
    parts = label.split()
    assert parts[0] == "1"
    assert len(parts) == 9
    assert all(0.0 <= float(v) <= 1.0 for v in parts[1:])


def test_core_checkpoint_loader_rejects_mismatched_state(tmp_path):
    from utils.core import load_checkpoint_strict

    torch.save({"state_dict": {"wrong.weight": torch.zeros(1)}}, tmp_path / "bad.pth")
    with pytest.raises(RuntimeError):
        load_checkpoint_strict(torch.nn.Linear(2, 2), tmp_path / "bad.pth", "cpu")

    lin = torch.nn.Linear(2, 2)
    torch.save({"module.weight": lin.weight, "module.bias": lin.bias}, tmp_path / "ok.pth")
    load_checkpoint_strict(torch.nn.Linear(2, 2), tmp_path / "ok.pth", "cpu")


def test_detector_predict_batch_returns_one_list_per_image():
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("timm")
    from models import InfrastructureDetector

    det = InfrastructureDetector.__new__(InfrastructureDetector)
    det.cfg = {"class_conf_thresh": {"transformer": 0.2, "well": 0.1}, "iou_thresh": 0.6, "img_size": 768}
    det.class_names = ["transformer", "well"]
    seen = {}

    class _Model:
        def predict(self, source, **kwargs):
            seen["n"] = len(source)
            seen["imgsz"] = kwargs["imgsz"]
            return [
                _FakeResult(_FakeBoxes([[0, 0, 10, 10], [5, 5, 9, 9]], [0, 1], [0.9, 0.05])),
                _FakeResult(_FakeBoxes([[1, 1, 2, 2]], [1], [0.5])),
                _FakeResult(None),
            ]

    det.model = _Model()
    out = det.predict_batch([np.zeros((8, 8, 3), np.uint8)] * 3)
    assert seen == {"n": 3, "imgsz": 768}
    assert [len(o) for o in out] == [1, 1, 0]  # the 0.05-confidence well is below its 0.1 threshold
    assert out[1][0]["class_name"] == "well"
    assert det.predict_batch([]) == []
