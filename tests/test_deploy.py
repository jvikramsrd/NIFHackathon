"""Tests for the web app's request handling, deployment tools and an end-to-end inference run
with small random weights (skips when a dependency is missing)."""
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _need(*modules):
    for m in modules:
        pytest.importorskip(m)


def _write_tif(path, width=300, height=200, data=None):
    import rasterio
    from rasterio.transform import from_origin

    if data is None:
        data = np.random.default_rng(0).integers(1, 255, (3, height, width), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2], count=data.shape[0],
                       dtype=data.dtype, crs="EPSG:3857", transform=from_origin(0, 100, 0.05, 0.05)) as dst:
        dst.write(data)


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_upload_validation_rejects_non_tiffs_and_huge_images(tmp_path):
    _need("torch", "rasterio")
    from deploy.service import InputError, check_upload

    good = tmp_path / "ok.tif"
    _write_tif(good)
    assert check_upload(good) == (300, 200)
    with pytest.raises(InputError):
        check_upload(good, limit_mp=0.01)
    # A VRT (which GDAL would follow to other files on the server) disguised as a TIFF.
    fake = tmp_path / "evil.tif"
    fake.write_text('<VRTDataset rasterXSize="1" rasterYSize="1"></VRTDataset>')
    with pytest.raises(InputError):
        check_upload(fake)
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"II*\x00garbage")
    with pytest.raises(InputError):
        check_upload(broken)


def test_safe_stem_strips_path_tricks():
    _need("torch")
    from deploy.service import safe_stem

    assert safe_stem("../../etc/pass wd.tif") == "pass_wd"
    assert safe_stem("....tif") == "raster"


def test_weights_are_missing_not_random_when_nothing_is_configured(tmp_path, monkeypatch):
    _need("torch")
    import config as CFG
    from deploy.weights import REPO_ENV, resolve_weights

    monkeypatch.delenv(REPO_ENV, raising=False)
    for attr in ("STAGE1_CKPT", "STAGE2A_CKPT", "STAGE2B_CKPT"):
        monkeypatch.setattr(CFG, attr, tmp_path / f"{attr}.pth")
    assert resolve_weights() == {"stage1": None, "stage2a": None, "stage2b": None}
    CFG.STAGE1_CKPT.write_bytes(b"x")
    assert resolve_weights()["stage1"] == CFG.STAGE1_CKPT


def test_web_job_runs_end_to_end_with_small_random_weights(tmp_path, monkeypatch):
    _need("torch", "rasterio", "geopandas", "cv2", "albumentations", "segmentation_models_pytorch",
          "timm", "skimage", "torchvision")
    import torch
    import config as CFG

    small = {**CFG.STAGE1, "arch": "Unet", "encoder": "resnet18", "encoder_weights": None,
             "patch_size": 128, "overlap": 32, "inference_batch_size": 2}
    monkeypatch.setattr(CFG, "STAGE1", small)
    from deploy.service import run_job
    from inference.pipeline import GeoIntelPipeline
    from models import Stage1Module

    torch.manual_seed(0)
    checkpoint = tmp_path / "stage1.pth"
    torch.save(Stage1Module(small, pretrained=False).state_dict(), checkpoint)
    pipeline = GeoIntelPipeline(str(checkpoint))  # no Stage 2 weights: those steps are skipped

    upload = tmp_path / "my ortho.tif"
    _write_tif(upload)
    preview, archive, summary = run_job(pipeline.run, str(upload))
    assert preview.shape == (200, 300, 3) and preview.dtype == np.uint8
    with zipfile.ZipFile(archive) as zf:
        assert "my_ortho_segmask.tif" in zf.namelist()
    assert "background" in summary


def test_space_bundle_contains_every_module_the_app_imports(tmp_path):
    files = _load_tool("deploy_space").assemble(tmp_path)
    for needed in ("app.py", "config.py", "models.py", "requirements.txt", "README.md",
                   "deploy/service.py", "inference/pipeline.py", "utils/raster_io.py", "data/dataset.py"):
        assert needed in files
    # Every first-party import inside the bundle resolves to a file in the bundle.
    import ast

    first_party = {"config", "models", "data", "deploy", "inference", "utils"}
    for rel in files:
        if not rel.endswith(".py"):
            continue
        for node in ast.walk(ast.parse((tmp_path / rel).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                top = node.module.split(".")[0]
                if top not in first_party:
                    continue
                path = node.module.replace(".", "/")
                assert f"{path}.py" in files or f"{path}/__init__.py" in files, (rel, node.module)


def test_landcoverai_conversion_remaps_classes(tmp_path):
    _need("torch", "rasterio", "geopandas", "cv2", "tqdm")
    import cv2

    tool = _load_tool("prepare_landcoverai")
    assert tool.remap(np.array([0, 1, 2, 3, 4], np.uint8)).tolist() == [0, 1, 0, 3, 2]
    source, out = tmp_path / "src", tmp_path / "out"
    (source / "images").mkdir(parents=True)
    (source / "masks").mkdir()
    _write_tif(source / "images" / "M-33-1.tif", 600, 600)
    mask = np.zeros((1, 600, 600), np.uint8)
    mask[0, :300] = 4   # road
    mask[0, 300:] = 2   # woodland -> background
    _write_tif(source / "masks" / "M-33-1.tif", data=mask)
    written = tool.convert(source, out, patch_size=512, overlap=102)
    names = sorted(p.name for p in (out / "patches").glob("*.png"))
    assert written == len(names) >= 1 and names[0] == "M-33-1_000000_000000.png"
    patch_mask = cv2.imread(str(out / "patch_masks" / names[0]), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(patch_mask)) <= {0, 2}


def test_weights_can_be_downloaded_from_a_release_url(tmp_path, monkeypatch):
    _need("torch")
    import config as CFG
    from deploy.weights import REPO_ENV, URL_ENV, resolve_weights

    served = tmp_path / "release"
    served.mkdir()
    (served / CFG.STAGE1_CKPT.name).write_bytes(b"weights")
    for attr in ("STAGE1_CKPT", "STAGE2A_CKPT", "STAGE2B_CKPT"):
        monkeypatch.setattr(CFG, attr, tmp_path / "local" / getattr(CFG, attr).name)
    monkeypatch.delenv(REPO_ENV, raising=False)
    monkeypatch.setenv(URL_ENV, served.as_uri())
    found = resolve_weights()
    assert found["stage1"].read_bytes() == b"weights"
    assert found["stage2a"] is None and found["stage2b"] is None  # not published -> disabled
