import os
import sys
import multiprocessing
import argparse
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

sys.path.insert(0, str(Path(__file__).parent))
from utils.core import get_logger
import config as CFG

log = get_logger(__name__)

def preprocess(data_root: str):
    from data.preprocessing import preprocess_dataset_root
    data_root_path = Path(data_root)
    if not data_root_path.exists():
        log.error("Data root does not exist: %s", data_root_path)
        return
    summary = preprocess_dataset_root(
        data_root=data_root_path,
        output_root=CFG.DATA_ROOT,
        patch_size=int(CFG.STAGE1["patch_size"]),
        overlap=float(CFG.STAGE1["overlap"]) / int(CFG.STAGE1["patch_size"]),
        role_map=CFG.SHP_LAYER_ROLES,
        resume=True,
        min_fg_ratio=float(CFG.STAGE1.get("min_fg_ratio", 0.003)),
        line_buffer_px=float(CFG.STAGE1.get("line_buffer_px", 3.0)),
        point_buffer_px=float(CFG.STAGE1.get("point_buffer_px", 6.0)),
    )
    log.info("PREPROCESSING COMPLETE: %s", {k: summary.get(k) for k in
             ("rasters", "failed", "patches", "skipped_background", "crops", "infra")})
    if summary.get("failed"):
        log.warning("%d raster(s) failed - see errors above; re-run to retry them.", summary["failed"])

def train_all():
    from train import train_stage1, train_stage2a, train_stage2b
    import torch

    log.info("STAGE 1 - Semantic Segmentation (%s %s)", CFG.STAGE1["arch"], CFG.STAGE1["encoder"])
    train_stage1()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("STAGE 2A - Rooftop Classifier (%s)", CFG.STAGE2A["arch"])
    train_stage2a()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("STAGE 2B - Infrastructure Detector (%s)", CFG.STAGE2B["model_variant"])
    train_stage2b()


def train_stage1_only():
    from train import train_stage1
    train_stage1()


def train_stage2_only():
    from train import train_stage2a, train_stage2b
    import torch

    train_stage2a()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train_stage2b()


def evaluate():
    """Evaluate the trained checkpoints on the validation splits -> outputs/results.json."""
    import json

    from data.dataset import split_clf_dataset, split_dataset
    from models import RooftopClassifier, Stage1Module
    from train import _amp, _loader, val_epoch_cls, val_epoch_seg
    from utils.core import load_checkpoint_strict, setup

    results: dict = {}
    device = setup(seed=int(CFG.STAGE1["seed"]))
    amp_kwargs, _ = _amp(device)
    out_path = CFG.ROOT / "outputs" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Stage 1
    if CFG.STAGE1_CKPT.exists():
        cfg1 = CFG.STAGE1
        _, val_ds = split_dataset(
            str(CFG.PATCH_DIR), str(CFG.MASK_DIR),
            cfg1["val_fraction"], cfg1["seed"],
            cfg1["num_classes"], cfg1["patch_size"], cfg1.get("patch_sizes"),
        )
        model = Stage1Module(cfg1, pretrained=False).to(device)
        load_checkpoint_strict(model, CFG.STAGE1_CKPT, device)
        val_loss, r = val_epoch_seg(
            model, _loader(val_ds, max(1, int(cfg1["batch_size"]) // 2), shuffle=False),
            device, cfg1["num_classes"], cfg1["class_names"], amp_kwargs,
        )
        results["stage1"] = {
            "val_loss": float(val_loss),
            "mIoU": float(r["mean_iou"]),
            "dice": float(r.get("mean_f1", 0.0)),
            "pixel_acc": float(r.get("pixel_acc", 0.0)),
            "n_val_tiles": int(r.get("n_images", 0)),
            "classes_absent_from_val": [
                n for n, ok in zip(cfg1["class_names"], r["class_present"]) if not ok
            ],
        }
        log.info("Stage 1 mIoU: %.4f", r["mean_iou"])
    else:
        log.warning("Stage 1 checkpoint not found: %s", CFG.STAGE1_CKPT)
        results["stage1"] = {"error": "checkpoint not found"}

    # Stage 2A
    if CFG.STAGE2A_CKPT.exists():
        cfg2a = CFG.STAGE2A
        _, val_ds2a = split_clf_dataset(
            str(CFG.CROP_DIR), cfg2a["class_names"],
            val_fraction=float(CFG.STAGE1["val_fraction"]),
            seed=int(CFG.STAGE1["seed"]),
            crop_size=int(cfg2a["crop_size"]),
            contrast_mode=str(cfg2a.get("crop_contrast_mode", "luminance")),
        )
        model2a = RooftopClassifier(cfg2a, pretrained=False).to(device)
        load_checkpoint_strict(model2a, CFG.STAGE2A_CKPT, device)
        _, m2a = val_epoch_cls(
            model2a, _loader(val_ds2a, int(cfg2a["batch_size"]), shuffle=False), device, amp_kwargs,
            len(cfg2a["class_names"]),
        )
        results["stage2a"] = {
            "accuracy": m2a["acc"],
            "macro_f1": m2a["macro_f1"],
            "balanced_accuracy": m2a["balanced_acc"],
            "per_class_recall": dict(zip(cfg2a["class_names"], m2a["per_class_recall"])),
        }
        log.info("Stage 2A accuracy %.4f | macro-F1 %.4f", m2a["acc"], m2a["macro_f1"])
    else:
        log.warning("Stage 2A checkpoint not found: %s", CFG.STAGE2A_CKPT)
        results["stage2a"] = {"error": "checkpoint not found"}

    # Stage 2B - read YOLO's own results.csv
    yolo_csv = CFG.STAGE2B_RUN_DIR / "results.csv"
    if yolo_csv.exists():
        import pandas as pd
        df = pd.read_csv(str(yolo_csv))
        df.columns = [c.strip() for c in df.columns]
        map50_cols = [c for c in df.columns if "map50" in c.lower() and "95" not in c.lower()]
        if map50_cols:
            results["stage2b"] = {"mAP_50": float(df[map50_cols[0]].max())}
            log.info("Stage 2B mAP@0.5: %.4f", results["stage2b"]["mAP_50"])
        else:
            results["stage2b"] = {"note": "mAP column not found in results.csv"}
    else:
        results["stage2b"] = {"error": "not trained yet"}

    out_path.write_text(json.dumps(results, indent=2))
    log.info("Results saved to: %s", out_path)
    return results


def infer(tif_path: str, out_dir: str, max_megapixels=None):
    from inference.pipeline import GeoIntelPipeline
    pipe = GeoIntelPipeline(str(CFG.STAGE1_CKPT), str(CFG.STAGE2A_CKPT), str(CFG.STAGE2B_CKPT))
    return pipe.run(tif_path, out_dir, max_megapixels=max_megapixels)


def cli_main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", required=True,
        choices=["preprocess", "train_stage1", "train_stage2", "train_all", "evaluate", "infer", "all"],
    )
    ap.add_argument("--data_root", default="./dataset")
    ap.add_argument("--tif", default=None)
    ap.add_argument("--out", default="./outputs/test")
    ap.add_argument(
        "--max_megapixels", type=float, default=None,
        help="infer: downsample larger images to this size first (much faster on a slow PC, "
             "but small objects may be missed), e.g. 25",
    )
    args = ap.parse_args(argv)

    if args.mode == "preprocess":
        preprocess(args.data_root)
    elif args.mode == "train_stage1":
        train_stage1_only()
    elif args.mode == "train_stage2":
        train_stage2_only()
    elif args.mode == "train_all":
        train_all()
    elif args.mode == "evaluate":
        evaluate()
    elif args.mode == "infer":
        if not args.tif:
            ap.error("--tif is required for --mode infer")
        infer(args.tif, args.out, args.max_megapixels)
    elif args.mode == "all":
        preprocess(args.data_root)
        train_all()
        evaluate()


if __name__ == "__main__":
    cli_main()
