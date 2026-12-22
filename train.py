"""Training entry point for all three stages.

    python train.py --stage 1     # semantic segmentation (Stage 1)
    python train.py --stage 2a    # rooftop material classifier
    python train.py --stage 2b    # YOLO infrastructure detector

Every hyper-parameter comes from ``config.py`` (STAGE1 / STAGE2A / STAGE2B).
"""
import argparse
import copy
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

import config as CFG
from data.dataset import split_dataset, split_clf_dataset
from models import Stage1Module, RooftopClassifier, InfrastructureDetector
from utils.core import setup, get_logger, atomic_torch_save, get_yolo_device
from utils.metrics import SegmentationMetrics
from utils.splits import choose_val_groups, n_val_groups

log = get_logger("train")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class ModelEMA:
    """Exponential moving average of model weights (and copy of buffers)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def restore_buffers(self, model: torch.nn.Module):
        """Overwrite the model's buffers (BatchNorm running stats, ...) with the EMA copy.

        A skipped non-finite step has already pushed inf/NaN into those running statistics
        during its forward pass; the EMA copy is clean."""
        ema_buffers = dict(self.module.named_buffers())
        for name, buf in model.named_buffers():
            if name in ema_buffers:
                buf.copy_(ema_buffers[name])

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        # Warm-up: use a smaller decay in the first steps so the EMA is not
        # dominated by the random initial weights.
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def _save_resume(path, epoch, best, model, optimizer, scheduler, ema, scaler) -> None:
    """Persist everything needed to continue a run after a crash or interruption."""
    atomic_torch_save({
        "epoch": int(epoch),
        "best": best,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "ema": ema.module.state_dict() if ema is not None else None,
        "ema_updates": ema.updates if ema is not None else 0,
        "scaler": scaler.state_dict() if scaler is not None else None,
    }, str(path))


def _load_resume(path, model, optimizer, scheduler, ema, scaler, device):
    """Restore a state written by :func:`_save_resume`; returns ``(last_epoch, best)``."""
    ck = torch.load(str(path), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    if ema is not None and ck.get("ema") is not None:
        ema.module.load_state_dict(ck["ema"])
        ema.updates = int(ck.get("ema_updates", 0))
    if scaler is not None and ck.get("scaler") is not None:
        scaler.load_state_dict(ck["scaler"])
    return int(ck["epoch"]), ck["best"]


def _amp(device: torch.device):
    """Return (autocast kwargs, GradScaler-or-None) for the configured AMP dtype."""
    enabled = device.type == "cuda" and CFG.AMP_DTYPE in (torch.float16, torch.bfloat16)
    ctx_kwargs = dict(device_type=device.type, dtype=CFG.AMP_DTYPE, enabled=enabled)
    scaler = None
    if enabled and CFG.AMP_DTYPE == torch.float16:
        scaler = torch.amp.GradScaler("cuda")
    return ctx_kwargs, scaler


def _make_scheduler(optimizer, total_steps: int, warmup_steps: int, kind: str = "cosine"):
    total_steps = max(1, total_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind != "cosine":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))) * 0.99 + 0.01

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _loader(ds, batch_size, shuffle, drop_last=False, sampler=None):
    workers = int(CFG.NUM_WORKERS)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        drop_last=drop_last,
        pin_memory=bool(CFG.PIN_MEMORY) and torch.cuda.is_available(),
        persistent_workers=bool(CFG.PERSISTENT_WORKERS) and workers > 0,
        prefetch_factor=int(CFG.PREFETCH_FACTOR) if workers > 0 else None,
    )


def train_epoch(model, loader, optimizer, scheduler, device, ema=None,
                grad_accum=1, scaler=None, amp_kwargs=None, max_optimizer_steps=None):
    """One epoch with gradient accumulation, AMP, clipping, LR schedule and EMA.

    * Each micro-batch loss is scaled by 1/(size of ITS accumulation window), so a short
      final window still produces a correctly scaled gradient.
    * An optimizer step whose gradients are non-finite is skipped (fp32/bf16: checked via
      the clipped grad-norm; fp16: the GradScaler skips it). The LR schedule still advances
      (it was planned for a fixed number of steps) but the EMA is not updated.
    * The loop itself adds no per-micro-batch GPU->CPU sync: losses are accumulated on the
      device and the only sync is one grad-norm check per optimizer step.
    """
    model.train()
    amp_kwargs = amp_kwargs or dict(device_type=device.type, enabled=False)
    grad_accum = max(1, int(grad_accum))
    n_total = len(loader)
    loss_sum = torch.zeros((), device=device)
    n_ok = torch.zeros((), device=device)
    opt_steps = 0
    skipped_steps = 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="Train", leave=False)
    for i, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        window_start = (i // grad_accum) * grad_accum
        window_size = min(grad_accum, n_total - window_start)

        with torch.autocast(**amp_kwargs):
            logits = model(images)
        loss = model.loss(logits.float(), labels)
        scaled = loss / window_size
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()

        d = loss.detach()
        finite = torch.isfinite(d)
        loss_sum += torch.where(finite, d, torch.zeros_like(d))
        n_ok += finite.float()

        if (i + 1) % grad_accum == 0 or i + 1 == n_total:
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before  # scale shrinks when inf grads were found
            else:
                stepped = bool(torch.isfinite(grad_norm))  # one sync per optimizer step
                if stepped:
                    optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if stepped:
                if ema is not None:
                    ema.update(model)
            else:
                skipped_steps += 1
                if ema is not None:
                    ema.restore_buffers(model)
            opt_steps += 1
            if opt_steps % 50 == 0:
                pbar.set_postfix(loss=f"{(loss_sum / n_ok.clamp(min=1)).item():.4f}")
            if max_optimizer_steps and opt_steps >= max_optimizer_steps:
                break
    if skipped_steps:
        log.warning("Skipped %d/%d optimizer steps because of non-finite gradients", skipped_steps, opt_steps)
    if float(n_ok.item()) == 0.0:
        return float("nan")  # no usable batch: say so instead of reporting a perfect 0.0
    return float((loss_sum / n_ok).item())


@torch.no_grad()
def val_epoch_seg(model, loader, device, num_classes, class_names, amp_kwargs):
    """Validation on (at most) ``MAX_VAL_STEPS`` batches. The returned metrics dict also
    carries ``n_images`` so logs show how many tiles the score is based on."""
    model.eval()
    loss_sum = torch.zeros((), device=device)
    n_imgs = 0
    metrics = SegmentationMetrics(num_classes, class_names)
    for i, (images, labels) in enumerate(tqdm(loader, desc="Val", leave=False)):
        if i >= int(CFG.MAX_VAL_STEPS):
            break
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(**amp_kwargs):
            logits = model(images)
        logits = logits.float()
        bs = images.size(0)
        loss_sum += model.loss(logits, labels).detach() * bs
        n_imgs += bs
        metrics.update(logits.argmax(1).cpu().numpy(), labels.cpu().numpy())
    res = metrics.compute()
    res["n_images"] = n_imgs
    return float(loss_sum.item() / max(1, n_imgs)), res


@torch.no_grad()
def val_epoch_cls(model, loader, device, amp_kwargs, num_classes):
    """Classification validation. Returns ``(loss, metrics)`` where metrics has ``acc``,
    ``macro_f1`` and ``balanced_acc`` (means over classes present in the validation set)
    and ``per_class_recall``. Overall accuracy alone is dominated by the majority class."""
    model.eval()
    loss_sum = torch.zeros((), device=device)
    n = 0
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)  # rows: target, cols: prediction
    for images, labels in tqdm(loader, desc="Val", leave=False):
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(**amp_kwargs):
            logits = model(images)
        logits = logits.float()
        bs = labels.size(0)
        loss_sum += model.loss(logits, labels).detach() * bs
        n += bs
        idx = num_classes * labels.cpu().numpy().astype(np.int64) + logits.argmax(1).cpu().numpy()
        conf += np.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)

    tp = np.diag(conf).astype(np.float64)
    support = conf.sum(1).astype(np.float64)
    predicted = conf.sum(0).astype(np.float64)
    has = support > 0
    recall = np.where(has, tp / np.maximum(support, 1), np.nan)
    f1 = np.where(has, 2 * tp / np.maximum(support + predicted, 1), np.nan)
    metrics = {
        "acc": float(tp.sum() / max(conf.sum(), 1)),
        "macro_f1": float(np.nanmean(f1)) if has.any() else 0.0,
        "balanced_acc": float(np.nanmean(recall)) if has.any() else 0.0,
        "per_class_recall": [None if np.isnan(r) else float(r) for r in recall],
    }
    return float(loss_sum.item() / max(1, n)), metrics


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1
# ─────────────────────────────────────────────────────────────────────────────

def train_stage1(resume: bool = False, epochs: int | None = None):
    cfg = CFG.STAGE1 if epochs is None else {**CFG.STAGE1, "epochs": int(epochs)}
    device = setup(cfg["seed"])

    train_ds, val_ds = split_dataset(
        str(CFG.PATCH_DIR), str(CFG.MASK_DIR),
        cfg["val_fraction"], cfg["seed"],
        cfg["num_classes"], cfg["patch_size"], cfg.get("patch_sizes"),
    )
    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    bs = int(cfg["batch_size"])
    accum = int(cfg.get("grad_accum", 1))
    train_loader = _loader(train_ds, bs, shuffle=True, drop_last=len(train_ds) >= bs)
    val_loader = _loader(val_ds, max(1, bs // 2), shuffle=False)

    model = Stage1Module(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.param_groups(cfg["lr"], cfg["weight_decay"], cfg.get("encoder_lr_mult", 1.0))
    )
    batches = len(train_loader)
    steps_per_epoch = math.ceil(batches / accum)
    cap = int(CFG.MAX_STEPS_PER_EPOCH)
    steps_per_epoch = min(steps_per_epoch, cap)
    scheduler = _make_scheduler(
        optimizer,
        total_steps=steps_per_epoch * int(cfg["epochs"]),
        warmup_steps=steps_per_epoch * int(cfg.get("warmup_epochs", 0)),
        kind=cfg.get("scheduler", "cosine"),
    )
    ema = ModelEMA(model, float(cfg["ema_decay"])) if cfg.get("use_ema") else None
    amp_kwargs, scaler = _amp(device)

    best_iou = -1.0
    ckpt_path = CFG.STAGE1_CKPT
    start_epoch = 1
    if resume:
        if CFG.STAGE1_LAST_CKPT.exists():
            last_epoch, best_iou = _load_resume(
                CFG.STAGE1_LAST_CKPT, model, optimizer, scheduler, ema, scaler, device
            )
            start_epoch = last_epoch + 1
            log.info("Resuming Stage 1 after epoch %d (best mIoU so far %.4f)", last_epoch, best_iou)
        else:
            log.warning("--resume given but %s does not exist: starting from scratch", CFG.STAGE1_LAST_CKPT)
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        log.info(f"Epoch {epoch}/{cfg['epochs']}")
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device, ema=ema,
            grad_accum=accum, scaler=scaler, amp_kwargs=amp_kwargs,
            max_optimizer_steps=cap,
        )
        eval_model = ema.module if ema is not None else model
        val_loss, metrics = val_epoch_seg(
            eval_model, val_loader, device, cfg["num_classes"], cfg["class_names"], amp_kwargs
        )
        miou = metrics["mean_iou"]
        absent = [n for n, ok in zip(cfg["class_names"], metrics["class_present"]) if not ok]
        log.info(  # compact line parsed by the GUI's live metric panel
            f"Ep {epoch:03d}/{int(cfg['epochs']):03d}  train={train_loss:.4f}  val={val_loss:.4f}  "
            f"mIoU={miou:.4f}  lr={optimizer.param_groups[-1]['lr']:.2e}"
        )
        log.info(
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | mIoU: {miou:.4f} "
            f"(on {metrics['n_images']} val tiles)"
            + (f" | classes absent from val subset (excluded): {absent}" if absent else "")
        )

        if miou > best_iou:
            best_iou = miou
            atomic_torch_save(eval_model.state_dict(), str(ckpt_path))
            log.info(f"Saved new best model -> {ckpt_path}")
        _save_resume(CFG.STAGE1_LAST_CKPT, epoch, best_iou, model, optimizer, scheduler, ema, scaler)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2A
# ─────────────────────────────────────────────────────────────────────────────

def train_stage2a(resume: bool = False, epochs: int | None = None):
    cfg = CFG.STAGE2A if epochs is None else {**CFG.STAGE2A, "epochs": int(epochs)}
    device = setup(CFG.STAGE1["seed"])

    train_ds, val_ds = split_clf_dataset(
        str(CFG.CROP_DIR),
        cfg["class_names"],
        val_fraction=CFG.STAGE1["val_fraction"],
        seed=CFG.STAGE1["seed"],
        crop_size=cfg["crop_size"],
        use_randaugment=bool(cfg.get("use_randaugment", False)),
        randaugment_n=int(cfg.get("randaugment_n", 2)),
        randaugment_m=int(cfg.get("randaugment_m", 7)),
        contrast_mode=str(cfg.get("crop_contrast_mode", "luminance")),
    )
    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    if len(val_ds) == 0:
        raise RuntimeError(
            "Validation set is empty - need crops from at least 2 rasters/folders to "
            "hold one out without leakage."
        )

    bs = int(cfg["batch_size"])
    accum = int(cfg.get("grad_accum", 1))
    sampler = None
    if cfg.get("use_balanced_sampler"):
        weights = train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights, num_samples=len(train_ds), replacement=True,
            generator=torch.Generator().manual_seed(int(CFG.STAGE1["seed"])),  # reproducible epochs
        )
    train_loader = _loader(train_ds, bs, shuffle=True, drop_last=len(train_ds) >= bs, sampler=sampler)
    val_loader = _loader(val_ds, bs, shuffle=False)

    model = RooftopClassifier(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    scheduler = _make_scheduler(
        optimizer,
        total_steps=steps_per_epoch * int(cfg["epochs"]),
        warmup_steps=steps_per_epoch * min(2, int(cfg["epochs"]) // 10),
    )
    ema = ModelEMA(model, float(cfg.get("ema_decay", 0.999))) if cfg.get("use_ema") else None
    amp_kwargs, scaler = _amp(device)

    num_classes = len(cfg["class_names"])
    best_score = (-1.0, -1.0)
    start_epoch = 1
    if resume:
        if CFG.STAGE2A_LAST_CKPT.exists():
            last_epoch, best_score = _load_resume(
                CFG.STAGE2A_LAST_CKPT, model, optimizer, scheduler, ema, scaler, device
            )
            start_epoch = last_epoch + 1
            log.info("Resuming Stage 2A after epoch %d (best macro-F1 so far %.4f)", last_epoch, best_score[0])
        else:
            log.warning("--resume given but %s does not exist: starting from scratch", CFG.STAGE2A_LAST_CKPT)
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        log.info(f"Epoch {epoch}/{cfg['epochs']}")
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device, ema=ema,
            grad_accum=accum, scaler=scaler, amp_kwargs=amp_kwargs,
        )
        eval_model = ema.module if ema is not None else model
        val_loss, m = val_epoch_cls(eval_model, val_loader, device, amp_kwargs, num_classes)
        recalls = {
            n: ("n/a" if r is None else f"{r:.2f}")
            for n, r in zip(cfg["class_names"], m["per_class_recall"])
        }
        log.info(  # compact line parsed by the GUI's live metric panel
            f"Ep {epoch:03d}/{int(cfg['epochs']):03d}  loss={train_loss:.4f}  val_acc={m['acc']:.4f}"
        )
        log.info(
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Acc: {m['acc']:.4f} | "
            f"macro-F1: {m['macro_f1']:.4f} | balanced-acc: {m['balanced_acc']:.4f} | recall: {recalls}"
        )

        # Select on macro-F1 (accuracy as tie-break): overall accuracy is dominated by the
        # majority class (RCC) and would hide poor Tin/Other recall.
        score = (m["macro_f1"], m["acc"])
        if score > best_score:
            best_score = score
            atomic_torch_save(eval_model.state_dict(), str(CFG.STAGE2A_CKPT))
            log.info(f"Saved new best model (macro-F1 {m['macro_f1']:.4f}) -> {CFG.STAGE2A_CKPT}")
        _save_resume(CFG.STAGE2A_LAST_CKPT, epoch, best_score, model, optimizer, scheduler, ema, scaler)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2B
# ─────────────────────────────────────────────────────────────────────────────

_INFRA_GROUP_RE = re.compile(r"^(?P<raster>.+?)_infra_")


def _label_classes(label_path: Path) -> set:
    """Class ids used in one YOLO label file (first token of every non-empty line)."""
    classes = set()
    try:
        for line in Path(label_path).read_text().splitlines():
            tok = line.split()
            if tok:
                classes.add(int(float(tok[0])))
    except (OSError, ValueError):
        pass
    return classes


def write_yolo_yaml(val_fraction: float | None = None, seed: int | None = None) -> str:
    """Split ``YOLO_DIR/images`` + ``labels`` by source raster and write ``data.yaml``.

    Tiles from one raster never straddle train/val. Returns the yaml path.
    """
    import random
    import yaml

    cfg = CFG.STAGE2B
    yolo_dir = Path(CFG.YOLO_DIR)
    imgs_dir, lbls_dir = yolo_dir / "images", yolo_dir / "labels"
    all_imgs = sorted(imgs_dir.glob("*.png"))
    if len(all_imgs) < 2:
        raise RuntimeError(
            f"Not enough YOLO tiles in {imgs_dir} (found {len(all_imgs)}). Run preprocessing first."
        )
    val_fraction = float(val_fraction if val_fraction is not None else CFG.STAGE1["val_fraction"])
    seed = int(seed if seed is not None else CFG.STAGE1["seed"])

    groups = defaultdict(list)
    for p in all_imgs:
        m = _INFRA_GROUP_RE.match(p.stem)
        groups[m.group("raster") if m else p.stem].append(p)
    names = sorted(groups)

    # Classes present in each source raster (from its YOLO label files).
    group_classes = {}
    for n in names:
        classes = set()
        for img_p in groups[n]:
            classes |= _label_classes(lbls_dir / f"{img_p.stem}.txt")
        group_classes[n] = classes

    n_val = n_val_groups(len(names), val_fraction)
    if n_val > 0:
        val_names, covered = choose_val_groups(names, n_val, group_classes, seed)
        if not covered:
            log.warning(
                "No raster-level split puts every infrastructure class in both train and val "
                "(%d rasters, %d held out); some classes are missing from one side.",
                len(names), n_val,
            )
        val_set = set(val_names)
        splits = {"train": [p for n in names if n not in val_set for p in groups[n]],
                  "val": [p for n in names if n in val_set for p in groups[n]]}
    else:  # single raster: fall back to a tile-level split
        only = groups[names[0]]
        n_val_tiles = max(1, int(len(only) * val_fraction))
        shuffled = list(only)
        random.Random(seed).shuffle(shuffled)
        splits = {"train": shuffled[n_val_tiles:], "val": shuffled[:n_val_tiles]}
        log.warning("Only one source raster - using a tile-level (leaky) train/val split.")

    for split, imgs in splits.items():
        split_root = yolo_dir / split
        if split_root.exists():
            shutil.rmtree(split_root)  # derived symlinks/copies only; sources are untouched
        (split_root / "images").mkdir(parents=True)
        (split_root / "labels").mkdir(parents=True)
        for img_p in imgs:
            lbl_p = lbls_dir / f"{img_p.stem}.txt"
            for src, dst in (
                (img_p, split_root / "images" / img_p.name),
                (lbl_p, split_root / "labels" / lbl_p.name),
            ):
                if not src.exists():
                    continue
                try:
                    dst.symlink_to(src.resolve())
                except OSError:  # e.g. Windows without symlink privilege
                    shutil.copy2(src, dst)

    names_list = list(cfg["class_names"])
    data = {
        "path": str(yolo_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(names_list),
        "names": names_list,
    }
    yaml_path = yolo_dir / "data.yaml"
    yaml_path.write_text(yaml.dump(data, default_flow_style=False))
    log.info("YOLO split: %d train / %d val tiles -> %s",
             len(splits["train"]), len(splits["val"]), yaml_path)
    return str(yaml_path)


def train_stage2b():
    cfg = CFG.STAGE2B
    yaml_path = write_yolo_yaml()
    if CFG.STAGE2B_CKPT.exists():
        log.warning("Existing Stage 2B weights at %s will be overwritten by this run.", CFG.STAGE2B_CKPT)
    detector = InfrastructureDetector(cfg, str(CFG.CKPT_DIR))
    log.info(f"Training Stage 2B on {yaml_path}")
    return detector.train(yaml_path, device=get_yolo_device())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["1", "2a", "2b"])
    parser.add_argument(
        "--resume", action="store_true",
        help="continue Stage 1 / 2A from the last completed epoch (needs the *_last.pth state file)",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="override the configured epoch count for Stage 1 / 2A (e.g. for time-limited free GPUs)",
    )
    args = parser.parse_args()

    if args.stage == "1":
        train_stage1(resume=args.resume, epochs=args.epochs)
    elif args.stage == "2a":
        train_stage2a(resume=args.resume, epochs=args.epochs)
    elif args.stage == "2b":
        train_stage2b()
