from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import timm

from utils.core import get_logger

log = get_logger(__name__)

# ==============================================================================
# STAGE 1: SEGMENTATION MODEL
# ==============================================================================


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Multi-class Lovasz-Softmax over a batch (a direct surrogate of mean IoU).

    probs: (B, C, H, W) softmax probabilities, targets: (B, H, W) class ids.
    Only classes present in the batch contribute (standard 'present' mode).
    """
    C = probs.shape[1]
    p = probs.permute(0, 2, 3, 1).reshape(-1, C)
    t = targets.reshape(-1)
    losses = []
    for c in range(C):
        fg = (t == c).float()
        if fg.sum() == 0:
            continue
        errors = (fg - p[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def _soft_boundary(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Morphological gradient (dilation - erosion) on soft maps, shape-preserving."""
    pad = k // 2
    return F.max_pool2d(x, k, 1, pad) + F.max_pool2d(-x, k, 1, pad)


class TriLoss(nn.Module):
    """Segmentation loss: Focal + Lovasz-Softmax + Boundary + Dice.

    Weights default to the values in ``config.STAGE1``; every term honours its
    weight (a weight of 0 disables the term).
    """

    def __init__(
        self,
        num_classes: int,
        focal_weight: float = 0.25,
        lovasz_weight: float = 0.40,
        boundary_weight: float = 0.20,
        dice_weight: float = 0.15,
        focal_gamma: float = 3.0,
        label_smoothing: float = 0.0,
        class_weights=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.fw = focal_weight
        self.lv_w = lovasz_weight
        self.bw = boundary_weight
        self.dw = dice_weight
        self.gamma = focal_gamma
        self.ls = label_smoothing

        w = (
            torch.tensor(list(class_weights), dtype=torch.float32)
            if class_weights is not None
            else torch.ones(num_classes)
        )
        w = w / (w.sum() + 1e-6) * num_classes
        self.register_buffer("cw", w)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0 or targets.numel() == 0:
            return logits.new_tensor(0.0)

        logits = logits.float()
        C = logits.shape[1]
        targets = torch.clamp(targets, 0, C - 1).long()
        probs = torch.softmax(logits, dim=1)

        total = logits.new_tensor(0.0)

        if self.fw > 0:
            ce_none = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.ls)
            # Focal modulator from the UNSMOOTHED true-class probability: with label smoothing
            # the smoothed CE has a floor > 0, so exp(-ce) would never approach 1 and easy
            # pixels would never be down-weighted.
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            focal = (self.cw[targets] * (1.0 - pt) ** self.gamma * ce_none).mean()
            total = total + self.fw * focal

        if self.lv_w > 0:
            total = total + self.lv_w * lovasz_softmax(probs, targets)

        if self.dw > 0 or self.bw > 0:
            tgt = F.one_hot(targets, C).permute(0, 3, 1, 2).float()

        if self.dw > 0:
            dims = (0, 2, 3)
            inter = (probs * tgt).sum(dim=dims)
            denom = probs.sum(dim=dims) + tgt.sum(dim=dims)
            dice = (1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
            total = total + self.dw * dice

        if self.bw > 0 and C > 1:
            # Boundary overlap of foreground classes only (class 0 is background).
            pb = _soft_boundary(probs[:, 1:])
            gb = _soft_boundary(tgt[:, 1:])
            inter = (pb * gb).sum(dim=(0, 2, 3))
            denom = pb.sum(dim=(0, 2, 3)) + gb.sum(dim=(0, 2, 3))
            present = gb.sum(dim=(0, 2, 3)) > 0
            if present.any():
                b_loss = (1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6))[present].mean()
                total = total + self.bw * b_loss

        return total


class Stage1Module(nn.Module):
    def __init__(self, cfg: dict, pretrained: bool = True):
        super().__init__()
        self.cfg = dict(cfg)  # NOT the read-only mappingproxy from config.py: it cannot be deep-copied (EMA)
        arch = cfg.get("arch", "Unet")
        ModelCls = getattr(smp, arch, None)
        if ModelCls is None:
            raise ValueError(f"Unknown smp architecture: {arch!r}")
        self.model = ModelCls(
            encoder_name=cfg["encoder"],
            encoder_weights=cfg.get("encoder_weights") if pretrained else None,
            in_channels=cfg["in_channels"],
            classes=cfg["num_classes"],
            activation=None,
        )
        self.criterion = TriLoss(
            cfg["num_classes"],
            focal_weight=cfg.get("focal_weight", 0.25),
            lovasz_weight=cfg.get("lovasz_weight", 0.40),
            boundary_weight=cfg.get("boundary_weight", 0.20),
            dice_weight=cfg.get("dice_weight", 0.15),
            focal_gamma=cfg.get("focal_gamma", 3.0),
            label_smoothing=cfg.get("label_smoothing", 0.0),
            class_weights=cfg.get("class_weights"),
        )

    def forward(self, x):
        return self.model(x)

    def loss(self, logits, masks):
        return self.criterion(logits, masks)

    def param_groups(self, lr: float, weight_decay: float, encoder_lr_mult: float = 1.0):
        enc = list(self.model.encoder.parameters())
        enc_ids = {id(p) for p in enc}
        rest = [p for p in self.model.parameters() if id(p) not in enc_ids]
        return [
            {"params": enc, "lr": lr * encoder_lr_mult, "weight_decay": weight_decay},
            {"params": rest, "lr": lr, "weight_decay": weight_decay},
        ]

    @torch.no_grad()
    def predict(self, images):
        self.eval()
        raw = self.model(images)
        if isinstance(raw, (list, tuple)):
            raw = raw[0]
        return raw.argmax(1)


# ==============================================================================
# STAGE 2A: ROOFTOP CLASSIFIER
# ==============================================================================

class GeMPooling(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x
        # GeM needs non-negative inputs, but the backbone's final feature map is signed
        # (it ends in a LayerNorm, no ReLU). softplus keeps a gradient and the information
        # of negative activations, unlike clamp(min=eps) which zeroes them.
        x = F.softplus(x) + self.eps
        return x.pow(self.p).mean(dim=(-2, -1)).pow(1.0 / self.p)


class RooftopClassifier(nn.Module):
    def __init__(self, cfg: dict, pretrained: bool = True):
        super().__init__()
        self.cfg = dict(cfg)  # NOT the read-only mappingproxy from config.py: it cannot be deep-copied (EMA)
        self.num_classes = cfg["num_classes"]

        self.backbone = timm.create_model(
            cfg["arch"],
            pretrained=bool(cfg["pretrained"]) and pretrained,
            num_classes=0,
            global_pool="",
        )
        self.gem = GeMPooling()
        in_features = self.backbone.num_features
        hidden_dim = max(512, in_features // 2)

        self.trunk = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.50),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.30),
            nn.Linear(hidden_dim, self.num_classes),
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.backbone(x)
        pooled = self.gem(spatial)
        return self.trunk(pooled)

    def loss(self, logits, labels):
        return self.criterion(logits, labels)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self(x).float(), dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_proba(x).argmax(1)


# ==============================================================================
# STAGE 2B: INFRASTRUCTURE DETECTOR
# ==============================================================================

class InfrastructureDetector:
    """Thin wrapper over an Ultralytics YOLO model (axis-aligned or OBB)."""

    def __init__(self, cfg: dict, ckpt_dir: str = "checkpoints", weights: Optional[str] = None):
        from ultralytics import YOLO

        self.cfg = dict(cfg)  # NOT the read-only mappingproxy from config.py: it cannot be deep-copied (EMA)
        self.ckpt_dir = Path(ckpt_dir).resolve()
        self.class_names: List[str] = list(cfg["class_names"])
        self.trained_weights_loaded = weights is not None
        if weights is not None:
            self.model = YOLO(str(weights))
        else:
            variant = (
                cfg.get("obb_model_variant", "yolo11l-obb")
                if cfg.get("use_obb")
                else cfg.get("model_variant", "yolo11l")
            )
            self.model = YOLO(f"{variant}.pt")

    def train(self, data_yaml: str, device: Optional[str] = None):
        cfg = self.cfg
        if device is None:
            from utils.core import get_yolo_device
            device = get_yolo_device()
        train_args = dict(
            data=data_yaml,
            epochs=int(cfg["epochs"]),
            imgsz=int(cfg["img_size"]),
            batch=int(cfg["batch_size"]),
            device=device,
            project=str(self.ckpt_dir),
            name=f"stage2b_{cfg['model_variant']}",
            exist_ok=True,
            lr0=float(cfg.get("lr0", 1e-3)),
            lrf=float(cfg.get("lrf", 0.01)),
            warmup_epochs=float(cfg.get("warmup_epochs", 3)),
            patience=int(cfg.get("patience", 20)),
            cos_lr=bool(cfg.get("cos_lr", True)),
            mosaic=float(cfg.get("mosaic", 1.0)),
            close_mosaic=int(cfg.get("close_mosaic", 20)),
            hsv_h=float(cfg.get("hsv_h", 0.015)),
            hsv_s=float(cfg.get("hsv_s", 0.5)),
            hsv_v=float(cfg.get("hsv_v", 0.3)),
            degrees=float(cfg.get("degrees", 15.0)),
            translate=float(cfg.get("translate", 0.1)),
            scale=float(cfg.get("scale", 0.5)),
            fliplr=float(cfg.get("fliplr", 0.5)),
            flipud=float(cfg.get("flipud", 0.0)),
            mixup=float(cfg.get("mixup", 0.15)),
            copy_paste=float(cfg.get("copy_paste", 0.30)),
            cache=cfg.get("cache", "disk"),
            dropout=float(cfg.get("dropout", 0.0)),
            multi_scale=bool(cfg.get("multi_scale", False)),
            workers=int(cfg.get("workers", 0)),
            amp=True,
            verbose=True,
        )
        return self.model.train(**train_args)

    def _detections_from_result(self, r) -> list:
        thresholds = dict(self.cfg.get("class_conf_thresh") or {})
        floor = min(thresholds.values()) if thresholds else float(self.cfg.get("conf_thresh", 0.10))
        obb = getattr(r, "obb", None)
        if obb is not None and len(obb) > 0:
            xyxy = obb.xyxy.cpu().numpy()
            cls = obb.cls.cpu().numpy()
            conf = obb.conf.cpu().numpy()
            xywhr = obb.xywhr.cpu().numpy()
        elif r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            xywhr = None
        else:
            return []
        out = []
        for i in range(len(xyxy)):
            cid = int(cls[i])
            name = self.class_names[cid] if 0 <= cid < len(self.class_names) else "unknown"
            if float(conf[i]) < float(thresholds.get(name, floor)):
                continue
            det = {
                "class_id": cid,
                "class_name": name,
                "bbox_xyxy": [float(v) for v in xyxy[i]],
                "conf": float(conf[i]),
            }
            if xywhr is not None:
                det["obb_xywhr"] = [float(v) for v in xywhr[i]]
            out.append(det)
        return out

    def _run(self, source):
        cfg = self.cfg
        thresholds = dict(cfg.get("class_conf_thresh") or {})
        floor = min(thresholds.values()) if thresholds else float(cfg.get("conf_thresh", 0.10))
        return self.model.predict(
            source,
            conf=floor,
            iou=float(cfg.get("iou_thresh", 0.6)),
            max_det=int(cfg.get("max_det", 300)),
            agnostic_nms=bool(cfg.get("agnostic_nms", False)),
            imgsz=int(cfg.get("img_size", 640)),  # same size the tiles are cut at
            verbose=False,
        )

    def predict_batch(self, images: list) -> List[list]:
        """Detect on several BGR images in one forward pass -> one detection list per image.

        Each detection has ``class_id``, ``class_name``, ``bbox_xyxy`` (pixels), ``conf`` and,
        for OBB models, ``obb_xywhr`` ([cx, cy, w, h, angle_rad]). Per-class thresholds from
        ``cfg['class_conf_thresh']`` are applied.
        """
        if not images:
            return []
        results = list(self._run(list(images)))
        if len(results) != len(images):
            raise RuntimeError(f"detector returned {len(results)} results for {len(images)} images")
        return [self._detections_from_result(r) for r in results]

    def predict(self, img_source) -> list:
        """Detect on one image (BGR ndarray or path); see :meth:`predict_batch`."""
        out: list = []
        for r in self._run(img_source):
            out.extend(self._detections_from_result(r))
        return out
