"""
data/dataset.py  (A4000-optimised)
────────────────────────────────────
• Larger patch/crop sizes matching new config
• Extra augmentations for drone aerial imagery
• Windows-safe: all DataLoader logic sets num_workers properly
• Persistent workers + prefetch_factor for 10-worker setup
"""

import os
import re
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from utils.splits import choose_val_groups, n_val_groups, stratified_pick

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — Segmentation Dataset
# ─────────────────────────────────────────────────────────────────────────────


class SegmentationDataset(Dataset):
    def __init__(
        self,
        img_dir,
        mask_dir,
        patch_size=640,
        patch_sizes=None,
        num_classes=4,
        transform=None,
        is_train=True,
        file_list=None,
    ):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.num_classes = num_classes
        self.patch_sizes = tuple(patch_sizes or (patch_size,))
        if file_list is not None:
            self.img_paths = [Path(p) for p in file_list if Path(p).exists()]
        else:
            # os.scandir is significantly faster than glob+stat on Windows: it
            # returns DirEntry objects whose stat is cached from the directory
            # enumeration, so the size check piggybacks on a single syscall.
            self.img_paths = [
                Path(e.path)
                for e in os.scandir(str(self.img_dir))
                if e.name.endswith(".png") and e.stat().st_size > 0
            ]
        if len(self.img_paths) == 0:
            raise ValueError(f"No valid PNG patches in {img_dir}")
        self.transform = transform or (
            get_train_transforms(patch_size, self.patch_sizes)
            if is_train
            else get_val_transforms(patch_size)
        )

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        ip = self.img_paths[idx]
        img = cv2.imread(str(ip))
        if img is None:
            raise ValueError(f"Failed to read image at {ip}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mp = self.mask_dir / ip.name
        if mp.exists() and mp.stat().st_size > 0:
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.size == 0:
                mask = np.zeros(img.shape[:2], dtype=np.uint8)
        else:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)

        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        mask = np.clip(mask, 0, self.num_classes - 1)

        aug = self.transform(image=img, mask=mask)
        return aug["image"], aug["mask"].long()


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2A — Rooftop Classification Dataset
# ─────────────────────────────────────────────────────────────────────────────


# Crops whose luminance std is below this (0-255 scale) are not amplified further: standardising
# a near-flat crop would otherwise blow sensor noise up to full contrast.
_MIN_CROP_STD = 4.0


def stretch_crop_contrast(img: np.ndarray, mode: str = "luminance") -> np.ndarray:
    """Per-crop contrast standardisation (uint8 RGB -> uint8 RGB).

    The SAME function and mode must be used at training, validation and inference time.

    mode="luminance"   the channel-average brightness is standardised to mean 127 / std 64
                       (std floored at ``_MIN_CROP_STD``) and the colour (each channel's
                       offset from that brightness) is added back UNCHANGED. Exposure and
                       contrast are normalised while the colour differences that separate
                       terracotta tile / grey RCC / blue-grey tin roofs are preserved and
                       never amplified (so flat, strongly coloured roofs do not saturate).
    mode="per_channel" every channel is standardised separately to mean 127 / std 64
                       (erases absolute colour).
    """
    img_f = img.astype(np.float32)
    if mode == "luminance":
        lum = img_f.mean(axis=2, keepdims=True)
        mean = float(lum.mean())
        gain = 64.0 / max(float(lum.std()), _MIN_CROP_STD)
        out = (lum - mean) * gain + 127.0 + (img_f - lum)
    elif mode == "per_channel":
        mean = img_f.mean(axis=(0, 1), keepdims=True)
        std = np.maximum(img_f.std(axis=(0, 1), keepdims=True), _MIN_CROP_STD)
        out = (img_f - mean) / std * 64.0 + 127.0
    else:
        raise ValueError(f"Unknown contrast mode: {mode!r} (use 'luminance' or 'per_channel')")
    np.clip(out, 0, 255, out=out)
    np.rint(out, out=out)
    return out.astype(np.uint8)


class RooftopDataset(Dataset):
    def __init__(
        self,
        root_dir,
        class_names,
        crop_size=224,
        transform=None,
        is_train=True,
        samples=None,
        use_randaugment=False,
        randaugment_n=2,
        randaugment_m=7,
        contrast_mode="luminance",
    ):
        self.contrast_mode = contrast_mode
        self.root = Path(root_dir)
        self.class_names = class_names
        self.c2id = {c: i for i, c in enumerate(class_names)}

        if samples is not None:
            self.samples = samples
        else:
            self.samples: List[Tuple[Path, int]] = []
            for cls in class_names:
                cls_dir = self.root / cls
                if cls_dir.is_dir():
                    for e in os.scandir(str(cls_dir)):
                        if e.name.endswith(".png") and e.stat().st_size > 0:
                            self.samples.append((Path(e.path), self.c2id[cls]))
            self.samples.sort(key=lambda x: str(x[0]))

        if len(self.samples) == 0:
            raise ValueError(f"No valid crops in {root_dir}")

        self.transform = transform or (
            get_clf_train_transforms(
                crop_size,
                use_randaugment=use_randaugment,
                randaugment_n=randaugment_n,
                randaugment_m=randaugment_m,
            )
            if is_train
            else get_clf_val_transforms(crop_size)
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to read image at {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = stretch_crop_contrast(img, mode=self.contrast_mode)

        img = self.transform(image=img)["image"]
        return img, torch.tensor(label, dtype=torch.long)

    def class_weights(self):
        labels = np.array([lbl for _, lbl in self.samples], dtype=np.int64)
        counts = torch.from_numpy(
            np.bincount(labels, minlength=len(self.class_names)).astype(np.float32)
        )
        w = 1.0 / (counts + 1e-6)
        return w / w.sum() * len(self.class_names)

    def get_sample_weights(self) -> torch.Tensor:
        """
        Return per-sample weights for WeightedRandomSampler.

        Each sample receives weight = 1 / class_count for its class.
        This ensures that in expectation, each class contributes equally
        to every mini-batch — critical for Tin and Other which can be
        <5% of SVAMITVA buildings.

        Returns:
            Tensor of shape (N,) with positive float weights.
        """
        labels = np.array([lbl for _, lbl in self.samples], dtype=np.int64)
        counts = np.bincount(labels, minlength=len(self.class_names)).astype(np.float64)
        # Inverse-frequency weight per class; clip to avoid div/0
        class_w = 1.0 / np.maximum(counts, 1.0)
        # Assign per-sample weight
        sample_weights = class_w[labels]
        return torch.from_numpy(sample_weights.astype(np.float32))


# ─────────────────────────────────────────────────────────────────────────────
# AUGMENTATION PIPELINES
# All tuned for drone aerial imagery (top-down perspective, no horizon)
# ─────────────────────────────────────────────────────────────────────────────


def get_train_transforms(patch_size: int = 640, patch_sizes=None):
    patch_sizes = tuple(int(p) for p in (patch_sizes or (patch_size,)))

    # Build a crop stage. The common config case (single patch_size matching
    # patch_size) was previously wrapped in an A.OneOf over a 1-element list
    # *and* included an identity A.Resize — both pure overhead. Detect that
    # case and drop straight to PadIfNeeded + RandomCrop.
    if len(patch_sizes) == 1 and patch_sizes[0] == patch_size:
        crop_stage = [
            A.PadIfNeeded(
                min_height=patch_size,
                min_width=patch_size,
                border_mode=cv2.BORDER_REFLECT,
            ),
            A.RandomCrop(height=patch_size, width=patch_size),
        ]
    else:
        multi_scale_crops = [
            A.Compose(
                [
                    A.PadIfNeeded(
                        min_height=crop_size,
                        min_width=crop_size,
                        border_mode=cv2.BORDER_REFLECT,
                    ),
                    A.RandomCrop(height=crop_size, width=crop_size),
                    A.Resize(height=patch_size, width=patch_size),
                ]
            )
            for crop_size in patch_sizes
        ]
        crop_stage = [A.OneOf(multi_scale_crops, p=1.0)]

    return A.Compose(
        [
            *crop_stage,
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=1.0),
            # NOTE: A.Transpose removed — it swaps row/col axes (matrix transpose),
            # which breaks geographic pixel-grid alignment when tiles are georeferenced.
            # RandomRotate90 + HFlip + VFlip already cover the full D4 dihedral group.
            A.OneOf(
                [
                    A.RandomBrightnessContrast(0.25, 0.25),
                    A.HueSaturationValue(12, 25, 25),
                    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8)),
                    A.RandomGamma(gamma_limit=(80, 120)),
                ],
                p=0.7,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.18)),
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.MotionBlur(blur_limit=7),
                    A.MedianBlur(blur_limit=3),
                ],
                p=0.35,
            ),
            # GridDistortion: simulates terrain undulation and minor orthorectification
            # artifacts present in drone imagery. More realistic than Perspective
            # (which can tilt buildings beyond their true aerial appearance).
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.20),
            # CoarseDropout: simulates tree canopy / building shadow occlusion.
            # fill=127 (neutral gray) instead of fill=0 (black) — fill=0 teaches the
            # network to predict background class for occluded black patches, which
            # incorrectly biases predictions toward class 0.
            A.CoarseDropout(
                num_holes_range=(8, 16),
                hole_height_range=(32, 64),
                hole_width_range=(32, 64),
                fill=127,
                p=0.35,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def get_val_transforms(patch_size: int = 640):
    return A.Compose(
        [
            A.PadIfNeeded(
                min_height=patch_size,
                min_width=patch_size,
                border_mode=cv2.BORDER_REFLECT,
            ),
            A.CenterCrop(height=patch_size, width=patch_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def get_clf_train_transforms(
    crop_size: int = 160,
    use_randaugment: bool = False,
    randaugment_n: int = 2,
    randaugment_m: int = 7,
):
    transforms = [
        # scale=(0.60,1.0): larger variance handles different drone altitudes.
        A.RandomResizedCrop(size=(crop_size, crop_size), scale=(0.60, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.SafeRotate(limit=180, p=0.85, border_mode=cv2.BORDER_REFLECT),
        # NOTE: A.Transpose removed — swaps row/col axes, breaking geospatial reference.
    ]
    if use_randaugment:
        transforms.append(_randaugment_block(randaugment_n, randaugment_m, p=0.85))
    transforms.extend(
        [
            A.ColorJitter(0.35, 0.35, 0.25, 0.08, p=0.7),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.16)),  # replaces var_limit
                    A.GaussianBlur(blur_limit=3),
                    A.Sharpen(alpha=(0.2, 0.5)),
                ],
                p=0.35,
            ),
            # Simulate shadow (rooftop lighting variation)
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), p=0.2),
            A.RandomFog(fog_coef_range=(0.05, 0.15), p=0.10),
            A.RandomSunFlare(
                src_radius=80,
                num_flare_circles_range=(2, 6),
                p=0.15,
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    return A.Compose(
        transforms
    )


def _randaugment_block(n: int = 2, m: int = 7, p: float = 0.85):
    """Albumentations RandAugment when available, otherwise a close fallback."""

    if hasattr(A, "RandAugment"):
        return A.RandAugment(num_ops=int(n), magnitude=int(m), p=p)

    magnitude = max(1, min(int(m), 10))
    rotate = 3 * magnitude
    color = 0.03 * magnitude
    ops = [
        A.RandomBrightnessContrast(color, color, p=1.0),
        A.HueSaturationValue(
            hue_shift_limit=2 * magnitude,
            sat_shift_limit=4 * magnitude,
            val_shift_limit=3 * magnitude,
            p=1.0,
        ),
        A.Sharpen(alpha=(0.05, min(0.8, 0.08 * magnitude)), p=1.0),
        A.Affine(
            rotate=(-rotate, rotate),
            translate_percent=(-0.01 * magnitude, 0.01 * magnitude),
            scale=(1.0 - 0.02 * magnitude, 1.0 + 0.02 * magnitude),
            border_mode=cv2.BORDER_REFLECT,
            p=1.0,
        ),
    ]
    # Posterize and Equalize API changed across albumentations versions—guard both
    if hasattr(A, "Posterize"):
        try:
            ops.append(A.Posterize(num_bits=max(4, 8 - magnitude // 2), p=1.0))
        except TypeError:
            pass  # older API may not accept num_bits kwarg
    if hasattr(A, "Equalize"):
        ops.append(A.Equalize(p=1.0))
    if hasattr(A, "SomeOf"):
        return A.SomeOf(ops, n=int(n), replace=False, p=p)
    return A.OneOf(ops, p=p)


def get_clf_val_transforms(crop_size: int = 160):
    return A.Compose(
        [
            A.Resize(height=crop_size, width=crop_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / VAL SPLIT  (in-memory, no symlinks, no file copies)
# ─────────────────────────────────────────────────────────────────────────────


_CROP_NAME_RE = re.compile(r"^(?P<folder>.*?)_bldg(?P<idx>\d{6,})_(?P<stem>.+)$")


def split_clf_dataset(
    root_dir,
    class_names,
    val_fraction=0.15,
    seed=42,
    crop_size=160,
    use_randaugment=False,
    randaugment_n=2,
    randaugment_m=7,
    contrast_mode="luminance",
):
    from collections import defaultdict
    c2id = {c: i for i, c in enumerate(class_names)}
    trn_samples = []
    val_samples = []
    rng = random.Random(seed)

    all_samples = []
    for cls in class_names:
        cls_dir = Path(root_dir) / cls
        if not cls_dir.is_dir():
            continue
        for e in os.scandir(str(cls_dir)):
            if e.name.endswith(".png") and e.stat().st_size > 0:
                all_samples.append((Path(e.path), c2id[cls]))

    if not all_samples:
        raise ValueError(f"No valid training samples found in {root_dir}")

    # Group crops by SOURCE RASTER so a raster never straddles train and val.
    # Crop names are  "<folder>_bldg<idx:06d>_<rasterstem>.png"  (see
    # data/preprocessing.py); the group key is therefore "<folder>|<rasterstem>".
    # Legacy names "<stem>_<idx>.png" fall back to the stem.
    raster_groups = defaultdict(list)
    for p, label in all_samples:
        m = _CROP_NAME_RE.match(p.stem)
        if m:
            prefix = f"{m.group('folder')}|{m.group('stem')}"
        else:
            prefix = p.stem.rsplit("_", 1)[0] or "ungrouped"
        raster_groups[prefix].append((p, label))

    raster_names = sorted(raster_groups.keys())
    n_rasters = len(raster_names)
    n_val_rasters = n_val_groups(n_rasters, val_fraction)

    import logging as _lg
    _l = _lg.getLogger(__name__)

    val_raster_set: set = set()
    if n_val_rasters > 0:
        # Choose held-out rasters so that EVERY class present anywhere appears in both
        # the training and the validation side (retries a deterministic shuffle).
        group_classes = {name: {lbl for _, lbl in samples} for name, samples in raster_groups.items()}
        val_names, covered = choose_val_groups(raster_names, n_val_rasters, group_classes, seed)
        val_raster_set = set(val_names)
        if not covered:
            _l.warning(
                "split_clf_dataset: no raster-level split puts every class in both train and "
                "val (%d rasters, %d held out). Some classes are missing from one side; "
                "per-class validation metrics for them are unreliable.",
                n_rasters, n_val_rasters,
            )

    for prefix in raster_names:
        if prefix in val_raster_set:
            val_samples.extend(raster_groups[prefix])
        else:
            trn_samples.extend(raster_groups[prefix])

    if not val_samples:
        # Only one source raster: a leak-free split is impossible. Fall back to a
        # shuffled crop-level hold-out and say so loudly.
        _l.warning(
            "split_clf_dataset: only %d source raster(s) found; falling back to a "
            "crop-level split (validation will be optimistic).", n_rasters,
        )
        trn_samples.sort(key=lambda x: str(x[0]))  # listing order is filesystem dependent
        rng.shuffle(trn_samples)
        n_val = max(1, len(trn_samples) // 10) if len(trn_samples) > 1 else 0
        val_samples = trn_samples[:n_val]
        trn_samples = trn_samples[n_val:]

    # Deterministic order independent of directory-listing order.
    trn_samples.sort(key=lambda x: str(x[0]))
    val_samples.sort(key=lambda x: str(x[0]))
    rng.shuffle(trn_samples)
    rng.shuffle(val_samples)

    import logging as _logging
    _log = _logging.getLogger(__name__)
    _log.info(
        "split_clf_dataset: %d rasters -> %d train / %d val rasters  "
        "(%d train crops, %d val crops)  [seed=%d]",
        n_rasters, n_rasters - len(val_raster_set), len(val_raster_set),
        len(trn_samples), len(val_samples), seed,
    )

    train_ds = RooftopDataset(
        root_dir,
        class_names,
        crop_size,
        is_train=True,
        samples=trn_samples,
        use_randaugment=use_randaugment,
        randaugment_n=randaugment_n,
        randaugment_m=randaugment_m,
        contrast_mode=contrast_mode,
    )
    val_ds = RooftopDataset(
        root_dir, class_names, crop_size, is_train=False, samples=val_samples,
        contrast_mode=contrast_mode,
    )
    return train_ds, val_ds


def split_dataset(
    img_dir,
    mask_dir,
    val_fraction=0.15,
    seed=42,
    num_classes=4,
    patch_size=640,
    patch_sizes=None,
):
    """Split a tile dataset into train/val with **zero raster leakage**.

    Standard stratified-random splits can place tiles from the *same*
    orthophoto in both train and val sets.  Models then learn scene-specific
    geographic texture (road colour, tree species, building hue) rather than
    semantic features, causing severe overfitting.

    This function groups tiles by their **source raster** (inferred from the
    filename suffix convention ``<rasterName>_<rowIdx>_<colIdx>.png`` produced
    by ``data/preprocessing.py``) and then assigns *entire rasters* to train
    or val so the two splits are geographically independent.

    Foreground-ratio stratification is preserved at the *raster* level: rasters
    are sorted by their mean fg-ratio before the val slice is taken, so val
    receives a representative mix of easy (low-fg) and hard (high-fg) scenes.

    Falls back to a single ``"ungrouped"`` bucket when filenames do not follow
    the ``_row_col`` convention.
    """
    from collections import defaultdict

    mask_dir_p = Path(mask_dir)
    all_imgs = [
        Path(e.path)
        for e in os.scandir(str(img_dir))
        if e.name.endswith(".png") and e.stat().st_size > 0
    ]
    if not all_imgs:
        raise ValueError(f"No valid PNG patches found in {img_dir}")
    all_imgs.sort()  # directory-listing order is filesystem dependent; keep splits reproducible

    rng = random.Random(seed)

    # ── Step 1: per-tile foreground ratio (parallelised) ────────────────────
    def _fg_ratio(img_path: Path) -> float:
        mp = mask_dir_p / img_path.name
        if not mp.exists() or mp.stat().st_size == 0:
            return 0.0
        try:
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None or m.size == 0:
                return 0.0
            return float((m > 0).mean())
        except Exception:
            return 0.0

    n_workers = max(2, min((os.cpu_count() or 4), 16))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        ratios = list(ex.map(_fg_ratio, all_imgs))

    tile_fg: dict[Path, float] = dict(zip(all_imgs, ratios))

    # ── Step 2: group tiles by source raster ────────────────────────────────
    # Convention from preprocessing.py:  <rasterName>_<rowIdx>_<colIdx>.png
    # The raster prefix is everything except the last two underscore-tokens.
    raster_groups: dict[str, list[Path]] = defaultdict(list)
    for img_path in all_imgs:
        parts = img_path.stem.split("_")
        # Need at least 3 parts to extract a meaningful prefix.
        if len(parts) >= 3:
            prefix = "_".join(parts[:-2])
        else:
            prefix = "ungrouped"   # graceful fallback
        raster_groups[prefix].append(img_path)

    n_rasters = len(raster_groups)
    raster_names = list(raster_groups.keys())

    # ── Step 3: sort rasters by mean fg-ratio for stratified split ──────────
    raster_mean_fg = {
        name: (sum(tile_fg[t] for t in tiles) / len(tiles))
        for name, tiles in raster_groups.items()
    }
    raster_names.sort(key=lambda n: (raster_mean_fg[n], n))

    # ── Step 4: stratified raster-level val selection ──────────────────────
    # Exactly n_val_rasters rasters are held out, spread evenly across the
    # foreground-ratio ranking (one random pick from each of n_val contiguous
    # segments), so validation covers sparse AND dense scenes. Deterministic per seed.
    n_val_rasters = n_val_groups(n_rasters, val_fraction)
    if n_val_rasters == 0:
        import logging as _lg0
        _lg0.getLogger(__name__).warning(
            "split_dataset: only %d source raster(s); falling back to a tile-level hold-out.",
            n_rasters,
        )
    val_raster_set: set[str] = set(stratified_pick(raster_names, n_val_rasters, rng))

    # ── Step 5: assign tiles based on raster assignment ─────────────────────
    trn_imgs: list[Path] = []
    val_imgs: list[Path] = []
    for name, tiles in raster_groups.items():
        if name in val_raster_set:
            val_imgs.extend(tiles)
        else:
            trn_imgs.extend(tiles)

    n_val_r = len(val_raster_set)
    n_trn_r = n_rasters - n_val_r
    import logging as _logging
    _log = _logging.getLogger(__name__)
    _log.info(
        "split_dataset: %d rasters -> %d train / %d val rasters  "
        "(%d train tiles, %d val tiles)  [seed=%d]",
        n_rasters, n_trn_r, n_val_r, len(trn_imgs), len(val_imgs), seed,
    )

    if not trn_imgs:
        trn_imgs = all_imgs
        val_imgs = []
    elif not val_imgs:
        rng.shuffle(trn_imgs)  # random (not spatially contiguous) hold-out
        val_imgs = trn_imgs[: max(1, len(trn_imgs) // 10)] if len(trn_imgs) > 10 else []
        trn_imgs = trn_imgs[len(val_imgs):]

    rng.shuffle(trn_imgs)
    rng.shuffle(val_imgs)

    train_ds = SegmentationDataset(
        img_dir, mask_dir, patch_size, patch_sizes,
        num_classes, is_train=True, file_list=trn_imgs,
    )
    val_ds = SegmentationDataset(
        img_dir, mask_dir, patch_size, patch_sizes,
        num_classes, is_train=False, file_list=val_imgs,
    )
    return train_ds, val_ds
