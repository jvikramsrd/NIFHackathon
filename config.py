"""
config.py  —  RTX A4000 16 GB  |  i9-13900  |  32 GB RAM
═══════════════════════════════════════════════════════════
Hardcoded to the actual SVAMITVA dataset structure:

  dataset/
    cg/   ← 5 TIF orthos + 1 ECW + shared SHPs
    pb/   ← 5 TIF orthos + 2 ECW + shared SHPs

SHP layers (same names in both cg/ and pb/):
  Built_Up_Area_type / Built_Up_Area_typ  → buildings  (col: type)
  Road                                    → roads       (col: road_type)
  Road_Centre_Line                        → roads       (col: road_type)
  Water_Body                              → waterbody   (col: water_type)
  Water_Body_Line                         → waterbody   (col: water_type)
  Waterbody_Point                         → waterbody   (col: water_type)
  Utility                                 → infra points(col: utility_type)
  Utility_Poly                            → infra poly  (col: utility_type)
  Bridge / Railway                        → road class  (infrastructure)

v2 — Maximum Accuracy Build:
  • Stage 1: mit_b5 encoder (82M), 4-scale MS training, Lovász weight boosted
  • Stage 2A: EfficientNetV2-L option, ensemble support, calibrated thresholds
  • Stage 2B: Improved per-class confidence floor, SAHI GREEDYNMM
  • Post-processing: bi_xy_std corrected to 20px (1m at 5cm GSD)
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path

import torch

# ─── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_ROOT = ROOT / "dataset"
PATCH_DIR = DATA_ROOT / "patches"
MASK_DIR = DATA_ROOT / "patch_masks"
CROP_DIR = DATA_ROOT / "building_crops"
YOLO_DIR = DATA_ROOT / "yolo_infra"
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
OUT_DIR = ROOT / "outputs" / "vectorized"
TRAIN_MASKS = DATA_ROOT / "masks"

for _d in [
    PATCH_DIR,
    MASK_DIR,
    CROP_DIR,
    YOLO_DIR,
    CKPT_DIR,
    LOG_DIR,
    OUT_DIR,
    TRAIN_MASKS,
]:
    _d.mkdir(parents=True, exist_ok=True)
del _d

# ─── Hardware — multi-backend (NVIDIA CUDA / AMD ROCm / Apple MPS / CPU) ─────
if torch.cuda.is_available():
    # Covers both NVIDIA (CUDA) and AMD (ROCm — reports as cuda in PyTorch).
    DEVICE = torch.device("cuda")
    # A4000 (16 GB) fragmentation control. expandable_segments=True is the
    # PyTorch 2.1+ Ampere-friendly allocator that grows segments on demand
    # rather than carving fixed slabs — it virtually eliminates the long-run
    # fragmentation that hurts ConvNeXt-L + bf16 + TTA mega-batches. We keep
    # max_split_size_mb as a defensive cap for legacy paths. setdefault is
    # critical so a user-set value via env wins.
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:256",
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    # bf16 is native on Ampere (NVIDIA) and CDNA2+ (AMD MI200+).
    # On older AMD cards PyTorch silently emulates it; fp16 is faster there,
    # Pre-Ampere cards (T4, P100 on free Kaggle / Colab) have no native bf16: it is either
    # emulated (slow) or unsupported there, so use fp16 with a GradScaler on them.
    try:
        _cuda_major = torch.cuda.get_device_capability()[0]
    except Exception:  # e.g. ZeroGPU's CUDA emulation at import time
        _cuda_major = 8
    AMP_DTYPE = torch.bfloat16 if _cuda_major >= 8 else torch.float16
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    # Apple Silicon (M1 / M2 / M3 / M4) — Metal Performance Shaders.
    # MPS does not support bfloat16 in all ops; use float16 instead.
    DEVICE = torch.device("mps")
    AMP_DTYPE = torch.float16
else:
    DEVICE = torch.device("cpu")
    AMP_DTYPE = torch.float32
NUM_WORKERS = min(8, os.cpu_count() or 4)  # never more loader workers than CPUs
PIN_MEMORY = True
PREFETCH_FACTOR = 4
PERSISTENT_WORKERS = True
MAX_STEPS_PER_EPOCH = 2000  # cap train steps/epoch; raised from 1000 for 30GB+ datasets
# Cap validation batches per epoch. Stage 1 val time scales linearly with the
# size of the val split, which on a 30 GB dataset dominates wall-clock. With
# val_loader shuffle=False the same 300 batches are sampled every epoch, which
# is exactly what we want for a stable best-checkpoint signal across runs.
MAX_VAL_STEPS = 300
# Run the (more expensive) batched TTA at validation every Nth epoch.
# Even-epoch TTA gives the best-model picker a high-fidelity signal at a
# fraction of the wall-clock cost.
VAL_TTA_EVERY = 2
# DenseCRF is CPU-heavy and tile-parallel. Four workers is a good default on
# 32 GB RAM: it reduces wall-clock without multiplying tile copies too much.
CRF_WORKERS = 4

# ─── SVAMITVA SHP → Class mapping ────────────────────────────────────────────
# Each SHP file uses a specific attribute column for classification.
# Values below are the actual strings found in SVAMITVA DBF files.

# Segmentation classes: 0=Background, 1=Building, 2=Road, 3=Waterbody
SHP_LAYER_ROLES = {
    # filename stem (lowercase, stripped)  → (seg_class_id, attribute_col)
    "built_up_area_type": (1, "type"),
    "built_up_area_typ": (1, "type"),  # PB truncated name
    "road": (2, "road_type"),
    "road_centre_line": (2, "road_type"),
    "water_body": (3, "water_type"),
    "water_body_line": (3, "water_type"),
    "waterbody_point": (3, "water_type"),
    "bridge": (2, "bridge_type"),  # treat as road class
    "railway": (2, "railway_type"),
    "utility": (0, "utility_type"),  # handled separately for Stage2B
    "utility_poly": (0, "utility_type"),
    "utility_poly_": (0, "utility_type"),  # PB trailing underscore
}

# Rooftop material values in Built_Up_Area_type.dbf → Stage2A class id
# SVAMITVA uses compound names like "Pucca_RCC", "Pucca_Tiled" etc.
ROOF_TYPE_MAP = {
    # Raw value (lowercase)  → Stage2A class name
    "pucca_rcc": "RCC",
    "pucca rcc": "RCC",
    "rcc": "RCC",
    "pucca_rcc_slab": "RCC",
    "rcc_slab": "RCC",
    "concrete": "RCC",
    "concrete_roof": "RCC",
    "pucca_tiled": "Tiled",
    "pucca tiled": "Tiled",
    "tiled": "Tiled",
    "mangalore_tile": "Tiled",
    "mangalore tile": "Tiled",
    "tile": "Tiled",
    "pucca_tin": "Tin",
    "pucca tin": "Tin",
    "tin": "Tin",
    "tin_roof": "Tin",
    "metal_roof": "Tin",
    "sheet_roof": "Tin",
    "galvanized": "Tin",
    "pucca_asbestos": "Tin",  # treat asbestos as Tin category
    "asbestos": "Tin",
    "semi_pucca": "Other",
    "kuccha": "Other",
    "other": "Other",
    "others": "Other",
    "1": "RCC",
    "2": "Tiled",
    "3": "Tin",
    "4": "Other",
}

# Infrastructure values in Utility.dbf → Stage2B class id
INFRA_TYPE_MAP = {
    # Raw value (lowercase)  → class name
    "electric_transformer": "transformer",
    "electric transformer": "transformer",
    "transformer": "transformer",
    "transformers": "transformer",
    "electrical_transformer": "transformer",
    "distribution_transformer": "transformer",
    "dt": "transformer",
    "overhead_water_tank": "overhead_tank",
    "overhead water tank": "overhead_tank",
    "water_tank": "overhead_tank",
    "water tank": "overhead_tank",
    "overhead_tank": "overhead_tank",
    "oht": "overhead_tank",
    "ohsr": "overhead_tank",
    "hand_pump": "well",
    "hand pump": "well",
    "well": "well",
    "wells": "well",
    "tube_well": "well",
    "tube well": "well",
    "tubewell": "well",
    "1": "transformer",
    "2": "well",
    "3": "overhead_tank",
    "11": "transformer",
    "14": "well",
}

# --- Stage 1: Semantic Segmentation ---
STAGE1 = dict(
    num_classes=4,
    class_names=['background', 'building', 'road', 'waterbody'],
    class_colors=[(0, 0, 0), (255, 0, 0), (128, 128, 128), (0, 0, 255)],
    # MAnet + MiT-B4 (batch 4 x grad_accum 8 = effective batch 32).
    # Note: smp's UnetPlusPlus rejects all MiT encoders. For UnetPlusPlus use e.g.
    # encoder='efficientnet-b4'.
    arch='MAnet',
    encoder='mit_b4',
    encoder_weights='imagenet',
    in_channels=3,
    patch_size=512,
    patch_sizes=None,  # Disabled multi-scale training to speed up dataset loading
    overlap=102,
    batch_size=4,      # Safely reduced for mit_b4 memory footprint
    grad_accum=8,      # Maintained effective batch 32
    lr=2e-4,
    encoder_lr_mult=0.1,
    weight_decay=1e-4,
    epochs=60,         # Updated to 60 per user request
    warmup_epochs=2,
    scheduler='cosine',
    # ── LOSS WEIGHTS (v2 — 4 terms: Focal + Lovász + Boundary + Dice)
    # Lovász directly optimises the mIoU metric → highest weight.
    # Dice gives stable gradient near convergence (Lovász grad is noisier near 1.0).
    # Boundary sharpens building polygon edges — critical for GIS output quality.
    # Focal handles class imbalance (road = 5px thin objects).
    focal_weight=0.25,    # reduced to make room for Dice
    boundary_weight=0.20,
    lovasz_weight=0.40,   # primary mIoU optimiser — keep dominant
    dice_weight=0.15,     # NEW: Dice loss for stable gradient near convergence
    focal_gamma=3.0,
    # ── CLASS WEIGHTS: higher weight on road (thin objects) and waterbody
    # Background at 0.20 (was 0.40) — reduced further since near-BG patches
    # are filtered by min_fg_ratio=0.003 (only ~10 % of such tiles are kept), so the
    # background CE signal is less critical.
    class_weights=[0.20, 2.00, 5.50, 3.00],
    label_smoothing=0.06,
    # ── EMA: ON (weight averaging used for validation and the saved checkpoint).
    use_ema=True,
    ema_decay=0.9999,
    val_fraction=0.15,
    seed=42,
    min_building_area_px=80,
    min_road_width_px=3,
    polygon_min_area_px={'building': 80, 'road': 120, 'waterbody': 160},
    polygon_simplify_tolerance=0.5,
    # ── CRF: DISABLED (pydensecrf not installed; install separately with
    # `pip install pydensecrf2` if needed for final submission inference).
    # At 70GB+ TIF scale CRF creates ~120K tiles and takes 2-4 hours per inference.
    # Enable only for final competition submission runs.
    crf_inference=False,
    crf_iter=10,
    # CRF bilateral parameters (corrected for 5cm GSD drone imagery):
    # bi_xy_std=20px = 1m at 5cm GSD (old bug: was 80px = 4m, far too broad).
    crf_bi_xy_std=20.0,
    crf_bi_rgb_std=13.0,
    crf_bi_w=10.0,
    crf_pos_xy_std=3.0,
    crf_pos_w=3.0,
    # ── MIN FG RATIO: raised from 1e-6 to 0.003 (0.3%)
    # 1e-6 effectively kept ALL patches including 99.9% background tiles.
    # 0.003 is permissive enough to keep edge-of-village tiles but filters
    # tiles that are pure background — reduces training noise significantly.
    min_fg_ratio=0.003,
    # Touching buildings are split only where the distance-transform peaks differ by more than
    # this many pixels from the saddle between them (flat ridges = one building).
    building_seed_prominence_px=1.5,
    # Linear (centre-line) and point layers are buffered by this many PIXELS when rasterised
    # for training; otherwise they become 1-pixel labels. Road/stream polygons are unaffected.
    line_buffer_px=3.0,
    point_buffer_px=6.0,
    inference_batch_size=12,
)
# --- Stage 2A: Rooftop Classification ---
STAGE2A = dict(
    num_classes=4,
    class_names=['RCC', 'Tiled', 'Tin', 'Other'],
    shp_roof_col='Roof_type',
    shp_roof_cols=('Roof_type', 'roof_type', 'type', 'Type', 'bldg_type', 'building_type'),
    roof_type_map=ROOF_TYPE_MAP,
    # Middle-ground config (Best Approach):
    arch='convnextv2_base',  # Swapped back to base per user request
    pretrained=True,
    crop_size=256,           # Kept at high-res 256 for texture accuracy
    min_crop_px=40,
    batch_size=32,           # Increased from 24 due to lighter 'base' model
    lr=5e-5,
    epochs=60,               # Maintained at 60 epochs
    label_smoothing=0.05,
    weight_decay=1e-4,
    grad_accum=2,            # effective batch 32 x 2 = 64
    # Per-crop contrast normalisation: 'luminance' keeps roof colour, 'per_channel' erases it.
    # Must be the same at training and inference (a retrain is needed when changed).
    crop_contrast_mode='luminance',
    # Per-class softmax confidence thresholds applied at inference: a roof
    # predicted below its class threshold is reported as 'Other'.
    # Tin and Other are rare -> lower threshold to improve recall on minority classes.
    stage2a_conf_thresh={'RCC': 0.45, 'Tiled': 0.50, 'Tin': 0.42, 'Other': 0.35},
    use_randaugment=True,
    randaugment_n=2,
    randaugment_m=9,  # stronger augmentation magnitude: rooftop textures benefit
    use_ema=True,
    ema_decay=0.9995,
    # Class-balanced sampling: oversample rare classes during training.
    # Addresses severe class imbalance in SVAMITVA (mostly RCC, few Tin/Other).
    use_balanced_sampler=True,
)
# --- Stage 2B: Infrastructure Detection ---
STAGE2B = dict(
    class_names=['transformer', 'overhead_tank', 'well'],
    num_classes=3,
    shp_infra_col='Utility_Ty',
    shp_infra_cols=('Utility_Ty', 'utility_type', 'Utility_Type', 'type', 'Type', 'name', 'Name'),
    infra_type_map=INFRA_TYPE_MAP,
    # YOLOv11l chosen over YOLOv9e:
    #   • ~2× faster at parity accuracy on small aerial objects (~25M vs 58M params)
    #   • C2PSA attention gives a small but consistent recall bump on tiny objects
    #     (wells ~15px, transformers ~30px)
    #   • Active Ultralytics maintenance branch; yolov9e-obb isn't a first-party
    #     release and silently fell back to AABB anyway
    #   • Frees ~2.5 GB VRAM at imgsz=1280 → batch can double from 2 to 4
    model_variant='yolo11l',
    # OBB enabled: YOLO11-OBB provides oriented bounding boxes for small
    # infrastructure objects (transformers, overhead tanks, wells). While many
    # of these are rotationally symmetric, OBB improves localization accuracy
    # at the edges and enables better non-max suppression for closely-spaced
    # objects. Falls back to AABB centroids for symmetric cases.
    use_obb=True,
    obb_model_variant='yolo11l-obb',
    img_size=768,         # 768 is a perfect compromise for speed/accuracy with yolo11l
    cache='ram',
    batch_size=8,         # Increased from 4 since img_size is reduced
    # Use the same parallel-loader budget as Stage 1/2A. workers=0 made YOLO
    # decode + Mosaic happen serially on the main thread, leaving the GPU idle
    # between batches.
    workers=NUM_WORKERS,
    # Light head dropout (0.1) and multi-scale training: documented YOLO
    # generalisation boosts. multi_scale resizes each batch within
    # ±50 % of img_size — combined with cache='ram' this is the most reliable
    # mAP lift on a fixed dataset. Watch VRAM at high img_size.
    dropout=0.1,
    multi_scale=True,
    epochs=60,            # Updated to 60 per user request
    lr0=1e-3,
    lrf=0.01,
    warmup_epochs=3,
    patience=20,
    cos_lr=True,
    mosaic=1.0,
    close_mosaic=20,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.3,
    degrees=15.0,
    translate=0.1,
    scale=0.6,
    fliplr=0.5,
    flipud=0.5,  # aerial images are rotation-invariant
    mixup=0.15,
    copy_paste=0.30,
    conf_thresh=0.08,  # lower global floor: per-class thresholds do the real filtering
    iou_thresh=0.60,
    max_det=1500,  # raised: dense villages can have many transformers/wells
    # Tile overlap (px) at inference. Must exceed the largest object box
    # (transformer buffer 100px -> 200px box) so every object lies fully inside
    # at least one tile; duplicates are removed by NMS across tiles.
    overlap=256,
    class_buffer_px={'transformer': 100, 'overhead_tank': 80, 'well': 40},
    # Number of tiles sent through the detector per forward pass at inference.
    inference_batch_size=8,
    # Fraction of extra empty (no-object) tiles written per positive tile for Stage 2B training.
    neg_tile_ratio=0.3,
    # Suppress cross-class duplicates when merging detections from overlapping tiles.
    agnostic_nms=True,
    # Per-class confidence thresholds (lowered for better recall on rare objects):
    # transformers are more common and distinctive -> higher threshold; wells are small and
    # subtle -> low threshold. Applied in InfrastructureDetector.predict.
    class_conf_thresh={
        'transformer': 0.18,
        'overhead_tank': 0.10,
        'well': 0.08,
    },
)

# ── Read-only config views ───────────────────────────────────────────────────
# Wrap stage configs in MappingProxyType to prevent accidental runtime mutation.
# All reads (dict.get, [], .keys, .values, .items, len, in, iter) work normally;
# writes ([]=, .update, .pop, .clear) raise TypeError.
from types import MappingProxyType
STAGE1 = MappingProxyType(STAGE1)    # type: ignore[assignment]
STAGE2A = MappingProxyType(STAGE2A)  # type: ignore[assignment]
STAGE2B = MappingProxyType(STAGE2B)  # type: ignore[assignment]

# ── Canonical checkpoint locations (single source of truth) ──────────────────
# train.py writes these, and run_pipeline / infer_folder / gui / export_models read them.
STAGE1_CKPT = CKPT_DIR / f"stage1_{STAGE1['encoder']}_best.pth"
STAGE2A_CKPT = CKPT_DIR / "stage2a_best.pth"
# Full training state (weights, optimizer, scheduler, EMA, epoch) written every epoch for `--resume`.
STAGE1_LAST_CKPT = CKPT_DIR / f"stage1_{STAGE1['encoder']}_last.pth"
STAGE2A_LAST_CKPT = CKPT_DIR / "stage2a_last.pth"
STAGE2B_RUN_DIR = CKPT_DIR / f"stage2b_{STAGE2B['model_variant']}"
STAGE2B_CKPT = STAGE2B_RUN_DIR / "weights" / "best.pt"

