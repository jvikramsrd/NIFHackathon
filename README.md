# Geo-Intel — Production Geospatial CV Pipeline

> AI-based feature extraction from drone orthophotos, tuned for the SVAMITVA dataset.  
> Supports NVIDIA CUDA · AMD ROCm · Apple Silicon MPS · CPU.

---

## Deploy (free)

A web app (`app.py`) turns an uploaded GeoTIFF into building, road and water shapefiles. It runs on a free Hugging Face ZeroGPU Space, in Docker, or locally. It needs trained weights first. See [DEPLOY.md](DEPLOY.md).

## Pipeline Architecture

```
INPUT: SVAMITVA drone orthophoto (GeoTIFF / ECW) + Annotation Shapefiles
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│  STAGE 1 — Semantic Segmentation                                     │
│  Architecture : MAnet decoder                                        │
│  Encoder      : MixTransformer B4 (mit_b4) — faster production fit  │
│  Input        : 512×512 patches                                      │
│  Output       : 4-class mask → Background / Building / Road / Water  │
│  Loss         : TriLoss [Focal + Lovász-Softmax + Boundary + Dice]   │
│  Inference    : Gaussian-blended sliding window                      │
│  Post-process : Morphology + vectorisation (DenseCRF optional)       │
└──────────────────────┬───────────────────────────────────────────────┘
                       │
         ┌─────────────┴─────────────┐
         │                           │
         ▼                           ▼
┌────────────────────────┐     ┌──────────────────────────────┐
│  STAGE 2A              │     │  STAGE 2B                    │
│  Rooftop Classifier    │     │  Infrastructure Detector     │
│  ConvNeXt V2 Base      │     │  YOLO11 (AABB / OBB)         │
│  + GeM pooling head    │     │  + tiled inference + NMS     │
│  256×256 crops         │     │  768×768 tiles               │
│                        │     │                              │
│  Classes:              │     │  Classes:                    │
│   RCC / Tiled /        │     │   Transformer / Well /       │
│   Tin / Other          │     │   Overhead Tank              │
└───────────┬────────────┘     └──────────────┬───────────────┘
            │                                 │
            ▼                                 ▼
   building_rooftop.shp          infrastructure_points.shp
```

---

## Installation

### Option A — Pre-built binary (recommended for new users)

Download the binary for your platform from the [GitHub Releases](../../releases) page:

| Platform | File |
|----------|------|
| Windows 10/11 (x64) | `GeoIntel-windows-x64.zip` |

**The binary is only the GUI shell.** You still need a Python environment with PyTorch + pipeline deps installed (see Option B below) for training and inference. The GUI auto-detects your active Python.

```
# After unzipping:
Windows:    GeoIntel\GeoIntel.exe
```

---

### Option B — Install from source (for training / development)

#### Prerequisites

- Python 3.10 – 3.12 (3.13 has known PyQt6 DLL issues on Windows; use 3.12)
- Git

#### 1. Clone

```bash
git clone https://github.com/jvikramsrd/NIFHackathon.git
cd NIFHackathon
```

#### 2. Install PyTorch for your hardware

Pick **one** of the following:

**NVIDIA GPU (CUDA 12.1) — RTX 20xx / 30xx / 40xx, A-series, Quadro:**
```bash
pip install -r requirements-torch-cuda.txt
```

**NVIDIA GPU (CUDA 11.8) — GTX 10xx / 20xx, older Ampere:**
```bash
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu118
```

**AMD GPU (ROCm 6.2) — RX 6600 XT or newer, Linux only:**
```bash
pip install -r requirements-torch-rocm.txt
```

**Apple Silicon (M1 / M2 / M3 / M4) — Metal MPS acceleration:**
```bash
pip install -r requirements-torch-cpu.txt    # standard wheel includes MPS
```

**CPU-only / unknown GPU:**
```bash
pip install -r requirements-torch-cpu.txt
```

#### 3. Install everything else

```bash
pip install -r requirements.txt
```

**Geospatial stack** (rasterio / fiona / geopandas):
```bash
pip install rasterio fiona geopandas
```

**ECW support** (optional — needed only if your input imagery is `.ecw`):

ECW is a proprietary Hexagon format that requires a special GDAL build. The pipeline auto-converts ECW → GeoTIFF at runtime using any of these backends (tried in order):

1. **OSGeo4W** *(recommended on Windows, free)*
   - Download: https://trac.osgeo.org/osgeo4w/ → Express Install → select **GDAL**
   - The pipeline finds `C:\OSGeo4W\bin\gdal_translate.exe` automatically — no extra config needed

2. **QGIS** — if already installed, its bundled `gdal_translate.exe` is used automatically

3. **Native rasterio ECW driver** — works if your GDAL was compiled with the Hexagon SDK
   (not available via standard pip/conda channels as of 2025 due to license restrictions)

> `conda install -c conda-forge libgdal-ecw` will fail — this package was removed from conda-forge
> because Hexagon's SDK cannot be freely redistributed. OSGeo4W is the easiest workaround.

**Optional — dense CRF boundary refinement** (set `STAGE1["crf_inference"]=True`) (requires C++ build tools):
```bash
pip install pydensecrf2
```

#### 4. One-shot installer scripts

**macOS / Linux** — auto-detects NVIDIA / AMD / Apple Silicon:
```bash
chmod +x install.sh
./install.sh
```

**Windows** — auto-detects NVIDIA CUDA 11/12, prompts for manual ROCm:
```
setup_venv.bat
```

---

### Option C — pip install

```bash
# Install PyTorch first (see step 2 above), then:
pip install .
```

This installs two console commands:
- `geo-intel-gui` — launch the desktop GUI
- `geo-intel-pipeline --mode ...` — CLI pipeline runner

---

## Hardware Support

| Accelerator | Platform | PyTorch Backend | AMP dtype |
|-------------|----------|-----------------|-----------|
| NVIDIA RTX 30xx / 40xx (Ampere) | Win / Linux | CUDA 12.1 | bfloat16 |
| NVIDIA RTX 20xx / older | Win / Linux | CUDA 11.8 | bfloat16 |
| AMD RX 6600 XT+ (RDNA 2/3) | Linux | ROCm 6.2 | bfloat16 |
| Apple M1 / M2 / M3 / M4 | macOS arm64 | MPS | float16 |
| Intel / AMD CPU | All | CPU | float32 |

> **ROCm on Windows:** ROCm does not support Windows. AMD GPU users on Windows must use CPU mode or WSL2.  
> **MPS note:** `torch.compile` and some fused kernels are disabled on MPS automatically.

### Peak VRAM by Stage

| Stage | Model | Input | Batch | NVIDIA A4000 | Apple M2 Max (96 GB unified) |
|-------|-------|-------|-------|--------------|-------------------------------|
| 1 — Segmentation | MAnet mit_b4 | 512×512 | 4 | ~12 GB | ~16 GB unified |
| 2A — Classification | ConvNeXt V2 Base | 256×256 | 32 | ~7.8 GB | ~8 GB unified |
| 2B — Detection | YOLOv11l | 768×768 | 8 | ~5.5 GB | ~7 GB unified |

---

## Quick Start

### Windows launchers (double-click)

| File | Action |
|------|--------|
| `launch_gui.bat` | Open the Operator Console GUI |
| `run.bat --mode ...` | CLI pipeline runner |

### Desktop GUI
```bash
python gui.py
# or on Windows:
launch_gui.bat
```

Tabs:
- **Pipeline Runner** — preprocess, train, evaluate, infer with live log + progress
- **Map Viewer** — side-by-side TIF vs. segmentation overlay with opacity slider
- **Results** — metrics table + bar chart, auto-reads `outputs/results.json`

### CLI

```bash
# Preprocess — strips rasters, burns masks, generates crops + YOLO labels
python run_pipeline.py --mode preprocess --data_root ./dataset

# Train all stages
python run_pipeline.py --mode train_all

# Evaluate (writes outputs/results.json)
python run_pipeline.py --mode evaluate

# Inference on a single image (.tif, .tiff, or .ecw)
python run_pipeline.py --mode infer \
  --tif "path/to/village.tif" \
  --out ./outputs/village_name

# Batch inference on a folder (all .tif / .tiff / .ecw files)
python infer_folder.py --test_folder "path/to/folder" --out_folder ./outputs/batch

# Slow PC or huge image: shrink to 25 megapixels first (faster, small objects may be missed)
python run_pipeline.py --mode infer --tif village.tif --out ./outputs/village --max_megapixels 25

# End-to-end
python run_pipeline.py --mode all --data_root ./dataset
```

On Windows, replace `python run_pipeline.py` with `run.bat`:
```
run.bat --mode infer --tif "path\to\village.ecw" --out .\outputs\village
```

### Detection counter

Every inference run reports how many objects were found and what they are: buildings (split by
roof type), road segments, water bodies, transformers, overhead tanks and wells, with ground area
and mean detector confidence. It appears in the log, in the web app, and as a running total in the
desktop GUI (`infer` mode), and is saved next to the results:

- `<image>_counts.csv` / `<image>_counts.json` for each image
- `batch_counts.csv` / `batch_counts.json` with the totals of a folder run

A road count is the number of *connected stretches* of road. A stage without trained weights is
listed as "not checked", never as 0.

### Running on a low-end PC

These adapt automatically and need no settings:

- Batch sizes follow the free GPU memory (halved again on an out-of-memory error); on a CPU,
  segmentation and detection process one tile at a time.
- Images are read strip by strip; one that would fill the RAM is kept in a temporary file in the
  output folder (needs free disk space of 3 bytes per pixel).
- Empty (black or white) tiles are skipped.

The production models are large, so a CPU still needs around a second or more per 512 px tile.
Use `--max_megapixels` (or **Detail: Fast** in the GUI) for large images.

> ECW files are auto-converted to GeoTIFF at runtime (requires OSGeo4W or QGIS — see ECW support above).

### Build a binary locally

```bash
pip install pyinstaller>=6.5.0
python build.py

# Output:
#   dist/GeoIntel/GeoIntel.exe     (Windows)
#   dist/GeoIntel.app              (macOS)
#   dist/GeoIntel/GeoIntel         (Linux)
```

---

## Data Structure

```
dataset/
├── cg/
│   ├── village1.tif        ← GeoTIFF  ┐
│   ├── village1.ecw        ← ECW      ┘ either format accepted
│   ├── Built_Up_Area_type.shp   (+ .dbf, .shx, .prj)
│   ├── Road.shp
│   ├── Water_Body.shp
│   └── Utility.shp
└── pb/
    └── ...
```

Column mappings (`type`, `road_type`, `Utility_Ty`, etc.) are in `config.py` → `SHP_LAYER_ROLES`.

---

## Project Structure

```
NIFHackathon/
├── config.py                      # Hardware, paths, hyperparameters, class maps
├── run_pipeline.py                # Master CLI (preprocess/train/evaluate/infer)
├── train.py                       # Training for all stages (python train.py --stage 1|2a|2b)
├── models.py                      # Stage1Module + TriLoss, RooftopClassifier, InfrastructureDetector
├── gui.py                         # Desktop operator console (PyQt6)
├── infer_folder.py                # Standalone batch inference script
├── export_models.py               # ONNX export utility
├── build.py                       # Binary build script (PyInstaller)
├── _setup_verify.py               # Post-install smoke test
├── geo_intel.spec                 # PyInstaller spec
├── pyproject.toml                 # pip-installable package definition
├── requirements.txt               # Base deps (no torch — platform-specific)
├── requirements-torch-cuda.txt    # NVIDIA CUDA 12.x torch
├── requirements-torch-cuda11.txt  # NVIDIA CUDA 11.x torch
├── requirements-torch-rocm.txt    # AMD ROCm torch
├── requirements-torch-cpu.txt     # CPU / Apple MPS torch
├── install.sh                     # macOS + Linux one-shot installer
├── setup_venv.bat                 # Windows one-shot setup
├── launch_gui.bat                 # Windows — double-click to launch GUI
├── run.bat                        # Windows — CLI wrapper for run_pipeline.py
├── PROJECT_REFERENCE.md           # Full technical reference (all components)
│
├── data/
│   ├── preprocessing.py           # TIF slicing, SHP burning, YOLO label gen
│   └── dataset.py                 # PyTorch Datasets + Albumentations pipelines
│
├── inference/
│   └── pipeline.py                # Batched multi-stage inference + shapefile export
│
├── utils/
│   ├── core.py                    # Logger, seeding/device setup, atomic + strict checkpoint IO
│   ├── counter.py                 # Detection counter: counts, areas, CSV/JSON/log output
│   ├── resources.py               # Batch sizes and buffers fitted to the machine
│   ├── image_utils.py             # Shared to_uint8() image normalisation
│   ├── inference.py               # Shared sliding-window inference with Gaussian weight map
│   ├── metrics.py                 # mIoU (absent classes excluded), Dice, per-class IoU
│   ├── tiling.py                  # Tile starts + streaming band accumulator (numpy only)
│   ├── splits.py                  # Raster-level, class-covering train/val selection
│   ├── detections.py              # Cross-tile NMS + clipped-fragment removal (numpy only)
│   ├── postprocess.py             # DenseCRF (optional), morphology, vectorisation
│   ├── window.py                  # Gaussian blending + cosine spline window
│   └── ecw_compat.py              # ECW → GeoTIFF auto-conversion (rasterio / gdal_translate / osgeo)
│
└── tests/
    ├── test_config_values.py      # Config value assertions
    ├── test_core_components.py    # Loss, detector, NMS merge, splits, YOLO yaml, checkpoint loading
    └── test_data_prep_and_rasterization.py  # Preprocessing unit tests
```

---

## Key Accuracy Features

| Feature | Stage | Impact |
|---------|-------|--------|
| MAnet decoder | 1 | Multi-scale attention for irregular building/road boundaries |
| Lovász-Softmax + Dice + Boundary + Focal loss | 1 | Directly optimises mIoU and sharpens polygon edges |
| EMA weights, AMP, grad accumulation, warmup + cosine LR | 1, 2A | Stable training at effective batch 32 |
| Raster-level train/val splits | 1, 2A, 2B | No geographic leakage between train and validation |
| Weighted sampling for rare roof classes | 2A | Improves Tin / Other recall |
| Identical crop preprocessing at train and inference | 2A | Validation accuracy reflects real inference accuracy |
| Per-class confidence thresholds (fallback to Other) | 2A | RCC=0.45 / Tiled=0.50 / Tin=0.42 / Other=0.35 |
| Overlapping detection tiles + cross-tile NMS | 2B | Objects on tile seams are found once, not duplicated |
| Per-class confidence thresholds | 2B | Well=0.08 / Overhead tank=0.10 / Transformer=0.18 |
| Band-wise streaming inference | 1 | Peak RAM ~ C·patch·W instead of C·H·W (no full probability volume) |
| Per-blob watershed with h-maxima seeds | 1 | Result independent of raster size; flat ridges (rectangles, L, T) stay whole; no building is deleted |
| Polygon filters in pixels, converted by pixel size | 1 | Same thresholds at any GSD / CRS |
| Explicit overlap priority building > road > water | 1 | Label no longer depends on shapefile file names |
| Line / point layers buffered by N px | 1 | Centre-lines and wells are not 1-pixel labels |
| Class-covering raster split + macro-F1 selection | 2A, 2B | Rare classes are present in validation and drive checkpoint choice |
| Strict checkpoint loading | all | Mismatched or old checkpoints fail loudly instead of silently running random weights |

---

## Configuration Reference

All hyperparameters live in `config.py`:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `DEVICE` | auto | cuda → mps → cpu, auto-detected |
| `AMP_DTYPE` | auto | bf16 (CUDA) · fp16 (MPS) · fp32 (CPU) |
| `STAGE1["arch"]` / `["encoder"]` | `MAnet` / `mit_b4` | smp decoder + encoder |
| `STAGE1["patch_size"]` / `["overlap"]` | `512` / `102` | Training patch size; inference tile overlap |
| `STAGE1["batch_size"]` × `["grad_accum"]` | `4` × `8` | Effective batch 32 |
| `STAGE1["epochs"]` | `60` | Warmup + cosine schedule, EMA weights are validated and saved |
| `STAGE1["class_weights"]` | `[0.20,2.00,5.50,3.00]` | Road 5.5× to force thin path connectivity |
| `STAGE1["min_fg_ratio"]` | `0.003` | Near-empty patches are dropped (10 % kept deterministically) |
| `STAGE1["crf_inference"]` | `False` | Enable DenseCRF at inference (needs `pydensecrf`) |
| `STAGE2A["stage2a_conf_thresh"]` | per-class dict | Below threshold → `Other` |
| `STAGE2A["use_balanced_sampler"]` | `True` | Class-balanced sampling for training |
| `STAGE2B["img_size"]` / `["overlap"]` | `768` / `256` | Inference tile size / overlap (px) |
| `STAGE2B["class_conf_thresh"]` | per-class dict | Minimum confidence per detected class |
| `STAGE2B["iou_thresh"]` / `["agnostic_nms"]` | `0.60` / `True` | YOLO NMS and cross-tile merge |
| `STAGE1_CKPT`, `STAGE2A_CKPT`, `STAGE2B_CKPT` | derived | Single source of truth for checkpoint paths |

### Data-preparation notes

- **Re-run preprocessing after upgrading.** Window placement, label priority, line/point
  buffering, Stage 2B labels and the crop contrast mode changed. Rasters recorded by an older
  `PREPROCESS_VERSION` are regenerated, but delete the old `dataset/patches`, `patch_masks`,
  `building_crops` and `yolo_infra` folders first or stale files stay in the training set.
  Checkpoints trained before the change (Stage 2A in particular: `crop_contrast_mode`) should
  be retrained.
- **Overlap priority** when layers cover the same pixel: building > road/bridge/rail > water.
- **Thresholds are in pixels.** `polygon_min_area_px`, `polygon_simplify_tolerance`,
  `line_buffer_px` and `point_buffer_px` are multiplied by the raster's pixel size.
- 12/16-bit and float rasters are converted to 8 bit with ONE per-raster percentile stretch (estimated from a decimated read) that both preprocessing and inference use, so such orthos are no longer nearly black and training patches match inference tiles. 8-bit rasters are used unchanged.
- An `.ecw` next to a same-named `.tif` (optionally with a `_3857`-style suffix) is skipped.
- Validation splits hold out whole rasters, spread across the foreground-density ranking, and
  try to keep every class on both sides (a warning is logged when that is impossible).

---

## Deliverables

- **Building footprints** — Polygon shapefiles with watershed-separated instances
- **Rooftop classification** — `roof_type` attribute (RCC / Tiled / Tin / Other)
- **Road networks** — Contiguous polygon shapefiles
- **Waterbodies** — Polygon shapefiles
- **Infrastructure points** — Transformer / well / overhead tank point shapefiles

---

## License

Built for the NIF Hackathon.
