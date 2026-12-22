# Deploying Geo-Intel for free

The web app (`app.py`) takes a GeoTIFF and returns a preview, a count of everything it detected by
type, and a zip of shapefiles, GeoJSON, the class mask and the counts (CSV / JSON).

**You need trained weights before it can predict anything.** The repository contains none, and
the app refuses to run with random weights: it starts and shows "No trained segmentation model".

## 1. Train a model (free GPU)

Kaggle Notebooks and Google Colab both offer free GPU time (check their current quotas). In a
GPU notebook:

```bash
git clone https://github.com/jvikramsrd/NIFHackathon.git
cd NIFHackathon
pip install -r requirements-deploy.txt
```

With your own SVAMITVA-style data (rasters plus shapefiles):

```bash
python run_pipeline.py --mode preprocess --data_root /path/to/data
python train.py --stage 1 --epochs 15
```

Or with the public LandCover.ai dataset (buildings, roads, water):

```bash
wget https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip
unzip landcover.ai.v1.zip -d landcoverai
python tools/prepare_landcoverai.py --source landcoverai
python train.py --stage 1 --epochs 10
```

LandCover.ai imagery is 25–50 cm per pixel. A model trained on it will do noticeably worse on
~5 cm drone orthophotos, and its licence (CC BY-NC-SA 4.0) forbids commercial use.

If a session ends early, continue with the same command plus `--resume`, keeping the same
`--epochs` value (for example `python train.py --stage 1 --epochs 10 --resume`). Keep
`checkpoints/stage1_mit_b4_last.pth` between sessions.

## 2. Publish the weights (free)

Either attach them to a GitHub release and set `GEOINTEL_WEIGHTS_URL`, or use a model repo:

```bash
pip install huggingface_hub
hf auth login
python tools/upload_weights.py --repo <user>/geo-intel-weights
```

## 3a. Host on a Hugging Face ZeroGPU Space (free, with GPU)

According to the [Spaces documentation](https://huggingface.co/docs/hub/spaces-overview), a free
personal account can host up to 2 Gradio Spaces on ZeroGPU if its email is verified and it is
older than 30 days. Other Gradio and Docker Spaces need a paid plan.

```bash
python tools/deploy_space.py --space <user>/geo-intel --model-repo <user>/geo-intel-weights
```

If the script cannot create the Space, create it at https://huggingface.co/new-space (SDK
**Gradio**, hardware **ZeroGPU**) and run the command again.

Limits to know:

- Visitors spend their own daily ZeroGPU quota (documented as 2 minutes anonymous, 5 minutes
  with a free account). Each request reserves `GEOINTEL_GPU_SECONDS` (default 90) of it.
- The Space sleeps when unused and its disk is not persistent.
- Images over `GEOINTEL_MAX_MEGAPIXELS` (default 25) are downsampled before processing.

## 3b. Run it yourself (free, on your own machine)

With Docker or Podman:

```bash
docker build -t geo-intel .
docker run -p 7860:7860 -e GEOINTEL_MODEL_REPO=<user>/geo-intel-weights geo-intel
```

or mount local weights with `-v "$PWD/checkpoints:/app/checkpoints:ro"`. Then open
http://localhost:7860. Without Docker: install PyTorch, then
`pip install -r requirements-deploy.txt "gradio==5.49.1"` and `python app.py`.

## Large GeoTIFFs

Orthomosaics are often many gigabytes. Shrink them on your own computer before uploading; the
tool reads block by block, so it does not need much RAM, and the result stays georeferenced.

```bash
pip install numpy rasterio
python tools/compress_geotiff.py village.tif                     # fits the 25 MP limit
python tools/compress_geotiff.py village.tif --resolution 0.25   # 25 cm per pixel
python tools/compress_geotiff.py village.tif --split             # keep detail, several files
```

It writes 8-bit RGB JPEG GeoTIFFs (`--lossless` for DEFLATE). A model trained on LandCover.ai
works best at about its training resolution, so try `--resolution 0.25` for drone imagery.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `GEOINTEL_MODEL_REPO` | (none) | Hugging Face model repo to download weights from |
| `GEOINTEL_WEIGHTS_URL` | (none) | Folder URL to download weights from, e.g. a GitHub release (`.../releases/download/<tag>`) |
| `GEOINTEL_MAX_MEGAPIXELS` | `25` | Size the models process; larger uploads are downsampled to it |
| `GEOINTEL_MAX_INPUT_MEGAPIXELS` | `1000` | Largest image accepted at all |
| `GEOINTEL_MAX_UPLOAD` | `500mb` | Largest upload |
| `GEOINTEL_GPU_SECONDS` | `90` | ZeroGPU time reserved per request |
| `HF_TOKEN` | (none) | Needed only for a private model repo (set it as a Space secret) |

Roof-type and infrastructure detection appear automatically once `stage2a_best.pth` /
`stage2b_best.pt` are uploaded too.

## Before you make it public

- **Licences.** This repository has no licence file. Ultralytics (YOLO) is AGPL-3.0, which
  requires publishing the source of a network service that uses it. The pretrained `mit_b4`
  encoder and LandCover.ai restrict commercial use; check them for your case.
- **Accuracy.** Outputs are predictions. Do not use them for land records without review.
- **Weights.** Only load model files from repos you trust (YOLO `.pt` files can execute code).

## Continuous integration

`.github/workflows/tests.yml` runs the test suite and builds the Docker image on every push.
It is free for public repositories.

### Training on Kaggle from the command line

`tools/kaggle/` holds a ready kernel that trains Stage 1 on LandCover.ai:

```bash
kaggle kernels push -p tools/kaggle --accelerator NvidiaTeslaT4
kaggle kernels status <user>/geo-intel-train
kaggle kernels output <user>/geo-intel-train -p ./kaggle-output
```
