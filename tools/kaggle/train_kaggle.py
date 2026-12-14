"""Kaggle script kernel: train the Stage-1 segmentation model on LandCover.ai.

Outputs (in /kaggle/working): stage1_mit_b4_best.pth, train.log and results.json.
LandCover.ai is CC BY-NC-SA 4.0: the resulting weights are for non-commercial use.
"""
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/jvikramsrd/NIFHackathon.git"
BRANCH = "fix/review-fixes-and-consolidation"
DATA_URL = "https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip"
EPOCHS = "15"
TRAIN_HOURS = 7  # hard stop well inside Kaggle's session limit

tmp = Path("/kaggle/tmp")
out = Path("/kaggle/working")
tmp.mkdir(parents=True, exist_ok=True)
repo = tmp / "repo"


def sh(*cmd, **kwargs):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


sh("git", "clone", "--quiet", "--depth", "1", "--branch", BRANCH, REPO, repo)
sh("git", "-C", repo, "log", "-1", "--format=%h %s")
sh(sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch>=0.3.3",
   "rasterio>=1.3.10", "albumentations>=1.4.0", "pyogrio")

archive = tmp / "landcover.zip"
print("downloading LandCover.ai ...", flush=True)
request = urllib.request.Request(DATA_URL, headers={"User-Agent": "geo-intel-training"})
with urllib.request.urlopen(request, timeout=600) as response, archive.open("wb") as fh:
    shutil.copyfileobj(response, fh)
print(f"downloaded {archive.stat().st_size / 1e9:.2f} GB", flush=True)
with zipfile.ZipFile(archive) as zf:
    zf.extractall(tmp / "landcover")
archive.unlink()
source = next(p.parent for p in (tmp / "landcover").rglob("images") if (p.parent / "masks").is_dir())

sh(sys.executable, repo / "tools" / "prepare_landcoverai.py", "--source", source, "--out", repo / "dataset", cwd=repo)
shutil.rmtree(tmp / "landcover")

log_path = out / "train.log"
with log_path.open("w") as log:
    try:
        subprocess.run(
            [sys.executable, "train.py", "--stage", "1", "--epochs", EPOCHS],
            cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=TRAIN_HOURS * 3600,
        )
    except subprocess.TimeoutExpired:
        print("time budget reached - keeping the best checkpoint so far", flush=True)
    except subprocess.CalledProcessError:
        log.flush()
        print(log_path.read_text()[-6000:])
        raise
print("\n".join(line for line in log_path.read_text().splitlines() if "mIoU" in line or "Train:" in line)[-4000:])

best = repo / "checkpoints" / "stage1_mit_b4_best.pth"
shutil.copyfile(best, out / best.name)  # fails loudly if no epoch finished
try:
    sh(sys.executable, "run_pipeline.py", "--mode", "evaluate", cwd=repo)
    shutil.copyfile(repo / "outputs" / "results.json", out / "results.json")
except Exception as exc:  # the weights matter more than the report
    print(f"evaluation failed: {exc}")
print("done", os.listdir(out))
