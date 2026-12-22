"""Locate trained weights: local ``checkpoints/`` first, then a download URL, then a Hugging
Face model repo."""
import hashlib
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import config as CFG
from utils.core import get_logger

log = get_logger(__name__)

REPO_ENV = "GEOINTEL_MODEL_REPO"  # e.g. "your-name/geo-intel-weights"
URL_ENV = "GEOINTEL_WEIGHTS_URL"  # folder URL, e.g. a GitHub release's ".../releases/download/<tag>"


def download_from_url(base: str, name: str) -> Optional[Path]:
    """Download ``base/name`` into a local cache; ``None`` when the file does not exist there."""
    cache = Path(tempfile.gettempdir()) / "geointel_weights" / hashlib.sha256(base.encode()).hexdigest()[:12]
    target = cache / name
    if target.exists():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"{name}.part"
    try:
        with urllib.request.urlopen(f"{base.rstrip('/')}/{name}", timeout=600) as response:
            with partial.open("wb") as fh:
                shutil.copyfileobj(response, fh)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, FileNotFoundError):  # file:// URLs
            return None
        raise
    os.replace(partial, target)  # never leave a half-downloaded file under the real name
    return target


def weight_files() -> Dict[str, tuple]:
    """stage -> (local path, file name inside the model repo)."""
    return {
        "stage1": (CFG.STAGE1_CKPT, CFG.STAGE1_CKPT.name),
        "stage2a": (CFG.STAGE2A_CKPT, CFG.STAGE2A_CKPT.name),
        # YOLO calls its file best.pt; give it an unambiguous name in the repo.
        "stage2b": (CFG.STAGE2B_CKPT, "stage2b_best.pt"),
    }


def resolve_weights() -> Dict[str, Optional[Path]]:
    """Path of each stage's weights, or ``None`` when that stage has not been trained/uploaded.

    A file missing from the model repo is not an error; a wrong repo name or missing access is.
    """
    repo = os.environ.get(REPO_ENV, "").strip()
    url = os.environ.get(URL_ENV, "").strip()
    found: Dict[str, Optional[Path]] = {}
    for stage, (local, remote_name) in weight_files().items():
        if Path(local).exists():
            found[stage] = Path(local)
            continue
        found[stage] = download_from_url(url, remote_name) if url else None
        if found[stage] is not None or not repo:
            continue
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            found[stage] = Path(hf_hub_download(repo_id=repo, filename=remote_name))
        except EntryNotFoundError:
            log.warning("%s is not in model repo %s - %s disabled", remote_name, repo, stage)
    return found
