"""Locate trained weights: local ``checkpoints/`` first, then a Hugging Face model repo."""
import os
from pathlib import Path
from typing import Dict, Optional

import config as CFG
from utils.core import get_logger

log = get_logger(__name__)

REPO_ENV = "GEOINTEL_MODEL_REPO"  # e.g. "your-name/geo-intel-weights"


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
    found: Dict[str, Optional[Path]] = {}
    for stage, (local, remote_name) in weight_files().items():
        if Path(local).exists():
            found[stage] = Path(local)
            continue
        found[stage] = None
        if not repo:
            continue
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        try:
            found[stage] = Path(hf_hub_download(repo_id=repo, filename=remote_name))
        except EntryNotFoundError:
            log.warning("%s is not in model repo %s - %s disabled", remote_name, repo, stage)
    return found
