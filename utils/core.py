import logging
import os
import random
from typing import Any, Dict

import numpy as np
import torch


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def setup(seed: int = 42) -> torch.device:
    """Seed RNGs and pick the compute device.

    ``cudnn.benchmark`` is enabled for speed (fixed-size inputs); full
    determinism is not requested because it is incompatible with benchmark mode.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atomic_torch_save(obj, filepath: str):
    tmp_path = filepath + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    torch.save(obj, tmp_path)
    os.replace(tmp_path, filepath)


def get_yolo_device() -> str:
    return "0" if torch.cuda.is_available() else "cpu"


def clean_state_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Unwrap ``{'state_dict': ...}`` checkpoints and strip DDP/compile prefixes."""
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    out = {}
    for k, v in state.items():
        for prefix in ("module.", "_orig_mod."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        out[k] = v
    return out


def load_checkpoint_strict(model: torch.nn.Module, path, device) -> None:
    """Load a checkpoint into ``model`` and fail loudly on any key mismatch.

    A silent ``strict=False`` load of an incompatible (old-architecture) checkpoint
    leaves the model randomly initialised and produces garbage predictions.
    """
    # weights_only=True: checkpoints may be downloaded (model repo), and a plain state_dict
    # never needs arbitrary unpickling.
    try:
        # mmap: tensors are read from disk as they are copied, not loaded a second time into RAM.
        raw = torch.load(str(path), map_location=device, weights_only=True, mmap=True)
    except (RuntimeError, ValueError):  # legacy (non-zip) checkpoints cannot be memory-mapped
        raw = torch.load(str(path), map_location=device, weights_only=True)
    state = clean_state_dict(raw)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint {path} does not match {type(model).__name__}: "
            f"{len(missing)} missing keys (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected keys (e.g. {unexpected[:3]}). "
            "It was probably trained with a different architecture/config - retrain or "
            "restore the matching config."
        )
