"""Fit the workload to the machine, so the pipeline also runs on low-end PCs.

Nothing here changes *what* is predicted, only how much is processed at once and whether the
decoded image lives in RAM or in a temporary file.
"""
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from utils.core import get_logger

log = get_logger(__name__)

# Conservative GPU memory per item (GB) at the production patch sizes; run_halving() covers
# the cases where this is too optimistic.
_GPU_GB_PER_ITEM = {"seg": 0.5, "clf": 0.12, "det": 0.6}
# Batching does not pay off on a CPU: MAnet/mit_b4 at 512 px is no faster with 12 tiles at once than
# with one, and needs about 1 GB more RAM.
_CPU_BATCH = {"seg": 1, "clf": 4, "det": 1}

# Use a disk-backed image buffer when the decoded raster would take more than this share of free RAM.
_MAX_RAM_SHARE = 0.4


def available_ram_bytes() -> Optional[int]:
    """Free RAM, honouring a container (cgroup v2) limit; ``None`` when unknown."""
    try:
        import psutil

        free = int(psutil.virtual_memory().available)
    except Exception:
        return None
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            used = int(Path("/sys/fs/cgroup/memory.current").read_text())
            free = min(free, max(0, int(limit) - used))
    except (OSError, ValueError):
        pass
    return free


def pick_batch_size(kind: str, configured: int, device: torch.device) -> int:
    """Batch size for ``kind`` ('seg' | 'clf' | 'det'): never above the configured one."""
    configured = max(1, int(configured))
    if device.type != "cuda":
        return min(configured, _CPU_BATCH[kind])
    try:
        # Memory PyTorch has cached but is not using is available to us as well.
        free = torch.cuda.mem_get_info()[0]
        free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    except Exception:
        return configured
    return max(1, min(configured, int(free * 0.8 / (_GPU_GB_PER_ITEM[kind] * 1e9))))


def run_halving(fn: Callable[[Sequence], List], items: Sequence) -> List:
    """``fn(items)`` -> list of results; on GPU out-of-memory retry with half the batch."""
    try:
        return list(fn(items))
    except torch.cuda.OutOfMemoryError:
        if len(items) <= 1:
            raise
    # Outside the except block: the traceback would keep the failed batch's tensors alive.
    torch.cuda.empty_cache()
    log.warning("  GPU out of memory with %d tiles at once; retrying with half.", len(items))
    mid = len(items) // 2
    return run_halving(fn, items[:mid]) + run_halving(fn, items[mid:])


def allocate_image(shape, scratch_dir) -> np.ndarray:
    """uint8 array of ``shape``: in RAM when it fits comfortably, otherwise backed by a file in
    ``scratch_dir`` (the OS then pages it in and out instead of the PC running out of memory)."""
    size = int(np.prod(shape, dtype=np.int64))
    free = available_ram_bytes()
    if free is None or size <= free * _MAX_RAM_SHARE:
        return np.empty(shape, dtype=np.uint8)
    log.info("  Image needs %.1f GB decoded; using a temporary file instead of RAM.", size / 1e9)
    return np.asarray(np.memmap(Path(scratch_dir) / "image.u8", dtype=np.uint8, mode="w+", shape=tuple(shape)))


def is_blank(patch: np.ndarray) -> bool:
    """True for a tile that is entirely (near) black or (near) white, i.e. the empty collar of an
    orthophoto. Other flat colours are NOT blank: calm water can be perfectly uniform."""
    corner = int(patch[0, 0].max())  # cheap rejection of ordinary tiles
    if corner <= 3:
        return int(patch.max()) <= 3
    if int(patch[0, 0].min()) >= 252:
        return int(patch.min()) >= 252
    return False
