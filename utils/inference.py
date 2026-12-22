from typing import Callable, List, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from utils.image_utils import to_uint8
from utils.resources import is_blank, run_halving
from utils.tiling import BandAccumulator, tile_starts
from utils.window import gaussian_window


def _geometry(H: int, W: int, patch_size: int, overlap: int, num_classes: int):
    if H <= 0 or W <= 0:
        raise ValueError(f"Invalid image dimensions: {H}x{W}")
    if patch_size <= 0:
        raise ValueError(f"Invalid patch_size: {patch_size}")
    if num_classes <= 0:
        raise ValueError(f"Invalid num_classes: {num_classes}")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < patch_size (got overlap={overlap}, "
            f"patch_size={patch_size}); a negative overlap leaves gaps and overlap>=patch "
            "makes the stride degenerate"
        )
    stride = patch_size - overlap
    # Tiles lie fully inside the image (last tile flush with the edge); padding is
    # only needed when the image is smaller than one tile.
    return tile_starts(H, patch_size, stride), tile_starts(W, patch_size, stride)


def _prepare_patch(image: np.ndarray, r: int, c: int, patch_size: int, transform):
    H, W = image.shape[:2]
    r2, c2 = min(r + patch_size, H), min(c + patch_size, W)
    patch = image[r:r2, c:c2].copy()
    ph, pw = patch.shape[:2]
    if ph < patch_size or pw < patch_size:
        patch = cv2.copyMakeBorder(
            patch, 0, patch_size - ph, 0, patch_size - pw, cv2.BORDER_REFLECT_101
        )
    if transform is not None:
        inp = transform(image=patch)["image"]
    else:
        inp = torch.from_numpy(to_uint8(patch).transpose(2, 0, 1).copy()).float().div_(255.0)
    return inp, ph, pw


@torch.inference_mode()
def _predict_probs(
    model: torch.nn.Module,
    inputs: list,
    device: torch.device,
    amp_dtype: torch.dtype,
    tta_fn: Callable | None,
    num_classes: int,
) -> np.ndarray:
    """Softmax probabilities for a batch of prepared patches -> (B, C, P, P) float32."""
    x = torch.stack(list(inputs)).to(device)
    if x.device.type == "cpu":
        x = x.contiguous(memory_format=torch.channels_last)  # the layout CPU convolutions are fastest in
    if tta_fn is not None:
        probs = tta_fn(model, x, num_classes, amp_dtype)
    else:
        device_type = device.type if hasattr(device, "type") else str(device)
        with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            raw = model(x)
            if isinstance(raw, (list, tuple)):
                raw = raw[0]
        if amp_dtype != torch.float32 and not torch.isfinite(raw).all():
            # Some GPUs (e.g. GTX 16xx) overflow in half precision: redo this batch in full precision.
            raw = model(x)
            if isinstance(raw, (list, tuple)):
                raw = raw[0]
        probs = torch.softmax(raw.float(), 1)
    return probs.float().cpu().numpy()


def _predict_all(model, inputs, device, amp_dtype, tta_fn, num_classes) -> list:
    """One (C, P, P) array per input; splits the batch if the GPU runs out of memory."""
    return run_halving(
        lambda part: _predict_probs(model, part, device, amp_dtype, tta_fn, num_classes), inputs
    )


def _iter_batches(image, rows, cols, patch_size, transform, batch_size, skip_blank=False):
    """Yield (row, [(c, ph, pw), ...], inputs) batches; a batch never spans two tile rows.
    With ``skip_blank`` the empty (all black / all white) tiles are left out."""
    batch_size = max(1, int(batch_size))
    for r in rows:
        inputs: list = []
        meta: List[Tuple[int, int, int]] = []
        for c in cols:
            if skip_blank and is_blank(image[r:r + patch_size, c:c + patch_size]):
                continue
            inp, ph, pw = _prepare_patch(image, r, c, patch_size, transform)
            inputs.append(inp)
            meta.append((c, ph, pw))
            if len(inputs) == batch_size:
                yield r, meta, inputs
                inputs, meta = [], []
        if inputs:
            yield r, meta, inputs


def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: int,
    overlap: int,
    num_classes: int,
    transform: Callable | None = None,
    batch_size: int = 16,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    tta_fn: Callable | None = None,
) -> np.ndarray:
    """Gaussian-blended sliding-window probabilities, (C, H, W) float32.

    Needs ``C*H*W*4`` bytes (+ ``H*W*4``); for large rasters that only need labels use
    :func:`sliding_window_segment`, which streams row bands.
    """
    H, W = image.shape[:2]
    rows, cols = _geometry(H, W, patch_size, overlap, num_classes)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    window = gaussian_window(patch_size)
    prob_sum = np.zeros((num_classes, H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    for r, meta, inputs in _iter_batches(image, rows, cols, patch_size, transform, batch_size):
        probs = _predict_all(model, inputs, device, amp_dtype, tta_fn, num_classes)
        for i, (c, ph, pw) in enumerate(meta):
            w = window[:ph, :pw]
            prob_sum[:, r:r + ph, c:c + pw] += probs[i][:, :ph, :pw] * w
            count_map[r:r + ph, c:c + pw] += w

    # In-place normalisation: no second full-size (C, H, W) copy.
    np.maximum(count_map, 1e-6, out=count_map)
    prob_sum /= count_map[None]
    return prob_sum


def sliding_window_segment(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: int,
    overlap: int,
    num_classes: int,
    transform: Callable | None = None,
    batch_size: int = 16,
    device: torch.device | None = None,
    amp_dtype: torch.dtype = torch.float32,
    tta_fn: Callable | None = None,
    skip_blank: bool = False,
) -> np.ndarray:
    """Same blending as :func:`sliding_window_inference` but returns the (H, W) uint8
    argmax label map, holding only one tile-row band of probabilities in memory
    (``C * patch_size * W`` floats instead of ``C * H * W``).

    ``skip_blank``: do not run the model on empty tiles; they become class 0."""
    H, W = image.shape[:2]
    rows, cols = _geometry(H, W, patch_size, overlap, num_classes)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    window = gaussian_window(patch_size)
    acc = BandAccumulator(num_classes, H, W, patch_size)
    n_cols = len(cols)
    with tqdm(total=len(rows) * n_cols, desc="  segmentation tiles", leave=False) as pbar:
        for r, meta, inputs in _iter_batches(
            image, rows, cols, patch_size, transform, batch_size, skip_blank
        ):
            probs = _predict_all(model, inputs, device, amp_dtype, tta_fn, num_classes)
            for i, (c, ph, pw) in enumerate(meta):
                acc.add_tile(r, c, probs[i][:, :ph, :pw], window[:ph, :pw])
            # Position in the image, so skipped (empty) tiles count as done.
            pbar.update(rows.index(r) * n_cols + cols.index(meta[-1][0]) + 1 - pbar.n)
        pbar.update(pbar.total - pbar.n)
    return acc.finish()
