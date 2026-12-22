import numpy as np


def bands_to_rgb(data: np.ndarray) -> np.ndarray:
    """(B, H, W) band stack -> (H, W, 3): 1 band is replicated, 2 bands become (b1, b2, b1),
    3 or more use the first three. The single definition used for training windows AND inference."""
    if data.ndim == 2:
        data = data[np.newaxis]
    b = data.shape[0]
    if b == 1:
        data = np.repeat(data, 3, axis=0)
    elif b == 2:
        data = np.concatenate([data, data[:1]], axis=0)
    return np.moveaxis(data[:3], 0, -1)


def stretch_params(rgb: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Per-channel (lo, hi) intensity range of a non-uint8 image, from ``rgb`` (H, W, 3).

    Percentiles of the valid (non-zero, finite) pixels, so black nodata borders do not drag
    the range down. Returns a float32 array of shape (3, 2) with ``hi > lo``.
    """
    out = np.zeros((3, 2), dtype=np.float32)
    for i in range(3):
        ch = rgb[..., i].astype(np.float32, copy=False)
        v = ch[np.isfinite(ch) & (ch > 0)]
        if v.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.percentile(v, [low_pct, high_pct])
            if hi <= lo:
                lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            hi = lo + 1.0
        out[i] = (lo, hi)
    return out


def to_uint8(arr: np.ndarray, params: np.ndarray | None = None) -> np.ndarray:
    """Convert an image to uint8 (H, W, 3).

    uint8 input is returned unchanged. For any other dtype ``params`` (from
    :func:`stretch_params`, computed ONCE per raster) should be given: every window of the
    raster is then scaled identically, so training patches and inference tiles agree and a
    12-bit or float orthomosaic is not left nearly black. Without ``params`` the old
    behaviour is kept (fixed dtype-range scaling for integers, per-array percentiles for
    floats).
    """
    if arr is None or arr.size == 0:
        return np.zeros((256, 256, 3), dtype=np.uint8)
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        if arr.ndim == 2:
            return np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3:
            return arr
        return np.zeros((256, 256, 3), dtype=np.uint8)
    if arr.ndim == 0:
        return np.zeros((256, 256, 3), dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3:
        return np.zeros((256, 256, 3), dtype=np.uint8)

    if params is not None and arr.shape[2] >= 3:
        params = np.asarray(params, dtype=np.float32)
        out = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
        scale = 255.0 / (params[:, 1] - params[:, 0])
        for r in range(0, arr.shape[0], 1024):  # row chunks keep the float temporaries small
            blk = arr[r:r + 1024, :, :3].astype(np.float32)
            blk -= params[:, 0]
            blk *= scale
            np.clip(blk, 0, 255, out=blk)
            out[r:r + 1024] = blk.astype(np.uint8)
        return out

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        if info.max <= 255:
            return arr.astype(np.uint8, copy=False)
        scaled = (arr.astype(np.float32) - info.min) * (255.0 / max(1, info.max - info.min))
        return np.clip(scaled, 0, 255).astype(np.uint8)

    arr_f = arr.astype(np.float32)
    bands = min(arr_f.shape[2], 3)
    out = np.zeros((arr_f.shape[0], arr_f.shape[1], 3), dtype=np.uint8)

    for i in range(bands):
        ch = arr_f[:, :, i]
        nz = ch[ch > 0]
        if nz.size > 0:
            lo, hi = np.percentile(nz, [2, 98])
            if hi <= lo:
                lo, hi = float(ch.min()), float(ch.max())
        else:
            lo, hi = 0.0, 1.0
        if hi > lo:
            out[:, :, i] = np.clip((ch - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    if bands < 3:
        out[:, :, 1] = out[:, :, 0]
        out[:, :, 2] = out[:, :, 0]

    return out
