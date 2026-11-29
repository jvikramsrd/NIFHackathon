"""
utils/window.py
────────────────────
Utility for creating a cosine‑spline window used for smooth tile blending.
Both the Stage‑1 segmentation tiler and the Dense‑CRF post‑processor rely on
the same window, so a single source of truth prevents bugs and makes tuning
easier.
"""

import numpy as np


def gaussian_window(window_size: int, sigma: float | None = None) -> np.ndarray:
    window_size = int(window_size)
    if sigma is None:
        sigma = window_size / 6.0
    ax = np.linspace(-(window_size - 1) / 2.0, (window_size - 1) / 2.0, window_size)
    gauss_1d = np.exp(-0.5 * (ax / sigma) ** 2)
    gauss_2d = np.outer(gauss_1d, gauss_1d)
    return gauss_2d.astype(np.float32)


def cosine_window_1d(window_size: int, overlap: int, power: float = 2.0) -> np.ndarray:
    """1-D cosine-spline weights: ramps 0 -> 1 over ``overlap`` samples at both ends, 1 between.

    ``overlap`` is clamped to ``window_size // 2`` so the two ramps never overlap (an
    overlap larger than half the window made the old window asymmetric, and an overlap
    larger than the window raised a broadcasting error).
    """
    window_size = int(window_size)
    overlap = max(0, min(int(overlap), window_size // 2))
    w = np.ones(window_size, dtype=np.float32)
    if overlap > 0:
        ramp = (np.cos(np.pi * np.arange(overlap) / overlap) + 1) / 2  # 1 -> ~0
        w[:overlap] = ramp[::-1]
        w[-overlap:] = ramp
    w **= power
    return w


def cosine_window(window_size: int, overlap: int, power: float = 2.0) -> np.ndarray:
    """
    Return a 2-D cosine spline window for seamless blending of overlapping tiles.

    Args:
        window_size: Size of the (square) tile, e.g. 512 or 2048.
        overlap:     Number of pixels that overlap between neighboring tiles.
        power:       Exponent applied to the 1-D cosine ramp (default = 2 -> cosine-squared).

    Returns:
        A ``window_size x window_size`` array with values in [0, 1]; the centre is 1 and
        the edges taper smoothly towards 0.
    """
    w = cosine_window_1d(window_size, overlap, power)
    return np.outer(w, w)
