"""Pure-numpy tiling helpers shared by training-data preparation and inference.

No torch / cv2 / rasterio imports here so the logic can be unit-tested anywhere.
"""
from typing import List

import numpy as np


def tile_starts(length: int, tile: int, stride: int) -> List[int]:
    """Start offsets of tiles that cover ``[0, length)``.

    * every tile lies fully inside the image (the last tile is flush with the
      far edge, so there is never a mostly-padding tail tile);
    * if the image is not larger than one tile the only start is ``0``
      (callers must pad in that case).

    ``stride`` must be <= ``tile`` for gap-free coverage (callers validate it).
    """
    length = int(length)
    tile = int(tile)
    stride = max(1, int(stride))
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


class BandAccumulator:
    """Streaming accumulator of weighted class probabilities.

    Holds only ``tile_rows`` image rows in memory at a time instead of the full
    ``(C, H, W)`` volume: a row is finalised (argmax -> uint8 label) as soon as no
    later tile can touch it.

    Tiles must be added in non-decreasing order of their top row ``r``.
    argmax over classes of ``sum(w * p)`` equals argmax of the weight-normalised
    average (the per-pixel weight sum is identical for every class), so no division
    is needed. Pixels never covered by any tile get label 0.
    """

    def __init__(self, num_classes: int, height: int, width: int, tile_rows: int):
        if min(num_classes, height, width, tile_rows) <= 0:
            raise ValueError("num_classes, height, width and tile_rows must be positive")
        self.C = int(num_classes)
        self.H = int(height)
        self.W = int(width)
        self.P = int(min(tile_rows, height))
        self.prob = np.zeros((self.C, self.P, self.W), dtype=np.float32)
        self.labels = np.zeros((self.H, self.W), dtype=np.uint8)
        self.base = 0  # image row held in buffer row 0

    def advance_to(self, row: int) -> None:
        """Finalise all rows ``< row`` and make ``row`` the top of the buffer."""
        row = min(int(row), self.H)
        n = row - self.base
        if n <= 0:
            return
        m = min(n, self.P)
        self.labels[self.base:self.base + m] = self.prob[:, :m].argmax(axis=0).astype(np.uint8)
        if n >= self.P:
            self.prob[:] = 0.0
        else:
            keep = self.P - n
            self.prob[:, :keep] = self.prob[:, n:]
            self.prob[:, keep:] = 0.0
        self.base = row

    def add_tile(self, r: int, c: int, probs: np.ndarray, weight: np.ndarray) -> None:
        """Add ``probs`` (C, ph, pw) weighted by ``weight`` (ph, pw) at pixel (r, c)."""
        if r < self.base:
            raise ValueError(f"tile row {r} is above the finalised band start {self.base}")
        self.advance_to(r)
        ph, pw = probs.shape[1], probs.shape[2]
        rr = r - self.base
        if rr + ph > self.P or c + pw > self.W:
            raise ValueError("tile exceeds the accumulator buffer")
        self.prob[:, rr:rr + ph, c:c + pw] += probs * weight[None, :ph, :pw]

    def finish(self) -> np.ndarray:
        """Finalise every remaining row and return the (H, W) uint8 label map."""
        self.advance_to(self.H)
        return self.labels
