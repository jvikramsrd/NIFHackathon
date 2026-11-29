"""Pure-numpy helpers for merging detections from overlapping inference tiles."""
from typing import List, Sequence

import numpy as np


def _box_areas(b: np.ndarray) -> np.ndarray:
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def nms_numpy(boxes: Sequence[Sequence[float]], scores: Sequence[float], iou_thresh: float) -> List[int]:
    """Greedy NMS. Returns indices to keep, highest score first.

    A box is suppressed when its IoU with an already kept, higher-scoring box is
    ``> iou_thresh`` (same convention as ``torchvision.ops.nms``).
    """
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64)
    areas = _box_areas(b)
    order = np.argsort(-s, kind="stable")
    keep: List[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        order = rest[iou <= iou_thresh]
    return keep


def merge_detections(
    dets: List[dict],
    iou_thresh: float,
    agnostic: bool,
    fragment_ios: float = 0.5,
) -> List[dict]:
    """De-duplicate detections produced by overlapping inference tiles.

    Each detection is a dict with ``bbox_xyxy`` (pixels in the full raster), ``conf``,
    ``class_id`` and optionally ``touches_tile_edge``.

    1. A detection flagged ``touches_tile_edge`` may be a *clipped fragment* of an object
       that another tile saw whole. Such a fragment is dropped when at least
       ``fragment_ios`` of its own area (intersection / own area) lies inside an interior
       detection (same class unless ``agnostic``). Clipped boxes that no other tile
       explains are kept.
    2. Greedy NMS on the pixel boxes removes the remaining duplicates (class-aware unless
       ``agnostic``). OBB detections are merged via their axis-aligned boxes.
    """
    if not dets:
        return []
    interior = [d for d in dets if not d.get("touches_tile_edge")]
    edge = [d for d in dets if d.get("touches_tile_edge")]

    kept_edge: List[dict] = []
    if edge and interior:
        ib = np.asarray([d["bbox_xyxy"] for d in interior], dtype=np.float64)
        ic = np.asarray([d["class_id"] for d in interior])
        for d in edge:
            b = np.asarray(d["bbox_xyxy"], dtype=np.float64)
            area = max(float(_box_areas(b[None])[0]), 1e-9)
            ix1 = np.maximum(ib[:, 0], b[0])
            iy1 = np.maximum(ib[:, 1], b[1])
            ix2 = np.minimum(ib[:, 2], b[2])
            iy2 = np.minimum(ib[:, 3], b[3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            ios = inter / area
            if not agnostic:
                ios = np.where(ic == d["class_id"], ios, 0.0)
            if float(ios.max(initial=0.0)) < fragment_ios:
                kept_edge.append(d)
    else:
        kept_edge = list(edge)

    cand = interior + kept_edge
    if len(cand) >= 2:
        boxes = [d["bbox_xyxy"] for d in cand]
        scores = [d["conf"] for d in cand]
        if agnostic:
            keep = nms_numpy(boxes, scores, iou_thresh)
        else:
            keep = []
            for cid in sorted({d["class_id"] for d in cand}):
                idx = [i for i, d in enumerate(cand) if d["class_id"] == cid]
                kept = nms_numpy([boxes[i] for i in idx], [scores[i] for i in idx], iou_thresh)
                keep.extend(idx[k] for k in kept)
            keep.sort(key=lambda i: -cand[i]["conf"])
        cand = [cand[i] for i in keep]
    for d in cand:
        d.pop("touches_tile_edge", None)
    return cand
