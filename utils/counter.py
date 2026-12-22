"""Detection counter: how many objects were found in an image, and what they are.

A *summary* is a plain dict (JSON-serialisable)::

    {"image": "village", "total": 131,
     "counts":     {"building": 96, "road": 12, "waterbody": 3, "transformer": 20, ...},
     "area_m2":    {"building": 8123.4, ...}   # None per class when the raster has no CRS
     "roof_types": {"RCC": 70, "Tin": 26},     # a breakdown of the buildings, not extra objects
     "confidence": {"transformer": 0.61},      # mean detector confidence
     "not_checked": ["infrastructure"]}        # stages without trained weights

A class that was looked for and not found is counted as 0; a stage that did not run is listed in
``not_checked`` and never reported as 0.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

LABELS = {
    "building": "Buildings",
    "road": "Road segments",  # one per connected stretch of road
    "waterbody": "Water bodies",
    "transformer": "Transformers",
    "overhead_tank": "Overhead tanks",
    "well": "Wells",
}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").capitalize())


def area_m2(gdf) -> Optional[float]:
    """Total ground area, or ``None`` when it cannot be known (no CRS)."""
    if gdf is None or len(gdf) == 0:
        return 0.0
    crs = gdf.crs
    if crs is None:
        return None
    try:
        # Degrees are not lengths, and Web Mercator inflates areas (by a third at 30 degrees).
        if not crs.is_projected or crs.to_epsg() == 3857:
            gdf = gdf.to_crs(gdf.estimate_utm_crs())
            crs = gdf.crs
        return float(gdf.geometry.area.sum()) * float(crs.axis_info[0].unit_conversion_factor) ** 2
    except Exception:
        return None  # an unusable CRS must not cost the user their results


def build_summary(
    image: str,
    class_names: Iterable[str],
    layers: Dict[str, object],
    roof_preds: Optional[Dict[int, str]] = None,
    detections: Optional[List[dict]] = None,
    infra_names: Iterable[str] = (),
) -> dict:
    """``roof_preds`` / ``detections`` are ``None`` when that stage did not run."""
    names = list(class_names)[1:]  # class 0 is background
    counts = {n: (len(layers[n]) if n in layers else 0) for n in names}
    areas = {}
    for n in names:
        area = area_m2(layers.get(n))
        areas[n] = None if area is None else round(area, 1)

    not_checked, confidence = [], {}
    if roof_preds is None:
        not_checked.append("roof types")
    if detections is None:
        not_checked.append("infrastructure")
    else:
        found = Counter(d["class_name"] for d in detections)
        counts.update({n: found.pop(n, 0) for n in infra_names})
        counts.update(found)
        for n in sorted({d["class_name"] for d in detections}):
            conf = [d["conf"] for d in detections if d["class_name"] == n]
            confidence[n] = round(sum(conf) / len(conf), 3)
    return {
        "image": image,
        "total": sum(counts.values()),
        "counts": counts,
        "area_m2": areas,
        "roof_types": dict(Counter((roof_preds or {}).values()).most_common()),
        "confidence": confidence,
        "not_checked": not_checked,
    }


def merge_summaries(summaries: List[dict]) -> dict:
    """Totals over several images (areas are ``None`` if unknown for any image)."""
    counts, roofs, areas = Counter(), Counter(), {}
    for s in summaries:
        counts.update(s["counts"])  # update() keeps zero counts
        roofs.update(s["roof_types"])
        for n, a in s["area_m2"].items():
            prev = areas.get(n, 0.0)
            areas[n] = None if a is None or prev is None else round(prev + a, 1)
    return {
        "image": f"{len(summaries)} images",
        "total": sum(counts.values()),
        "counts": dict(counts),
        "area_m2": areas,
        "roof_types": dict(roofs.most_common()),
        "confidence": {},
        "not_checked": sorted({n for s in summaries for n in s["not_checked"]}),
    }


# ── Output formats ───────────────────────────────────────────────────────────

def _rows(summary: dict) -> List[tuple]:
    """(type, count, area_m2, mean_confidence); roof types follow the buildings."""
    rows = []
    for name, n in summary["counts"].items():
        rows.append((label(name), n, summary["area_m2"].get(name), summary["confidence"].get(name)))
        if name == "building":
            rows.extend((f"- {roof} roof", k, None, None) for roof, k in summary["roof_types"].items())
    return rows


def _details(area, conf) -> str:
    parts = []
    if area:
        parts.append(f"{area:,.0f} m²")
    if conf is not None:
        parts.append(f"{conf:.0%} mean confidence")
    return ", ".join(parts)


def _objects(n: int) -> str:
    return f"{n:,} object{'' if n == 1 else 's'} detected"


def format_text(summary: dict) -> str:
    lines = [f"{summary['image']}: {_objects(summary['total'])}"]
    for name, n, area, conf in _rows(summary):
        lines.append(f"    {name:<18}{n:>8,}   {_details(area, conf)}".rstrip())
    if summary["not_checked"]:
        lines.append(f"    Not checked (no trained model): {', '.join(summary['not_checked'])}")
    return "\n".join(lines)


def format_markdown(summary: dict) -> str:
    lines = [f"## {_objects(summary['total'])}", "", "| Type | Count | Details |", "|---|---:|---|"]
    for name, n, area, conf in _rows(summary):
        name = name.replace("- ", "&nbsp;&nbsp;&nbsp;", 1) if name.startswith("- ") else f"**{name}**"
        lines.append(f"| {name} | {n:,} | {_details(area, conf)} |")
    if summary["not_checked"]:
        lines += ["", f"Not checked (no trained model): {', '.join(summary['not_checked'])}"]
    return "\n".join(lines)


def write_summary(summary: dict, out_dir, stem: str) -> None:
    """``<stem>_counts.json`` (complete) and ``<stem>_counts.csv`` (opens in a spreadsheet)."""
    base = Path(out_dir)
    (base / f"{stem}_counts.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (base / f"{stem}_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["type", "count", "area_m2", "mean_confidence"])
        for name, n, area, conf in _rows(summary):
            w.writerow([name.removeprefix("- "), n, "" if area is None else area, "" if conf is None else conf])
        w.writerow(["Total objects", summary["total"], "", ""])


# ── One-line form: printed to the log per image and read back by the desktop GUI ──

_LINE_RE = re.compile(r"DETECTED total=(\d+)((?: [\w:]+=\d+)*)")


def to_line(summary: dict) -> str:
    def key(s: str) -> str:
        return re.sub(r"\W+", "_", s)

    pairs = [f"{key(n)}={k}" for n, k in summary["counts"].items()]
    pairs += [f"roof:{key(n)}={k}" for n, k in summary["roof_types"].items()]
    return " ".join([f"DETECTED total={summary['total']}", *pairs])


def parse_line(line: str) -> Optional[Dict[str, int]]:
    """Inverse of :func:`to_line`: ``{"building": 96, "roof:RCC": 70, ...}`` or ``None``."""
    m = _LINE_RE.search(line)
    if not m:
        return None
    return {k: int(v) for k, v in (p.split("=") for p in m.group(2).split())}
