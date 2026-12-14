import tempfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import rasterio
import torch
from tqdm import tqdm

import config as CFG
from data.dataset import get_clf_val_transforms, get_val_transforms, stretch_crop_contrast
from models import Stage1Module, RooftopClassifier, InfrastructureDetector
from utils.core import get_logger, setup, load_checkpoint_strict
from utils.inference import sliding_window_inference, sliding_window_segment
from utils.postprocess import (
    apply_dense_crf,
    clean_segmentation_mask,
    detections_to_shapefile,
    mask_to_shapefile,
    merge_rooftop_labels,
)
from utils.detections import merge_detections
from utils.image_utils import bands_to_rgb, to_uint8
from utils.raster_io import raster_stretch_params
from utils.tiling import tile_starts as _tile_starts  # shared with training-data windows

log = get_logger(__name__)

# A detection box within this many pixels of an interior tile border counts as touching it.
_EDGE_MARGIN_PX = 2.0


class GeoIntelPipeline:
    def __init__(self, stage1_ckpt, stage2a_ckpt=None, stage2b_ckpt=None):
        self.device = setup()

        # pretrained=False: the checkpoint supplies every weight, so do not
        # download ImageNet weights just to overwrite them.
        log.info("[1] Loading Stage-1 segmentation model ...")
        self.seg = Stage1Module(CFG.STAGE1, pretrained=False).to(self.device)
        load_checkpoint_strict(self.seg, stage1_ckpt, "cpu")  # copied onto the model's device
        self.seg.eval()
        self.seg_tf = get_val_transforms(int(CFG.STAGE1.get("patch_size", 512)))

        log.info("[2] Loading Stage-2A rooftop classifier ...")
        self.clf = None
        self.clf_tf = get_clf_val_transforms(int(CFG.STAGE2A.get("crop_size", 160)))
        if stage2a_ckpt and Path(stage2a_ckpt).exists():
            self.clf = RooftopClassifier(CFG.STAGE2A, pretrained=False).to(self.device)
            load_checkpoint_strict(self.clf, stage2a_ckpt, "cpu")
            self.clf.eval()
        else:
            log.warning(
                "Stage-2A weights not found (%s) - rooftop classification will be skipped.",
                stage2a_ckpt,
            )

        log.info("[3] Loading Stage-2B infrastructure detector ...")
        self.detector = None
        if stage2b_ckpt and Path(stage2b_ckpt).exists():
            self.detector = InfrastructureDetector(
                CFG.STAGE2B, str(CFG.CKPT_DIR), weights=str(stage2b_ckpt)
            )
        else:
            # Never fall back to the COCO-pretrained weights: they would emit
            # 'person'/'car' boxes labelled as transformer/well.
            log.warning(
                "Stage-2B weights not found (%s) - infrastructure detection will be skipped.",
                stage2b_ckpt,
            )

        log.info("✓ All models ready")

    # ------------------------------------------------------------------ run
    def run(self, tif_path: str, out_dir: str):
        from utils.ecw_compat import ecw_to_tif, is_ecw

        out_dir_p = Path(out_dir)
        out_dir_p.mkdir(parents=True, exist_ok=True)
        raster_path = Path(tif_path)
        prefix = raster_path.stem

        ecw_tmp = None
        try:
            if is_ecw(raster_path):
                ecw_tmp = tempfile.TemporaryDirectory(prefix="geointel_ecw_")
                raster_path = ecw_to_tif(raster_path, Path(ecw_tmp.name))
            self._run_raster(raster_path, out_dir_p, prefix)
        finally:
            if ecw_tmp is not None:
                ecw_tmp.cleanup()

    def _run_raster(self, raster_path: Path, out_dir_p: Path, prefix: str):
        try:
            with rasterio.open(str(raster_path)) as src:
                meta = src.meta.copy()
                crs = src.crs
                transform = src.transform
                bands = min(src.count, 3)
                # ONE 8-bit mapping per raster (from a decimated read), the same rule that built
                # the training windows; None for uint8 rasters.
                stretch = raster_stretch_params(src)
                img = bands_to_rgb(src.read(list(range(1, bands + 1))))
        except Exception as e:
            log.error("Failed to read raster %s: %s", raster_path, e)
            raise

        if crs is None:
            log.warning(
                "%s has no CRS - output vectors will be in raw pixel-transform units and "
                "carry no spatial reference.", raster_path.name,
            )

        if img.dtype != np.uint8:
            img = to_uint8(img, stretch)

        # Stage 1: Segmentation
        log.info("[Stage 1] Tiled segmentation ...")
        amp_dtype = CFG.AMP_DTYPE if self.device.type in ("cuda", "mps") else torch.bfloat16
        seg_kwargs = dict(
            model=self.seg.model,
            image=img,
            patch_size=int(CFG.STAGE1["patch_size"]),
            overlap=int(CFG.STAGE1["overlap"]),
            num_classes=int(CFG.STAGE1["num_classes"]),
            transform=self.seg_tf,
            batch_size=int(CFG.STAGE1.get("inference_batch_size", 16)),
            device=self.device,
            amp_dtype=amp_dtype,
        )
        if CFG.STAGE1.get("crf_inference"):
            # CRF needs the full probability volume (memory heavy: C*H*W*4 bytes).
            prob_map = sliding_window_inference(**seg_kwargs)
            log.info("  Dense CRF refinement ...")
            prob_map = apply_dense_crf(
                img,
                prob_map,
                n_iter=int(CFG.STAGE1.get("crf_iter", 10)),
                pos_xy_std=float(CFG.STAGE1.get("crf_pos_xy_std", 3.0)),
                pos_w=float(CFG.STAGE1.get("crf_pos_w", 3.0)),
                bi_xy_std=float(CFG.STAGE1.get("crf_bi_xy_std", 20.0)),
                bi_rgb_std=float(CFG.STAGE1.get("crf_bi_rgb_std", 13.0)),
                bi_w=float(CFG.STAGE1.get("crf_bi_w", 10.0)),
            )
            seg_mask = prob_map.argmax(0).astype(np.uint8)
            del prob_map
        else:
            # Streams one tile-row band at a time: memory ~ C*patch*W, not C*H*W.
            seg_mask = sliding_window_segment(**seg_kwargs)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        seg_mask = clean_segmentation_mask(seg_mask, CFG.STAGE1)

        # Single-band label mask: drop the source's nodata (it would hide class 0 = background in
        # GIS tools) and compress it; BIGTIFF only when the file could exceed 4 GB.
        meta.update(count=1, dtype=rasterio.uint8, nodata=None, compress="deflate", BIGTIFF="IF_SAFER")
        mask_path = out_dir_p / f"{prefix}_segmask.tif"
        with rasterio.open(str(mask_path), "w", **meta) as dst:
            dst.write(seg_mask[np.newaxis])

        class_names = [str(x) for x in CFG.STAGE1.get("class_names", [])]
        mask_to_shapefile(seg_mask, transform, crs, class_names, str(out_dir_p), prefix)

        bld_shp = out_dir_p / f"{prefix}_building.shp"
        building_polygons = None
        if bld_shp.exists():
            import geopandas as gpd
            building_polygons = gpd.read_file(str(bld_shp))

        # Stage 2A: Rooftop Classification
        log.info("[Stage 2A] Rooftop classification ...")
        if self.clf is not None and bld_shp.exists():
            roof_preds = self._classify_rooftops(img, str(bld_shp), transform, building_polygons)
            merge_rooftop_labels(str(bld_shp), roof_preds, str(out_dir_p / f"{prefix}_building_rooftop.shp"))
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Stage 2B: Infrastructure Detection
        if self.detector is not None:
            log.info("[Stage 2B] Infrastructure detection ...")
            dets = self._detect(img)
            if dets:
                detections_to_shapefile(dets, transform, crs, str(out_dir_p / f"{prefix}_infrastructure.shp"))
            else:
                log.info("  No infrastructure detected.")

        log.info(f"✓ Done → {out_dir_p}")

    # ----------------------------------------------------------- Stage 2A
    def _classify_rooftops(self, img_rgb, bld_shp_path, transform, building_polygons=None) -> Dict[int, str]:
        import geopandas as gpd

        gdf = building_polygons if building_polygons is not None else gpd.read_file(bld_shp_path)
        if len(gdf) == 0:
            return {}

        cfg = CFG.STAGE2A
        class_names = [str(x) for x in cfg["class_names"]]
        thresholds = dict(cfg.get("stage2a_conf_thresh") or {})
        min_crop = int(cfg.get("min_crop_px", 16))
        crop_sz = int(cfg["crop_size"])
        contrast_mode = str(cfg.get("crop_contrast_mode", "luminance"))
        H_img, W_img = img_rgb.shape[:2]
        inv_transform = ~transform
        batch_size = 64

        preds: Dict[int, str] = {}
        batch_inputs: list = []
        batch_idx: list = []

        def flush():
            if not batch_inputs:
                return
            x = torch.stack(batch_inputs).to(self.device)
            with torch.no_grad():
                probs = self.clf.predict_proba(x).cpu().numpy()
            for k, idx in enumerate(batch_idx):
                cid = int(probs[k].argmax())
                name = class_names[cid]
                preds[idx] = name if float(probs[k, cid]) >= float(thresholds.get(name, 0.0)) else "Other"
            batch_inputs.clear()
            batch_idx.clear()

        geoms = gdf.geometry.values
        index = gdf.index.to_numpy()
        for k in tqdm(range(len(geoms)), desc="  roofs"):
            idx = index[k]
            geom = geoms[k]
            if geom is None or geom.is_empty:
                preds[idx] = "Other"
                continue

            gx1, gy1, gx2, gy2 = geom.bounds
            px1, py1 = inv_transform * (gx1, gy1)
            px2, py2 = inv_transform * (gx2, gy2)
            x1, x2 = sorted((int(px1), int(px2)))
            y1, y2 = sorted((int(py1), int(py2)))
            x1c, y1c, x2c, y2c = max(0, x1), max(0, y1), min(W_img, x2), min(H_img, y2)
            # Same minimum footprint used when the training crops were extracted.
            if (x2c - x1c) < min_crop or (y2c - y1c) < min_crop:
                preds[idx] = "Other"
                continue

            # Identical preprocessing to training: tight bbox -> INTER_AREA resize
            # -> per-crop contrast stretch -> val transforms.
            crop = img_rgb[y1c:y2c, x1c:x2c]
            crop = cv2.resize(crop, (crop_sz, crop_sz), interpolation=cv2.INTER_AREA)
            crop = stretch_crop_contrast(crop, mode=contrast_mode)
            batch_inputs.append(self.clf_tf(image=crop)["image"])
            batch_idx.append(idx)
            if len(batch_inputs) >= batch_size:
                flush()
        flush()
        return preds

    # ----------------------------------------------------------- Stage 2B
    def _detect(self, img_rgb) -> List[dict]:
        cfg = CFG.STAGE2B
        H, W = img_rgb.shape[:2]
        tile = int(cfg["img_size"])
        overlap = min(int(cfg.get("overlap", 256)), tile // 2)
        stride = max(1, tile - overlap)
        rows = _tile_starts(H, tile, stride)
        cols = _tile_starts(W, tile, stride)
        dets: List[dict] = []
        batch_size = max(1, int(cfg.get("inference_batch_size", 8)))

        def _flush(batch):
            # batch: list of (r, c, r2, c2, bgr_patch); one forward pass for the whole batch
            for (r, c, r2, c2, _), tile_dets in zip(batch, self.detector.predict_batch([b[4] for b in batch])):
                tile_h, tile_w = r2 - r, c2 - c
                for d in tile_dets:
                    x1, y1, x2, y2 = d["bbox_xyxy"]
                    # A box touching a tile border that is NOT the raster border may be
                    # a clipped fragment of an object that a neighbouring tile sees whole.
                    d["touches_tile_edge"] = bool(
                        (c > 0 and x1 <= _EDGE_MARGIN_PX)
                        or (r > 0 and y1 <= _EDGE_MARGIN_PX)
                        or (c2 < W and x2 >= tile_w - _EDGE_MARGIN_PX)
                        or (r2 < H and y2 >= tile_h - _EDGE_MARGIN_PX)
                    )
                    d["bbox_xyxy"] = [x1 + c, y1 + r, x2 + c, y2 + r]
                    if "obb_xywhr" in d:
                        cx, cy, w, h, ang = d["obb_xywhr"]
                        d["obb_xywhr"] = [cx + c, cy + r, w, h, ang]
                    dets.append(d)

        batch: list = []
        for r in tqdm(rows, desc="  det tiles"):
            for c in cols:
                r2, c2 = min(r + tile, H), min(c + tile, W)
                patch = img_rgb[r:r2, c:c2]
                if patch.size == 0:
                    continue
                batch.append((r, c, r2, c2, cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)))
                if len(batch) >= batch_size:
                    _flush(batch)
                    batch = []
        if batch:
            _flush(batch)

        # Objects seen by several overlapping tiles are reported once.
        return merge_detections(
            dets,
            iou_thresh=float(cfg.get("iou_thresh", 0.6)),
            agnostic=bool(cfg.get("agnostic_nms", False)),
        )
