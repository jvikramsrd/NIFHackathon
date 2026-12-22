"""Geo-Intel web app (Gradio): upload a GeoTIFF, get buildings / roads / water as vector files.

Runs the same code locally (``python app.py``), in Docker, or on a free Hugging Face ZeroGPU
Space. See DEPLOY.md.
"""
import logging
import os

try:  # Hugging Face ZeroGPU: must be imported before anything initialises CUDA
    import spaces
except ImportError:
    spaces = None

import gradio as gr

from deploy.service import InputError, max_megapixels, run_job
from deploy.weights import REPO_ENV, resolve_weights

log = logging.getLogger("geointel.app")

GPU_SECONDS = int(os.environ.get("GEOINTEL_GPU_SECONDS", "90"))  # ZeroGPU time per request
MAX_UPLOAD = os.environ.get("GEOINTEL_MAX_UPLOAD", "500mb")  # streamed to disk, not held in RAM


def load_pipeline():
    """``(pipeline or None, status message)``. A random-weight model is never served."""
    try:
        weights = resolve_weights()
        if weights["stage1"] is None:
            return None, (
                "No trained segmentation model yet. Put it in checkpoints/ or set "
                f"{REPO_ENV} to your Hugging Face model repo (see DEPLOY.md)."
            )
        from inference.pipeline import GeoIntelPipeline

        pipe = GeoIntelPipeline(
            str(weights["stage1"]),
            str(weights["stage2a"]) if weights["stage2a"] else None,
            str(weights["stage2b"]) if weights["stage2b"] else None,
        )
        extras = [n for n, k in (("roof type", "stage2a"), ("infrastructure", "stage2b")) if weights[k]]
        return pipe, "Model loaded: buildings, roads, water" + "".join(f", {e}" for e in extras)
    except Exception as exc:  # show a status instead of a crash loop
        log.exception("model load failed")
        return None, f"The model could not be loaded ({type(exc).__name__}). See the server log."


# Loaded at import time: ZeroGPU expects models to be placed on the GPU at module level.
PIPELINE, STATUS = load_pipeline()


def _infer(raster: str, out_dir: str) -> dict:
    return PIPELINE.run(raster, out_dir)


if spaces is not None:
    _infer = spaces.GPU(duration=GPU_SECONDS)(_infer)


def process(upload):
    if PIPELINE is None:
        raise gr.Error(STATUS)
    if not upload:
        raise gr.Error("Upload a GeoTIFF first.")
    try:
        return run_job(_infer, upload)
    except InputError as exc:
        raise gr.Error(str(exc)) from exc


def build_ui() -> "gr.Blocks":
    with gr.Blocks(title="Geo-Intel", delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# Geo-Intel\nBuildings, roads and water from aerial or drone orthophotos.\n\n"
            f"**Status:** {STATUS}\n\nImages over {max_megapixels():g} megapixels are downsampled "
            f"automatically. Upload limit: {MAX_UPLOAD}. For large orthomosaics, shrink them on your "
            "computer first (much faster to upload) with "
            "[compress_geotiff.py](https://github.com/jvikramsrd/NIFHackathon/blob/"
            "fix/review-fixes-and-consolidation/tools/compress_geotiff.py).\n\n"
            "Results are model predictions and need checking before real use."
        )
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="GeoTIFF", file_types=[".tif", ".tiff"], type="filepath")
                button = gr.Button("Extract features", variant="primary", interactive=PIPELINE is not None)
            with gr.Column():
                preview = gr.Image(label="Preview (red: buildings, grey: roads, blue: water)")
                summary = gr.Markdown()  # detection counter first, then class shares and files
                archive = gr.File(label="Download (shapefiles, GeoJSON, mask, counts)")
        button.click(process, inputs=upload, outputs=[preview, archive, summary])
    return demo


demo = build_ui()
demo.queue(max_size=8, default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(max_file_size=MAX_UPLOAD)
