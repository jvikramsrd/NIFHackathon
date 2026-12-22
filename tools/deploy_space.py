#!/usr/bin/env python
"""Create or update a free Hugging Face ZeroGPU Space running app.py.

Log in first (``hf auth login``) or set HF_TOKEN. Then:

    python tools/deploy_space.py --space <user>/geo-intel --model-repo <user>/geo-intel-weights

``--dry-run`` only assembles the Space folder and lists it (nothing is uploaded).
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "app.py",
    "config.py",
    "models.py",
    "data/__init__.py",
    "data/dataset.py",
    "inference/__init__.py",
    "inference/pipeline.py",
    "deploy/*.py",
    "utils/*.py",
]
SPACE_README = """---
title: Geo-Intel
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12.12"
app_file: app.py
---

Buildings, roads and water from aerial / drone orthophotos (GeoTIFF upload).
"""


def assemble(folder: Path) -> list:
    """Copy exactly what the app needs into ``folder``; returns the relative paths."""
    for pattern in FILES:
        matches = sorted(ROOT.glob(pattern))
        if not matches:
            raise SystemExit(f"missing file for pattern {pattern!r}")
        for source in matches:
            target = folder / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    deps = (ROOT / "requirements-deploy.txt").read_text()
    (folder / "requirements.txt").write_text("torch>=2.8.0\ntorchvision\n" + deps)
    (folder / "packages.txt").write_text("libgl1\nlibglib2.0-0\n")
    (folder / "README.md").write_text(SPACE_README)
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", help="<user>/<space-name>")
    ap.add_argument("--model-repo", help="<user>/<model-repo> holding the trained weights")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        files = assemble(Path(tmp))
        if args.dry_run:
            print("\n".join(files))
            return 0
        if not args.space:
            ap.error("--space is required unless --dry-run is given")

        from huggingface_hub import HfApi

        api = HfApi()
        if not api.repo_exists(args.space, repo_type="space"):
            try:
                # Free accounts can only create Gradio Spaces on ZeroGPU hardware.
                api.create_repo(args.space, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g")
            except Exception as exc:
                print(
                    f"Could not create the Space automatically: {exc}\n"
                    "Create it at https://huggingface.co/new-space (SDK: Gradio, hardware: ZeroGPU), "
                    "then run this command again.",
                    file=sys.stderr,
                )
                return 1
        api.upload_folder(repo_id=args.space, repo_type="space", folder_path=tmp)
        if args.model_repo:
            api.add_space_variable(args.space, "GEOINTEL_MODEL_REPO", args.model_repo)
    print(f"Done: https://huggingface.co/spaces/{args.space}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
