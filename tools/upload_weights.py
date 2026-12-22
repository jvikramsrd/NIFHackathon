#!/usr/bin/env python
"""Upload trained checkpoints to a (free) Hugging Face model repo used by the web app.

    python tools/upload_weights.py --repo <user>/geo-intel-weights [--private]

Log in first (``hf auth login``) or set HF_TOKEN. A private repo also needs HF_TOKEN set as a
secret on the Space.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="<user>/<model-repo>")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    from deploy.weights import weight_files

    present = [(local, name) for local, name in weight_files().values() if Path(local).exists()]
    if not present:
        print("No trained checkpoints found in checkpoints/ - train a model first.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    for local, name in present:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=name, repo_id=args.repo)
        print(f"uploaded {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
