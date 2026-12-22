"""Hugging Face Space loader: fetches the pinned project source from GitHub and runs its app."""
import importlib
import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

try:  # ZeroGPU: must be imported before anything initialises CUDA
    import spaces  # noqa: F401
except ImportError:
    pass

COMMIT = "46215c9cb44d9ae806cff56925ded735d2c2be11"
SOURCE = Path(__file__).resolve().parent / f"NIFHackathon-{COMMIT}"

# Models load at startup: restart the Space after publishing new weights.
os.environ.setdefault(
    "GEOINTEL_WEIGHTS_URL", "https://github.com/jvikramsrd/NIFHackathon/releases/download/weights-v1"
)

if not (SOURCE / "app.py").exists():
    url = f"https://codeload.github.com/jvikramsrd/NIFHackathon/tar.gz/{COMMIT}"
    with urllib.request.urlopen(url, timeout=300) as response:
        with tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz") as archive:
            archive.extractall(SOURCE.parent, filter="data")

sys.path.insert(0, str(SOURCE))
os.chdir(SOURCE)
project = importlib.import_module("app")  # the project's app.py (this file runs as __main__)
demo = project.demo
demo.launch(max_file_size=project.MAX_UPLOAD)
