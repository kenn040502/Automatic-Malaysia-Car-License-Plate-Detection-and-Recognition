"""Locate trained weight files.

Weights are looked up in this order:
1. ``<repo>/weights/<name>`` (or the folder in the ``WEIGHTS_DIR`` env var)
2. A Hugging Face Hub model repo named in the ``WEIGHTS_REPO`` env var
   (e.g. ``your-user/malaysia-alpr-weights``), downloaded on first use.

Keeping weights in a separate Hub repo keeps large binaries out of GitHub.
"""
import os
from pathlib import Path

WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", Path(__file__).resolve().parent.parent / "weights"))
WEIGHTS_REPO = os.environ.get("WEIGHTS_REPO", "").strip()

# key -> file (or folder) name, as written by the scripts in training/
FILES = {
    "yolo": "yolov8_plate.pt",
    "ssd": "ssd_plate.pth",
    "crnn": "crnn_plate.pth",
    "trocr": "trocr_plate",  # folder from save_pretrained()
}
ALWAYS_AVAILABLE = {"pretrained"}  # public models that download themselves


class MissingWeights(FileNotFoundError):
    pass


def resolve(key: str) -> Path:
    name = FILES[key]
    local = WEIGHTS_DIR / name
    if local.exists():
        return local

    if WEIGHTS_REPO:
        from huggingface_hub import hf_hub_download, snapshot_download

        try:
            if key == "trocr":
                path = Path(snapshot_download(WEIGHTS_REPO, allow_patterns=[f"{name}/*"])) / name
            else:
                path = Path(hf_hub_download(WEIGHTS_REPO, name))
            if path.exists():
                return path
        except Exception as e:  # not in the repo, no network, ...
            raise MissingWeights(f"Could not download '{name}' from {WEIGHTS_REPO}: {e}") from e

    raise MissingWeights(
        f"Weights for '{key}' not found. Put '{name}' in {WEIGHTS_DIR} "
        f"or set WEIGHTS_REPO to a Hugging Face repo that contains it.")


_repo_files = None


def _in_repo(name: str) -> bool:
    global _repo_files
    if _repo_files is None:
        try:
            from huggingface_hub import list_repo_files

            _repo_files = set(list_repo_files(WEIGHTS_REPO))
        except Exception:
            _repo_files = set()
    return name in _repo_files or any(f.startswith(name + "/") for f in _repo_files)


def load_metrics() -> dict:
    """Test-set results written by training/evaluate.py (local file, else from WEIGHTS_REPO)."""
    import json

    path = WEIGHTS_DIR / "metrics.json"
    if not path.exists() and WEIGHTS_REPO:
        try:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(WEIGHTS_REPO, "metrics.json"))
        except Exception:
            return {}
    return json.loads(path.read_text()) if path.exists() else {}


def available(key: str) -> bool:
    if key in ALWAYS_AVAILABLE:
        return True
    if key == "tesseract":
        from .ocr import tesseract_available

        return tesseract_available()
    if (WEIGHTS_DIR / FILES[key]).exists():
        return True
    return bool(WEIGHTS_REPO) and _in_repo(FILES[key])
