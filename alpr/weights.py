"""Locate trained weight files.

Weights are looked up in this order:
1. ``<repo>/weights/<name>`` (or the folder in the ``WEIGHTS_DIR`` env var) - after training locally.
2. A download cache (``~/.cache/malaysia-alpr``, or ``WEIGHTS_CACHE``).
3. The GitHub release in ``WEIGHTS_URL`` (default: this repo's ``weights-v1`` release), downloaded on
   first use. GitHub Releases hold files up to 2 GB, so the 250 MB TrOCR model stays out of git.

Release assets are single files; the TrOCR folder is uploaded as ``trocr_plate.zip``
(``python training/pack_weights.py`` builds the files to upload).
"""
import json
import os
import shutil
import zipfile
from functools import lru_cache
from pathlib import Path

WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", Path(__file__).resolve().parent.parent / "weights"))
WEIGHTS_URL = os.environ.get(
    "WEIGHTS_URL",
    "https://github.com/kenn040502/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition"
    "/releases/download/weights-v1").strip().rstrip("/")
CACHE_DIR = Path(os.environ.get("WEIGHTS_CACHE", Path.home() / ".cache" / "malaysia-alpr"))

# key -> file (or folder) name, as written by the scripts in training/
FILES = {
    "yolo": "yolov8_plate.pt",
    "ssd": "ssd_plate.pth",
    "crnn": "crnn_plate.pth",
    "trocr": "trocr_plate",  # folder from save_pretrained(); released as trocr_plate.zip
}
ALWAYS_AVAILABLE = {"pretrained"}  # public models that download themselves


class MissingWeights(FileNotFoundError):
    pass


def asset_name(key: str) -> str:
    """File name of the weights in the GitHub release."""
    return FILES[key] + ".zip" if key == "trocr" else FILES[key]


def _download(asset: str, dest: Path) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(f"{WEIGHTS_URL}/{asset}", stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)  # only a complete download gets the real name


def resolve(key: str) -> Path:
    name = FILES[key]
    for folder in (WEIGHTS_DIR, CACHE_DIR):
        if (folder / name).exists():
            return folder / name
    if not WEIGHTS_URL:
        raise MissingWeights(f"Weights for '{key}' not found in {WEIGHTS_DIR} and WEIGHTS_URL is empty.")

    asset = asset_name(key)
    try:
        _download(asset, CACHE_DIR / asset)
        if asset.endswith(".zip"):
            tmp = CACHE_DIR / (name + ".extracting")
            shutil.rmtree(tmp, ignore_errors=True)
            with zipfile.ZipFile(CACHE_DIR / asset) as z:
                z.extractall(tmp)
            inner = tmp / name if (tmp / name).is_dir() else tmp  # zip with or without the top folder
            inner.replace(CACHE_DIR / name)
            shutil.rmtree(tmp, ignore_errors=True)
            (CACHE_DIR / asset).unlink()
    except Exception as e:  # not in the release, no network, ...
        raise MissingWeights(f"Could not download '{asset}' from {WEIGHTS_URL}: {e}") from e
    return CACHE_DIR / name


@lru_cache(maxsize=None)
def _released(asset: str) -> bool:
    """Whether the release has this file (HEAD request, follows GitHub's redirect to the file host)."""
    if not WEIGHTS_URL:
        return False
    try:
        import requests

        return requests.head(f"{WEIGHTS_URL}/{asset}", allow_redirects=True, timeout=15).ok
    except Exception:
        return False


def load_metrics() -> dict:
    """Test-set results written by training/evaluate.py (local file, else metrics.json from the release)."""
    for path in (WEIGHTS_DIR / "metrics.json", CACHE_DIR / "metrics.json"):
        if path.exists():
            return json.loads(path.read_text())
    if WEIGHTS_URL:
        try:
            _download("metrics.json", CACHE_DIR / "metrics.json")
            return json.loads((CACHE_DIR / "metrics.json").read_text())
        except Exception:
            pass
    return {}


def available(key: str) -> bool:
    if key in ALWAYS_AVAILABLE:
        return True
    if key == "tesseract":
        from .ocr import tesseract_available

        return tesseract_available()
    if any((folder / FILES[key]).exists() for folder in (WEIGHTS_DIR, CACHE_DIR)):
        return True
    return _released(asset_name(key))
