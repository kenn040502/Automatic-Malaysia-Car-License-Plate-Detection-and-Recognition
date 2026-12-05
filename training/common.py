"""Shared helpers for the training / evaluation scripts: paths, label I/O and detection metrics."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make `alpr` importable when running `python training/xxx.py`

DATA = Path(os.environ.get("ALPR_DATA", ROOT / "data"))
DET_DIR = DATA / "detection"       # written by prepare_data.py (YOLO format)
OCR_DIR = DATA / "ocr"             # written by make_ocr_crops.py
WEIGHTS = Path(os.environ.get("WEIGHTS_DIR", ROOT / "weights"))  # same env var as alpr.weights
CLASSES = ("car", "plate")         # class ids 0, 1  (SSD uses 1, 2 with 0 = background)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def split_images(split: str):
    return sorted(p for p in (DET_DIR / split / "images").glob("*") if p.suffix.lower() in IMG_EXT)


def label_path(img_path: Path) -> Path:
    return img_path.parent.parent / "labels" / (img_path.stem + ".txt")


def read_labels(img_path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    """YOLO txt -> [(class_id, x1, y1, x2, y2)] in pixels."""
    out = []
    lp = label_path(img_path)
    if not lp.exists():
        return out
    for line in lp.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


# ---------------------------------------------------------------- metrics
def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(preds, gts, thr=0.5):
    """Greedy matching of predictions (sorted by score) to ground truth for ONE image and ONE class.

    preds: [(score, box)], gts: [box]. Returns [(score, is_true_positive, iou)] and the IoUs of matches.
    """
    used, results, ious = set(), [], []
    for score, box in sorted(preds, key=lambda p: -p[0]):
        best, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if j not in used:
                v = iou(box, g)
                if v > best:
                    best, best_j = v, j
        if best >= thr:
            used.add(best_j)
            results.append((score, True, best))
            ious.append(best)
        else:
            results.append((score, False, best))
    return results, ious


def average_precision(matches, n_gt: int) -> tuple[float, float, float]:
    """VOC-style all-point AP from [(score, tp, iou)] over the whole set. Returns (AP, precision, recall)
    where precision/recall are taken at the operating point of the given score threshold (all matches)."""
    if n_gt == 0:
        return 0.0, 0.0, 0.0
    if not matches:
        return 0.0, 0.0, 0.0
    matches = sorted(matches, key=lambda m: -m[0])
    tp = np.cumsum([m[1] for m in matches])
    fp = np.cumsum([not m[1] for m in matches])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    # precision envelope, integrate over recall
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, float(precision[-1]), float(recall[-1])


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
