"""Cut every ground-truth plate out of data/detection and pre-label its text.

    python training/make_ocr_crops.py

Writes data/ocr/crops/*.jpg and data/ocr/labels.csv with columns
    file, split, text, verified
`text` starts as a guess from the pretrained plate OCR (+ plate-format correction) and `verified` = 0.
Review the guesses with `python training/label_tool.py` before training the OCR models:
the OCR models can only be as accurate as these labels.
Crops keep the split of their source image, so OCR train/test never share a photo.
Re-running keeps labels you already verified.
"""
import argparse
import csv

import cv2
from tqdm import tqdm

from common import OCR_DIR, read_labels, split_images
from alpr.ocr import ocr_pretrained
from alpr.plate_rules import correct

PAD = 0.06  # extra margin around each plate box (fraction of box size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-width", type=int, default=24, help="skip plates narrower than this (pixels)")
    ap.add_argument("--no-guess", action="store_true", help="leave text empty instead of auto-labelling")
    args = ap.parse_args()

    crops_dir = OCR_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    labels_csv = OCR_DIR / "labels.csv"
    old = {}
    if labels_csv.exists():
        with open(labels_csv, newline="", encoding="utf-8") as f:
            old = {r["file"]: r for r in csv.DictReader(f)}

    rows = []
    for split in ("train", "val", "test"):
        for img_path in tqdm(split_images(split), desc=split):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for k, (c, x1, y1, x2, y2) in enumerate(read_labels(img_path, w, h)):
                if c != 1 or x2 - x1 < args.min_width:
                    continue
                px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
                crop = img[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))]
                if crop.size == 0:
                    continue
                name = f"{img_path.stem}__{k}.jpg"
                cv2.imwrite(str(crops_dir / name), crop)
                if name in old and old[name].get("verified") in ("1", "skip"):  # keep reviewed labels
                    rows.append({**old[name], "split": split})
                    continue
                guess = "" if args.no_guess else correct(ocr_pretrained(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                rows.append({"file": name, "split": split, "text": guess, "verified": "0"})

    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "split", "text", "verified"])
        wr.writeheader()
        wr.writerows(rows)
    done = sum(r["verified"] == "1" for r in rows)
    print(f"{len(rows)} plate crops -> {labels_csv}  ({done} already verified, {len(rows) - done} to review)")
    print("Next: python training/label_tool.py")


if __name__ == "__main__":
    main()
