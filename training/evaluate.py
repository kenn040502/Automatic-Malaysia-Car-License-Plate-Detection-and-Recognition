"""Compare all models on the held-out test split and write the results.

    python training/evaluate.py

1. Detection (every detector with weights): plate & car AP@0.5, precision / recall at the app's
   default confidence (0.35), mean IoU of matched plates, ms per image.
2. OCR (every engine, on verified test crops): exact plate accuracy, character accuracy, CER,
   accuracy gain from plate-format correction (Extension 1), ms per plate.
3. Low light (Extension 2): the test images are darkened (simulated night) and the full
   pipeline (best detector + best OCR) is run with enhancement Off vs Always.

Writes weights/metrics.json (shown in the web app's Models tab) and training/results.md.
"""
import argparse
import csv
import json
import time
from collections import defaultdict

import cv2
import numpy as np

from common import OCR_DIR, ROOT, WEIGHTS, average_precision, iou, levenshtein, match_detections, read_labels, split_images
from alpr import enhance, weights
from alpr.detectors import DETECTORS
from alpr.ocr import OCR_ENGINES
from alpr.plate_rules import clean, correct

APP_CONF = 0.35


def eval_detector(fn, images):
    matches, n_gt, ious, times = defaultdict(list), defaultdict(int), [], []
    at_thr = defaultdict(lambda: [0, 0])  # class -> [tp, fp] at APP_CONF
    for p in images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_labels(p, w, h)
        t0 = time.perf_counter()
        dets = fn(img, 0.05)
        times.append(time.perf_counter() - t0)
        for c, name in ((0, "car"), (1, "plate")):
            gts = [b[1:] for b in gt if b[0] == c]
            preds = [(d.score, (d.x1, d.y1, d.x2, d.y2)) for d in dets if (d.label == "plate") == (c == 1)]
            m, matched = match_detections(preds, gts)
            matches[name] += m
            n_gt[name] += len(gts)
            if name == "plate":
                ious += [v for s, tp, v in m if tp and s >= APP_CONF]
            for s, tp, _ in m:
                if s >= APP_CONF:
                    at_thr[name][0 if tp else 1] += 1
    out = {}
    for name in ("plate", "car"):
        ap, _, _ = average_precision(matches[name], n_gt[name])
        tp, fp = at_thr[name]
        out[name] = {"ap50": ap, "precision": tp / max(tp + fp, 1), "recall": tp / max(n_gt[name], 1), "n_gt": n_gt[name]}
    plate = out["plate"]
    return {"map50": plate["ap50"], "precision": plate["precision"], "recall": plate["recall"],
            "iou": float(np.mean(ious)) if ious else 0.0, "ms": 1000 * float(np.median(times)),
            "car_ap50": out["car"]["ap50"], "n_plates": plate["n_gt"]}


def test_crops():
    with open(OCR_DIR / "labels.csv", newline="", encoding="utf-8") as f:
        return [(r["file"], r["text"]) for r in csv.DictReader(f)
                if r["split"] == "test" and r["verified"] == "1" and r["text"]]


def eval_ocr(fn, rows):
    exact = exact_raw = edits = chars = 0
    times = []
    for f, truth in rows:
        crop = cv2.cvtColor(cv2.imread(str(OCR_DIR / "crops" / f)), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        raw = clean(fn(crop))
        times.append(time.perf_counter() - t0)
        pred = correct(raw)
        exact += pred == truth
        exact_raw += raw == truth
        edits += levenshtein(pred, truth)
        chars += len(truth)
    n = max(len(rows), 1)
    return {"plate_acc": exact / n, "plate_acc_no_correction": exact_raw / n, "char_acc": max(0.0, 1 - edits / max(chars, 1)),
            "cer": edits / max(chars, 1), "ms": 1000 * float(np.median(times)) if times else 0.0, "n": len(rows)}


def eval_low_light(det_fn, ocr_fn, images, texts):
    """End-to-end on darkened test images: fraction of labelled plates found AND read exactly."""
    rng = np.random.RandomState(0)
    res = {}
    for mode in ("Off", "Always"):
        found = read = total = 0
        rng.seed(0)
        for p in images:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gts = [(k, b[1:]) for k, b in enumerate(read_labels(p, w, h)) if b[0] == 1]
            dark = enhance.darken(img, rng)
            frame, _ = enhance.apply(dark, mode)
            dets = [d for d in det_fn(frame, APP_CONF) if d.label == "plate"]
            for k, box in gts:
                truth = texts.get(f"{p.stem}__{k}.jpg")
                if not truth:
                    continue
                total += 1
                best = max(dets, key=lambda d: iou((d.x1, d.y1, d.x2, d.y2), box), default=None)
                if best is None or iou((best.x1, best.y1, best.x2, best.y2), box) < 0.5:
                    continue
                found += 1
                crop = cv2.cvtColor(frame[best.y1:best.y2, best.x1:best.x2], cv2.COLOR_BGR2RGB)
                read += correct(ocr_fn(crop)) == truth
        res[mode] = {"detected": found / max(total, 1), "read": read / max(total, 1), "n": total}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=0, help="limit test images (0 = all)")
    ap.add_argument("--skip-pretrained", action="store_true")
    args = ap.parse_args()

    images = split_images("test")
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        raise SystemExit("No test images. Run training/prepare_data.py first.")
    skip = {"pretrained"} if args.skip_pretrained else set()

    metrics = {"detection": {}, "ocr": {}}
    for name, (key, fn) in DETECTORS.items():
        if key in skip or not weights.available(key):
            continue
        print(f"detection: {name} on {len(images)} images ...")
        metrics["detection"][name] = eval_detector(fn, images)

    rows = test_crops() if (OCR_DIR / "labels.csv").exists() else []
    for name, (key, fn) in OCR_ENGINES.items():
        if key in skip or not weights.available(key) or not rows:
            continue
        print(f"ocr: {name} on {len(rows)} crops ...")
        metrics["ocr"][name] = eval_ocr(fn, rows)

    if metrics["detection"] and metrics["ocr"]:
        best_det = max(metrics["detection"], key=lambda k: metrics["detection"][k]["map50"])
        best_ocr = max(metrics["ocr"], key=lambda k: metrics["ocr"][k]["plate_acc"])
        print(f"low light: {best_det} + {best_ocr} ...")
        metrics["low_light"] = {"pipeline": f"{best_det} + {best_ocr}",
                                **eval_low_light(DETECTORS[best_det][1], OCR_ENGINES[best_ocr][1], images,
                                                 dict(rows))}

    WEIGHTS.mkdir(exist_ok=True)
    (WEIGHTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    md = ["# Test-set results", "", f"{len(images)} test images, {len(rows)} verified test plate crops.", "",
          "## Detection", "", "| Detector | Plate mAP@0.5 | Precision | Recall | Mean IoU | Car AP@0.5 | ms/img |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['map50']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['iou']:.3f} | "
           f"{v['car_ap50']:.3f} | {v['ms']:.0f} |" for k, v in metrics["detection"].items()]
    md += ["", f"Precision / recall at confidence {APP_CONF}.", "", "## OCR", "",
           "| OCR | Plate accuracy | (without correction) | Char accuracy | CER | ms/plate |", "|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['plate_acc']:.1%} | {v['plate_acc_no_correction']:.1%} | {v['char_acc']:.1%} | "
           f"{v['cer']:.3f} | {v['ms']:.0f} |" for k, v in metrics["ocr"].items()]
    if "low_light" in metrics:
        ll = metrics["low_light"]
        md += ["", "## Low light (simulated night, Extension 2)", "", f"Pipeline: {ll['pipeline']}", "",
               "| Enhancement | Plates detected | Plates read exactly |", "|---|---|---|",
               f"| Off | {ll['Off']['detected']:.1%} | {ll['Off']['read']:.1%} |",
               f"| On | {ll['Always']['detected']:.1%} | {ll['Always']['read']:.1%} |"]
    (ROOT / "training" / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
