"""Fine-tune YOLOv8 (COCO-pretrained, transfer learning) on data/detection.

    python training/train_yolo.py                    # yolov8s, 100 epochs
    python training/train_yolo.py --model yolov8n.pt --epochs 50 --batch 8

Output: weights/yolov8_plate.pt  (+ full training run in runs/yolo/)
An RTX 4060 (8 GB) trains yolov8s at 640 px with batch 16 in roughly 1-2 min per 1000 images per epoch.
"""
import argparse
import shutil

from common import DET_DIR, ROOT, WEIGHTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt", help="starting checkpoint (transfer learning)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20, help="early stopping")
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: auto)")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = DET_DIR / "data.yaml"
    if not data.exists():
        raise SystemExit("Run training/prepare_data.py first.")

    model = YOLO(args.model)
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=args.patience,
        device=args.device, project=str(ROOT / "runs" / "yolo"), name="train", exist_ok=True,
        # augmentation: strong brightness variation for low-light robustness (Extension 2),
        # no left-right flip (it mirrors the plate characters)
        hsv_v=0.6, hsv_s=0.6, fliplr=0.0, degrees=5, scale=0.5, mosaic=1.0, mixup=0.1,
    )
    best = ROOT / "runs" / "yolo" / "train" / "weights" / "best.pt"
    WEIGHTS.mkdir(exist_ok=True)
    shutil.copy2(best, WEIGHTS / "yolov8_plate.pt")

    metrics = YOLO(str(best)).val(data=str(data), split="test", imgsz=args.imgsz, verbose=False)
    print(f"\nTEST  mAP@0.5={metrics.box.map50:.3f}  P={metrics.box.mp:.3f}  R={metrics.box.mr:.3f}")
    print(f"Saved {WEIGHTS / 'yolov8_plate.pt'}")


if __name__ == "__main__":
    main()
