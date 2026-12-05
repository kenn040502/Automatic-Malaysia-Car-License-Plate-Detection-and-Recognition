"""Fine-tune SSD300-VGG16 (COCO-pretrained) on data/detection with plain PyTorch.

    python training/train_ssd.py --epochs 60

Output: weights/ssd_plate.pth (state_dict, best validation mAP@0.5 for plates).

Improvements over legacy/SSD:
  * the classification head is really replaced (the legacy code kept the 91-class COCO head),
  * images are fed in [0, 1] and normalised once (torchvision does it internally),
  * augmentation: photometric jitter, simulated night shots, random crop-zoom; no horizontal flip,
  * validation mAP after every epoch picks the best checkpoint, cosine LR schedule, AMP on GPU.
"""
import argparse
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import WEIGHTS, average_precision, match_detections, read_labels, split_images
from alpr.detectors import build_ssd
from alpr.enhance import darken


class DetDataset(Dataset):
    def __init__(self, split, train):
        self.images, self.train = split_images(split), train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = cv2.imread(str(self.images[i]))
        h, w = img.shape[:2]
        boxes = np.array([b[1:] for b in read_labels(self.images[i], w, h)], dtype=np.float32).reshape(-1, 4)
        labels = np.array([b[0] + 1 for b in read_labels(self.images[i], w, h)], dtype=np.int64)  # 0 = background

        if self.train:
            if random.random() < 0.5:  # random crop-zoom that keeps every box
                x0 = random.uniform(0, boxes[:, 0].min() if len(boxes) else w * 0.2)
                y0 = random.uniform(0, boxes[:, 1].min() if len(boxes) else h * 0.2)
                x1 = random.uniform(boxes[:, 2].max() if len(boxes) else w * 0.8, w)
                y1 = random.uniform(boxes[:, 3].max() if len(boxes) else h * 0.8, h)
                img = img[int(y0):int(y1), int(x0):int(x1)]
                boxes -= [int(x0), int(y0), int(x0), int(y0)]
                ch, cw = img.shape[:2]
                boxes = np.clip(boxes, 0, [cw, ch, cw, ch]).astype(np.float32)
            if random.random() < 0.25:
                img = darken(img)
            else:
                img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-25, 25))

        rgb = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)
        return rgb, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels)}


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def evaluate(model, loader, device, conf=0.05):
    """mAP@0.5 per class on a split, using the same metric code as training/evaluate.py."""
    model.eval()
    matches, n_gt = {1: [], 2: []}, {1: 0, 2: 0}
    for imgs, targets in loader:
        preds = model([i.to(device) for i in imgs])
        for p, t in zip(preds, targets):
            for c in (1, 2):
                gts = t["boxes"][t["labels"] == c].tolist()
                keep = (p["labels"] == c) & (p["scores"] >= conf)
                pr = list(zip(p["scores"][keep].tolist(), p["boxes"][keep].tolist()))
                m, _ = match_detections(pr, gts)
                matches[c] += m
                n_gt[c] += len(gts)
    return {c: average_precision(matches[c], n_gt[c])[0] for c in (1, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl = DataLoader(DetDataset("train", True), args.batch, shuffle=True, collate_fn=collate,
                          num_workers=args.workers, persistent_workers=args.workers > 0)
    val_dl = DataLoader(DetDataset("val", False), args.batch, collate_fn=collate, num_workers=args.workers)
    if not len(train_dl.dataset):
        raise SystemExit("Run training/prepare_data.py first.")

    model = build_ssd(pretrained=True).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl),
                                                pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best = -1.0
    WEIGHTS.mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for imgs, targets in tqdm(train_dl, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False):
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                losses = model(imgs, targets)
                loss = sum(losses.values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        ap50 = evaluate(model, val_dl, device)
        score = ap50[2]  # plates matter most
        print(f"epoch {epoch + 1:3d}  loss {total / len(train_dl):.3f}  val AP50 car {ap50[1]:.3f} plate {ap50[2]:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), WEIGHTS / "ssd_plate.pth")
    print(f"Best val plate AP50 {best:.3f} -> {WEIGHTS / 'ssd_plate.pth'}")


if __name__ == "__main__":
    main()
