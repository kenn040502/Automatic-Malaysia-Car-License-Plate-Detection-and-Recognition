"""Train the CRNN plate reader (CNN + BiLSTM + CTC) on the verified crops in data/ocr.

    python training/train_crnn.py            # ~200 epochs, ~45 min on an RTX 4060

Output: weights/crnn_plate.pth (best validation plate accuracy).
CTC models sit on a loss plateau (~2.6, 0 % plates) for a long time before they start reading; with the
pretrained ResNet-18 backbone on ~700 plates that lasts ~65 epochs, so do not stop training early.
Only crops with verified = 1 in data/ocr/labels.csv are used (see training/label_tool.py).
Augmentation: small rotation/shear and crop jitter (imperfect detector boxes), blur, brightness/contrast,
simulated night shots and JPEG-like noise.
"""
import argparse
import csv
import math
import random

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)  # OpenCV threads inside DataLoader workers crash on Windows ("Unknown C++ exception")

from common import OCR_DIR, WEIGHTS, levenshtein
from alpr.enhance import darken
from alpr.ocr import ALPHABET, CRNN, crnn_preprocess, ctc_decode


def load_rows(split):
    with open(OCR_DIR / "labels.csv", newline="", encoding="utf-8") as f:
        return [(r["file"], r["text"]) for r in csv.DictReader(f)
                if r["split"] == split and r["verified"] == "1" and r["text"]
                and all(c in ALPHABET for c in r["text"])]


def augment(img):
    h, w = img.shape[:2]
    if random.random() < 0.7:  # rotation + shear + crop jitter
        angle, shear = random.uniform(-6, 6), random.uniform(-0.15, 0.15)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, random.uniform(0.9, 1.1))
        m[0, 1] += shear
        m[:, 2] += [random.uniform(-0.05, 0.05) * w, random.uniform(-0.08, 0.08) * h]
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if random.random() < 0.2:
        img = darken(img)
    elif random.random() < 0.6:
        img = cv2.convertScaleAbs(img, alpha=random.uniform(0.6, 1.4), beta=random.uniform(-30, 30))
    if random.random() < 0.2:  # low-resolution / far-away plates
        f = random.uniform(0.3, 0.7)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f), (w, h))
    return img


class Crops(Dataset):
    def __init__(self, rows, train):
        self.rows, self.train = rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        f, text = self.rows[i]
        img = cv2.cvtColor(cv2.imread(str(OCR_DIR / "crops" / f)), cv2.COLOR_BGR2RGB)
        if self.train:
            img = augment(img)
        return crnn_preprocess(img), text


def collate(batch):
    imgs, texts = zip(*batch)
    targets = torch.tensor([ALPHABET.index(c) + 1 for t in texts for c in t], dtype=torch.long)
    return torch.stack(imgs), targets, torch.tensor([len(t) for t in texts]), list(texts)


def run_epoch(model, loader, ctc, device, opt=None, sched=None):
    model.train(opt is not None)
    loss_sum, exact, edits, chars, n = 0.0, 0, 0, 0, 0
    with torch.set_grad_enabled(opt is not None):
        for imgs, targets, lengths, texts in loader:
            out = model(imgs.to(device))
            input_len = torch.full((out.size(1),), out.size(0), dtype=torch.long)
            loss = ctc(F.log_softmax(out, 2), targets, input_len, lengths)
            if opt:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
                if sched:
                    sched.step()
            loss_sum += loss.item()
            for p, t in zip(ctc_decode(out), texts):
                exact += p == t
                edits += levenshtein(p, t)
                chars += len(t)
                n += 1
    return loss_sum / max(len(loader), 1), exact / max(n, 1), 1 - edits / max(chars, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="constant, then cosine decay over the last 40%% of training")
    ap.add_argument("--min-steps", type=int, default=4000,
                    help="train at least this many batches (small datasets get more epochs)")
    ap.add_argument("--patience", type=int, default=30, help="early stopping, only after the first 50%% of training")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = load_rows("train"), load_rows("val")
    print(f"train {len(train)}  val {len(val)} verified crops")
    if len(train) < 50:
        raise SystemExit("Too few verified crops. Run make_ocr_crops.py and label_tool.py first.")
    train_dl = DataLoader(Crops(train, True), args.batch, shuffle=True, collate_fn=collate, num_workers=2,
                          persistent_workers=True)
    val_dl = DataLoader(Crops(val, False), args.batch, collate_fn=collate)

    model = CRNN(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Constant LR while CTC escapes its plateau, then cosine decay. (A plateau scheduler on plate accuracy
    # kills the LR: accuracy stays 0 for many epochs while CTC is still learning.)
    epochs = max(args.epochs, -(-args.min_steps // len(train_dl)))
    total, hold = epochs * len(train_dl), int(0.6 * epochs * len(train_dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 if s < hold else 0.5 * (1 + math.cos(math.pi * (s - hold) / max(total - hold, 1))))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    print(f"{epochs} epochs x {len(train_dl)} batches")

    best, wait = (-1.0, -1.0), 0
    WEIGHTS.mkdir(exist_ok=True)
    for epoch in range(epochs):
        tl, ta, _ = run_epoch(model, train_dl, ctc, device, opt, sched)
        vl, va, vc = run_epoch(model, val_dl, ctc, device)
        print(f"epoch {epoch + 1:3d}  train loss {tl:.3f} acc {ta:.1%}  |  val loss {vl:.3f} "
              f"plate acc {va:.1%} char acc {vc:.1%}")
        if (va, vc) > best:  # best plate accuracy, ties broken by character accuracy
            best, wait = (va, vc), 0
            torch.save(model.state_dict(), WEIGHTS / "crnn_plate.pth")
        elif epoch >= 0.5 * epochs:
            wait += 1
            if wait >= args.patience:
                print("early stopping")
                break
    print(f"Best val plate accuracy {best[0]:.1%} (char {best[1]:.1%}) -> {WEIGHTS / 'crnn_plate.pth'}")


if __name__ == "__main__":
    main()
