"""Fine-tune TrOCR (Vision Transformer encoder + text decoder) on the verified crops in data/ocr.

    python training/train_trocr.py            # ~10 min on an RTX 4060

Starts from microsoft/trocr-small-printed (fits an 8 GB GPU) and saves the best model by validation
plate accuracy to weights/trocr_plate/ (save_pretrained format).
The legacy ViT model underfit (25.8 % accuracy); starting from a printed-text checkpoint, using
augmentation and evaluating on exact plate match addresses that.

Targets are spelled with spaces ("Q K D 8 3 9 9") so every character is one token. Unspaced, the
sentencepiece tokenizer splits plates into chunks ("Q","K","D","83","99") and the model learned to drop
whole chunks. plate_rules.clean() strips the spaces at inference.
"""
import argparse
import csv
import os
import random

os.environ.setdefault("USE_TF", "0")  # PyTorch only: don't let transformers import TensorFlow

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import OCR_DIR, WEIGHTS
from alpr.plate_rules import clean
from train_crnn import augment


def load_rows(split):
    with open(OCR_DIR / "labels.csv", newline="", encoding="utf-8") as f:
        return [(r["file"], r["text"]) for r in csv.DictReader(f)
                if r["split"] == split and r["verified"] == "1" and r["text"]]


class Crops(Dataset):
    def __init__(self, rows, processor, train):
        self.rows, self.processor, self.train = rows, processor, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        f, text = self.rows[i]
        img = cv2.cvtColor(cv2.imread(str(OCR_DIR / "crops" / f)), cv2.COLOR_BGR2RGB)
        if self.train:
            img = augment(img)
        pixels = self.processor(images=Image.fromarray(img), return_tensors="pt").pixel_values[0]
        return pixels, text


class Collate:
    """Batch images and tokenise the target texts (module-level so DataLoader workers can pickle it)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, batch):
        pixels, texts = zip(*batch)
        labels = self.tok([" ".join(t) for t in texts], padding=True, return_tensors="pt").input_ids
        labels = labels[:, 1:]  # drop <s>: the decoder is primed with decoder_start_token_id instead
        labels[labels == self.tok.pad_token_id] = -100  # ignored by the loss
        return torch.stack(pixels), labels, list(texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/trocr-small-printed")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()

    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(args.base)
    model = VisionEncoderDecoderModel.from_pretrained(args.base).to(device)
    tok = processor.tokenizer
    # One start token for training and generation (the base checkpoint has 0 in config, 2 in generation_config;
    # a mismatch makes the decoder skip characters). </s> = 2 as in the original TrOCR.
    start = tok.eos_token_id
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id = start
    model.config.pad_token_id = model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.max_new_tokens = 24  # 10 characters + spaces

    train, val = load_rows("train"), load_rows("val")
    print(f"train {len(train)}  val {len(val)} verified crops")
    if len(train) < 50:
        raise SystemExit("Too few verified crops. Run make_ocr_crops.py and label_tool.py first.")

    train_dl = DataLoader(Crops(train, processor, True), args.batch, shuffle=True, collate_fn=Collate(tok), num_workers=2,
                          persistent_workers=True)
    val_dl = DataLoader(Crops(val, processor, False), args.batch, collate_fn=Collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out_dir = WEIGHTS / "trocr_plate"

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for pixels, labels, _ in train_dl:
            labels = labels.to(device)
            # Loss computed here, not via model(labels=...): recent transformers versions use ForCausalLMLoss,
            # which shifts the labels a second time, so the model learns to predict the character after next.
            dec_in = torch.cat([torch.full_like(labels[:, :1], start), labels[:, :-1]], 1)
            dec_in[dec_in == -100] = tok.pad_token_id
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(pixel_values=pixels.to(device), decoder_input_ids=dec_in).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()

        model.eval()
        correct = n = 0
        with torch.no_grad():
            for pixels, _, texts in val_dl:
                ids = model.generate(pixels.to(device))
                for p, t in zip(processor.batch_decode(ids, skip_special_tokens=True), texts):
                    correct += clean(p) == t
                    n += 1
        acc = correct / max(n, 1)
        print(f"epoch {epoch + 1:3d}  train loss {total / len(train_dl):.3f}  val plate acc {acc:.1%}")
        if acc > best:
            best = acc
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)
    print(f"Best val plate accuracy {best:.1%} -> {out_dir}")


if __name__ == "__main__":
    random.seed(0)
    main()
