# Training guide

Rebuild every model from scratch on a single GPU (tested on an RTX 4060 Laptop, 8 GB).
All commands run from the repository root.

```bash
pip install -r requirements-train.txt
```

## 1. Collect data → `data/raw/`

Put each dataset in its **own folder** under `data/raw/`. Two annotation formats are read:

| Format | Looks like | Typical source |
|---|---|---|
| YOLO | `data.yaml` + `images/` + `labels/` (any split folders) | Roboflow Universe "YOLOv8" export, Mendeley |
| Pascal VOC | `image.jpg` + `image.xml` | LabelImg / LabelMe, the original team's SSD annotations |

Sources (check each licence before publishing results):

- **Lecturer's dashcam dataset** (from the assignment brief, Swinburne login):
  https://swinburnesarawak-my.sharepoint.com/:f:/g/personal/shlee_swinburne_edu_my/EpFNsVGQi5dJl_y2JUU1cZ4Bs1cRaY4zynjC3vRZLkZI0A?e=X16gxi
  — unannotated: draw `car` and `plate` boxes with [LabelImg](https://github.com/HumanSignal/labelImg)
  (Pascal VOC mode) and save the `.xml` next to each image.
- **Malaysian Car Plate Dataset** (Mendeley Data, YOLO format, classes `car_plate`, `car`):
  https://data.mendeley.com/datasets/9795rjwxnd
- **Roboflow Universe** — search "malaysia license plate"; for example
  [Malaysian-License-Plate-Detection](https://universe.roboflow.com/tajdid-corporation-sdn-bhd/malaysian-license-plate-detection),
  [Malaysia License Plate Detection](https://universe.roboflow.com/dominic-j6yps/malaysia-license-plate-detection-qod8x),
  [Malaysian plate](https://universe.roboflow.com/ilnur-khatmullin-ip8wp/malaysian-plate).
  Download → *YOLOv8* format → unzip into `data/raw/<name>/`. (Only the dataset is downloaded:
  all training and evaluation is plain PyTorch / Ultralytics in this repo.)

Class names are mapped automatically: anything containing "plate"/"license" → `plate`,
`car`/`vehicle`/`truck`/… → `car`. Other classes (e.g. single characters) are dropped and reported.

## 2. Build the dataset

```bash
python training/prepare_data.py
```

Merges all sources, removes near-duplicate images (dHash), and splits **70 / 10 / 20**
(train / val / test) into `data/detection/`. Roboflow augmentations of one photo stay in one split.

## 3. Train the detectors

```bash
python training/train_yolo.py            # -> weights/yolov8_plate.pt
python training/train_ssd.py             # -> weights/ssd_plate.pth
```

## 4. Plate text labels for OCR

```bash
python training/make_ocr_crops.py        # crops every plate + guesses its text
python training/label_tool.py            # web tool: confirm / fix each guess (Enter = next)
```

The guesses come from a pretrained plate OCR; **every crop you train or test on must be checked
by a person** (`verified = 1` in `data/ocr/labels.csv`). Test crops are shown first.
Roughly 1–2 seconds per plate.

## 5. Train the OCR models

```bash
python training/train_crnn.py            # -> weights/crnn_plate.pth
python training/train_trocr.py           # -> weights/trocr_plate/
```

Tesseract needs no training (install it: Windows installer from UB Mannheim, or `apt install tesseract-ocr`).

## 6. Evaluate and compare

```bash
python training/evaluate.py              # -> training/results.md + weights/metrics.json
```

Detection mAP@0.5 / precision / recall / IoU / speed, OCR plate & character accuracy / CER
(with and without plate-format correction), and the low-light study (Extension 2).
The web app's **Models** tab shows `weights/metrics.json`.

## 7. Publish the weights for the web app

```bash
python -c "from huggingface_hub import login; login()"
python training/upload_weights.py        # -> https://huggingface.co/<you>/malaysia-alpr-weights
```

The app downloads from `Ken2124/malaysia-alpr-weights` by default; for another repo set the environment
variable (or Streamlit secret) `WEIGHTS_REPO=<you>/malaysia-alpr-weights`.

Without the command line: create the model repo on huggingface.co and upload the *contents* of `weights/`
(files at the repo root, `trocr_plate/` as a folder).

## Tests

```bash
python -m pytest tests
```
