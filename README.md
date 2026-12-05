# Automatic Malaysia Car License Plate Detection and Recognition (ALPR)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![Gradio](https://img.shields.io/badge/Web_app-Gradio-orange)

Detects cars and number plates in **images, videos and a live camera**, reads the plate, and checks it
against Malaysian (JPJ) plate format rules, with optional **low-light enhancement** for night scenes.
Two detectors (YOLOv8, SSD300-VGG16) and three OCR approaches (CRNN, TrOCR/ViT, Tesseract) can be
compared side by side in a web app.

Originally built for **COS30018 Intelligent Systems** (Swinburne University of Technology, 2025),
rebuilt in 2026 with a clean codebase, retraining pipeline and hosted web app.

## Pipeline

```
 image / video / camera frame
            │
            ▼
 ┌──────────────────────┐   dark frame?   gamma + CLAHE + denoise          (alpr/enhance.py)
 │ Low-light enhancement │ ─────────────►
 └──────────────────────┘
            ▼
 ┌──────────────────────┐   YOLOv8  |  SSD300-VGG16  → car + plate boxes  (alpr/detectors.py)
 │ Object detection      │
 └──────────────────────┘
            ▼  crop each plate
 ┌──────────────────────┐   CRNN (CNN+BiLSTM+CTC) | TrOCR (ViT) | Tesseract (alpr/ocr.py)
 │ Character recognition │
 └──────────────────────┘
            ▼
 ┌──────────────────────┐   fix look-alike characters (O→0, 8→B …) by plate layout,
 │ Plate rules           │   then valid / special series / invalid + reasons   (alpr/plate_rules.py)
 └──────────────────────┘
            ▼
   boxes coloured by validity + plate list
```

## Features

- **Model choice:** any detector × any OCR engine, switchable in the app.
- **Image, video and live camera:** video frames stream to the page as they are processed; the camera
  tab works with a laptop webcam or a phone browser.
- **Illegal plate detection (Extension 1):** checks prefix / state code, number range (1–9999, no leading
  zero), letters not issued (I, O; Z reserved for the military) and special series; explains every failure.
  Also used to correct OCR mistakes.
- **Low-light enhancement (Extension 2):** automatic for dark frames; training adds simulated night shots;
  `evaluate.py` measures the effect.
- **Reproducible training:** dataset merging with duplicate removal, a labelling tool for plate text,
  training scripts for all models, one evaluation script for the comparison tables.

## Repository structure

```
alpr/                 core package used by the app and the training scripts
  detectors.py        YOLOv8, SSD300-VGG16 (+ public pretrained fallback)
  ocr.py              CRNN, TrOCR, Tesseract (+ public pretrained fallback)
  plate_rules.py      OCR correction + Malaysian plate validation
  enhance.py          low-light enhancement + night-shot augmentation
  pipeline.py         enhance → detect → OCR → validate → draw; video iterator
  weights.py          finds weights locally or on the Hugging Face Hub
webapp/               Gradio web app (Hugging Face Space)
training/             data preparation, labelling tool, training, evaluation  → see training/README.md
tests/                unit tests
weights/              trained weights (not in git)
data/                 datasets (not in git)
legacy/               the original 2025 code, kept for reference
```

## Quick start

```bash
pip install -r requirements.txt
python webapp/app.py            # http://127.0.0.1:7860
```

Without trained weights the app still runs, using public pretrained models (marked "generic").
To train our own models see **[training/README.md](training/README.md)**; to host the app see
**[webapp/README.md](webapp/README.md)**.

## Results

Run `python training/evaluate.py` after training; it writes `training/results.md` (detection mAP /
precision / recall / IoU / speed, OCR plate & character accuracy, low-light study).

Original 2025 results (models since lost, kept for reference):

| Detector | mAP@0.5 | Precision | Recall |
|---|---|---|---|
| YOLOv8s | 0.979 | 0.969 | 0.990 |
| SSD (VGG-16) | 0.914 | 0.630 | 0.750 |

| OCR | Character accuracy | CER |
|---|---|---|
| CRNN | 71.7 % | 0.502 |
| TrOCR (ViT) | 25.8 % | 0.741 |
| Tesseract | 19.5 % | 0.805 |

The 2025 SSD had a head-replacement bug (the 91-class COCO head was kept) and double input
normalisation; both are fixed in the rebuild.

## Team (Group 2, 2025)

* **Kenneth Hui Hong CHUA** — YOLOv8 model lead & optimisation; 2026 rebuild
* **Andrew Kian Fui VOON** — SSD model development & data pipeline
* **Daniel Meng En PANG** — system integration, GUI development & model compilation
* **Jia Yi LIM** — CRNN training, ViT debugging & data annotation
* **Jewel Ze Syn LAI** — TrOCR (ViT) model lead & Tesseract benchmarking
