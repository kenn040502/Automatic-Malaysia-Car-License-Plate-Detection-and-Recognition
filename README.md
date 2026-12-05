# Automatic Malaysia Car License Plate Detection and Recognition (ALPR)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![Streamlit](https://img.shields.io/badge/Web_app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Detects cars and number plates in **images, videos and camera photos**, reads the plate, and checks it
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
 ┌──────────────────────┐   dark frame?   CLAHE on the lightness channel   (alpr/enhance.py)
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
- **Image, video and camera:** video frames appear as they are processed, with a downloadable annotated
  video; the camera tab takes photos from a laptop webcam or a phone browser.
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
  weights.py          finds weights locally or downloads them from the GitHub release
streamlit_app/        Streamlit web app (hosted on Streamlit Community Cloud)
training/             data preparation, labelling tool, training, evaluation  → see training/README.md
tests/                unit tests for the plate rules (run by GitHub Actions)
legacy/               the original 2025 code, kept for reference
requirements.txt      app dependencies (also used by Streamlit Cloud)
requirements-train.txt  extra dependencies for training
packages.txt          system packages for Streamlit Cloud (Tesseract, OpenCV libraries)

not in git:
data/                 datasets (data/raw → prepare_data.py → data/detection, data/ocr)
weights/              trained weights, published as the GitHub release `weights-v1`
dist/                 files packed for the release (training/pack_weights.py)
runs/                 training logs and YOLO training plots
```

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app/streamlit_app.py      # http://localhost:8501
```

Trained weights are read from `weights/`, or downloaded on first use from this repo's GitHub release
`weights-v1` (override with the `WEIGHTS_URL` environment variable). Models whose weights are missing are
hidden in the app; the public "generic" models always work.
To train the models yourself see **[training/README.md](training/README.md)**.

## Deploy (Streamlit Community Cloud, free)

1. Publish the weights as a GitHub release (git cannot hold the 250 MB TrOCR file; releases take up to 2 GB
   per file): `python training/pack_weights.py`, then on GitHub **Releases → Draft a new release**,
   tag `weights-v1`, drag in every file from `dist/weights-release/`, **Publish release**.
2. On https://share.streamlit.io: **Create app** → this repo, branch `main`,
   main file `streamlit_app/streamlit_app.py`, Python 3.11 (Advanced settings).

Streamlit Cloud installs `requirements.txt` and `packages.txt` from the repo root. Measured on CPU: all models
loaded use ~1.45 GB RAM (free tier ~2.7 GB); YOLOv8 + CRNN takes ~0.1 s per photo, YOLOv8 + TrOCR ~0.5 s.
After uploading new weights, reboot the app (**Manage app → ⋮ → Reboot**) so it finds them.

## Results

Test set: 165 photos / 198 hand-checked plates that no model saw in training
(near-duplicates removed across splits). Full tables: [training/results.md](training/results.md).

| Detector | Plate mAP@0.5 | Precision | Recall | Mean IoU | ms/img (RTX 4060) |
|---|---|---|---|---|---|
| **YOLOv8s** | **0.921** | 0.802 | **0.956** | 0.772 | 15 |
| SSD300-VGG16 | 0.838 | **0.902** | 0.588 | 0.779 | 32 |
| Generic pretrained YOLOv9 (baseline) | 0.632 | 0.722 | 0.637 | 0.690 | 34 |

| OCR | Plates read exactly | Character accuracy | CER | ms/plate |
|---|---|---|---|---|
| **TrOCR (ViT, fine-tuned)** | **81.3 %** | **96.2 %** | **0.038** | 97 |
| CRNN (ResNet-18 + BiLSTM + CTC) | 48.0 % | 86.8 % | 0.132 | 8 |
| Generic pretrained plate OCR (baseline) | 72.2 %* | 91.4 %* | 0.086 | 13 |

\* optimistic: its guesses pre-filled the labelling tool, so its own mistakes were sometimes accepted.

**Low light** (test photos darkened with noise, YOLOv8 + TrOCR): CLAHE enhancement raises plates detected from
92.4 % to 94.9 %; plates read exactly stay at 75.8 %. With the weaker generic OCR, enhancement raised plates read
exactly from 63.6 % to 73.7 %. Global brightening (gamma) made both worse, so only CLAHE is used.

**Compared with the 2025 project:** characters read correctly rose from 71.7 % (CRNN) / 25.8 % (TrOCR) to
86.8 % / 96.2 %. Fixes that mattered: TrOCR targets spelled character by character and a loss computed with a
single label shift (recent `transformers` shifts twice, teaching the model to skip characters); a pretrained
ResNet-18 backbone for the CRNN (the from-scratch CNN never got past CTC's initial plateau on ~700 plates);
the SSD head-replacement bug and double input normalisation. The 2025 detector scores (YOLOv8 mAP 0.979,
SSD 0.914) came from a test set that may have overlapped training, so they are not directly comparable.

## Team (Group 2, 2025)

* **Kenneth Hui Hong CHUA** — YOLOv8 model lead & optimisation; 2026 rebuild
* **Andrew Kian Fui VOON** — SSD model development & data pipeline
* **Daniel Meng En PANG** — system integration, GUI development & model compilation
* **Jia Yi LIM** — CRNN training, ViT debugging & data annotation
* **Jewel Ze Syn LAI** — TrOCR (ViT) model lead & Tesseract benchmarking
