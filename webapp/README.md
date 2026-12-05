---
title: Malaysia License Plate Recognition
emoji: 🚗
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# Malaysian License Plate Detection & Recognition

Detect cars and number plates in images, videos or a live camera, read the plate, and check it against
Malaysian (JPJ) plate format rules. Choose the object detector (YOLOv8 / SSD) and the OCR model
(CRNN / TrOCR / Tesseract). Low-light enhancement switches on automatically for dark scenes.

Source code and training: https://github.com/kenn040502/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition

---

## Hosting notes (for maintainers)

The Space holds only the code (`app.py`, `alpr/`, `requirements.txt`, `packages.txt`, this README).
Trained weights are downloaded from a Hugging Face model repo named in the Space variable
**`WEIGHTS_REPO`** (uploaded with `training/upload_weights.py`). Models whose weights are missing
show as unavailable; the public "generic" fallback models always work.

Deploy from the repository root:

```bash
python -c "from huggingface_hub import login; login()"     # WRITE token
python webapp/deploy.py <user>/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition
```

or automatically via `.github/workflows/deploy-space.yml` on every push to `main`
(repo secret `HF_TOKEN`, repo variable `HF_SPACE`).

| Space variable | Default | Meaning |
|---|---|---|
| `WEIGHTS_REPO` | — | Hugging Face repo with the trained weights |
| `MAX_VIDEO_SECONDS` | `60` | Longest video segment a user can process |

Run locally: `python webapp/app.py` → http://127.0.0.1:7860
