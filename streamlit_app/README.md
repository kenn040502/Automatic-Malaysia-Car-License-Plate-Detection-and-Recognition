# Streamlit version of the web app

Same pipeline as the Gradio app in `webapp/` (both use the `alpr/` package), packaged for
**Streamlit Community Cloud**, which hosts public GitHub repos for free.

```bash
streamlit run streamlit_app/streamlit_app.py      # local: http://localhost:8501
```

Tabs: image, video (frames shown as they are processed + annotated download), camera photo, plate checker,
model status and test-set results. Unlike the Gradio app there is no continuous live-camera stream:
`st.camera_input` takes single photos.

## Deploy

1. **Weights → Hugging Face model repo** (free storage; GitHub cannot hold the 240 MB TrOCR file):
   ```bash
   python -c "from huggingface_hub import login; login()"   # token with WRITE access
   python training/upload_weights.py                          # -> <user>/malaysia-alpr-weights
   ```
2. **Push this repo to GitHub** (must be public for the free tier, or grant Streamlit access).
3. On https://share.streamlit.io → **Create app → Deploy a public app from GitHub**:
   - Repository: `kenn040502/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition`
   - Branch: the branch you pushed
   - Main file path: `streamlit_app/streamlit_app.py`
   - Advanced settings → Python **3.11**
   - If the weights repo is not `Ken2124/malaysia-alpr-weights`, add the secret `WEIGHTS_REPO = "<user>/<repo>"`.

Streamlit Cloud reads `requirements.txt` from this folder but `packages.txt` (Tesseract, and libGL + GLib
for OpenCV, which `ultralytics` installs with GUI support) only from the repository root.
The first build takes ~5–10 minutes; the first use of each model downloads its weights (TrOCR ~240 MB).

**Limits:** the free tier has ~2.7 GB RAM and shared CPU. Measured on CPU: all models loaded use ~1.45 GB;
YOLOv8 + CRNN takes ~0.1 s per photo, YOLOv8 + TrOCR ~0.5 s. Each model is loaded once and kept, so trying every
model in one session uses the most memory; if the app restarts with "resource limits", prefer
YOLOv8 + CRNN/TrOCR and avoid loading all detectors. Apps sleep after a few days without visitors and wake
up on the next visit (about a minute).
