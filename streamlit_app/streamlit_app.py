"""Malaysian car license plate detection & recognition — web interface (Streamlit).

Run locally:   streamlit run streamlit_app/streamlit_app.py
Hosted on:     Streamlit Community Cloud (see the Deploy section of the main README)

Trained weights come from ../weights/ when present, otherwise from the Hugging Face model repo in
WEIGHTS_REPO (Streamlit secret or environment variable; default below).
"""
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Must be set before alpr.weights is imported. Root-level Streamlit secrets are also environment variables.
os.environ.setdefault("WEIGHTS_REPO", "Ken2124/malaysia-alpr-weights")
os.environ.setdefault("USE_TF", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alpr import enhance, weights  # noqa: E402
from alpr.detectors import DETECTORS  # noqa: E402
from alpr.ocr import OCR_ENGINES  # noqa: E402
from alpr.pipeline import analyse_frame, iter_video  # noqa: E402
from alpr.plate_rules import check, correct  # noqa: E402

MAX_VIDEO_SECONDS = int(os.environ.get("MAX_VIDEO_SECONDS", 30))
PLATE_COLS = ["Plate", "Status", "Details", "Raw OCR", "Detection conf."]
VIDEO_COLS = ["Plate", "Status", "Details", "Times seen", "Best conf.", "First seen (s)"]

st.set_page_config(page_title="Malaysia ALPR", page_icon="🚗", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_data(ttl=3600, show_spinner=False)
def availability():
    """Which models can run here (checks local weights / the Hub repo / Tesseract once per hour)."""
    keys = {k for k, _ in list(DETECTORS.values()) + list(OCR_ENGINES.values())}
    return {k: weights.available(k) for k in keys}


@st.cache_data(ttl=3600, show_spinner=False)
def metrics():
    return weights.load_metrics()


ABOUT = {  # one line per model, shown in the sidebar help and the Models tab
    "YOLOv8": "Trained on Malaysian car photos. Best detector: finds 96 % of plates.",
    "SSD (VGG-16)": "Trained on Malaysian car photos. Fewer false alarms, but misses small or distant plates.",
    "Pretrained YOLOv9 (generic)": "Public plate detector, not trained on this project's data (baseline).",
    "CRNN": "CNN + BiLSTM trained on Malaysian plates. Fastest reader.",
    "TrOCR (ViT)": "Vision Transformer fine-tuned on Malaysian plates. Most accurate reader.",
    "Tesseract": "Classic open-source OCR engine (baseline).",
    "Pretrained plate OCR (generic)": "Public plate reader, not trained on this project's data (baseline).",
}


def plate_table(plates):
    return pd.DataFrame([[p.text or "(unreadable)", p.check.label, p.check.describe(), p.raw, round(p.score, 3)]
                         for p in plates], columns=PLATE_COLS)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_upload(file) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def analyse(frame_bgr):
    with st.spinner("Analysing… (the first run of a model also downloads it, up to a minute)"):
        return analyse_frame(frame_bgr, detector, ocr, conf, show_vehicles, light)


def show_result(res):
    left, right = st.columns([3, 2])
    left.image(to_rgb(res.image_bgr), caption="Result", width="stretch")
    with right:
        if res.plates:
            for p in res.plates:
                st.markdown(f"### {p.text or '?'}  {p.check.label}")
                if p.check.region:
                    st.caption(p.check.region)
        else:
            st.info("No plate found. Try a lower confidence threshold or another detector.")
        st.caption(f"{len(res.plates)} plate(s), {len(res.vehicles)} vehicle(s) · {detector} + {ocr} · "
                   f"{res.ms:.0f} ms" + (" · 🌙 low-light enhancement applied" if res.enhanced else ""))
        crops = [p for p in res.plates if p.crop_rgb.size]
        if crops:
            cols = st.columns(min(len(crops), 4))
            for c, p in zip(cols, crops):
                c.image(p.crop_rgb, caption=p.text or "?", width="stretch")
    if res.plates:
        st.dataframe(plate_table(res.plates), hide_index=True, width="stretch")


# ------------------------------------------------------------------ sidebar
avail = availability()


def model_choice(label, registry, prefer=()):
    """Only models that can run here are offered; missing ones are reported in the server log, not to visitors."""
    names = [n for n in registry if avail[registry[n][0]]]
    for n in registry:
        if not avail[registry[n][0]]:
            why = ("tesseract-ocr is not installed" if registry[n][0] == "tesseract" else
                   f"weights not found locally or in WEIGHTS_REPO={weights.WEIGHTS_REPO!r}")
            print(f"[alpr] hidden model {n!r}: {why}")
    default = next((names.index(n) for n in prefer if n in names), 0)
    return st.selectbox(label, names, index=default,
                        help="  \n".join(f"**{n}**: {ABOUT.get(n, '')}" for n in names))


with st.sidebar:
    st.header("⚙️ Models & settings")
    detector = model_choice("Object detection model", DETECTORS, prefer=("YOLOv8",))
    ocr = model_choice("OCR model", OCR_ENGINES, prefer=("TrOCR (ViT)", "CRNN", "Pretrained plate OCR (generic)"))
    conf = st.slider("Detection confidence threshold", 0.05, 0.95, 0.35, 0.05)
    light = st.radio("🌙 Low-light enhancement", list(enhance.MODES), horizontal=True,
                     help="Auto = only when the frame is dark")
    show_vehicles = st.checkbox("Show vehicle boxes", value=True)
    st.markdown("---")
    st.markdown("**Box colours**  \n🟨 valid plate · 🟪 special series · 🟥 invalid format · 🟦 vehicle")
    st.caption("Best accuracy: YOLOv8 + TrOCR. Fastest: YOLOv8 + CRNN.")

st.title("🚗 Malaysian License Plate Detection & Recognition")
st.write("Detect cars and number plates in images, videos or camera photos, read the plate, and check it "
         "against Malaysian (JPJ) plate format rules.")

tab_img, tab_vid, tab_cam, tab_chk, tab_models = st.tabs(
    ["🖼️ Image", "🎞️ Video", "📷 Camera", "✅ Plate checker", "📊 Models"])

# ------------------------------------------------------------------ image
with tab_img:
    up = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        img = decode_upload(up)
        if img is None:
            st.error("Could not read this image.")
        else:
            show_result(analyse(img))

# ------------------------------------------------------------------ video
with tab_vid:
    vid = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    c1, c2 = st.columns(2)
    step = c1.slider("Analyse every Nth frame (higher = faster)", 1, 10, 3)
    seconds = c2.slider("Process the first N seconds", 1, MAX_VIDEO_SECONDS, min(10, MAX_VIDEO_SECONDS))
    if vid and st.button("▶ Process video", type="primary"):
        st.caption("Frames appear as they are processed. Changing any setting stops processing.")
        tmp = Path(tempfile.mkdtemp())
        src, out = tmp / ("input" + Path(vid.name).suffix), tmp / "annotated.mp4"
        src.write_bytes(vid.getvalue())
        live, status, table = st.empty(), st.empty(), st.empty()
        tally = None
        try:
            for idx, total, res, tally in iter_video(str(src), str(out), detector, ocr, conf, show_vehicles,
                                                     light, step, seconds):
                live.image(to_rgb(res.image_bgr), caption=f"Frame {idx + 1}/{total or '?'}", width="stretch")
                status.caption(f"{res.ms:.0f} ms/frame · {len(tally.seen)} distinct plate(s) so far")
                table.dataframe(pd.DataFrame(tally.rows(), columns=VIDEO_COLS), hide_index=True,
                                width="stretch")
        except ValueError as e:
            st.error(str(e))
        if tally is not None and out.exists():
            rows = tally.rows()
            status.success(f"Done: {len(rows)} distinct plate(s)." + (f" Most seen: **{rows[0][0]}**" if rows else ""))
            st.video(str(out))
            st.download_button("⬇ Download annotated video", out.read_bytes(), "annotated.mp4", "video/mp4")
            crops = tally.crops()
            if crops:
                st.markdown("**Best crop per plate**")
                cols = st.columns(min(len(crops), 6))
                for i, (crop, text) in enumerate(crops):
                    cols[i % len(cols)].image(crop, caption=text, width="stretch")

# ------------------------------------------------------------------ camera
with tab_cam:
    st.write("Take a photo with your laptop webcam or phone camera. Each photo is analysed on the server.")
    shot = st.camera_input("Camera")
    if shot:
        show_result(analyse(decode_upload(shot)))

# ------------------------------------------------------------------ plate checker
with tab_chk:
    st.write("Type any plate number to test the OCR correction and JPJ format rules (Extension 1). "
             "Examples: `WXY 1234`, `QAA 1234 A`, `PUTRAJAYA 8`, `WOA 1234`, `WXY 0123`, `WXY 12O4`.")
    text = st.text_input("Plate number", placeholder="e.g. WXY 1234")
    if text:
        fixed = correct(text)
        result = check(fixed)
        st.markdown(f"## {result.text or '—'}  {result.label}" + (f" — {result.region}" if result.region else ""))
        if fixed != text.upper().replace(" ", ""):
            st.write(f"OCR correction: `{text.upper()}` → `{fixed}`")
        for r in result.reasons:
            st.write(f"- {r}")

# ------------------------------------------------------------------ models
with tab_models:
    st.subheader("Models in this app")
    rows = [[kind, n, ABOUT.get(n, "")] for kind, reg in (("Detection", DETECTORS), ("OCR", OCR_ENGINES))
            for n, (k, _) in reg.items() if avail[k]]
    st.dataframe(pd.DataFrame(rows, columns=["Type", "Model", "About"]), hide_index=True, width="stretch")
    m = metrics()
    if m:
        st.subheader("Test-set results")
        st.caption("165 test photos / 198 hand-checked plates never seen in training (training/evaluate.py).")
        st.dataframe(pd.DataFrame([[k, v["map50"], v["precision"], v["recall"], v["iou"], round(v["ms"])]
                                   for k, v in m.get("detection", {}).items()],
                                  columns=["Detector", "Plate mAP@0.5", "Precision", "Recall", "Mean IoU", "ms/img (GPU)"]),
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([[k, f"{v['plate_acc']:.1%}", f"{v['char_acc']:.1%}", round(v["cer"], 3), round(v["ms"])]
                                   for k, v in m.get("ocr", {}).items()],
                                  columns=["OCR", "Plates read exactly", "Character accuracy", "CER", "ms/plate (GPU)"]),
                     hide_index=True, width="stretch")
        ll = m.get("low_light")
        if ll:
            st.subheader("Low light (test photos darkened with noise)")
            st.dataframe(pd.DataFrame([[label, f"{ll[k]['detected']:.1%}", f"{ll[k]['read']:.1%}"]
                                       for label, k in (("Off", "Off"), ("CLAHE enhancement", "Always")) if k in ll],
                                      columns=["Enhancement", "Plates detected", "Plates read exactly"]),
                         hide_index=True, width="stretch")
            st.caption(f"Pipeline: {ll.get('pipeline', '')}")
    st.caption("Source code: https://github.com/kenn040502/Automatic-Malaysia-Car-License-Plate-Detection-and-Recognition")
