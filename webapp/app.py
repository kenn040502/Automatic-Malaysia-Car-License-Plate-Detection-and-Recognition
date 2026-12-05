"""Malaysian car license plate detection & recognition — web interface (Gradio).

Run locally:   python webapp/app.py      (then open http://127.0.0.1:7860)
Hosted on:     Hugging Face Spaces (see webapp/README.md)
"""
import os
import sys
import tempfile

import cv2
import gradio as gr

# The alpr package lives at the repo root (and at the Space root when deployed).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alpr import enhance, weights  # noqa: E402
from alpr.detectors import DETECTORS  # noqa: E402
from alpr.ocr import OCR_ENGINES  # noqa: E402
from alpr.pipeline import analyse_frame, iter_video  # noqa: E402
from alpr.plate_rules import check, correct  # noqa: E402

MAX_VIDEO_SECONDS = float(os.environ.get("MAX_VIDEO_SECONDS", 60))
PLATE_HEADERS = ["#", "Plate", "Status", "Details", "Raw OCR", "Detection conf."]
VIDEO_HEADERS = ["Plate", "Status", "Details", "Times seen", "Best conf.", "First seen (s)"]


# ------------------------------------------------------------------ helpers
def _missing(key):
    if key == "tesseract":
        return "Tesseract is not installed on this server"
    return f"weights missing (`{weights.FILES[key]}`)"


def _check_models(detector, ocr):
    for name, (key, _) in ((detector, DETECTORS[detector]), (ocr, OCR_ENGINES[ocr])):
        if not weights.available(key):
            raise gr.Error(f"{name}: {_missing(key)}. Pick another model.")


def _plate_rows(plates):
    return [[i + 1, p.text or "(unreadable)", p.check.label, p.check.describe(), p.raw, round(p.score, 3)]
            for i, p in enumerate(plates)]


def _summary(res, detector, ocr):
    lines = []
    if res.plates:
        lines.append("## " + " · ".join(f"{p.text or '?'} {p.check.label.split()[0]}" for p in res.plates))
    lines.append(f"**{len(res.plates)}** plate(s), **{len(res.vehicles)}** vehicle(s) — "
                 f"{detector} + {ocr} — {res.ms:.0f} ms"
                 + (" — 🌙 low-light enhancement applied" if res.enhanced else ""))
    return "\n\n".join(lines)


# ------------------------------------------------------------------ handlers
def run_image(image_rgb, detector, ocr, conf, light, show_vehicles):
    if image_rgb is None:
        raise gr.Error("Upload an image first.")
    _check_models(detector, ocr)
    try:
        res = analyse_frame(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), detector, ocr, conf, show_vehicles, light)
    except weights.MissingWeights as e:
        raise gr.Error(str(e))
    crops = [(p.crop_rgb, p.text or "?") for p in res.plates if p.crop_rgb.size]
    return cv2.cvtColor(res.image_bgr, cv2.COLOR_BGR2RGB), _summary(res, detector, ocr), _plate_rows(res.plates), crops


def run_video(video_path, detector, ocr, conf, light, show_vehicles, frame_step, max_seconds):
    """Generator: streams each analysed frame to the page, then returns the full annotated video."""
    if not video_path:
        raise gr.Error("Upload a video first.")
    _check_models(detector, ocr)
    out_path = os.path.join(tempfile.mkdtemp(), "annotated.mp4")
    tally = None
    try:
        for idx, total, res, tally in iter_video(video_path, out_path, detector, ocr, conf, show_vehicles,
                                                 light, int(frame_step), float(max_seconds)):
            status = (f"⏳ Frame {idx + 1}/{total or '?'} — {res.ms:.0f} ms/frame — "
                      f"{len(tally.seen)} distinct plate(s) so far")
            yield cv2.cvtColor(res.image_bgr, cv2.COLOR_BGR2RGB), status, tally.rows(), None, None
    except weights.MissingWeights as e:
        raise gr.Error(str(e))
    rows = tally.rows() if tally else []
    done = f"✅ Done — **{len(rows)}** distinct plate(s)." + (f" Most seen: **{rows[0][0]}**" if rows else "")
    yield gr.skip(), done, rows, out_path, tally.crops() if tally else []


def run_webcam(frame_rgb, detector, ocr, conf, light, show_vehicles):
    if frame_rgb is None:
        return None, []
    if not (weights.available(DETECTORS[detector][0]) and weights.available(OCR_ENGINES[ocr][0])):
        return frame_rgb, []
    res = analyse_frame(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), detector, ocr, conf, show_vehicles, light)
    return cv2.cvtColor(res.image_bgr, cv2.COLOR_BGR2RGB), _plate_rows(res.plates)


def run_checker(text):
    fixed = correct(text)
    result = check(fixed)
    note = f"OCR correction: `{text.upper()}` → `{fixed}`\n\n" if fixed != text.upper().replace(" ", "") else ""
    region = f" — {result.region}" if result.region else ""
    reasons = "".join(f"\n- {r}" for r in result.reasons)
    return f"## {result.text or '—'}  {result.label}{region}\n\n{note}{reasons}"


# ------------------------------------------------------------------ models tab
def _status(name, key):
    if not weights.available(key):
        return f"| {name} | ❌ {_missing(key)} |"
    if key == "pretrained":
        return f"| {name} | ✅ ready — public model, not trained by us |"
    return f"| {name} | ✅ ready |"


def models_md():
    lines = ["### Available models", "| Model | Status |", "|---|---|"]
    lines += [_status(n, k) for n, (k, _) in DETECTORS.items()]
    lines += [_status(n, k) for n, (k, _) in OCR_ENGINES.items()]
    m = weights.load_metrics()
    if m:
        lines += ["", "### Test-set results (training/evaluate.py)", "", "| Detector | mAP@0.5 | Precision | Recall | IoU | ms/img |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {k} | {v['map50']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['iou']:.3f} | {v['ms']:.0f} |"
                  for k, v in m.get("detection", {}).items()]
        lines += ["", "| OCR | Plate accuracy | Char accuracy | CER | ms/plate |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['plate_acc']:.1%} | {v['char_acc']:.1%} | {v['cer']:.3f} | {v['ms']:.0f} |"
                  for k, v in m.get("ocr", {}).items()]
    else:
        lines += ["", "_Test-set results appear here after running `training/evaluate.py`._"]
    return "\n".join(lines)


# ------------------------------------------------------------------ layout
def _default(registry, skip=()):
    return next((n for n, (k, _) in registry.items() if k not in skip and weights.available(k)), next(iter(registry)))


LEGEND = ("Plate boxes: <span style='color:#e6c200'>■ valid</span> · "
          "<span style='color:#c850ff'>■ special series</span> · "
          "<span style='color:#ff2828'>■ invalid format</span> · "
          "<span style='color:#00aaff'>■ vehicle</span>")

with gr.Blocks(title="Malaysia ALPR", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚗 Malaysian License Plate Detection & Recognition\n"
                "Detect cars and number plates in images, videos or a live camera, read the plate, "
                "and check it against Malaysian (JPJ) plate format rules.\n\n" + LEGEND)

    with gr.Accordion("⚙️ Models & settings", open=True):
        with gr.Row():
            detector = gr.Dropdown(list(DETECTORS), value=_default(DETECTORS), label="Object detection model")
            ocr = gr.Dropdown(list(OCR_ENGINES), value=_default(OCR_ENGINES, skip={"tesseract"}), label="OCR model")
        with gr.Row():
            conf = gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Detection confidence threshold")
            light = gr.Radio(list(enhance.MODES), value="Auto", label="🌙 Low-light enhancement",
                             info="Auto = only when the frame is dark")
            show_vehicles = gr.Checkbox(value=True, label="Show vehicle boxes")
    settings = [detector, ocr, conf, light, show_vehicles]

    with gr.Tab("🖼️ Image"):
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="numpy", label="Input image", sources=["upload", "clipboard"])
                img_btn = gr.Button("Detect plates", variant="primary")
            with gr.Column():
                img_out = gr.Image(type="numpy", label="Result")
                img_sum = gr.Markdown()
        img_tbl = gr.Dataframe(headers=PLATE_HEADERS, label="Plates", interactive=False, wrap=True)
        img_gal = gr.Gallery(label="Plate crops", columns=6, height=150)
        img_btn.click(run_image, [img_in] + settings, [img_out, img_sum, img_tbl, img_gal])

    with gr.Tab("🎞️ Video (live)"):
        with gr.Row():
            with gr.Column():
                vid_in = gr.Video(label="Input video", sources=["upload"])
                with gr.Row():
                    v_step = gr.Slider(1, 10, value=2, step=1, label="Analyse every Nth frame (higher = faster)")
                    v_max = gr.Slider(1, MAX_VIDEO_SECONDS, value=min(20, MAX_VIDEO_SECONDS), step=1,
                                      label="Process first N seconds")
                with gr.Row():
                    vid_btn = gr.Button("▶ Process video", variant="primary")
                    vid_stop = gr.Button("■ Stop")
            with gr.Column():
                vid_live = gr.Image(label="Live detection", type="numpy")
                vid_status = gr.Markdown()
        vid_tbl = gr.Dataframe(headers=VIDEO_HEADERS, label="Plates seen", interactive=False, wrap=True)
        with gr.Row():
            vid_out = gr.Video(label="Annotated video (download)")
            vid_gal = gr.Gallery(label="Best crop per plate", columns=4, height=220)
        ev = vid_btn.click(run_video, [vid_in] + settings + [v_step, v_max],
                           [vid_live, vid_status, vid_tbl, vid_out, vid_gal])
        vid_stop.click(None, cancels=[ev])

    with gr.Tab("📷 Live camera"):
        gr.Markdown("Allow camera access. Works with a laptop webcam or a phone browser. "
                    "Each frame is analysed on the server, so speed depends on the hardware.")
        with gr.Row():
            cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
            cam_out = gr.Image(type="numpy", label="Detection")
        cam_tbl = gr.Dataframe(headers=PLATE_HEADERS, label="Plates in view", interactive=False, wrap=True)
        cam_in.stream(run_webcam, [cam_in] + settings, [cam_out, cam_tbl],
                      stream_every=0.3, time_limit=300, concurrency_limit=4)

    with gr.Tab("✅ Plate checker"):
        gr.Markdown("Type any plate number to test the OCR correction and JPJ format rules (Extension 1).")
        with gr.Row():
            chk_in = gr.Textbox(label="Plate number", placeholder="e.g. WXY 1234, QAA 1234 A, WOA 0123")
            chk_btn = gr.Button("Check", variant="primary")
        chk_out = gr.Markdown()
        gr.Examples([["WXY 1234"], ["QAA 1234 A"], ["PUTRAJAYA 8"], ["WOA 1234"], ["WXY 0123"], ["WXY 12O4"]],
                    inputs=[chk_in])
        chk_btn.click(run_checker, chk_in, chk_out)
        chk_in.submit(run_checker, chk_in, chk_out)

    with gr.Tab("📊 Models"):
        models_view = gr.Markdown(models_md())
        demo.load(models_md, None, models_view)

demo.queue(default_concurrency_limit=2)

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", 7860)))
