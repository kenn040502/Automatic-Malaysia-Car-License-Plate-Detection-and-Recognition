"""End-to-end pipeline: (enhance) -> detect -> crop -> OCR -> correct + validate -> draw.

``analyse_frame`` handles one image / video frame / webcam frame.
``iter_video`` walks through a video, yielding each analysed frame so a UI can show it live,
while writing the full annotated video to disk.
"""
import time
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import enhance
from .detectors import DETECTORS
from .ocr import OCR_ENGINES
from .plate_rules import PlateCheck, read_and_check

# BGR colours
STATUS_COLOR = {"valid": (0, 230, 255), "special": (255, 80, 200), "invalid": (40, 40, 255)}
VEHICLE_COLOR = (255, 170, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class PlateResult:
    raw: str              # OCR output before correction
    check: PlateCheck     # corrected text + validity
    score: float          # detection confidence
    crop_rgb: np.ndarray
    box: tuple

    @property
    def text(self) -> str:
        return self.check.text


@dataclass
class FrameResult:
    image_bgr: np.ndarray                          # annotated frame
    plates: list = field(default_factory=list)     # PlateResult
    vehicles: list = field(default_factory=list)   # Detection
    enhanced: bool = False
    ms: float = 0.0


def _label(img, text, x, y, color, scale, thick):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y = max(y, th + base + 4)
    cv2.rectangle(img, (x, y - th - base - 6), (x + tw + 6, y), color, cv2.FILLED)
    cv2.putText(img, text, (x + 3, y - base - 2), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)


def draw(frame_bgr: np.ndarray, plates, vehicles, enhanced: bool = False) -> np.ndarray:
    """Draw vehicle boxes, then plate boxes coloured by validity with the plate text above."""
    out = frame_bgr.copy()
    unit = max(1, round(max(out.shape[:2]) / 900))  # line/text size scales with resolution
    for d in vehicles:
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), VEHICLE_COLOR, 2 * unit)
        _label(out, f"{d.label} {d.score:.2f}", d.x1, d.y1, VEHICLE_COLOR, 0.5 * unit, unit)
    for p in plates:
        x1, y1, x2, y2 = p.box
        color = STATUS_COLOR[p.check.status]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 * unit)
        tag = p.text or "?"
        if p.check.status == "invalid" and p.text:
            tag += " (INVALID)"
        scale = max(0.6 * unit, (x2 - x1) / 160)
        _label(out, tag, x1, y1, color, scale, max(unit, int(scale * 2)))
    if enhanced:
        _label(out, "LOW-LIGHT ENHANCED", 8, 30 * unit, (200, 200, 200), 0.6 * unit, unit)
    return out


def analyse_frame(frame_bgr: np.ndarray, detector: str, ocr: str, conf: float = 0.35,
                  show_vehicles: bool = True, light_mode: str = "Auto") -> FrameResult:
    t0 = time.perf_counter()
    frame, enhanced = enhance.apply(frame_bgr, light_mode)
    detections = DETECTORS[detector][1](frame, conf)
    read = OCR_ENGINES[ocr][1]

    result = FrameResult(frame, enhanced=enhanced)
    for d in detections:
        if d.label != "plate":
            result.vehicles.append(d)
            continue
        crop = cv2.cvtColor(frame[d.y1:d.y2, d.x1:d.x2], cv2.COLOR_BGR2RGB)
        raw = read(crop) if crop.size else ""
        result.plates.append(PlateResult(raw, read_and_check(raw), d.score, crop, (d.x1, d.y1, d.x2, d.y2)))

    result.image_bgr = draw(frame, result.plates, result.vehicles if show_vehicles else [], enhanced)
    result.ms = (time.perf_counter() - t0) * 1000
    return result


class PlateTally:
    """Aggregates plate readings over video frames: one row per distinct plate text."""

    def __init__(self):
        self.seen = defaultdict(lambda: {"count": 0, "best": 0.0, "first": 0.0, "crop": None, "check": None})

    def add(self, plates, t_seconds: float):
        for p in plates:
            if len(p.text) < 2:
                continue
            s = self.seen[p.text]
            if s["count"] == 0:
                s["first"], s["check"] = t_seconds, p.check
            s["count"] += 1
            if p.score > s["best"]:
                s["best"], s["crop"] = p.score, p.crop_rgb

    def rows(self):
        """[plate, status, details, times seen, best confidence, first seen (s)], most seen first."""
        rows = [[t, s["check"].label, s["check"].describe(), s["count"], round(s["best"], 3), round(s["first"], 1)]
                for t, s in self.seen.items()]
        return sorted(rows, key=lambda r: -r[3])

    def crops(self):
        return [(self.seen[r[0]]["crop"], r[0]) for r in self.rows() if self.seen[r[0]]["crop"] is not None]


def iter_video(path_in: str, path_out: str, detector: str, ocr: str, conf: float = 0.35,
               show_vehicles: bool = True, light_mode: str = "Auto", frame_step: int = 1,
               max_seconds: float = 0):
    """Analyse every ``frame_step``-th frame and yield ``(frame_index, total_frames, FrameResult, tally)``.

    Skipped frames reuse the last overlay, so the video written to ``path_out`` (H.264, playable in
    browsers) keeps the original frame rate.
    """
    import imageio.v2 as imageio

    cap = cv2.VideoCapture(path_in)
    if not cap.isOpened():
        raise ValueError("Could not read this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    limit = int(fps * max_seconds) if max_seconds else total
    if total:
        limit = min(limit, total) if limit else total

    writer = imageio.get_writer(path_out, fps=fps, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=2, ffmpeg_log_level="error")
    tally = PlateTally()
    last = None
    idx = 0
    try:
        while not limit or idx < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_step == 0:
                last = analyse_frame(frame, detector, ocr, conf, show_vehicles, light_mode)
                tally.add(last.plates, idx / fps)
                annotated = last.image_bgr
                yield idx, limit, last, tally
            elif last is not None:
                # skipped frame: reuse the last analysed frame's boxes
                shown, enhanced = enhance.apply(frame, light_mode)
                annotated = draw(shown, last.plates, last.vehicles if show_vehicles else [], enhanced)
            else:
                annotated = frame
            h, w = annotated.shape[:2]
            writer.append_data(cv2.cvtColor(annotated[: h - h % 2, : w - w % 2], cv2.COLOR_BGR2RGB))
            idx += 1
    finally:
        cap.release()
        writer.close()
