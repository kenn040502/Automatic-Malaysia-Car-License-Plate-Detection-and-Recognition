"""Low-light enhancement (Extension 2).

Dark frames are brightened before detection and OCR:
  1. gamma correction lifts the shadows (strength depends on how dark the frame is), then
  2. CLAHE on the L channel of LAB boosts local contrast so plate characters separate from the plate,
  3. a light bilateral filter suppresses the sensor noise that brightening amplifies.
"""
import cv2
import numpy as np

DARK_THRESHOLD = 80  # mean brightness (0-255) below which a frame counts as low light
MODES = ("Auto", "Always", "Off")


def brightness(frame_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).mean())


def is_low_light(frame_bgr: np.ndarray) -> bool:
    return brightness(frame_bgr) < DARK_THRESHOLD


def enhance(frame_bgr: np.ndarray) -> np.ndarray:
    mean = max(brightness(frame_bgr), 1.0)
    # gamma < 1 brightens; aim the mean towards ~110, never darken
    gamma = float(np.clip(np.log(110 / 255) / np.log(mean / 255), 0.35, 1.0))
    lut = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    out = cv2.LUT(frame_bgr, lut)

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(out, 5, 40, 40)


def apply(frame_bgr: np.ndarray, mode: str = "Auto"):
    """Returns (frame to analyse, whether enhancement was applied)."""
    if mode == "Always" or (mode == "Auto" and is_low_light(frame_bgr)):
        return enhance(frame_bgr), True
    return frame_bgr, False


def darken(frame_bgr: np.ndarray, rng=np.random) -> np.ndarray:
    """Training augmentation: simulate a night shot (darker, lower contrast, sensor noise)."""
    factor = rng.uniform(0.15, 0.5)
    gamma = rng.uniform(1.2, 2.2)
    img = ((frame_bgr / 255.0) ** gamma * factor * 255)
    img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
