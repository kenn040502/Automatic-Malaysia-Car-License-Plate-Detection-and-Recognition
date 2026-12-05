"""OCR engines: CRNN, TrOCR (ViT), Tesseract and a public pretrained fallback.

Each engine takes a plate crop as an RGB numpy array and returns the raw text (uppercase A-Z0-9).
Plate-format correction happens afterwards in ``plate_rules``.
The CRNN model and its preprocessing live here so training (training/train_crnn.py) and the app share them.
"""
import os
import shutil
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn as nn

from . import weights
from .detectors import DEVICE
from .plate_rules import clean

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CRNN_SIZE = (320, 64)  # (width, height)


# ---------------------------------------------------------------- CRNN
class CRNN(nn.Module):
    """CNN feature extractor -> 2-layer BiLSTM -> per-column character logits, trained with CTC.

    The CNN is ResNet-18 up to layer3 (ImageNet-pretrained for training), with layer3 striding only
    vertically so 320 px of plate width become 40 time steps. The 4 feature rows are flattened into
    each column instead of averaged, which keeps where a character sits vertically (two-line plates).

    The 2025 CRNN used a 7-layer CNN trained from scratch. On the rebuilt dataset (711 training plates)
    it stayed at 0 % plate accuracy for 120 epochs; the pretrained backbone starts reading after ~65.
    """

    def __init__(self, alphabet: str = ALPHABET, pretrained: bool = False):
        super().__init__()
        import torchvision

        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        r.layer3[0].conv1.stride = (2, 1)
        r.layer3[0].downsample[0].stride = (2, 1)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.proj = nn.Linear(256 * 4, 256)
        self.rnn = nn.LSTM(256, 256, 2, bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(512, len(alphabet) + 1)  # +1 for the CTC blank (index 0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):                                   # x: (B, 3, 64, 320) RGB in [0, 1]
        x = self.cnn((x - self.mean) / self.std)            # (B, 256, 4, 40)
        b, c, h, w = x.shape
        x = self.proj(x.permute(3, 0, 1, 2).reshape(w, b, c * h))  # (40, B, 256)
        x, _ = self.rnn(x)                                  # (40, B, 512)
        return self.fc(x)                                   # (40, B, classes)


def crnn_preprocess(crop_rgb: np.ndarray) -> torch.Tensor:
    """RGB crop -> (3, 64, 320) float tensor in [0, 1]."""
    img = cv2.resize(crop_rgb, CRNN_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


def ctc_decode(logits: torch.Tensor) -> list[str]:
    """Greedy CTC decoding: best class per column, merge repeats, drop blanks."""
    texts = []
    for seq in logits.permute(1, 0, 2).argmax(2).cpu().numpy():
        out, prev = [], None
        for i in seq:
            if i != 0 and i != prev:
                out.append(ALPHABET[i - 1])
            prev = i
        texts.append("".join(out))
    return texts


@lru_cache(maxsize=1)
def _crnn():
    model = CRNN()
    model.load_state_dict(torch.load(weights.resolve("crnn"), map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def ocr_crnn(crop_rgb: np.ndarray) -> str:
    with torch.no_grad():
        return ctc_decode(_crnn()(crnn_preprocess(crop_rgb).unsqueeze(0).to(DEVICE)))[0]


# ---------------------------------------------------------------- TrOCR (ViT)
@lru_cache(maxsize=1)
def _trocr():
    os.environ.setdefault("USE_TF", "0")  # PyTorch only: don't let transformers import TensorFlow
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    path = str(weights.resolve("trocr"))
    return (TrOCRProcessor.from_pretrained(path),
            VisionEncoderDecoderModel.from_pretrained(path).to(DEVICE).eval())


def ocr_trocr(crop_rgb: np.ndarray) -> str:
    from PIL import Image

    processor, model = _trocr()
    pixels = processor(images=Image.fromarray(crop_rgb), return_tensors="pt").pixel_values.to(DEVICE)
    with torch.no_grad():
        ids = model.generate(pixels, max_new_tokens=24)  # trained on spaced characters: "Q K D 8 3 9 9"
    return clean(processor.batch_decode(ids, skip_special_tokens=True)[0])


# ---------------------------------------------------------------- Tesseract (baseline)
WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None or os.path.exists(WINDOWS_TESSERACT)


def ocr_tesseract(crop_rgb: np.ndarray) -> str:
    import pytesseract

    if shutil.which("tesseract") is None and os.path.exists(WINDOWS_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT
    # upscale small crops, grayscale, denoise, Otsu binarisation; one text line (psm 7)
    scale = max(1.0, 64 / max(crop_rgb.shape[0], 1))
    gray = cv2.cvtColor(cv2.resize(crop_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                        cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 3)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if thresh.mean() < 127:  # Malaysian plates are mostly white text on black: make text dark
        thresh = 255 - thresh
    return clean(pytesseract.image_to_string(thresh, config=f"--psm 7 -c tessedit_char_whitelist={ALPHABET}"))


# ---------------------------------------------------------------- Pretrained fallback
# Not trained by us: fast-plate-ocr's multi-country plate model (ONNX).
@lru_cache(maxsize=1)
def _plate_ocr():
    from fast_plate_ocr import LicensePlateRecognizer

    return LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")


def ocr_pretrained(crop_rgb: np.ndarray) -> str:
    pred = _plate_ocr().run(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))[0]
    return clean(getattr(pred, "plate", pred))


# display name -> (weights key, function)
OCR_ENGINES = {
    "CRNN": ("crnn", ocr_crnn),
    "TrOCR (ViT)": ("trocr", ocr_trocr),
    "Tesseract": ("tesseract", ocr_tesseract),
    "Pretrained plate OCR (generic)": ("pretrained", ocr_pretrained),
}
