"""Object detectors: YOLOv8, SSD300-VGG16 and a public pretrained fallback.

Each detector takes a BGR frame and a confidence threshold and returns a list of ``Detection``
in original-image pixel coordinates. Every detector uses the same two classes: ``car`` and ``plate``.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from . import weights

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ("car", "plate")  # YOLO class ids 0, 1 ; SSD labels 1, 2 (0 = background)


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str  # "plate" or a vehicle class name
    score: float


def _clip(box, w, h):
    x1, y1, x2, y2 = box
    return (int(max(0, min(x1, w - 1))), int(max(0, min(y1, h - 1))),
            int(max(0, min(x2, w))), int(max(0, min(y2, h))))


# ---------------------------------------------------------------- YOLOv8
@lru_cache(maxsize=1)
def _yolo():
    from ultralytics import YOLO

    return YOLO(str(weights.resolve("yolo")))


def detect_yolo(frame_bgr: np.ndarray, conf: float) -> list[Detection]:
    h, w = frame_bgr.shape[:2]
    res = _yolo()(frame_bgr, conf=conf, verbose=False)[0]
    out = []
    for box in res.boxes:
        name = str(res.names[int(box.cls[0])]).lower()
        x1, y1, x2, y2 = _clip(box.xyxy[0].tolist(), w, h)
        out.append(Detection(x1, y1, x2, y2, "plate" if "plate" in name else name, float(box.conf[0])))
    return out


# ---------------------------------------------------------------- SSD
def build_ssd(num_classes: int = len(CLASSES) + 1, pretrained: bool = False):
    """SSD300-VGG16 with its classification head rebuilt for ``num_classes`` (incl. background).

    The legacy code only overwrote ``classification_head.cls_logits``, an attribute torchvision never
    calls, so it silently kept the 91-class COCO head. Replacing the whole head fixes that.
    """
    from torchvision.models.detection import SSD300_VGG16_Weights, ssd300_vgg16
    from torchvision.models.detection import _utils as det_utils
    from torchvision.models.detection.ssd import SSDClassificationHead

    model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1 if pretrained else None,
                         weights_backbone=None)
    in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
    anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(in_channels, anchors, num_classes)
    return model


@lru_cache(maxsize=1)
def _ssd():
    model = build_ssd()
    model.load_state_dict(torch.load(weights.resolve("ssd"), map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def detect_ssd(frame_bgr: np.ndarray, conf: float) -> list[Detection]:
    # torchvision's SSD resizes to 300x300 and normalises internally: feed RGB in [0, 1].
    h, w = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1], dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(DEVICE)
    with torch.no_grad():
        pred = _ssd()([tensor])[0]
    out = []
    for box, label, score in zip(pred["boxes"].tolist(), pred["labels"].tolist(), pred["scores"].tolist()):
        if score < conf or not 1 <= label <= len(CLASSES):
            continue
        x1, y1, x2, y2 = _clip(box, w, h)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append(Detection(x1, y1, x2, y2, CLASSES[label - 1], float(score)))
    return out


# ---------------------------------------------------------------- Pretrained fallback
# Not trained by us: a public YOLOv9-tiny plate detector (open-image-models, ONNX) plus the
# COCO YOLOv8n model for vehicles. Lets the demo run before our own weights exist.
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


@lru_cache(maxsize=1)
def _pretrained():
    from open_image_models import LicensePlateDetector
    from ultralytics import YOLO

    plate = LicensePlateDetector(detection_model="yolo-v9-t-384-license-plate-end2end", conf_thresh=0.05)
    return plate, YOLO("yolov8n.pt")


def detect_pretrained(frame_bgr: np.ndarray, conf: float) -> list[Detection]:
    plate_model, coco = _pretrained()
    h, w = frame_bgr.shape[:2]
    out = []
    for r in plate_model.predict(frame_bgr):
        if r.confidence < conf:
            continue
        b = r.bounding_box
        x1, y1, x2, y2 = _clip((b.x1, b.y1, b.x2, b.y2), w, h)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append(Detection(x1, y1, x2, y2, "plate", float(r.confidence)))
    res = coco(frame_bgr, conf=conf, verbose=False)[0]
    for box in res.boxes:
        name = str(res.names[int(box.cls[0])])
        if name in VEHICLE_CLASSES:
            x1, y1, x2, y2 = _clip(box.xyxy[0].tolist(), w, h)
            out.append(Detection(x1, y1, x2, y2, name, float(box.conf[0])))
    return out


# display name -> (weights key, function)
DETECTORS = {
    "YOLOv8": ("yolo", detect_yolo),
    "SSD (VGG-16)": ("ssd", detect_ssd),
    "Pretrained YOLOv9 (generic)": ("pretrained", detect_pretrained),
}
