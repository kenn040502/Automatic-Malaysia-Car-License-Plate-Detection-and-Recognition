# Test-set results

33 test images, 33 verified test plate crops.

## Detection

| Detector | Plate mAP@0.5 | Precision | Recall | Mean IoU | Car AP@0.5 | ms/img |
|---|---|---|---|---|---|---|
| YOLOv8 | 0.969 | 0.970 | 0.970 | 0.945 | 0.961 | 10 |
| SSD (VGG-16) | 0.959 | 0.627 | 0.970 | 0.883 | 0.949 | 15 |

Precision / recall at confidence 0.35.

## OCR

| OCR | Plate accuracy | (without correction) | Char accuracy | CER | ms/plate |
|---|---|---|---|---|---|
| CRNN | 3.0% | 3.0% | 74.8% | 0.252 | 7 |
| TrOCR (ViT) | 0.0% | 0.0% | 51.0% | 0.490 | 48 |

## Low light (simulated night, Extension 2)

Pipeline: YOLOv8 + CRNN

| Enhancement | Plates detected | Plates read exactly |
|---|---|---|
| Off | 87.9% | 6.1% |
| On | 81.8% | 6.1% |
