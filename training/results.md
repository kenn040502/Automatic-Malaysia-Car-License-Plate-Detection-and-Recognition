# Test-set results

165 test images, 198 verified test plate crops.

## Detection

| Detector | Plate mAP@0.5 | Precision | Recall | Mean IoU | Car AP@0.5 | ms/img |
|---|---|---|---|---|---|---|
| YOLOv8 | 0.921 | 0.802 | 0.956 | 0.772 | 0.939 | 15 |
| SSD (VGG-16) | 0.838 | 0.902 | 0.588 | 0.779 | 0.972 | 32 |
| Pretrained YOLOv9 (generic) | 0.632 | 0.722 | 0.637 | 0.690 | 0.574 | 34 |

Precision / recall at confidence 0.35.

## OCR

| OCR | Plate accuracy | (without correction) | Char accuracy | CER | ms/plate |
|---|---|---|---|---|---|
| CRNN | 48.0% | 48.0% | 86.8% | 0.132 | 8 |
| TrOCR (ViT) | 81.3% | 81.3% | 96.2% | 0.038 | 97 |
| Pretrained plate OCR (generic) | 72.2% | 72.2% | 91.4% | 0.086 | 13 |

## Low light (simulated night, Extension 2)

Pipeline: YOLOv8 + TrOCR (ViT)

| Enhancement | Plates detected | Plates read exactly |
|---|---|---|
| Off | 92.4% | 75.8% |
| On | 94.9% | 75.8% |
