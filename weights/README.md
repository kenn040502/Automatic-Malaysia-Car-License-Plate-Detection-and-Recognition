# Model weights (not in git)

The training scripts write here; the app reads from here, or downloads the GitHub release `weights-v1`.

| File / folder | Model | Written by |
|---|---|---|
| `yolov8_plate.pt` | YOLOv8 detector (classes `car`, `plate`) | `training/train_yolo.py` |
| `ssd_plate.pth` | SSD300-VGG16 detector (state_dict) | `training/train_ssd.py` |
| `crnn_plate.pth` | CRNN plate reader (state_dict) | `training/train_crnn.py` |
| `trocr_plate/` | TrOCR plate reader (`save_pretrained` folder) | `training/train_trocr.py` |
| `metrics.json` | test-set results shown in the app | `training/evaluate.py` |

Pack them for the release with `python training/pack_weights.py` (see training/README.md, step 7).
