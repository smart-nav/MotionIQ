# Ballistics

Single-class football detector for aerial, broadcast, and drone footage. Built on YOLOv8 / YOLOv9 / RT-DETR with aggressive size + aspect-ratio filtering to reject the usual false positives on players, referees, and crowd.

Part of [SmartNav](https://smartnav.ai) - modular intelligence for autonomous drones.

---

## Why

Off-the-shelf "person + sports ball" detectors light up every player, referee, and audience face when you point them at a match. Ballistics is tuned for one thing: find the ball, even when it is eight pixels wide from eighty metres up.

The trick is not a fancier model - it is pairing a small, fast detector with two geometry priors:

- **Size.** A football occupies 0.01-0.25% of frame area. A player body is 0.6-1.3%. One threshold separates them cleanly.
- **Aspect ratio.** Footballs are round (~1:1). Standing players are tall (3:1+).

Result: one ball, every frame, no clutter.

---

## Quick start

```bash
# 1. Python 3.11 or 3.12 recommended (3.13+ not yet supported by ultralytics)
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # Windows
# source .venv/bin/activate      # Linux / Mac

# 2. PyTorch (pick one)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# CUDA 12.1:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Everything else
pip install -r requirements.txt

# 4. Grab a dataset (see dataset/README.md for options)
python scripts/download_keremberke.py

# 5. Train
python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8

# 6. Run on video
python infer_video.py --model yolov9t --video videos/input/match.mp4
```

Trained weights land in `models/weights/<model>/best.pt`. Output video goes to `videos/output/`.

---

## Models

| Model      | Params | Notes                                                |
|------------|--------|------------------------------------------------------|
| YOLOv8s    | 11M    | Strong baseline, well-supported                      |
| YOLOv9t    | 2M     | Recommended default - fast, accurate on tiny objects |
| RT-DETR-L  | 32M    | Best mAP, slower; good for offline analysis          |

Select with `--model yolov9t` (or `yolov8s` / `rtdetr-l`) at train and inference time.

---

## Tuning the filter

Defaults are tuned for 1080p broadcast footage. Twist these if the ball gets lost or player boxes start sneaking back in:

| Flag             | Default | Too many false positives | Ball missed    |
|------------------|---------|--------------------------|----------------|
| `--conf`         | 0.50    | raise to 0.60            | drop to 0.30   |
| `--max-box-frac` | 0.003   | lower to 0.002           | raise to 0.005 |
| `--max-aspect`   | 3.0     | lower to 2.0             | raise to 4.0   |
| `--max-det`      | 3       | lower to 1               | raise to 5     |
| `--iou`          | 0.25    | lower to 0.20            | raise to 0.35  |

For low-altitude shots or very fast ball motion, add `--ball-mode` (lowers conf to 0.40 automatically).

---

## Project layout

```
ballistics/
|-- train.py              # Training entrypoint
|-- evaluate.py           # mAP / P / R on val set
|-- infer_video.py        # Video inference with size + aspect filter
|-- infer_image.py        # Single image or folder inference
|
|-- configs/
|   `-- train_config.yaml # Hyperparameters, augmentation, NMS
|
|-- dataset/
|   `-- README.md         # How to fetch supported datasets
|
|-- scripts/
|   |-- extract_frames.py       # Pull frames from video for labelling
|   |-- extract_tiny_frames.py  # Find the hardest high-altitude frames
|   |-- augment_dataset.py      # Zoom, blur, jitter, haze augmentations
|   |-- tile_dataset.py         # Slice large frames into model-sized tiles
|   |-- benchmark_models.py     # FPS / RAM / mAP comparison across models
|   `-- download_keremberke.py  # Fetch keremberke/football-object-detection
|
`-- utils/
    |-- common.py         # Logger, config, weight resolver
    |-- dataset_utils.py  # Label validation, remapping
    `-- visualization.py  # Boxes, trails, HUD
```

---

## Training tips

The dataset matters far more than the model. Two reliable tricks:

1. **Stage your training.** Run round 1 on a clean ball-only dataset, then fine-tune on harder footage. Each `python train.py --data <new>.yaml` automatically picks up the previous `best.pt` and continues.
2. **Tile high-resolution footage.** `scripts/tile_dataset.py` slices 4K frames into 640px tiles, which makes the football look much bigger relative to the input. Big recall boost on aerial footage.

Augmentation defaults in `configs/train_config.yaml` are tuned for drone-like motion (small rotations, slight perspective, mild HSV shift). Disable mosaic if your dataset is already heavily varied.
