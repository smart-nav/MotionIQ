# Datasets

Ballistics is trained on publicly available football detection datasets.
None of them ship with this repo - fetch one (or combine several) yourself.

## Option 1 - HuggingFace: keremberke/football-object-detection

Full-match footage including goal-mouth scenes. Auto-converts to YOLO format
and keeps only the ball class.

```bash
python scripts/download_keremberke.py
```

Output: `dataset/keremberke_football/`

## Option 2 - HuggingFace: martinjolif/football-ball-detection

Clean, single-class ball dataset.

```bash
hf download martinjolif/football-ball-detection --repo-type dataset --local-dir dataset/hf_football
```

## Option 3 - Roboflow Universe

Search "football" / "soccer ball" on https://universe.roboflow.com,
export as YOLOv8, drop the folder here.

## Combining datasets (recommended)

Train in rounds - each round loads the previous `best.pt` and continues.

```bash
python train.py --data dataset/hf_football/data/data.yaml --epochs 100
python train.py --data dataset/keremberke_football/data.yaml --epochs 50
python train.py --data dataset/custom/data.yaml --epochs 30
```
