"""
download_keremberke.py
=======================
Downloads keremberke/football-object-detection from HuggingFace
and converts it to YOLO format, keeping ONLY the football/ball class.

Original dataset classes (auto-detected at runtime, printed below):
  Typically: ball, goalkeeper, player, referee

This script keeps ONLY the ball class, remaps it to class 0,
and saves directly into: dataset/keremberke_football/

Usage:
    python scripts/download_keremberke.py
"""

import os
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Installing datasets library...")
    os.system(f"{sys.executable} -m pip install datasets pillow --quiet")
    from datasets import load_dataset

OUT_ROOT = Path("dataset/keremberke_football")
SPLITS_MAP = {"train": "train", "validation": "valid", "test": "test"}

BALL_KEYWORDS = ["ball", "football"]


def find_ball_class_id(category_names):
    """Auto-detect which class ID corresponds to the ball."""
    for idx, name in enumerate(category_names):
        if any(k in name.lower() for k in BALL_KEYWORDS):
            return idx
    return None


def convert_split(ds_split, split_name, ball_class_id, category_names):
    img_dir = OUT_ROOT / split_name / "images"
    lbl_dir = OUT_ROOT / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_images = 0
    n_ball_boxes = 0
    n_skipped_empty = 0

    for i, example in enumerate(ds_split):
        image = example["image"]
        width = example["width"]
        height = example["height"]
        objects = example["objects"]

        bboxes = objects.get("bbox", [])
        categories = objects.get("category", [])

        lines = []
        for bbox, cat_id in zip(bboxes, categories):
            if cat_id != ball_class_id:
                continue  # skip players, referees, goalkeepers

            # bbox format in this dataset is COCO-style: [x_min, y_min, w, h]
            x_min, y_min, bw, bh = bbox
            cx = (x_min + bw / 2) / width
            cy = (y_min + bh / 2) / height
            nw = bw / width
            nh = bh / height
            cx, cy, nw, nh = [max(0.0, min(1.0, v)) for v in (cx, cy, nw, nh)]
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if not lines:
            n_skipped_empty += 1
            continue  # keep only images that contain a ball

        img_name = f"{split_name}_{i:05d}.jpg"
        lbl_name = f"{split_name}_{i:05d}.txt"

        image.convert("RGB").save(img_dir / img_name, quality=95)
        with open(lbl_dir / lbl_name, "w") as f:
            f.write("\n".join(lines) + "\n")

        n_images += 1
        n_ball_boxes += len(lines)

        if (i + 1) % 100 == 0:
            print(f"  [{split_name}] processed {i+1} examples...")

    print(f"[{split_name}] DONE: {n_images} images saved | "
          f"{n_ball_boxes} ball boxes | {n_skipped_empty} skipped (no ball)")
    return n_images


def main():
    print("=" * 60)
    print("  Downloading keremberke/football-object-detection")
    print("=" * 60)

    ds = load_dataset("keremberke/football-object-detection")

    first_split = list(ds.keys())[0]
    features = ds[first_split].features
    category_names = features["objects"].feature["category"].names
    print(f"\nCategory names found: {category_names}")

    ball_class_id = find_ball_class_id(category_names)
    if ball_class_id is None:
        print("\nWARNING: Could not auto-detect ball class!")
        print(f"Available classes: {list(enumerate(category_names))}")
        print("Edit BALL_KEYWORDS in this script or set ball_class_id manually.")
        sys.exit(1)

    print(f"Ball class ID detected: {ball_class_id} ('{category_names[ball_class_id]}')")
    print(f"Output folder: {OUT_ROOT}\n")

    total = 0
    for hf_split, out_split in SPLITS_MAP.items():
        if hf_split not in ds:
            print(f"  (skipping '{hf_split}' - not present in dataset)")
            continue
        total += convert_split(ds[hf_split], out_split, ball_class_id, category_names)

    yaml_content = """path: dataset/keremberke_football
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: football
"""
    with open(OUT_ROOT / "data.yaml", "w") as f:
        f.write(yaml_content)

    print(f"\nTotal images with football: {total}")
    print(f"data.yaml written: {OUT_ROOT / 'data.yaml'}")
    print(f"\nTrain with:")
    print(f"  python train.py --model yolov9t --epochs 50 --imgsz 640 --batch 8 --data {OUT_ROOT}/data.yaml")


if __name__ == "__main__":
    main()
