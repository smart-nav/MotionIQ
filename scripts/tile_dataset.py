"""
scripts/tile_dataset.py
========================
Ballistics â€" Dataset Tiling

Slices large aerial images into smaller tiles so the model sees
the football at a larger relative size during training.

For each tile that contains at least one football annotation,
a new image + label pair is generated.

Usage:
  python scripts/tile_dataset.py
  python scripts/tile_dataset.py --tile-size 640 --overlap 0.2 --split train
  python scripts/tile_dataset.py --dataset dataset/Soccer_New.v1i.yolov8 --out dataset/tiled
"""

import argparse
import os
import sys
import cv2
import glob
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from utils.common import setup_logger

log = setup_logger("tile_dataset")


def parse_args():
    p = argparse.ArgumentParser(description="Tile dataset images for tiny-object training")
    p.add_argument("--dataset",    default="dataset/Soccer_New.v1i.yolov8")
    p.add_argument("--out",        default="dataset/tiled")
    p.add_argument("--split",      default="train", choices=["train", "valid", "all"])
    p.add_argument("--tile-size",  type=int, default=640,  help="Tile width/height in pixels")
    p.add_argument("--overlap",    type=float, default=0.25, help="Tile overlap ratio (0â€"0.5)")
    p.add_argument("--min-vis",    type=float, default=0.3,  help="Min label visibility to keep tile")
    p.add_argument("--pad-color",  type=int, nargs=3, default=[80, 120, 60], help="BGR padding color")
    return p.parse_args()


# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
# Label I/O
# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

def load_labels(path: str):
    if not os.path.exists(path):
        return []
    labels = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                labels.append([int(parts[0])] + [float(v) for v in parts[1:]])
    return labels


def yolo_to_xyxy(lb, img_w, img_h):
    cls, cx, cy, bw, bh = lb
    x1 = (cx - bw / 2) * img_w
    y1 = (cy - bh / 2) * img_h
    x2 = (cx + bw / 2) * img_w
    y2 = (cy + bh / 2) * img_h
    return cls, x1, y1, x2, y2


def xyxy_to_yolo(cls, x1, y1, x2, y2, tile_w, tile_h):
    cx = ((x1 + x2) / 2) / tile_w
    cy = ((y1 + y2) / 2) / tile_h
    bw = (x2 - x1) / tile_w
    bh = (y2 - y1) / tile_h
    return [cls, cx, cy, bw, bh]


def clip_box(x1, y1, x2, y2, max_x, max_y):
    return max(0.0, x1), max(0.0, y1), min(float(max_x), x2), min(float(max_y), y2)


def compute_visibility(orig_x1, orig_y1, orig_x2, orig_y2,
                       clip_x1, clip_y1, clip_x2, clip_y2) -> float:
    orig_area = max(1e-6, (orig_x2 - orig_x1) * (orig_y2 - orig_y1))
    clip_area = max(0.0,  (clip_x2 - clip_x1) * (clip_y2 - clip_y1))
    return clip_area / orig_area


# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
# Core tiling
# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

def tile_image(image: np.ndarray, labels: list,
               tile_size: int, overlap: float, min_vis: float,
               pad_color: list):
    h, w = image.shape[:2]
    step = int(tile_size * (1 - overlap))
    step = max(step, 1)

    tiles = []  # (tile_img, tile_labels, row, col)

    for row, y0 in enumerate(range(0, h, step)):
        for col, x0 in enumerate(range(0, w, step)):
            x1 = x0 + tile_size
            y1 = y0 + tile_size

            # Crop (may be smaller at edges)
            crop = image[y0:min(y1, h), x0:min(x1, w)]
            ch, cw = crop.shape[:2]

            # Pad to tile_size if needed
            if ch < tile_size or cw < tile_size:
                pad = np.full((tile_size, tile_size, 3), pad_color, dtype=np.uint8)
                pad[:ch, :cw] = crop
                crop = pad

            # Transform + filter labels
            tile_labels = []
            for lb in labels:
                cls, bx1, by1, bx2, by2 = yolo_to_xyxy(lb, w, h)

                # Shift to tile coordinates
                tx1 = bx1 - x0
                ty1 = by1 - y0
                tx2 = bx2 - x0
                ty2 = by2 - y0

                # Clip to tile bounds
                cx1, cy1, cx2, cy2 = clip_box(tx1, ty1, tx2, ty2, tile_size, tile_size)

                # Skip if barely visible
                vis = compute_visibility(tx1, ty1, tx2, ty2, cx1, cy1, cx2, cy2)
                if vis < min_vis:
                    continue

                # Skip degenerate boxes
                if cx2 - cx1 < 1 or cy2 - cy1 < 1:
                    continue

                tile_labels.append(xyxy_to_yolo(cls, cx1, cy1, cx2, cy2, tile_size, tile_size))

            if tile_labels:  # Only save tiles with at least one football
                tiles.append((crop, tile_labels, row, col))

    return tiles


def process_split(dataset_root: str, split: str, out_root: str,
                  tile_size: int, overlap: float, min_vis: float, pad_color: list):
    img_dir   = os.path.join(dataset_root, split, "images")
    label_dir = os.path.join(dataset_root, split, "labels")

    if not os.path.exists(img_dir):
        log.warning(f"[{split}] Not found: {img_dir}")
        return

    out_img   = os.path.join(out_root, split, "images")
    out_label = os.path.join(out_root, split, "labels")
    os.makedirs(out_img,   exist_ok=True)
    os.makedirs(out_label, exist_ok=True)

    images = glob.glob(os.path.join(img_dir, "*.jpg")) + \
             glob.glob(os.path.join(img_dir, "*.png"))

    total_tiles = 0
    for img_path in images:
        stem = Path(img_path).stem
        label_path = os.path.join(label_dir, stem + ".txt")

        image = cv2.imread(img_path)
        if image is None:
            continue
        labels = load_labels(label_path)
        if not labels:
            continue

        tiles = tile_image(image, labels, tile_size, overlap, min_vis, pad_color)

        for tile_img, tile_labels, row, col in tiles:
            tile_name = f"{stem}_r{row:03d}c{col:03d}"
            cv2.imwrite(os.path.join(out_img, tile_name + ".jpg"), tile_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
            with open(os.path.join(out_label, tile_name + ".txt"), "w") as f:
                for lb in tile_labels:
                    f.write(f"{lb[0]} {lb[1]:.6f} {lb[2]:.6f} {lb[3]:.6f} {lb[4]:.6f}\n")
            total_tiles += 1

    log.info(f"[{split}] Generated {total_tiles} tiles from {len(images)} images â†' {out_img}")
    return total_tiles


def main():
    args = parse_args()
    splits = ["train", "valid"] if args.split == "all" else [args.split]

    log.info("=" * 55)
    log.info("  Ballistics - Dataset Tiling")
    log.info("=" * 55)
    log.info(f"Tile size : {args.tile_size}px  |  Overlap: {args.overlap:.0%}")
    log.info(f"Min vis   : {args.min_vis:.0%}")
    log.info(f"Output    : {args.out}")

    for split in splits:
        process_split(args.dataset, split, args.out,
                      args.tile_size, args.overlap, args.min_vis, args.pad_color)

    # Write data.yaml for tiled dataset
    orig_yaml = os.path.join(args.dataset, "data.yaml")
    tiled_yaml = os.path.join(args.out, "data.yaml")
    if os.path.exists(orig_yaml):
        import yaml
        with open(orig_yaml) as f:
            data = yaml.safe_load(f)
        data["path"] = os.path.abspath(args.out)
        with open(tiled_yaml, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        log.info(f"Tiled data.yaml â†' {tiled_yaml}")

    log.info("\nâœ… Tiling complete.")
    log.info(f"   Use --data {tiled_yaml} in train.py to train on tiled dataset.")


if __name__ == "__main__":
    main()
