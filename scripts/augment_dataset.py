"""
scripts/augment_dataset.py
===========================
Ballistics â€" Dataset Augmentation

Generates augmented copies of training images with:
  â€¢ Zoom-out (simulates higher altitude, makes football tinier)
  â€¢ Gaussian blur (motion/compression blur)
  â€¢ Drone jitter (small random affine distortions)
  â€¢ Brightness/contrast shifts (lighting conditions)
  â€¢ Aerial haze (fog overlay)
  â€¢ Mosaic-style tiling for context variety

All labels are correctly transformed alongside images.

Usage:
  python scripts/augment_dataset.py
  python scripts/augment_dataset.py --split train --factor 3 --out dataset/augmented
"""

import argparse
import os
import sys
import cv2
import numpy as np
import glob
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from utils.common import setup_logger

log = setup_logger("augment_dataset")

random.seed(42)
np.random.seed(42)


def parse_args():
    p = argparse.ArgumentParser(description="Augment Ballistics dataset")
    p.add_argument("--dataset", default="dataset/Soccer_New.v1i.yolov8")
    p.add_argument("--split",   default="train",  help="Split to augment: train | valid | all")
    p.add_argument("--factor",  type=int, default=3, help="Augmentation multiplier per image")
    p.add_argument("--out",     default=None, help="Output dir (default: augments in-place)")
    p.add_argument("--zoom-out-only", action="store_true", help="Only apply zoom-out augmentation")
    return p.parse_args()


# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
# Label helpers (YOLO format: cls cx cy w h, normalized)
# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

def load_labels(label_path: str):
    if not os.path.exists(label_path):
        return []
    labels = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                labels.append([int(parts[0])] + [float(v) for v in parts[1:]])
    return labels


def save_labels(label_path: str, labels: list):
    with open(label_path, "w") as f:
        for lb in labels:
            f.write(f"{lb[0]} {lb[1]:.6f} {lb[2]:.6f} {lb[3]:.6f} {lb[4]:.6f}\n")


def clip_label(lb: list) -> list:
    """Clip cx, cy, w, h to valid [0,1] range."""
    cls, cx, cy, w, h = lb
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w  = max(0.001, min(1.0, w))
    h  = max(0.001, min(1.0, h))
    return [cls, cx, cy, w, h]


# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
# Augmentation functions
# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

def aug_zoom_out(image: np.ndarray, labels: list,
                 min_scale: float = 0.5, max_scale: float = 0.85) -> tuple:
    """
    Zoom-out: place image on a background at reduced scale.
    Simulates higher drone altitude (football becomes tinier).
    """
    h, w = image.shape[:2]
    scale = random.uniform(min_scale, max_scale)
    new_h, new_w = int(h * scale), int(w * scale)

    # Random grass-like background
    bg_color = (
        random.randint(50, 90),
        random.randint(100, 150),
        random.randint(40, 80),
    )
    canvas = np.full((h, w, 3), bg_color, dtype=np.uint8)

    # Random placement
    y_off = random.randint(0, h - new_h)
    x_off = random.randint(0, w - new_w)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    # Transform labels
    new_labels = []
    for lb in labels:
        cls, cx, cy, bw, bh = lb
        # Convert to canvas coordinates
        new_cx = (x_off + cx * new_w) / w
        new_cy = (y_off + cy * new_h) / h
        new_bw = bw * scale
        new_bh = bh * scale
        new_labels.append(clip_label([cls, new_cx, new_cy, new_bw, new_bh]))

    return canvas, new_labels


def aug_blur(image: np.ndarray, labels: list,
             min_k: int = 1, max_k: int = 5) -> tuple:
    """Gaussian blur to simulate motion blur / compression artifacts."""
    k = random.choice([1, 3, 5, 7])
    k = min(k, max_k * 2 - 1)
    if k > 1:
        image = cv2.GaussianBlur(image, (k, k), 0)
    return image, labels


def aug_jitter(image: np.ndarray, labels: list,
               max_translate: float = 0.03,
               max_rotate: float = 5.0,
               max_scale: float = 0.05) -> tuple:
    """Drone jitter: small affine distortion."""
    h, w = image.shape[:2]

    angle = random.uniform(-max_rotate, max_rotate)
    tx    = random.uniform(-max_translate * w, max_translate * w)
    ty    = random.uniform(-max_translate * h, max_translate * h)
    sc    = random.uniform(1.0 - max_scale, 1.0 + max_scale)

    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, sc)
    M[0, 2] += tx
    M[1, 2] += ty

    image = cv2.warpAffine(image, M, (w, h),
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)

    # Transform labels (approximate â€" rotate centre point)
    import math
    cos_a = math.cos(math.radians(-angle)) * sc
    sin_a = math.sin(math.radians(-angle)) * sc

    new_labels = []
    for lb in labels:
        cls, cx, cy, bw, bh = lb
        px = cx * w - w / 2
        py = cy * h - h / 2
        new_px = cos_a * px - sin_a * py + tx + w / 2
        new_py = sin_a * px + cos_a * py + ty + h / 2
        new_cx = new_px / w
        new_cy = new_py / h
        new_labels.append(clip_label([cls, new_cx, new_cy, bw * sc, bh * sc]))

    return image, new_labels


def aug_brightness(image: np.ndarray, labels: list,
                   alpha_range=(0.7, 1.3), beta_range=(-30, 30)) -> tuple:
    """Random brightness/contrast."""
    alpha = random.uniform(*alpha_range)
    beta  = random.randint(*beta_range)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return image, labels


def aug_haze(image: np.ndarray, labels: list,
             max_intensity: float = 0.25) -> tuple:
    """Aerial haze / fog overlay to simulate atmospheric scattering."""
    intensity = random.uniform(0.0, max_intensity)
    haze = np.full_like(image, 200, dtype=np.uint8)  # light grey
    image = cv2.addWeighted(image, 1 - intensity, haze, intensity, 0)
    return image, labels


def aug_flip_horizontal(image: np.ndarray, labels: list) -> tuple:
    image = cv2.flip(image, 1)
    new_labels = []
    for lb in labels:
        cls, cx, cy, bw, bh = lb
        new_labels.append([cls, 1.0 - cx, cy, bw, bh])
    return image, new_labels


# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
# Augmentation pipeline
# â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

def augment_image(image: np.ndarray, labels: list, zoom_out_only: bool = False) -> tuple:
    """Apply a random combination of augmentations."""
    aug_fns = [aug_zoom_out, aug_blur, aug_jitter, aug_brightness, aug_haze, aug_flip_horizontal]
    if zoom_out_only:
        aug_fns = [aug_zoom_out]

    random.shuffle(aug_fns)
    # Always apply zoom-out; randomly apply others
    applied = [aug_zoom_out]
    for fn in aug_fns:
        if fn != aug_zoom_out and random.random() > 0.5:
            applied.append(fn)

    for fn in applied:
        image, labels = fn(image, labels)

    return image, labels


def process_split(dataset_root: str, split: str, factor: int, out_dir: str,
                  zoom_out_only: bool):
    img_dir   = os.path.join(dataset_root, split, "images")
    label_dir = os.path.join(dataset_root, split, "labels")

    if not os.path.exists(img_dir):
        log.warning(f"Split '{split}' not found at {img_dir}")
        return

    out_img_dir   = os.path.join(out_dir, split, "images") if out_dir else img_dir
    out_label_dir = os.path.join(out_dir, split, "labels") if out_dir else label_dir
    os.makedirs(out_img_dir,   exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    images = glob.glob(os.path.join(img_dir, "*.jpg")) + \
             glob.glob(os.path.join(img_dir, "*.png"))

    log.info(f"[{split}] {len(images)} source images Ã- {factor} augmentations")

    generated = 0
    for img_path in images:
        stem = Path(img_path).stem
        label_path = os.path.join(label_dir, stem + ".txt")

        image = cv2.imread(img_path)
        if image is None:
            continue
        labels = load_labels(label_path)
        if not labels:
            continue  # Skip unannotated images

        for i in range(factor):
            aug_img, aug_labels = augment_image(image.copy(), [lb[:] for lb in labels], zoom_out_only)

            out_img_name   = f"{stem}_aug{i:02d}.jpg"
            out_label_name = f"{stem}_aug{i:02d}.txt"

            cv2.imwrite(os.path.join(out_img_dir, out_img_name), aug_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            save_labels(os.path.join(out_label_dir, out_label_name), aug_labels)
            generated += 1

    log.info(f"[{split}] Generated {generated} augmented samples â†' {out_img_dir}")


def main():
    args = parse_args()
    out_dir = args.out  # None = augment in-place alongside originals

    splits = ["train", "valid"] if args.split == "all" else [args.split]

    log.info("=" * 50)
    log.info("  Ballistics - Dataset Augmentation")
    log.info("=" * 50)
    log.info(f"Dataset  : {args.dataset}")
    log.info(f"Splits   : {splits}")
    log.info(f"Factor   : Ã-{args.factor}")
    log.info(f"Zoom-out only: {args.zoom_out_only}")
    log.info(f"Output   : {out_dir or '(in-place)'}")

    for split in splits:
        process_split(args.dataset, split, args.factor, out_dir, args.zoom_out_only)

    log.info("\nâœ… Augmentation complete.")
    log.info("   Re-run train.py to retrain with augmented data.")


if __name__ == "__main__":
    main()
