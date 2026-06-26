"""
utils/dataset_utils.py
Dataset validation, label inspection, and conversion utilities.
Handles OneDrive file-lock PermissionErrors gracefully.
"""

import os
import glob
from typing import Tuple, List
from utils.common import setup_logger

log = setup_logger("dataset_utils")


def count_dataset(split_dir: str) -> Tuple[int, int]:
    imgs   = glob.glob(os.path.join(split_dir, "images", "*.*"))
    labels = glob.glob(os.path.join(split_dir, "labels", "*.txt"))
    return len(imgs), len(labels)


def validate_labels(label_dir: str, expected_class: int = 0) -> List[str]:
    """Check all .txt label files. Skips locked/unreadable files (OneDrive)."""
    bad = []
    for f in glob.glob(os.path.join(label_dir, "*.txt")):
        try:
            with open(f, encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        cls_id = int(parts[0])
                    except ValueError:
                        continue
                    if cls_id != expected_class:
                        bad.append(f)
                        break
        except (PermissionError, OSError):
            continue
    return bad


def remap_labels_to_football_only(label_dir: str, football_class_id: int = 0,
                                  keep_only: bool = True) -> int:
    """Remap football_class_id -> 0, drop all other classes."""
    modified = 0
    for f in glob.glob(os.path.join(label_dir, "*.txt")):
        try:
            lines = []
            changed = False
            with open(f, encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        cls_id = int(parts[0])
                    except ValueError:
                        continue
                    if cls_id == football_class_id:
                        parts[0] = "0"
                        lines.append(" ".join(parts) + "\n")
                        changed = True
                    elif keep_only:
                        changed = True
            if changed:
                with open(f, "w", encoding="utf-8") as fp:
                    fp.writelines(lines)
                modified += 1
        except (PermissionError, OSError):
            continue
    return modified


def print_dataset_summary(dataset_root: str = "dataset/football"):
    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(dataset_root, split)
        if not os.path.exists(split_dir):
            continue
        n_imgs, n_labels = count_dataset(split_dir)
        label_dir = os.path.join(split_dir, "labels")
        bad = validate_labels(label_dir)
        log.info(f"[{split}] images={n_imgs} | labels={n_labels} | bad_class_files={len(bad)}")
        if bad:
            log.warning(f"  Files with non-football classes: {bad[:5]}")


def check_tiny_objects(label_dir: str, size_threshold: float = 0.03) -> int:
    tiny_count = 0
    for f in glob.glob(os.path.join(label_dir, "*.txt")):
        try:
            with open(f, encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        w, h = float(parts[3]), float(parts[4])
                        if w < size_threshold or h < size_threshold:
                            tiny_count += 1
                    except ValueError:
                        continue
        except (PermissionError, OSError):
            continue
    return tiny_count
