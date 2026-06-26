"""
utils/common.py
Shared utilities for the Ballistics.
"""

import os
import yaml
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any


def setup_logger(name: str, log_dir: str = "logs", level=logging.INFO) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s | %(name)s | %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        try:
            fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"), encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except (PermissionError, OSError):
            pass
        logger.addHandler(sh)
    return logger


def load_config(path: str = "configs/train_config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_weights(model_name: str, config: Optional[Dict] = None) -> str:
    """
    Look for trained weights in models/weights/<model_name>/.
    Fall back to base pretrained weights if not found.
    """
    trained_dirs = [
        f"models/weights/{model_name}/best.pt",
        f"models/weights/{model_name}/weights/best.pt",
    ]
    for path in trained_dirs:
        if os.path.exists(path):
            return path

    if config:
        base = config.get("models", {}).get(model_name, {}).get("base")
        if base:
            return base

    defaults = {
        "yolov8s": "yolov8s.pt",
        "yolov9t": "yolov9t.pt",
        "rtdetr-l": "rtdetr-l.pt",
    }
    return defaults.get(model_name, "yolov8s.pt")


class Timer:
    def __init__(self):
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start

    def eta(self, done: int, total: int) -> str:
        elapsed = self.elapsed()
        if done == 0:
            return "N/A"
        rate = done / elapsed
        remaining = (total - done) / rate
        m, s = divmod(int(remaining), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


def ensure_dirs(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def latest_output_path(video_path: str, suffix: str = "_detected") -> str:
    stem = Path(video_path).stem
    out_dir = "videos/output"
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{stem}{suffix}.mp4")
