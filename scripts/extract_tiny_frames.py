"""
scripts/extract_tiny_frames.py
===============================
Extract the HARDEST high-altitude frames for dataset improvement.
Specifically targets frames where:
  - Football is tiny (small bounding boxes)
  - Image is blurry (motion blur / compression)
  - High-altitude perspective (uniform green background)

Use the output to annotate and add to your training set to improve
tiny-football recall.

Usage:
  python scripts/extract_tiny_frames.py --video drone.mp4 --out dataset/hard_frames
  python scripts/extract_tiny_frames.py --video drone.mp4 --model yolov8s --conf 0.05
"""

import argparse
import os
import sys
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from utils.common import setup_logger, load_config, resolve_weights

log = setup_logger("extract_tiny_frames")


def parse_args():
    p = argparse.ArgumentParser(description="Extract hard high-altitude tiny-football frames")
    p.add_argument("--video",    required=True)
    p.add_argument("--out",      default="dataset/hard_frames")
    p.add_argument("--model",    default="yolov8s")
    p.add_argument("--conf",     type=float, default=0.05,  help="Very low conf to catch near-misses")
    p.add_argument("--imgsz",    type=int,   default=1280)
    p.add_argument("--every",    type=int,   default=10,    help="Check every N frames")
    p.add_argument("--max",      type=int,   default=300,   help="Max frames to save")
    p.add_argument("--blur-thresh", type=float, default=80.0, help="Laplacian blur threshold (lower=blurrier)")
    p.add_argument("--min-tiny-ratio", type=float, default=0.03, help="Box area ratio to consider tiny")
    p.add_argument("--mode",     default="detected",
                   choices=["detected", "blurry", "all"],
                   help="Extraction mode: detected=frames with low-conf detections, blurry=blurry frames, all=both")
    p.add_argument("--config",   default="configs/train_config.yaml")
    return p.parse_args()


def is_blurry(frame: np.ndarray, threshold: float) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return lap_var < threshold


def detect_tiny_balls(model, frame: np.ndarray, conf: float, imgsz: int,
                       tiny_ratio: float) -> list:
    """Run model, return detections where box is tiny (likely distant football)."""
    h, w = frame.shape[:2]
    results = model(frame, imgsz=imgsz, conf=conf, verbose=False)
    tiny = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            area_ratio = bw * bh
            if area_ratio < tiny_ratio:
                tiny.append({
                    "xyxy": [x1, y1, x2, y2],
                    "conf": float(box.conf[0]),
                    "area_ratio": area_ratio,
                })
    return tiny


def draw_debug(frame, detections):
    out = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
        label = f"⚽ {d['conf']:.2f} ({d['area_ratio']*100:.2f}%)"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 100), 2)
        cv2.putText(out, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 100), 1, cv2.LINE_AA)
    return out


def main():
    args = parse_args()
    cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    debug_dir = os.path.join(args.out, "debug_annotated")
    os.makedirs(debug_dir, exist_ok=True)

    # Load model for detection mode
    model = None
    if args.mode in ["detected", "all"]:
        from ultralytics import YOLO
        weights = resolve_weights(args.model, cfg)
        if os.path.exists(weights):
            log.info(f"Loading model: {weights}")
            model = YOLO(weights)
        else:
            log.warning(f"Weights not found ({weights}), falling back to blurry mode only")
            args.mode = "blurry"

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log.error(f"Cannot open: {args.video}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info(f"Video: {args.video}  |  Frames: {total}")
    log.info(f"Mode: {args.mode}  |  conf: {args.conf}  |  every: {args.every}")

    frame_idx = 0
    saved = 0
    stats = {"blurry": 0, "tiny_detected": 0, "skipped": 0}

    while saved < args.max:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % args.every != 0:
            stats["skipped"] += 1
            continue

        reasons = []

        # Check blur
        if args.mode in ["blurry", "all"]:
            if is_blurry(frame, args.blur_thresh):
                reasons.append("blurry")
                stats["blurry"] += 1

        # Check for tiny detections
        detections = []
        if model and args.mode in ["detected", "all"]:
            detections = detect_tiny_balls(model, frame, args.conf, args.imgsz, args.min_tiny_ratio)
            if detections:
                reasons.append(f"tiny_det({len(detections)})")
                stats["tiny_detected"] += 1

        if reasons or args.mode == "all":
            suffix = "_".join(reasons) if reasons else "sampled"
            fname = f"hard_{frame_idx:06d}_{suffix}.jpg"
            cv2.imwrite(os.path.join(args.out, fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            if detections:
                debug_frame = draw_debug(frame, detections)
                cv2.imwrite(os.path.join(debug_dir, f"dbg_{frame_idx:06d}.jpg"), debug_frame)

            saved += 1
            if saved % 20 == 0:
                log.info(f"  Saved {saved}/{args.max} | blurry={stats['blurry']} | tiny_det={stats['tiny_detected']}")

    cap.release()
    log.info(f"\n✅ Done. Saved {saved} hard frames → {args.out}")
    log.info(f"   Blurry: {stats['blurry']} | Tiny detected: {stats['tiny_detected']}")
    log.info(f"   Debug annotated frames: {debug_dir}")
    log.info(f"\n💡 Next step: annotate these frames with your labeling tool")
    log.info(f"   and add to dataset/Soccer_New.v1i.yolov8/train/")


if __name__ == "__main__":
    main()
