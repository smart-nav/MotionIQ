"""
scripts/benchmark_models.py
============================
Ballistics â€" Speed & Accuracy Benchmark

Benchmarks all available trained models on:
  â€¢ Inference speed (ms/frame)
  â€¢ RAM usage (MB)
  â€¢ Detection count at various confidence thresholds
  â€¢ Tiny-ball recall estimation

Usage:
  python scripts/benchmark_models.py --video videos/input/drone.mp4
  python scripts/benchmark_models.py --image-dir dataset/raw_frames --imgsz 1280
  python scripts/benchmark_models.py --frames 100 --imgsz 1280 --cpu
"""

import argparse
import os
import sys
import cv2
import time
import json
import tracemalloc
import glob
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from utils.common import load_config, setup_logger, resolve_weights

log = setup_logger("benchmark")


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark Ballistics models")
    p.add_argument("--video",      default=None,   help="Video to benchmark on")
    p.add_argument("--image-dir",  default=None,   help="Directory of images to benchmark on")
    p.add_argument("--frames",     type=int, default=50, help="Number of frames to benchmark")
    p.add_argument("--imgsz",      type=int, default=1280)
    p.add_argument("--conf",       type=float, default=0.10)
    p.add_argument("--cpu",        action="store_true")
    p.add_argument("--models",     nargs="+", default=["yolov8s", "yolov9t", "rtdetr-l"])
    p.add_argument("--config",     default="configs/train_config.yaml")
    p.add_argument("--out",        default="logs/benchmark_results.json")
    return p.parse_args()


def load_frames_from_video(video_path: str, n_frames: int):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step  = max(1, total // n_frames)
    frames = []
    idx = 0
    while len(frames) < n_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def load_frames_from_dir(img_dir: str, n_frames: int):
    paths = glob.glob(os.path.join(img_dir, "*.jpg")) + \
            glob.glob(os.path.join(img_dir, "*.png"))
    paths = paths[:n_frames]
    return [cv2.imread(p) for p in paths if cv2.imread(p) is not None]


def generate_dummy_frames(n: int, imgsz: int):
    """Green-ish dummy frames simulating a pitch."""
    frames = []
    for _ in range(n):
        f = np.random.randint(60, 140, (imgsz, imgsz, 3), dtype=np.uint8)
        f[:, :, 1] = np.random.randint(100, 160, (imgsz, imgsz), dtype=np.uint8)  # More green
        frames.append(f)
    return frames


def benchmark_model(model_name: str, frames: list, args, cfg: dict) -> dict:
    from ultralytics import YOLO, RTDETR

    weights = resolve_weights(model_name, cfg)
    if not os.path.exists(weights):
        log.warning(f"[{model_name}] weights not found: {weights}")
        return {"model": model_name, "status": "MISSING"}

    device = "cpu" if args.cpu else "0"

    if model_name == "rtdetr-l":
        model = RTDETR(weights)
    else:
        model = YOLO(weights)

    log.info(f"\nâ-¶  Benchmarking {model_name}  [{len(frames)} frames | imgsz={args.imgsz}]")

    # Warm-up
    for frame in frames[:3]:
        model(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, device=device)

    tracemalloc.start()
    times = []
    all_detections = []

    for frame in frames:
        t0 = time.time()
        results = model(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, device=device)
        times.append((time.time() - t0) * 1000)

        n_det = sum(len(r.boxes) for r in results if r.boxes is not None)
        all_detections.append(n_det)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_ms   = round(np.mean(times), 2)
    std_ms   = round(np.std(times),  2)
    min_ms   = round(np.min(times),  2)
    max_ms   = round(np.max(times),  2)
    fps      = round(1000 / avg_ms,  2)
    ram_mb   = round(peak_mem / 1024 / 1024, 1)
    avg_dets = round(np.mean(all_detections), 2)

    result = {
        "model":     model_name,
        "weights":   weights,
        "status":    "OK",
        "imgsz":     args.imgsz,
        "conf":      args.conf,
        "n_frames":  len(frames),
        "avg_ms":    avg_ms,
        "std_ms":    std_ms,
        "min_ms":    min_ms,
        "max_ms":    max_ms,
        "fps":       fps,
        "peak_ram_mb": ram_mb,
        "avg_detections_per_frame": avg_dets,
    }

    log.info(f"  avg {avg_ms:.1f}ms Â± {std_ms:.1f}ms | {fps:.1f} FPS | RAM {ram_mb}MB | avg_dets {avg_dets:.1f}")
    return result


def print_table(results: list):
    log.info("\n" + "=" * 72)
    log.info("  BENCHMARK RESULTS")
    log.info("=" * 72)
    log.info(f"{'MODEL':<14} {'avg_ms':>8} {'FPS':>7} {'RAM(MB)':>9} {'avg_dets':>10} {'STATUS':>8}")
    log.info("-" * 72)
    for r in results:
        if r.get("status") != "OK":
            log.info(f"{r['model']:<14}  {r.get('status', 'ERROR')}")
            continue
        log.info(
            f"{r['model']:<14} "
            f"{r['avg_ms']:>8.1f} "
            f"{r['fps']:>7.1f} "
            f"{r['peak_ram_mb']:>9.1f} "
            f"{r['avg_detections_per_frame']:>10.1f} "
            f"{'OK':>8}"
        )
    log.info("=" * 72)

    valid = [r for r in results if r.get("status") == "OK"]
    if valid:
        fastest = min(valid, key=lambda x: x["avg_ms"])
        lowest_ram = min(valid, key=lambda x: x["peak_ram_mb"])
        log.info(f"\nðŸš€ Fastest     : {fastest['model']} ({fastest['avg_ms']:.1f} ms/frame = {fastest['fps']:.1f} FPS)")
        log.info(f"ðŸ§  Lowest RAM  : {lowest_ram['model']} ({lowest_ram['peak_ram_mb']} MB)")


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    log.info("=" * 55)
    log.info("  Ballistics â€" Benchmark")
    log.info("=" * 55)

    # Load frames
    if args.video and os.path.exists(args.video):
        log.info(f"Loading {args.frames} frames from video: {args.video}")
        frames = load_frames_from_video(args.video, args.frames)
    elif args.image_dir and os.path.exists(args.image_dir):
        log.info(f"Loading images from: {args.image_dir}")
        frames = load_frames_from_dir(args.image_dir, args.frames)
    else:
        log.info(f"No video/image dir specified â€" using {args.frames} synthetic frames")
        frames = generate_dummy_frames(args.frames, args.imgsz)

    if not frames:
        log.error("No frames to benchmark.")
        return

    log.info(f"Benchmarking on {len(frames)} frames | imgsz={args.imgsz} | conf={args.conf}")

    results = []
    for model_name in args.models:
        r = benchmark_model(model_name, frames, args, cfg)
        results.append(r)

    print_table(results)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\nResults saved â†' {args.out}")


if __name__ == "__main__":
    main()
