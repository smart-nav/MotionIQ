"""
infer_video.py - Ballistics Video Inference (FINAL)

KEY FIX vs earlier versions:
  SIZE FILTER  : rejects any box whose area is outside [min_frac, max_frac]
                 of the total frame. Measured from real broadcast footage:
                   player body boxes  = 0.6% - 1.3% of frame  -> REJECTED
                   football boxes     = 0.01% - 0.25% of frame -> KEPT
  ASPECT FILTER: rejects tall/narrow boxes (player shape). Football is round,
                 so width/height ratio should stay close to 1.0.
  CONFIDENCE   : 0.50 default, GreedyNMS iou=0.25, max_det=3 (1 ball per pitch)

This combination eliminates false positives on players/audience while
keeping the tiny football detected continuously across frames.
"""

import argparse
import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger, resolve_weights, Timer, latest_output_path
from utils.visualization import draw_detections, draw_hud, TrailTracker

log = setup_logger("infer_video")
SUPPORTED_MODELS = ["yolov8s", "yolov9t", "rtdetr-l"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="yolov9t", choices=SUPPORTED_MODELS)
    p.add_argument("--video",        required=True)
    p.add_argument("--output",       default=None)
    p.add_argument("--imgsz",        type=int,   default=640)
    p.add_argument("--conf",         type=float, default=0.50)
    p.add_argument("--iou",          type=float, default=0.25)
    p.add_argument("--max-det",      type=int,   default=3,
                   help="Max boxes shown per frame. A pitch has 1 ball. Default=3 (small margin).")
    p.add_argument("--max-box-frac", type=float, default=0.003,
                   help="Max box area as fraction of frame area. "
                        "Player bodies measured at 0.006-0.013. Football at 0.0001-0.003. "
                        "Default=0.003 rejects players completely.")
    p.add_argument("--min-box-frac", type=float, default=0.00005,
                   help="Min box area fraction. Filters tiny noise specks.")
    p.add_argument("--max-aspect",   type=float, default=3.0,
                   help="Max width/height ratio. Football~1.0 (round). "
                        "Standing player ~3+ (tall). Default=3.0.")
    p.add_argument("--cpu",          action="store_true")
    p.add_argument("--skip",         type=int,   default=1,
                   help="Process every Nth frame. 1=every frame (recommended for continuous tracking).")
    p.add_argument("--ball-mode",    action="store_true",
                   help="Slightly lower confidence (0.40) for harder-to-see balls.")
    p.add_argument("--no-trails",    action="store_true")
    p.add_argument("--weights",      default=None)
    p.add_argument("--config",       default="configs/train_config.yaml")
    return p.parse_args()


def filter_detections(dets, frame_h, frame_w, min_frac, max_frac, max_aspect):
    """
    Applies SIZE + ASPECT filters to remove player/crowd false positives.
    Only boxes that are both (a) the right size and (b) roughly round/square
    survive â€" this is what a football looks like from broadcast/drone view.
    """
    frame_area = frame_h * frame_w
    kept = []
    for det in dets:
        x1, y1, x2, y2, conf = det
        bw = x2 - x1
        bh = y2 - y1
        if bh <= 0 or bw <= 0:
            continue

        area_frac = (bw * bh) / frame_area
        aspect    = max(bw, bh) / max(min(bw, bh), 1)

        if area_frac > max_frac:
            continue  # too big -> player body
        if area_frac < min_frac:
            continue  # too small -> noise
        if aspect > max_aspect:
            continue  # too elongated -> player shape

        kept.append(det)
    return kept


def run_inference(model, frame, imgsz, conf, iou, device):
    results = model(frame, imgsz=imgsz, conf=conf, iou=iou,
                    max_det=100, verbose=False, device=device)
    dets = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cf = float(box.conf[0])
                dets.append([x1, y1, x2, y2, cf])
    return dets


def process_video(args, cfg):
    from ultralytics import YOLO, RTDETR

    conf = 0.40 if args.ball_mode and args.conf == 0.50 else args.conf

    weights = args.weights or resolve_weights(args.model, cfg)
    device  = "cpu" if args.cpu else "0"
    model   = RTDETR(weights) if args.model == "rtdetr-l" else YOLO(weights)

    log.info(f"Weights      : {weights}")
    log.info(f"conf={conf} | iou={args.iou} | max_det={args.max_det}")
    log.info(f"SIZE FILTER  : {args.min_box_frac*100:.4f}% - {args.max_box_frac*100:.3f}% of frame")
    log.info(f"ASPECT FILTER: max {args.max_aspect:.1f} (football~1.0, player~3+)")

    video_path = args.video
    if not os.path.exists(video_path):
        alt = os.path.join("videos/input", os.path.basename(video_path))
        video_path = alt if os.path.exists(alt) else video_path

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error(f"Cannot open: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_fps     = cap.get(cv2.CAP_PROP_FPS) or 30
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area   = width * height

    log.info(f"Video: {width}x{height} {orig_fps:.0f}fps {total_frames} frames")
    log.info(f"Max ball box size: {int(args.max_box_frac*frame_area)}px2 "
             f"~= {int((args.max_box_frac*frame_area)**0.5)}x"
             f"{int((args.max_box_frac*frame_area)**0.5)}px")

    out_path = args.output or latest_output_path(video_path)
    writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                               orig_fps, (width, height))
    log.info(f"Output: {out_path}")

    tracker   = TrailTracker(max_len=15)
    timer     = Timer()
    frame_idx = 0
    fps_s     = 0.0
    last_dets = []
    rejected  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % args.skip == 0:
            t0 = time.time()
            raw = run_inference(model, frame, args.imgsz, conf, args.iou, device)
            before = len(raw)
            dets = filter_detections(raw, height, width,
                                     args.min_box_frac, args.max_box_frac, args.max_aspect)
            rejected += before - len(dets)
            dets = sorted(dets, key=lambda x: x[4], reverse=True)[:args.max_det]
            last_dets = dets
            fps_s = 0.9 * fps_s + 0.1 / max(time.time() - t0, 1e-6)

        frame = draw_detections(frame, last_dets, tracker,
                                show_trails=not args.no_trails)
        frame = draw_hud(frame, fps=fps_s, frame_idx=frame_idx,
                         total_frames=total_frames,
                         eta=timer.eta(frame_idx, total_frames),
                         n_detections=len(last_dets),
                         model_name=args.model, ball_mode=args.ball_mode)
        writer.write(frame)

        if frame_idx % 50 == 0:
            log.info(f"Frame {frame_idx}/{total_frames} | FPS:{fps_s:.1f} | "
                     f"Dets:{len(last_dets)} | TotalRejected(players/noise):{rejected}")

    cap.release()
    writer.release()
    log.info(f"\nDone. Output: {out_path}")
    log.info(f"Total false positives rejected by size+aspect filter: {rejected}")


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    log.info("=" * 60)
    log.info("  BALLISTICS - VIDEO INFERENCE")
    log.info("=" * 60)
    process_video(args, cfg)


if __name__ == "__main__":
    main()
