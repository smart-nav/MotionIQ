"""
infer_image.py
Single image / batch image inference, same size+aspect filter as infer_video.py.

Usage:
    python infer_image.py --model yolov9t --image frame.jpg
    python infer_image.py --model yolov9t --image-dir dataset/raw_frames
"""

import argparse
import os
import sys
import glob
import cv2
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger, resolve_weights
from utils.visualization import draw_detections

log = setup_logger("infer_image")
SUPPORTED_MODELS = ["yolov8s", "yolov9t", "rtdetr-l"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--image-dir")
    p.add_argument("--model",        default="yolov9t", choices=SUPPORTED_MODELS)
    p.add_argument("--out",          default="videos/output/images")
    p.add_argument("--imgsz",        type=int,   default=640)
    p.add_argument("--conf",         type=float, default=0.50)
    p.add_argument("--iou",          type=float, default=0.25)
    p.add_argument("--max-det",      type=int,   default=3)
    p.add_argument("--max-box-frac", type=float, default=0.003)
    p.add_argument("--min-box-frac", type=float, default=0.00005)
    p.add_argument("--max-aspect",   type=float, default=3.0)
    p.add_argument("--cpu",          action="store_true")
    p.add_argument("--show",         action="store_true")
    p.add_argument("--weights",      default=None)
    p.add_argument("--config",       default="configs/train_config.yaml")
    return p.parse_args()


def collect_images(args):
    if args.image:
        if not os.path.exists(args.image):
            log.error(f"Not found: {args.image}")
            sys.exit(1)
        return [args.image]
    paths = []
    for ext in IMG_EXTS:
        paths += glob.glob(os.path.join(args.image_dir, f"*{ext}"))
        paths += glob.glob(os.path.join(args.image_dir, f"*{ext.upper()}"))
    if not paths:
        log.error(f"No images in: {args.image_dir}")
        sys.exit(1)
    return sorted(paths)


def filter_detections(dets, frame_h, frame_w, min_frac, max_frac, max_aspect):
    frame_area = frame_h * frame_w
    kept = []
    for det in dets:
        x1, y1, x2, y2, conf = det
        bw, bh = x2 - x1, y2 - y1
        if bh <= 0 or bw <= 0:
            continue
        area_frac = (bw * bh) / frame_area
        aspect    = max(bw, bh) / max(min(bw, bh), 1)
        if min_frac <= area_frac <= max_frac and aspect <= max_aspect:
            kept.append(det)
    return kept


def main():
    args   = parse_args()
    cfg    = load_config(args.config)
    images = collect_images(args)
    os.makedirs(args.out, exist_ok=True)

    weights = args.weights or resolve_weights(args.model, cfg)
    device  = "cpu" if args.cpu else "0"
    from ultralytics import YOLO, RTDETR
    model = RTDETR(weights) if args.model == "rtdetr-l" else YOLO(weights)

    log.info(f"Weights: {weights} | {len(images)} image(s)")

    total_dets = 0
    for i, img_path in enumerate(images):
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        h, w = frame.shape[:2]

        results = model(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                        max_det=100, verbose=False, device=device)
        raw = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cf = float(box.conf[0])
                    raw.append([x1, y1, x2, y2, cf])

        dets = filter_detections(raw, h, w, args.min_box_frac, args.max_box_frac, args.max_aspect)
        dets = sorted(dets, key=lambda x: x[4], reverse=True)[:args.max_det]

        frame = draw_detections(frame, dets, tracker=None, show_trails=False)
        out_path = os.path.join(args.out, f"{Path(img_path).stem}_detected.jpg")
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        total_dets += len(dets)

        log.info(f"[{i+1:04d}/{len(images)}] {Path(img_path).name} -> {len(dets)} detection(s)")

        if args.show:
            cv2.imshow("Ballistics", frame)
            if cv2.waitKey(0 if len(images) == 1 else 300) == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()

    log.info(f"\nDone. {len(images)} images | {total_dets} total detections | output: {args.out}")


if __name__ == "__main__":
    main()
