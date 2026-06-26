"""
evaluate.py
Evaluate trained model on validation set. Reports mAP50, mAP50-95, Precision, Recall.

Usage:
    python evaluate.py --model yolov9t
    python evaluate.py --model all --save-json
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger, resolve_weights

log = setup_logger("evaluate")
SUPPORTED_MODELS = ["yolov8s", "yolov9t", "rtdetr-l", "all"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default="yolov9t", choices=SUPPORTED_MODELS)
    p.add_argument("--imgsz",  type=int,   default=640)
    p.add_argument("--conf",   type=float, default=0.10)
    p.add_argument("--iou",    type=float, default=0.45)
    p.add_argument("--cpu",    action="store_true")
    p.add_argument("--data",   default=None)
    p.add_argument("--config", default="configs/train_config.yaml")
    p.add_argument("--save-json", action="store_true")
    return p.parse_args()


def evaluate_model(model_name, args, cfg):
    from ultralytics import YOLO, RTDETR

    weights = resolve_weights(model_name, cfg)
    if not os.path.exists(weights):
        log.warning(f"Weights not found for {model_name}: {weights}. Skipping.")
        return {}

    data_yaml = args.data or cfg["data_yaml"]
    device = "cpu" if args.cpu else "0"

    log.info(f"\n{'='*50}\nEvaluating: {model_name}\n  Weights: {weights}\n{'='*50}")
    t0 = time.time()

    model = RTDETR(weights) if model_name == "rtdetr-l" else YOLO(weights)
    metrics = model.val(data=data_yaml, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, device=device, split="val", verbose=True)
    elapsed = time.time() - t0

    results = {"model": model_name, "weights": weights, "imgsz": args.imgsz,
              "conf": args.conf, "eval_time_s": round(elapsed, 2)}

    if hasattr(metrics, "box"):
        results.update({
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        })
        log.info(f"\n  mAP50:{results['mAP50']:.4f}  mAP50-95:{results['mAP50-95']:.4f}  "
                 f"P:{results['precision']:.4f}  R:{results['recall']:.4f}")

    return results


def main():
    args = parse_args()
    cfg = load_config(args.config)
    models = ["yolov8s", "yolov9t", "rtdetr-l"] if args.model == "all" else [args.model]

    all_results = [r for m in models if (r := evaluate_model(m, args, cfg))]
    if not all_results:
        log.error("No models evaluated.")
        return

    log.info("\n" + "="*65)
    log.info(f"{'MODEL':<15}{'mAP50':>8}{'mAP50-95':>10}{'PRECISION':>11}{'RECALL':>8}")
    for r in all_results:
        log.info(f"{r['model']:<15}{r.get('mAP50','N/A'):>8}{r.get('mAP50-95','N/A'):>10}"
                 f"{r.get('precision','N/A'):>11}{r.get('recall','N/A'):>8}")

    if args.save_json:
        os.makedirs("logs", exist_ok=True)
        with open("logs/eval_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
        log.info("Saved -> logs/eval_results.json")


if __name__ == "__main__":
    main()
