"""
train.py
========
Ballistics - Training

Supports: YOLOv8s | YOLOv9t | RT-DETR-L
Fixes applied:
  - Absolute paths so weights save inside project (not PycharmProjects)
  - workers=0 default (Windows-safe)
  - batch=8 default (fits 4GB GPU at imgsz=640)
  - No deprecated label_smoothing / invalid conf param passed to .train()

Usage:
  python train.py --model yolov9t --epochs 100 --imgsz 640 --batch 8
  python train.py --model yolov9t --epochs 50 --imgsz 640 --batch 8 --data dataset/keremberke_football/data.yaml
  python train.py --model yolov9t --resume
"""

import argparse
import os
import sys
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from utils.common import load_config, setup_logger, resolve_weights, ensure_dirs
from utils.dataset_utils import print_dataset_summary, check_tiny_objects

log = setup_logger("train")

SUPPORTED_MODELS = ["yolov8s", "yolov9t", "rtdetr-l"]


def parse_args():
    p = argparse.ArgumentParser(description="Ballistics - Training")
    p.add_argument("--model",      default="yolov9t",  choices=SUPPORTED_MODELS)
    p.add_argument("--epochs",     type=int, default=100)
    p.add_argument("--imgsz",      type=int, default=640)
    p.add_argument("--batch",      type=int, default=8)
    p.add_argument("--workers",    type=int, default=0)
    p.add_argument("--cpu",        action="store_true")
    p.add_argument("--resume",     action="store_true")
    p.add_argument("--data",       default=None)
    p.add_argument("--config",     default="configs/train_config.yaml")
    p.add_argument("--patience",   type=int, default=30)
    p.add_argument("--no-augment", action="store_true")
    return p.parse_args()


def get_device(force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            log.info("CUDA GPU detected - using GPU")
            return "0"
    except ImportError:
        pass
    log.info("No GPU detected - using CPU")
    return "cpu"


def find_data_yaml(cfg: dict, override: str = None) -> str:
    if override:
        p = Path(override)
        return str(p.resolve()) if p.exists() else override
    candidates = [
        ROOT / cfg.get("data_yaml", ""),
        ROOT / "dataset" / "football" / "data.yaml",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return cfg.get("data_yaml", "dataset/football/data.yaml")


def get_weights_out(model_name: str, cfg: dict) -> str:
    raw = cfg.get("models", {}).get(model_name, {}).get(
        "weights_out", f"models/weights/{model_name}")
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def train_yolo(args, cfg: dict):
    from ultralytics import YOLO

    weights_out = get_weights_out(args.model, cfg)
    data_yaml   = find_data_yaml(cfg, args.data)
    device      = get_device(args.cpu)

    if args.resume:
        last_pt = Path(weights_out) / "weights" / "last.pt"
        weights = str(last_pt) if last_pt.exists() else resolve_weights(args.model, cfg)
        log.info(f"Resuming from: {weights}")
    else:
        weights = resolve_weights(args.model, cfg)
        log.info(f"Starting from: {weights}")

    model     = YOLO(weights)
    aug_cfg   = cfg.get("augmentation", {}) if not args.no_augment else {}
    loss_cfg  = cfg.get("loss", {})
    train_cfg = cfg.get("training", {})

    log.info(f"Model      : {args.model}")
    log.info(f"Data       : {data_yaml}")
    log.info(f"Weights out: {weights_out}")
    log.info(f"imgsz={args.imgsz} | epochs={args.epochs} | batch={args.batch} | device={device}")

    project_dir = str(ROOT / "models" / "weights")
    run_name    = args.model

    train_kwargs = dict(
        data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, device=device, patience=args.patience,
        project=project_dir, name=run_name, exist_ok=True, save=True,
        save_period=train_cfg.get("save_period", 10),
        cos_lr=train_cfg.get("cos_lr", True),
        multi_scale=train_cfg.get("multi_scale", False),
        cache=False, resume=args.resume,
        hsv_h=aug_cfg.get("hsv_h", 0.015), hsv_s=aug_cfg.get("hsv_s", 0.7),
        hsv_v=aug_cfg.get("hsv_v", 0.4), degrees=aug_cfg.get("degrees", 10.0),
        translate=aug_cfg.get("translate", 0.1), scale=aug_cfg.get("scale", 0.5),
        shear=aug_cfg.get("shear", 2.0), perspective=aug_cfg.get("perspective", 0.0002),
        flipud=aug_cfg.get("flipud", 0.0), fliplr=aug_cfg.get("fliplr", 0.5),
        mosaic=aug_cfg.get("mosaic", 1.0), mixup=aug_cfg.get("mixup", 0.1),
        copy_paste=aug_cfg.get("copy_paste", 0.1),
        box=loss_cfg.get("box", 7.5), cls=loss_cfg.get("cls", 0.5), dfl=loss_cfg.get("dfl", 1.5),
    )

    results = model.train(**train_kwargs)

    best_src = Path(project_dir) / run_name / "weights" / "best.pt"
    best_dst = Path(weights_out) / "best.pt"
    if best_src.exists():
        shutil.copy2(str(best_src), str(best_dst))
        log.info(f"Best weights saved: {best_dst}")

    return results


def train_rtdetr(args, cfg: dict):
    from ultralytics import RTDETR

    weights_out = get_weights_out("rtdetr-l", cfg)
    data_yaml   = find_data_yaml(cfg, args.data)
    device      = get_device(args.cpu)

    if args.resume:
        last_pt = Path(weights_out) / "weights" / "last.pt"
        weights = str(last_pt) if last_pt.exists() else resolve_weights("rtdetr-l", cfg)
    else:
        weights = resolve_weights("rtdetr-l", cfg)

    log.info(f"RT-DETR-L | imgsz={args.imgsz} | epochs={args.epochs} | device={device}")
    model = RTDETR(weights)

    project_dir = str(ROOT / "models" / "weights")
    run_name    = "rtdetr-l"

    results = model.train(
        data=data_yaml, epochs=args.epochs, imgsz=args.imgsz,
        batch=max(1, args.batch // 2), workers=args.workers, device=device,
        patience=args.patience, project=project_dir, name=run_name,
        exist_ok=True, save=True,
        save_period=cfg.get("training", {}).get("save_period", 10),
        cos_lr=True, cache=False, resume=args.resume,
    )

    best_src = Path(project_dir) / run_name / "weights" / "best.pt"
    best_dst = Path(weights_out) / "best.pt"
    if best_src.exists():
        shutil.copy2(str(best_src), str(best_dst))
        log.info(f"Best weights saved: {best_dst}")

    return results


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    log.info("=" * 60)
    log.info("  BALLISTICS - TRAINING")
    log.info("=" * 60)
    log.info(f"Working dir: {ROOT}")

    data_yaml = find_data_yaml(cfg, args.data)
    ds_root   = str(Path(data_yaml).parent)
    print_dataset_summary(ds_root)

    for split in ["train", "valid"]:
        label_dir = os.path.join(ds_root, split, "labels")
        if os.path.exists(label_dir):
            n_tiny = check_tiny_objects(label_dir)
            log.info(f"[{split}] tiny football annotations (<3% box size): {n_tiny}")

    start = time.time()

    try:
        if args.model in ["yolov8s", "yolov9t"]:
            results = train_yolo(args, cfg)
        elif args.model == "rtdetr-l":
            results = train_rtdetr(args, cfg)
        else:
            log.error(f"Unknown model: {args.model}")
            sys.exit(1)
    except Exception as e:
        log.error(f"Training crashed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start
    log.info(f"Training complete in {elapsed / 60:.1f} min")
    log.info(f"Best weights: models/weights/{args.model}/best.pt")
    log.info("")
    log.info("Run inference with:")
    log.info(f"  python infer_video.py --model {args.model} --video videos/input/drone.mp4 --conf 0.50 --iou 0.25 --max-det 3 --max-box-frac 0.003")


if __name__ == "__main__":
    main()
