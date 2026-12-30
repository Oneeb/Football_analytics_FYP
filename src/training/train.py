"""
YOLOv8 Ball Detection Training - Football FYP (Workstream B)

Trains a YOLO detection model on the El Clasico ball dataset
(data/yolo_dataset + configs/data.yaml, single class: ball).

Outputs follow the project structure:
    models/trained/           -> best weights copied here
    results/training_plots/   -> results.png, confusion matrix, curves
    results/metrics/          -> training_summary.txt

Usage:
    python src/training/train.py                    # defaults (cpu-friendly)
    python src/training/train.py --model yolov8s.pt --epochs 100 --device 0
    python src/training/train.py --imgsz 640 --batch 16   # faster on cpu
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_ROOT / "configs" / "data.yaml"
PRETRAINED_DIR = PROJECT_ROOT / "models" / "pretrained"
TRAINED_DIR = PROJECT_ROOT / "models" / "trained"
PLOTS_DIR = PROJECT_ROOT / "results" / "training_plots"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO ball detector")
    p.add_argument("--model", default="yolov8n.pt",
                   help="pretrained weights (name downloads automatically, default: yolov8n.pt)")
    p.add_argument("--epochs", type=int, default=60, help="training epochs (default: 60)")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="train image size (default: 1280, native frame resolution)")
    p.add_argument("--batch", type=int, default=4, help="batch size (default: 4, cpu-safe)")
    p.add_argument("--device", default="cpu", help="'cpu' or gpu id e.g. '0' (default: cpu)")
    p.add_argument("--workers", type=int, default=2, help="dataloader workers (default: 2)")
    p.add_argument("--resume", action="store_true", help="resume from last interrupted run")
    return p.parse_args()


def main():
    args = parse_args()

    if not DATA_YAML.is_file():
        sys.exit(f"[ERROR] {DATA_YAML} not found - run src/annotation/prepare_yolo_dataset.py first")

    for d in (TRAINED_DIR, PLOTS_DIR, METRICS_DIR, PRETRAINED_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Resolve model path: local file wins, otherwise ultralytics downloads it
    model_path = args.model
    local = PRETRAINED_DIR / args.model
    if local.is_file():
        model_path = str(local)
    elif Path(args.model).is_file():
        model_path = args.model  # e.g. an existing trained.pt

    from ultralytics import YOLO

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("=" * 60)
    print("YOLO Ball Detection Training - El Clasico (Workstream B)")
    print("=" * 60)
    print(f"  data:     {DATA_YAML}")
    print(f"  model:    {model_path}")
    print(f"  epochs:   {args.epochs}  imgsz: {args.imgsz}  batch: {args.batch}")
    print(f"  device:   {args.device}  workers: {args.workers}")
    print(f"  stamp:    {stamp}")
    print("=" * 60)

    model = YOLO(model_path)

    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(TRAINED_DIR),
        name=f"ball_{stamp}",
        exist_ok=True,
        seed=42,
        patience=20,          # early stopping
        save=True,
        plots=True,           # results.png, PR curves, confusion matrix
        # augmentation tuned for a small single-class object:
        hsv_h=0.005,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=3.0,          # slight rotation only - ball shape matters
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        erasing=0.0,          # do not erase the ball we are trying to learn
    )

    run_dir = Path(results.save_dir)

    # ---- copy artifacts into project structure ----
    best = run_dir / "weights" / "best.pt"
    if best.is_file():
        dst = TRAINED_DIR / "ball_best.pt"
        shutil.copy2(best, dst)
        print(f"[OK] best weights -> {dst}")

    # newer Ultralytics versions save e.g. BoxPR_curve.svg instead of PR_curve.png
    plots = [f"{pre}{stem}{ext}"
             for stem in ("results", "confusion_matrix", "confusion_matrix_normalized",
                          "PR_curve", "F1_curve", "P_curve", "R_curve")
             for pre in ("", "Box") for ext in (".png", ".svg")]
    for f in (*plots, "labels.jpg", "train_batch0.jpg", "val_batch0_labels.jpg", "val_batch0_pred.jpg"):
        src = run_dir / f
        if src.is_file():
            shutil.copy2(src, PLOTS_DIR / f)

    # ---- write summary ----
    summary = [
        "YOLO Ball Detection - Training Summary",
        "=" * 45,
        f"date:            {datetime.now():%Y-%m-%d %H:%M}",
        f"model:           {model_path}",
        f"epochs:          {args.epochs}   imgsz: {args.imgsz}   batch: {args.batch}   device: {args.device}",
        f"run dir:         {run_dir}",
        f"best weights:    {TRAINED_DIR / 'ball_best.pt'}",
        "",
        "Final metrics (best epoch):",
    ]
    try:
        m = results.results_dict
        summary.append(f"  precision:     {m.get('metrics/precision(B)', 0):.4f}")
        summary.append(f"  recall:        {m.get('metrics/recall(B)', 0):.4f}")
        summary.append(f"  mAP50:         {m.get('metrics/mAP50(B)', 0):.4f}")
        summary.append(f"  mAP50-95:      {m.get('metrics/mAP50-95(B)', 0):.4f}")
    except Exception:
        pass
    summary.append("")
    summary.append("Curves/plots in: results/training_plots/")
    (METRICS_DIR / "training_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"[OK] summary -> {METRICS_DIR / 'training_summary.txt'}")

    print("\nNext step: run inference on a sample video with src/inference/")


if __name__ == "__main__":
    main()
