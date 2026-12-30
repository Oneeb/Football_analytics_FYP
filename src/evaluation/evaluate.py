"""
Ball Detection Model Evaluation - Football FYP (Workstream B)

Evaluates the trained YOLO model on the dataset's test split and reports:
    Precision, Recall, mAP50, mAP50-95
    + saves confusion matrix and precision-recall curve plots
    + writes a text report to results/metrics/evaluation_report.txt

Default model path: models/trained/ball_best.pt (created after training).

Usage:
    python src/evaluation/evaluate.py                        # test split
    python src/evaluation/evaluate.py --split valid
    python src/evaluation/evaluate.py --model models/trained/ball_best.pt --device 0
"""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "trained" / "ball_best.pt"
DEFAULT_DATA = PROJECT_ROOT / "configs" / "data.yaml"
PLOTS_DIR = PROJECT_ROOT / "results" / "training_plots"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
CONF_MATRIX_DIR = PROJECT_ROOT / "results" / "confusion_matrix"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate YOLO ball detector on test split")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="weights path (default: models/trained/ball_best.pt)")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="dataset yaml (default: configs/data.yaml)")
    p.add_argument("--split", default="test", choices=["test", "valid", "val"],
                   help="dataset split to evaluate (default: test)")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default: 1280)")
    p.add_argument("--device", default="cpu", help="'cpu' or GPU id e.g. '0' (default: cpu)")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- checks (no fake fallback) ----
    model_path = Path(args.model)
    if not model_path.is_file():
        sys.exit(
            "[ERROR] Model weights not found:\n"
            f"        {model_path}\n"
            "        Train first (Kaggle kernel) and copy best weights to:\n"
            f"        {DEFAULT_MODEL}\n"
            "        Evaluation cannot run without a trained model."
        )
    data_path = Path(args.data)
    if not data_path.is_file():
        sys.exit(f"[ERROR] Dataset yaml not found: {data_path}")

    # data.yaml calls this split "val" (its folder is named valid/)
    split = "val" if args.split == "valid" else args.split

    for d in (PLOTS_DIR, METRICS_DIR, CONF_MATRIX_DIR):
        d.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    print("=" * 60)
    print("Ball Detection - Evaluation")
    print("=" * 60)
    print(f"  model: {model_path}")
    print(f"  data:  {data_path} (split: {split})")
    print(f"  imgsz: {args.imgsz}  device: {args.device}")
    print("=" * 60)

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split=split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(PROJECT_ROOT / "results" / "evaluation_runs"),
        name=split,
        plots=True,       # confusion matrix + PR curve PNGs in the val run dir
        verbose=True,
    )

    box = metrics.box
    results_dict = metrics.results_dict
    precision = float(box.mp)     # mean precision
    recall = float(box.mr)        # mean recall
    map50 = float(box.map50)      # mAP @ IoU 0.50
    map5095 = float(box.map)      # mAP @ IoU 0.50:0.95

    print("\n--- RESULTS ---")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"mAP50     : {map50:.4f}")
    print(f"mAP50-95  : {map5095:.4f}")

    # ---- locate val run dir and copy plots ----
    save_dir = Path(metrics.save_dir) if getattr(metrics, "save_dir", None) else None
    copied = []
    if save_dir and save_dir.is_dir():
        # newer Ultralytics versions save e.g. BoxPR_curve.svg instead of PR_curve.png
        for stem in ("confusion_matrix_normalized", "confusion_matrix",
                     "PR_curve", "F1_curve", "P_curve", "R_curve"):
            for f in (f"{pre}{stem}{ext}" for pre in ("", "Box") for ext in (".png", ".svg")):
                src = save_dir / f
                if src.is_file():
                    dst = (CONF_MATRIX_DIR if "confusion" in f else PLOTS_DIR) / f
                    shutil.copy2(src, dst)
                    copied.append(str(dst))

    # ---- text report ----
    report = [
        "Ball Detection - Evaluation Report",
        "=" * 45,
        f"date:        {datetime.now():%Y-%m-%d %H:%M}",
        f"model:       {model_path}",
        f"dataset:     {data_path}",
        f"split:       {split}   imgsz: {args.imgsz}   device: {args.device}",
        "",
        "Metrics (single class: ball):",
        f"  Precision : {precision:.4f}",
        f"  Recall    : {recall:.4f}",
        f"  mAP50     : {map50:.4f}",
        f"  mAP50-95  : {map5095:.4f}",
        "",
        "Raw results_dict:",
        json.dumps({k: round(float(v), 6) for k, v in results_dict.items()}, indent=2),
        "",
        "Plots:",
        *(copied if copied else ["  (no plots saved)"]),
    ]
    report_path = METRICS_DIR / "evaluation_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"\n[OK] report -> {report_path}")
    for c in copied:
        print(f"[OK] plot   -> {c}")


if __name__ == "__main__":
    main()
