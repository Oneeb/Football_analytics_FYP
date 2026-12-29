"""
Ball Detection Inference on Images - Football FYP (Workstream B)

Runs the trained YOLO model on images (single image, folder, or glob pattern),
detects ONLY the ball class (class ID 0), draws boxes + confidence, and
exports detections to CSV.

Default model path: models/trained/best.pt (created after Kaggle/Colab training
finishes - copy ball_best.pt there and rename it to best.pt, or pass --model).

Usage:
    python src/inference/predict.py                          # defaults below
    python src/inference/predict.py --source data/extracted_frames/el_clasico_2017-04-23/first_half --max-images 20
    python src/inference/predict.py --model models/pretrained/yolov8n.pt --classes 32   # COCO smoke test
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "trained" / "best.pt"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "extracted_frames" / "el_clasico_2017-04-23" / "first_half"
DEFAULT_SAVE_DIR = PROJECT_ROOT / "results" / "detection_images" / "predictions"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Ball detection on images (YOLO)")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="weights path (default: models/trained/best.pt)")
    p.add_argument("--source", default=str(DEFAULT_SOURCE),
                   help="image file / folder / glob (default: extracted first half)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default: 1280)")
    p.add_argument("--classes", default="0",
                   help="comma-separated class IDs to keep (default: '0' = ball only)")
    p.add_argument("--max-images", type=int, default=50,
                   help="max images to process when source is a folder (default: 50)")
    p.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR), help="output folder")
    p.add_argument("--no-save-annotated", action="store_true",
                   help="skip writing annotated images (CSV only)")
    return p.parse_args()


def resolve_images(source: Path):
    if source.is_file() and source.suffix.lower() in IMG_EXTS:
        return [source]
    if source.is_dir():
        imgs = sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS)
    else:
        import glob as _glob
        imgs = sorted(Path(x) for x in _glob.glob(str(source)) if Path(x).suffix.lower() in IMG_EXTS)
    return imgs


def main():
    args = parse_args()

    # ---- model check (no fake fallback) ----
    model_path = Path(args.model)
    if not model_path.is_file():
        sys.exit(
            "[ERROR] Model weights not found:\n"
            f"        {model_path}\n"
            "        Train first (Kaggle kernel) and copy best weights to:\n"
            f"        {DEFAULT_MODEL}\n"
            "        Or point --model at existing weights, e.g. --model models/pretrained/yolov8n.pt"
        )

    images = resolve_images(Path(args.source))
    if not images:
        sys.exit(f"[ERROR] No images found at: {args.source}")
    if args.max_images > 0:
        images = images[: args.max_images]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        class_ids = [int(c) for c in args.classes.split(",") if c.strip() != ""]
    except ValueError:
        sys.exit(f"[ERROR] --classes must be comma-separated integers, got: {args.classes}")

    from ultralytics import YOLO
    print(f"[INFO] loading model: {model_path}")
    model = YOLO(str(model_path))
    print(f"[INFO] {len(images)} images | conf={args.conf} | classes={class_ids} | imgsz={args.imgsz}")

    csv_path = save_dir / "detections.csv"
    n_detected = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "x1", "y1", "x2", "y2", "center_x", "center_y", "confidence"])
        for i, img_path in enumerate(images, 1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] unreadable, skipping: {img_path.name}")
                continue
            results = model.predict(
                img, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                classes=class_ids or None, verbose=False,
            )
            r = results[0]
            boxes = r.boxes
            n_det = 0
            if boxes is not None and len(boxes):
                for box in boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    conf = float(box.conf[0])
                    writer.writerow([img_path.name,
                                     f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                                     f"{cx:.1f}", f"{cy:.1f}", f"{conf:.4f}"])
                    n_det += 1
                if not args.no_save_annotated:
                    # plot() returns annotated BGR array (class-filtered, conf labels)
                    cv2.imwrite(str(save_dir / f"pred_{img_path.stem}{img_path.suffix.lower()}"),
                                r.plot())
            n_detected += n_det
            if i % 10 == 0 or i == len(images):
                print(f"    {i}/{len(images)} processed, {n_detected} ball detections so far")

    print(f"\n[OK] {n_detected} detections across {len(images)} images")
    print(f"[OK] CSV      -> {csv_path}")
    if not args.no_save_annotated:
        print(f"[OK] images   -> {save_dir}")


if __name__ == "__main__":
    main()
