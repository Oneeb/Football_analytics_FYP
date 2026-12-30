"""
Ball Detection Video Inference - Football FYP (Workstream B)

Loads a match video with OpenCV, runs the trained YOLO model frame by frame,
detects ONLY the ball class (class ID 0), and produces:

    1. An annotated output video (boxes + confidence + ball centre marked)
    2. A CSV of all detections:
       frame_number, timestamp (s), x1, y1, x2, y2, centre_x, centre_y, confidence

Default model path: models/trained/ball_best.pt (copy ball_best.pt there after training).

Usage:
    python src/inference/video_inference.py --video data/raw/el_clasico_2017-04-23/1_720p.mkv
    python src/inference/video_inference.py --max-frames 300          # short test run
    python src/inference/video_inference.py --model models/pretrained/yolov8n.pt --classes 32
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "trained" / "ball_best.pt"
DEFAULT_VIDEO = PROJECT_ROOT / "data" / "raw" / "el_clasico_2017-04-23" / "1_720p.mkv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "detection_images" / "video_inference"


def parse_args():
    p = argparse.ArgumentParser(description="Ball detection on video (YOLO, frame by frame)")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="weights path (default: models/trained/ball_best.pt)")
    p.add_argument("--video", default=str(DEFAULT_VIDEO),
                   help="input video path (default: el clasico 1st half)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default: 1280)")
    p.add_argument("--classes", default="0",
                   help="comma-separated class IDs to keep (default: '0' = ball only)")
    p.add_argument("--max-frames", type=int, default=0,
                   help="stop after N frames (0 = whole video)")
    p.add_argument("--stride", type=int, default=1,
                   help="process every Nth frame (default: 1 = all frames)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder")
    return p.parse_args()


def fmt_ts(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:05.2f}"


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

    # ---- video check ----
    video_path = Path(args.video)
    if not video_path.is_file():
        sys.exit(f"[ERROR] Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] OpenCV could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] video : {video_path.name} ({width}x{height} @ {fps:.1f} fps, {total} frames)")

    try:
        class_ids = [int(c) for c in args.classes.split(",") if c.strip() != ""]
    except ValueError:
        sys.exit(f"[ERROR] --classes must be comma-separated integers, got: {args.classes}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video_path = out_dir / f"{video_path.stem}_ball_detected.mp4"
    csv_path = out_dir / f"{video_path.stem}_detections.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps / max(args.stride, 1), (width, height))
    if not writer.isOpened():
        cap.release()
        sys.exit("[ERROR] could not open output VideoWriter (mp4v codec)")

    from ultralytics import YOLO
    print(f"[INFO] model : {model_path} | conf={args.conf} | classes={class_ids}")
    model = YOLO(str(model_path))

    frame_idx = 0
    written = 0
    n_detected = 0
    t0 = time.time()
    rows = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break  # end of video
        if args.max_frames and frame_idx >= args.max_frames:
            break

        if frame_idx % max(args.stride, 1) == 0:
            results = model.predict(
                frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                classes=class_ids or None, verbose=False,
            )
            r = results[0]
            timestamp = frame_idx / fps
            n_det = 0
            if r.boxes is not None and len(r.boxes):
                for box in r.boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    conf = float(box.conf[0])
                    rows.append([frame_idx, f"{timestamp:.3f}",
                                 f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                                 f"{cx:.1f}", f"{cy:.1f}", f"{conf:.4f}"])
                    n_det += 1
                    # draw: box, confidence label, centre crosshair
                    p1, p2 = int(x1), int(y1)
                    cv2.rectangle(frame, (p1, p2), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ball {conf:.2f}", (p1, max(p2 - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.circle(frame, (int(cx), int(cy)), 3, (0, 0, 255), -1)
            if n_det:
                n_detected += n_det
            cv2.putText(frame, f"frame {frame_idx} {fmt_ts(timestamp)}",
                        (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            written += 1

        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - t0
            print(f"    frame {frame_idx}/{args.max_frames or total} | "
                  f"{n_detected} detections | {elapsed:.0f}s elapsed")

    cap.release()
    writer.release()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_number", "timestamp_s", "x1", "y1", "x2", "y2",
                    "centre_x", "centre_y", "confidence"])
        w.writerows(rows)

    elapsed = time.time() - t0
    print(f"\n[OK] processed {frame_idx} frames ({written} annotated), "
          f"{n_detected} ball detections in {elapsed:.0f}s")
    print(f"[OK] video -> {out_video_path}")
    print(f"[OK] CSV   -> {csv_path}")


if __name__ == "__main__":
    main()
