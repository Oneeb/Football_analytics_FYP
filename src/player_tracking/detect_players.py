"""
detect_players.py
-----------------
Run player detection on an image, a folder of images, or a video.
Saves annotated output and a CSV. No tracking IDs yet (that is Phase 3).

Usage (from the project root):
    python src/player_tracking/detect_players.py --source clip.mp4
    python src/player_tracking/detect_players.py --source frames_folder --max-frames 20

Default model: models/trained/player_best.pt. Until it is available, use the
standard pretrained model (detects any person, not only players):
    --model models/pretrained/yolov8n.pt

The CSV uses the same columns as the ball CSV from
src/inference/video_inference.py, plus image, class_id and class_name.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import PlayerDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "trained" / "player_best.pt"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "player_detection"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_COLUMNS = ["frame_number", "timestamp_s", "x1", "y1", "x2", "y2",
               "centre_x", "centre_y", "confidence", "image", "class_id", "class_name"]


def parse_args():
    p = argparse.ArgumentParser(description="Player detection on images or video (YOLO)")
    p.add_argument("--source", required=True, help="image, folder of images, or video")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="weights path (default: models/trained/player_best.pt)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default: 1280)")
    p.add_argument("--device", default="cpu", help="'cpu' or GPU id e.g. '0' (default: cpu)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder")
    return p.parse_args()


def draw(frame, detections):
    for d in detections:
        p1 = (int(d.x1), int(d.y1))
        cv2.rectangle(frame, p1, (int(d.x2), int(d.y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"{d.class_name} {d.confidence:.2f}", (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)


def image_frames(paths):
    for i, path in enumerate(paths):
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"[WARN] unreadable, skipping: {path.name}")
            continue
        yield i, "", path.name, frame


def video_frames(cap, fps):
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield i, f"{i / fps:.3f}", "", frame
        i += 1


def main():
    args = parse_args()
    source = Path(args.source)
    if not source.exists():
        sys.exit(f"[ERROR] Source not found: {source}")

    try:
        detector = PlayerDetector(args.model, args.conf, args.iou, args.imgsz, args.device)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[ERROR] {e}")
    kept = [detector.names[i] for i in detector.class_ids]
    print(f"[INFO] model: {args.model} | classes: {kept} | conf={args.conf} | imgsz={args.imgsz}")

    cap = writer = None
    out_dir = Path(args.out_dir)
    if source.is_dir() or source.suffix.lower() in IMG_EXTS:
        paths = [source] if source.is_file() else sorted(
            p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not paths:
            sys.exit(f"[ERROR] No images found in: {source}")
        frames = image_frames(paths)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            sys.exit(f"[ERROR] OpenCV could not open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_video = out_dir / f"{source.stem}_players_detected.mp4"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            sys.exit("[ERROR] could not open output VideoWriter (mp4v codec)")
        frames = video_frames(cap, fps)

    csv_path = out_dir / f"{source.stem}_players.csv"
    n_frames = n_detections = 0
    seconds = []
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(CSV_COLUMNS)
        for number, timestamp, image, frame in frames:
            start = time.perf_counter()
            detections = detector.detect(frame)
            seconds.append(time.perf_counter() - start)
            for d in detections:
                cx, cy = d.centre
                out.writerow([number, timestamp, f"{d.x1:.1f}", f"{d.y1:.1f}", f"{d.x2:.1f}",
                              f"{d.y2:.1f}", f"{cx:.1f}", f"{cy:.1f}", f"{d.confidence:.4f}",
                              image, d.class_id, d.class_name])
            draw(frame, detections)
            if writer:
                writer.write(frame)
            else:
                cv2.imwrite(str(out_dir / f"players_{image}"), frame)
            n_frames += 1
            n_detections += len(detections)
            if args.max_frames and n_frames >= args.max_frames:
                break
    if cap:
        cap.release()
        writer.release()

    if not n_frames:
        sys.exit("[ERROR] No frames could be read")
    timed = seconds[1:] or seconds  # the first frame includes model warm-up
    print(f"[OK] {n_frames} frames, {n_detections} detections "
          f"({n_detections / n_frames:.1f} per frame), "
          f"{len(timed) / sum(timed):.1f} frames/s (detection only)")
    print(f"[OK] CSV    -> {csv_path}")
    print(f"[OK] output -> {out_video if writer else out_dir}")


if __name__ == "__main__":
    main()
