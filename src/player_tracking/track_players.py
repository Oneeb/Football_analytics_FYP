"""
track_players.py
----------------
Track players through a video: detect, assign persistent IDs, and save a CSV
and an MP4 with each player's box, ID and movement trail (one colour per ID).

Usage (from the project root):
    python src/player_tracking/track_players.py --source clip.mp4

Default model: models/trained/player_best.pt. Until it is available, use the
standard pretrained model (tracks any person, not only players):
    --model models/pretrained/yolov8n.pt

The first nine CSV columns are the same as in the ball CSV from
src/inference/video_inference.py, so the two can be joined on frame_number
when both were made from the same video.
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_players import DEFAULT_MODEL, PROJECT_ROOT, video_frames
from detector import PlayerDetector
from tracker import PlayerTracker
from visualizer import TrackVisualizer

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "player_tracking"
CSV_COLUMNS = ["frame_number", "timestamp_s", "x1", "y1", "x2", "y2",
               "centre_x", "centre_y", "confidence", "track_id", "class_id", "class_name"]


def parse_args():
    p = argparse.ArgumentParser(description="Player tracking on video (YOLO + BoT-SORT or ByteTrack)")
    p.add_argument("--source", required=True, help="video file")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="weights path (default: models/trained/player_best.pt)")
    p.add_argument("--imgsz", type=int, default=1280, help="inference size (default: 1280)")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    p.add_argument("--device", default="cpu", help="'cpu' or GPU id e.g. '0' (default: cpu)")
    p.add_argument("--tracker", choices=["botsort", "bytetrack"], default="botsort",
                   help="botsort corrects for camera movement (default: botsort)")
    p.add_argument("--high-thresh", type=float, default=0.3,
                   help="detections at or above this are matched first (default: 0.3)")
    p.add_argument("--new-thresh", type=float, default=0.4,
                   help="confidence needed to start a new ID (default: 0.4)")
    p.add_argument("--low-thresh", type=float, default=0.1,
                   help="weakest detection that can continue a track (default: 0.1)")
    p.add_argument("--track-buffer", type=int, default=30,
                   help="frames a hidden player keeps their ID (default: 30)")
    p.add_argument("--match-thresh", type=float, default=0.95,
                   help="higher = more lenient matching (default: 0.95)")
    p.add_argument("--trail-length", type=int, default=50,
                   help="past frames shown in each movement trail, 0 = off (default: 50)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder")
    return p.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    if not source.is_file():
        sys.exit(f"[ERROR] Video not found: {source}")
    if not args.low_thresh <= args.high_thresh:
        sys.exit("[ERROR] --low-thresh must not be above --high-thresh")
    try:
        detector = PlayerDetector(args.model, args.low_thresh, args.iou, args.imgsz, args.device)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[ERROR] {e}")
    tracker = PlayerTracker(args.tracker, args.high_thresh, args.low_thresh, args.new_thresh,
                            args.track_buffer, args.match_thresh)
    visualizer = TrackVisualizer(args.trail_length)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        sys.exit(f"[ERROR] OpenCV could not open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / f"{source.stem}_players_tracked.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        sys.exit("[ERROR] could not open output VideoWriter (mp4v codec)")
    print(f"[INFO] video: {source.name} ({size[0]}x{size[1]} @ {fps:.1f} fps) | model: {args.model} | "
          f"tracker: {args.tracker}")

    csv_path = out_dir / f"{source.stem}_player_tracks.csv"
    frames_per_id = Counter()
    n_frames = 0
    start = time.perf_counter()
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(CSV_COLUMNS)
        for number, timestamp, _, frame in video_frames(cap, fps):
            players = tracker.update(detector.detect(frame), frame)
            for p in players:
                d = p.detection
                cx, cy = d.centre
                out.writerow([number, timestamp, f"{d.x1:.1f}", f"{d.y1:.1f}", f"{d.x2:.1f}",
                              f"{d.y2:.1f}", f"{cx:.1f}", f"{cy:.1f}", f"{d.confidence:.4f}",
                              p.track_id, d.class_id, d.class_name])
                frames_per_id[p.track_id] += 1
            visualizer.draw(frame, players, number)
            writer.write(frame)
            n_frames += 1
            if n_frames % 100 == 0:
                print(f"    {n_frames} frames | {len(frames_per_id)} IDs so far")
            if args.max_frames and n_frames >= args.max_frames:
                break
    cap.release()
    writer.release()

    if not n_frames:
        sys.exit("[ERROR] No frames could be read")
    print(f"[OK] {n_frames} frames at {n_frames / (time.perf_counter() - start):.1f} frames/s, "
          f"{len(frames_per_id)} IDs, {sum(frames_per_id.values()) / n_frames:.1f} players per frame")
    print(f"[OK] CSV    -> {csv_path}")
    print(f"[OK] output -> {out_video}")


if __name__ == "__main__":
    main()
