"""
combine_tracks.py
-----------------
Combine player tracks and ball detections made from the SAME video into one CSV
and one annotated MP4.

Usage (from the project root):
    python src/player_tracking/combine_tracks.py --video clip.mp4 \
        --players results/player_tracking/clip_player_tracks.csv \
        --ball results/detection_images/video_inference/clip_detections.csv

--players  CSV from src/player_tracking/track_players.py
--ball     CSV from src/inference/video_inference.py

If the ball CSV has several detections in a frame, only the most confident one is
kept, because there is one ball in play. Frames without a detection stay empty:
no ball positions are guessed.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_players import PROJECT_ROOT, video_frames
from detector import Detection
from tracker import TrackedPlayer
from visualizer import TrackVisualizer

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "combined_tracking"
SHARED = ["frame_number", "timestamp_s", "x1", "y1", "x2", "y2",
          "centre_x", "centre_y", "confidence"]          # the same in both input CSVs
CSV_COLUMNS = SHARED + ["object_type", "track_id", "class_name"]


def read_rows(path, needs_track_id):
    """Return {frame_number: [row, ...]} after checking that it is the right kind of CSV."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        missing = [c for c in SHARED if c not in columns]
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(missing)}")
        if needs_track_id != ("track_id" in columns):
            raise ValueError(f"{path}: this is not a "
                             f"{'player' if needs_track_id else 'ball'} CSV - are the two files swapped?")
        frames = defaultdict(list)
        for row in reader:
            frames[int(row["frame_number"])].append(row)
    return frames


def check_same_video(rows, name, n_frames, fps):
    """Stop if a CSV clearly comes from a different video."""
    if not rows:
        return
    last = max(rows)
    if n_frames > 0 and last >= n_frames:
        raise ValueError(f"the {name} CSV goes to frame {last}, but the video has {n_frames} frames")
    if abs(float(rows[last][0]["timestamp_s"]) - last / fps) > 0.1:
        raise ValueError(f"the {name} CSV has a different frame rate from the video")


def to_player(row):
    box = (float(row[c]) for c in ("x1", "y1", "x2", "y2", "confidence"))
    return TrackedPlayer(int(row["track_id"]), Detection(*box, int(row["class_id"]), row["class_name"]))


def draw_ball(frame, row):
    centre = (int(float(row["centre_x"])), int(float(row["centre_y"])))
    size = max(float(row["x2"]) - float(row["x1"]), float(row["y2"]) - float(row["y1"]))
    radius = max(8, int(size / 2) + 4)
    cv2.circle(frame, centre, radius, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(frame, centre, radius, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "BALL", (centre[0] - 18, centre[1] - radius - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, "BALL", (centre[0] - 18, centre[1] - radius - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description="Combine player tracks and ball detections")
    p.add_argument("--video", required=True, help="the video both CSVs were made from")
    p.add_argument("--players", required=True, help="CSV from track_players.py")
    p.add_argument("--ball", required=True, help="CSV from src/inference/video_inference.py")
    p.add_argument("--trail-length", type=int, default=50,
                   help="past frames in each player trail, 0 = off (default: 50)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder")
    args = p.parse_args()

    for path in (args.video, args.players, args.ball):
        if not Path(path).is_file():
            sys.exit(f"[ERROR] File not found: {path}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[ERROR] OpenCV could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        players, balls = read_rows(args.players, True), read_rows(args.ball, False)
        check_same_video(players, "player", n_video, fps)
        check_same_video(balls, "ball", n_video, fps)
    except ValueError as e:
        sys.exit(f"[ERROR] {e}")

    extra = sum(len(rows) - 1 for rows in balls.values())
    ball = {f: max(rows, key=lambda r: float(r["confidence"])) for f, rows in balls.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    csv_path, out_video = out_dir / f"{stem}_combined.csv", out_dir / f"{stem}_combined.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        sys.exit("[ERROR] could not open output VideoWriter (mp4v codec)")

    visualizer = TrackVisualizer(args.trail_length)
    n_frames = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, CSV_COLUMNS, extrasaction="ignore")
        out.writeheader()
        for number, _, _, frame in video_frames(cap, fps):
            rows = players.get(number, [])
            for row in rows:
                out.writerow({**row, "object_type": "player"})
            visualizer.draw(frame, [to_player(r) for r in rows], number)
            if number in ball:
                out.writerow({**ball[number], "object_type": "ball", "track_id": "", "class_name": "ball"})
                draw_ball(frame, ball[number])
            writer.write(frame)
            n_frames += 1
    cap.release()
    writer.release()

    ids = {r["track_id"] for rows in players.values() for r in rows}
    print(f"[OK] {n_frames} frames | {len(ids)} player IDs | ball in {len(ball)} frames "
          f"({len(ball) / max(n_frames, 1):.0%})")
    if extra:
        print(f"[INFO] ignored {extra} extra ball detections (kept the most confident per frame)")
    if not ball:
        print("[WARN] the ball CSV has no detections")
    print(f"[OK] CSV    -> {csv_path}")
    print(f"[OK] output -> {out_video}")


if __name__ == "__main__":
    main()
