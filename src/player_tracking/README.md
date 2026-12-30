# Player tracking module (Member 2)

Detects players, gives each one a persistent ID, draws boxes and movement trails,
measures tracking accuracy, and combines the result with ball detection.

```
video ─▶ detector.py ─▶ tracker.py ─▶ visualizer.py ─▶ players MP4 + CSV ─▶ evaluate_tracking.py
          (YOLO)        (BoT-SORT)                            │
video ─▶ src/inference/video_inference.py ─▶ ball CSV ────────┴─▶ combine_tracks.py ─▶ combined MP4 + CSV
```

| File | Purpose |
|---|---|
| `detector.py` | `PlayerDetector`: finds players in one frame |
| `tracker.py` | `PlayerTracker`: persistent IDs with BoT-SORT (default) or ByteTrack |
| `visualizer.py` | `TrackVisualizer`: one colour per ID, boxes and trails |
| `detect_players.py` | Detection only, on images or video |
| `track_players.py` | Tracks a whole video |
| `evaluate_tracking.py` | MOTA, IDF1, ID switches and track continuity |
| `combine_tracks.py` | Joins player tracks and ball detections |

## Setup

```
pip install -r requirements.txt
```

Put the trained player model at `models/trained/player_best.pt` (made with
`notebooks/player_training.ipynb`). Its class names must include `player`, `goalkeeper`,
`referee` or `person`; other classes are ignored.

## Use (from the project root)

**1. Track the players**

```
python src/player_tracking/track_players.py --source data/raw/clip.mp4
```

**2. Detect the ball in the same video**

```
python src/inference/video_inference.py --video data/raw/clip.mp4 --model models/trained/ball_best.pt
```

**3. Combine them**

```
python src/player_tracking/combine_tracks.py --video data/raw/clip.mp4 --players results/player_tracking/clip_player_tracks.csv --ball results/detection_images/video_inference/clip_detections.csv
```

**4. Measure accuracy** (needs ground-truth labels in MOT format)

```
python src/player_tracking/evaluate_tracking.py --gt gt.txt --pred results/player_tracking/clip_player_tracks.csv --exclude-ids 16
```

`--exclude-ids` leaves out labelled objects that are not players, such as the ball.

Run any script with `--help` to see all its settings.

## Combined CSV

One row per object per frame. Frames start at 0 and boxes are in pixels.

| Column | Meaning |
|---|---|
| `frame_number`, `timestamp_s` | Position in the video |
| `x1`, `y1`, `x2`, `y2` | Box corners |
| `centre_x`, `centre_y` | Box centre |
| `confidence` | Detection confidence |
| `object_type` | `player` or `ball` |
| `track_id` | Player ID (empty for the ball) |
| `class_name` | Class from the model, e.g. `player`, `referee`, or `ball` |

## Use in other code

```python
import cv2
from detector import PlayerDetector
from tracker import PlayerTracker

detector = PlayerDetector("models/trained/player_best.pt", conf=0.1)
tracker = PlayerTracker()
video = cv2.VideoCapture("data/raw/clip.mp4")
while True:
    ok, frame = video.read()
    if not ok:
        break
    for p in tracker.update(detector.detect(frame), frame):
        print(p.track_id, p.detection.centre)
```

Add `src/player_tracking` to the Python path first. Give the tracker every frame, in
order, and call `tracker.reset()` before a new video.

## Results

SoccerNet clip SNMOT-132 (30 s, 24 people, referees included), overlap IoU >= 0.5.

| Player model | Tracker | MOTA | IDF1 | ID switches |
|---|---|---|---|---|
| Standard `yolov8n` | ByteTrack, default settings | 78.2% | 48.8% | 88 |
| Standard `yolov8n` | BoT-SORT, tuned | 78.7% | 62.5% | 38 |
| **Trained `player_best.pt`** | **BoT-SORT, retuned (current default)** | **86.7%** | **67.2%** | **33** |

- The player model was trained with `notebooks/player_training.ipynb` on two matches
  (1,900 images) and checked on a third. SNMOT-132 is from a fourth match.
- The settings were tuned on SNMOT-068 and SNMOT-160, which come from the checking match
  and one of the training matches. SNMOT-132 was used only for scoring.
- Ball: on the same clip, `ball_best.pt` found the ball (centre within 20 px) in 34.7% of
  frames, and 71.4% of the ball positions shown were right. It found almost nothing in the
  first 5 s and the last 10 s.

## Known limits

- IDs can switch when players overlap, and players hidden for more than about one
  second usually get a new ID. Camera cuts also give new IDs.
- IDs are not shirt numbers, and teams are not identified.
- Trails show positions on the screen, not on the pitch, so they must not be used to
  measure distance or speed.
- Goalkeepers are often labelled `player`, so do not rely on `class_name` to find them.
- The ball is detected frame by frame; it has no track and missing frames stay empty.
- About 2 to 3 frames per second on a laptop CPU at image size 1280.
- Tune the tracker settings again when the player model changes.

## Data credit

Tuning and evaluation clips: SoccerNet-Tracking (Cioppa et al., CVPR Workshops 2022),
https://github.com/SoccerNet/sn-tracking. Check SoccerNet's terms before sharing footage.
