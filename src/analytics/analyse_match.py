"""
analyse_match.py
----------------
Football analytics from player tracks and ball detections made from the SAME video:
team colours, ball path, positions in metres, distance, speed, direction and possession.

Usage (from the project root):
    python src/analytics/analyse_match.py --video data/raw/SNMOT-132.avi \
        --players results/player_tracking/final/SNMOT-132_player_tracks.csv \
        --ball results/player_tracking/final/SNMOT-132_detections.csv \
        --camera configs/camera_SNMOT-132.json

It only reads the tracking results. New files go to results/analytics/:
    <clip>_camera.csv      where the camera points in every frame, and the line error
    <clip>_positions.csv   one row per person per frame: metres, speed, direction, team
    <clip>_players.csv     one row per track ID: distance, speeds, average position
    <clip>_ball.csv        cleaned ball path; "source" is detected or filled
    <clip>_possession.csv  nearest player to the ball in every frame with a ball

Distances and speeds are ESTIMATES. A track ID is not a footballer's identity: one person
can have several IDs, so an ID's distance covers only the time that ID was visible.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pitch_camera import Camera, fit_view, follow_points, pitch_markings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_GAP = 12            # frames of a track or of the ball path that may be filled in
SMOOTH = 25             # frames (1 s at 25 fps) used to smooth a position
MAX_SPEED = 10.5        # m/s; anything faster is a tracking error, not a run
TEAM_WINDOW = 30        # frames before and after that vote on the team of a track
SPRINT, RUN, JOG = 7.0, 5.5, 2.0        # m/s (25.2, 19.8 and 7.2 km/h)
TOUCH = 2.0             # metres: the nearest player this close to the ball has it
MIN_SEEN_S = 2.0        # shorter tracks get no distance or speed


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, columns)
        out.writeheader()
        out.writerows(rows)


def shirt_colour(frame, box):
    """(shirt colour minus the colour of the grass beside it, shirt colour), both in Lab.
    The difference is used for the teams, because fog and shade change both alike."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    top, low = max(0, int(y1 + .18 * h)), int(y1 + .48 * h)
    crop = frame[top:low, max(0, int(x1 + .25 * w)):int(x2 - .25 * w)]
    beside = [frame[top:low, max(0, int(x1 - w)):max(0, int(x1 - .2 * w))],
              frame[top:low, int(x2 + .2 * w):int(x2 + w)]]
    beside = np.vstack([c.reshape(-1, 3) for c in beside])
    if crop.size < 60 or len(beside) < 20:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    grass = np.median(cv2.cvtColor(beside[None], cv2.COLOR_BGR2LAB)[0].astype(float), 0)
    shirt = lab[np.linalg.norm(lab - grass, axis=1) > 10]
    if len(shirt) < 15:
        return None
    shirt = np.median(shirt, 0)
    return shirt - grass, shirt


def read_video(video, players, camera_info):
    """One pass over the video: camera view per frame and shirt colours per track."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"[ERROR] OpenCV could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if list(size) != camera_info["image_size"]:
        sys.exit(f"[ERROR] the camera file is for {camera_info['image_size']}, the video is {size}")
    markings = pitch_markings(camera_info["pitch_length_m"], camera_info["pitch_width_m"])
    view = list(camera_info["first_view"].values())
    place = (camera_info["position_m"], size, camera_info["lens_bend"])
    cameras, quality, colours, before = [], [], defaultdict(list), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n = len(cameras)
        rows = players.get(n, [])
        boxes = [r["box"] for r in rows]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        now = Camera(place[0], view, size, place[2])
        flow = None
        if before is not None:
            p, q = follow_points(before, gray, last_boxes)
            flow = (now.rays(p), q)
        view, error, used = fit_view(gray, now, markings, boxes, flow)
        cameras.append(Camera(place[0], view, size, place[2]))
        quality.append((error, used))
        if n % 5 == 0:
            for r in rows:
                c = shirt_colour(frame, r["box"])
                if c is not None:
                    colours[r["id"]].append((n, *c))
        before, last_boxes = gray, boxes
        if n % 100 == 0:
            print(f"  frame {n}: line error {error:.2f} px on {used} points", flush=True)
    cap.release()
    return cameras, quality, colours, fps


def assign_teams(colours, roles, frames_of):
    """Split the shirts into two colours, then decide the team of each track by a vote of the
    shirts seen within a second or two. An ID that jumps to an opponent therefore changes team
    instead of keeping the wrong one. Returns {(id, frame): team} and the two shirt colours."""
    ids = [i for i in colours if roles[i] == "player"]
    x = np.array([c[1] for i in ids for c in colours[i]])
    order = x[:, 0].argsort()
    centres = np.stack([x[order[-len(x) // 4:]].mean(0), x[order[:len(x) // 4]].mean(0)])   # light, dark
    for _ in range(30):
        own = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(1)
        centres = np.stack([np.median(x[own == k], 0) for k in (0, 1)])
    team = {}
    for i, frames in frames_of.items():
        seen = [(n, np.linalg.norm(d - centres, axis=1).argmin()) for n, d, _ in colours.get(i, [])]
        for f in frames:
            votes = [k for n, k in seen if abs(n - f) <= TEAM_WINDOW] or [k for _, k in seen]
            team[i, f] = ("referee" if roles[i] == "referee" else "goalkeeper" if roles[i] == "goalkeeper"
                          else "other" if not votes else "AB"[int(np.mean(votes) >= 0.5)])
    shirts = np.array([c[2] for i in ids for c in colours[i]])
    rgb = []
    for k in (0, 1):
        bgr = cv2.cvtColor(np.uint8([[np.median(shirts[own == k], 0)]]), cv2.COLOR_LAB2BGR)[0, 0]
        rgb.append("#%02x%02x%02x" % tuple(int(v) for v in bgr[::-1]))
    return team, rgb


def smooth(values, window):
    """Local straight-line fit (robust to the ends of a track): returns value and slope."""
    n, half = len(values), window // 2
    value, slope = np.empty_like(values), np.empty_like(values)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        t = np.arange(a, b) - i
        fit = np.polynomial.polynomial.polyfit(t, values[a:b], 1)
        value[i], slope[i] = fit[0], fit[1]
    return value, slope


def movement(track, fps):
    """track: {frame: (X, Y)} -> list of pieces (frames, smoothed XY, speed m/s, direction deg)."""
    frames = np.array(sorted(track))
    pieces = np.split(frames, np.flatnonzero(np.diff(frames) > MAX_GAP + 1) + 1)
    out = []
    for f in pieces:
        if len(f) < fps * 0.6:
            continue
        xy = np.array([track[i] for i in f])
        every = np.arange(f[0], f[-1] + 1)
        full = np.c_[np.interp(every, f, xy[:, 0]), np.interp(every, f, xy[:, 1])]
        pos, vel = smooth(full, SMOOTH)
        vel = vel * fps
        out.append((every, pos, np.hypot(*vel.T), np.degrees(np.arctan2(-vel[:, 1], vel[:, 0])) % 360))
    return out


def clean_ball(rows, cameras, fps):
    """Keep detections that move like one ball and fill short gaps.

    Works with viewing directions (camera movement removed), so a ball in the air is fine.
    Every detection is linked to the best earlier one it can be reached from."""
    f = np.array([r["frame"] for r in rows])
    seen = np.array([r["xy"] for r in rows], float)
    conf = np.array([r["conf"] for r in rows])
    d = np.stack([cameras[k].rays(p[None])[0] for k, p in zip(f, seen)])
    d /= np.linalg.norm(d, axis=1)[:, None]
    score, prev = conf.copy(), np.full(len(f), -1)
    for i in range(len(f)):
        for j in range(i - 1, -1, -1):
            gap = f[i] - f[j]
            if gap > MAX_GAP + 1:
                break
            if gap == 0:
                continue
            angle = np.arccos(np.clip(d[i] @ d[j], -1, 1))
            # about 40 m/s seen from 50 m, plus detection jitter
            if angle <= 40 / 50 / fps * gap + 0.004 and score[j] + conf[i] > score[i]:
                score[i], prev[i] = score[j] + conf[i], j
    keep, used = [], np.zeros(len(f), bool)
    for i in np.argsort(-score):
        chain = []
        while i >= 0 and not used[i]:
            chain.append(i)
            i = prev[i]
        if len(chain) < 3:
            continue
        lo, hi = f[chain[-1]], f[chain[0]]
        if any(lo <= b and hi >= a for a, b, _ in keep):
            continue
        used[chain] = True
        keep.append((lo, hi, chain[::-1]))
    path = {}
    for _, _, chain in keep:
        for i in chain:
            path[int(f[i])] = (seen[i], conf[i], "detected")
        for i, j in zip(chain, chain[1:]):
            for k in range(f[i] + 1, f[j]):
                t = (k - f[i]) / (f[j] - f[i])
                far = np.array(cameras[k].position) + 100 * ((1 - t) * d[i] + t * d[j])
                path[int(k)] = (cameras[k].project(far[None])[0], None, "filled")
    return dict(sorted(path.items()))


def nearest_player(point, people):
    """people: [(id, team, X, Y)] -> (distance, id, team) of the closest one"""
    return min(((np.hypot(x - point[0], y - point[1]), i, t) for i, t, x, y in people), default=None)


def main():
    p = argparse.ArgumentParser(description="Distance, speed, positions and possession in metres")
    p.add_argument("--video", required=True)
    p.add_argument("--players", required=True, help="CSV from track_players.py")
    p.add_argument("--ball", required=True, help="CSV from src/inference/video_inference.py")
    p.add_argument("--camera", required=True, help="camera file of this clip, see configs/")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "analytics"))
    args = p.parse_args()
    for path in (args.video, args.players, args.ball, args.camera):
        if not Path(path).is_file():
            sys.exit(f"[ERROR] File not found: {path}")
    info = json.loads(Path(args.camera).read_text(encoding="utf-8"))

    players, names = defaultdict(list), defaultdict(Counter)
    for r in read_csv(args.players):
        i = int(r["track_id"])
        players[int(r["frame_number"])].append(
            {"id": i, "box": [float(r[c]) for c in ("x1", "y1", "x2", "y2")]})
        names[i][r["class_name"]] += 1
    roles = {i: c.most_common(1)[0][0] for i, c in names.items()}
    ball_rows = [{"frame": int(r["frame_number"]), "conf": float(r["confidence"]),
                  "xy": (float(r["centre_x"]), float(r["centre_y"]))} for r in read_csv(args.ball)]

    print("[1/3] camera and shirt colours")
    cameras, quality, colours, fps = read_video(args.video, players, info)
    if max(players) >= len(cameras):
        sys.exit("[ERROR] the player CSV is longer than the video")

    print("[2/3] positions, distance and speed")
    half_l, half_w = info["pitch_length_m"] / 2, info["pitch_width_m"] / 2
    tracks = defaultdict(dict)
    for f, rows in players.items():
        feet = cameras[f].to_pitch([((r["box"][0] + r["box"][2]) / 2, r["box"][3]) for r in rows])
        for r, (x, y) in zip(rows, feet):
            if abs(x) < half_l + 6 and abs(y) < half_w + 6:
                tracks[r["id"]][f] = (x, y)
    moves = {i: movement(tracks[i], fps) for i in tracks}
    frames_of = {i: sorted({int(f) for m in moves[i] for f in m[0]} | set(tracks[i])) for i in tracks}
    teams, team_rgb = assign_teams(colours, roles, frames_of)
    positions, summary, people = [], [], defaultdict(list)
    for i in sorted(tracks):
        pieces = moves[i]
        usual = Counter(teams[i, f] for f in frames_of[i]).most_common(1)[0][0]
        seen = len(tracks[i]) / fps
        dist, speeds, xy = 0.0, [], []
        for frames, pos, speed, heading in pieces:
            too_fast = speed > MAX_SPEED
            dist += float(speed[~too_fast].sum() / fps)
            speeds.append(np.where(too_fast, np.nan, speed))
            xy.append(pos)
            for f, (x, y), v, h, bad in zip(frames, pos, speed, heading, too_fast):
                people[int(f)].append((i, teams[i, int(f)], x, y))
                positions.append({"frame_number": int(f), "timestamp_s": f"{f / fps:.3f}", "track_id": i,
                                  "role": roles[i], "team": teams[i, int(f)], "x_m": f"{x:.2f}", "y_m": f"{y:.2f}",
                                  "speed_kmh": "" if bad else f"{v * 3.6:.1f}",
                                  "direction_deg": f"{h:.0f}" if v > 0.5 and not bad else ""})
        row = {"track_id": i, "role": roles[i], "team": usual, "seen_s": f"{seen:.1f}",
               "first_s": f"{min(tracks[i]) / fps:.1f}", "last_s": f"{max(tracks[i]) / fps:.1f}"}
        if speeds and seen >= MIN_SEEN_S:
            v, q = np.concatenate(speeds), np.vstack(xy)
            v = v[np.isfinite(v)]
            row.update(distance_m=f"{dist:.1f}", average_kmh=f"{v.mean() * 3.6:.1f}",
                       top_kmh=f"{np.percentile(v, 98) * 3.6:.1f}",
                       walk_s=f"{(v < JOG).sum() / fps:.1f}", jog_s=f"{((v >= JOG) & (v < RUN)).sum() / fps:.1f}",
                       run_s=f"{((v >= RUN) & (v < SPRINT)).sum() / fps:.1f}",
                       sprint_s=f"{(v >= SPRINT).sum() / fps:.1f}",
                       mean_x_m=f"{q[:, 0].mean():.1f}", mean_y_m=f"{q[:, 1].mean():.1f}")
        summary.append(row)

    print("[3/3] ball path and possession")
    path = clean_ball(ball_rows, cameras, fps)
    ball_out, possession = [], []
    for f, (xy, conf, source) in path.items():
        x, y = cameras[f].to_pitch([xy])[0]
        ball_out.append({"frame_number": f, "timestamp_s": f"{f / fps:.3f}", "centre_x": f"{xy[0]:.1f}",
                         "centre_y": f"{xy[1]:.1f}", "x_m": f"{x:.2f}", "y_m": f"{y:.2f}",
                         "confidence": "" if conf is None else f"{conf:.4f}", "source": source})
        near = nearest_player((x, y), [q for q in people[f] if q[1] != "referee"])
        if near:
            has = near[0] <= TOUCH
            possession.append({"frame_number": f, "timestamp_s": f"{f / fps:.3f}", "nearest_id": near[1],
                               "nearest_team": near[2], "distance_m": f"{near[0]:.2f}",
                               "team_with_ball": near[2] if has and near[2] in ("A", "B") else ""})

    out, stem = Path(args.out_dir), Path(args.video).stem
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"{stem}_camera.csv",
              [{"frame_number": n, **{k: f"{v:.5f}" for k, v in zip(("pan", "tilt", "roll", "log_focal_px"), c.view)},
                "line_error_px": f"{e:.2f}", "line_points": u} for n, (c, (e, u)) in enumerate(zip(cameras, quality))],
              ["frame_number", "pan", "tilt", "roll", "log_focal_px", "line_error_px", "line_points"])
    positions.sort(key=lambda r: (r["frame_number"], r["track_id"]))
    write_csv(out / f"{stem}_positions.csv", positions, list(positions[0]))
    write_csv(out / f"{stem}_players.csv", summary,
              ["track_id", "role", "team", "seen_s", "first_s", "last_s", "distance_m", "average_kmh", "top_kmh",
               "walk_s", "jog_s", "run_s", "sprint_s", "mean_x_m", "mean_y_m"])
    write_csv(out / f"{stem}_ball.csv", ball_out, ["frame_number", "timestamp_s", "centre_x", "centre_y",
                                                 "x_m", "y_m", "confidence", "source"])
    write_csv(out / f"{stem}_possession.csv", possession, ["frame_number", "timestamp_s", "nearest_id",
                                                         "nearest_team", "distance_m", "team_with_ball"])
    held = Counter(r["team_with_ball"] for r in possession if r["team_with_ball"])
    (out / f"{stem}_teams.json").write_text(json.dumps({"A": team_rgb[0], "B": team_rgb[1]}, indent=2), encoding="utf-8")
    print(f"[OK] line error, median {np.nanmedian([q[0] for q in quality]):.2f} px | team shirts {team_rgb}")
    print(f"[OK] ball in {len(path)} of {len(cameras)} frames "
          f"({sum(s == 'filled' for *_, s in path.values())} filled) | frames with ball at feet {dict(held)}")
    print(f"[OK] CSV files -> {out}")


if __name__ == "__main__":
    main()
