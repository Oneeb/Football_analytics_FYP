"""
evaluate_analytics.py
---------------------
Checks the analytics against hand-made labels (SoccerNet / MOT format).

Usage (from the project root, after analyse_match.py):
    python src/analytics/evaluate_analytics.py --labels data/raw/SNMOT-132 \
        --players results/player_tracking/final/SNMOT-132_player_tracks.csv \
        --ball results/player_tracking/final/SNMOT-132_detections.csv \
        --camera configs/camera_SNMOT-132.json

The labels give boxes, teams and the ball in pixels. They do not give metres, so distance
and speed are compared with the same calculation made from the hand-made boxes. That shows
the error added by detection and tracking, not the error of the camera model.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_match import MAX_SPEED, PROJECT_ROOT, TOUCH, movement, nearest_player, read_csv
from pitch_camera import Camera

NEAR_PX = 20            # a ball position this close to the label counts as right


def overlap(a, b):
    a, b = np.array(a, float)[:, None], np.array(b, float)[None]
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    both = wh.prod(2)
    return both / ((a[..., 2:] - a[..., :2]).prod(2) + (b[..., 2:] - b[..., :2]).prod(2) - both)


def ball_score(found, truth):
    right = sum(f in truth and np.hypot(*(np.array(p) - truth[f])) <= NEAR_PX for f, p in found.items())
    right = int(right)
    p, r = right / max(len(found), 1), right / max(len(truth), 1)
    return {"frames_shown": len(found), "right": right, "labelled_frames": len(truth),
            "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def main():
    a = argparse.ArgumentParser(description="Check the analytics against hand-made labels")
    a.add_argument("--labels", required=True, help="clip folder with gt/gt.txt and gameinfo.ini")
    a.add_argument("--players", required=True)
    a.add_argument("--ball", required=True, help="the raw ball CSV")
    a.add_argument("--camera", required=True)
    a.add_argument("--results", default=str(PROJECT_ROOT / "results" / "analytics"))
    args = a.parse_args()
    clip, res = Path(args.labels), Path(args.results)
    info = json.loads(Path(args.camera).read_text(encoding="utf-8"))
    stem = info["clip"]
    kind = {int(k): v.strip() for k, v in
            re.findall(r"trackletID_(\d+)\s*=\s*(.+)", (clip / "gameinfo.ini").read_text(encoding="utf-8"))}
    ball_id = next(i for i, v in kind.items() if v.startswith("ball"))
    side = {i: "referee" if v.startswith("referee") else "goalkeeper" if v.startswith("goalkeeper")
            else "left" if "left" in v else "right" for i, v in kind.items()}
    truth, true_ball = defaultdict(list), {}
    for line in (clip / "gt" / "gt.txt").read_text().split():
        f, i, x, y, w, h = map(float, line.split(",")[:6])
        if int(i) == ball_id:
            true_ball[int(f) - 1] = np.array([x + w / 2, y + h / 2])
        else:
            truth[int(f) - 1].append((int(i), [x, y, x + w, y + h]))
    cams = [Camera(info["position_m"], [float(r[c]) for c in ("pan", "tilt", "roll", "log_focal_px")],
                   info["image_size"], info["lens_bend"]) for r in read_csv(res / f"{stem}_camera.csv")]
    fps = 25.0
    team = {(int(r["track_id"]), int(r["frame_number"])): r["team"] for r in read_csv(res / f"{stem}_positions.csv")}

    # tracked boxes -> labelled people
    tracked = defaultdict(list)
    for r in read_csv(args.players):
        tracked[int(r["frame_number"])].append((int(r["track_id"]), [float(r[c]) for c in ("x1", "y1", "x2", "y2")]))
    match = {}
    for f in truth:
        if not tracked[f]:
            continue
        iou = overlap([b for _, b in truth[f]], [b for _, b in tracked[f]])
        while iou.max() >= 0.5:
            i, j = np.unravel_index(iou.argmax(), iou.shape)
            match[f, tracked[f][j][0]] = truth[f][i][0]
            iou[i], iou[:, j] = 0, 0
    n_true, n_found = sum(map(len, truth.values())), sum(map(len, tracked.values()))
    out = {"clip": stem, "people": {"precision": len(match) / n_found, "recall": len(match) / n_true,
                                    "f1": 2 * len(match) / (n_found + n_true)}}

    # teams: which shirt is which side is not known, so the better naming is used
    votes = Counter((team[t, f], side[g]) for (f, t), g in match.items() if (t, f) in team)
    same = votes["A", "left"] + votes["B", "right"], votes["A", "right"] + votes["B", "left"]
    name = {"A": "left", "B": "right"} if same[0] >= same[1] else {"A": "right", "B": "left"}
    outfield = sum(n for (_, s), n in votes.items() if s in ("left", "right"))
    out["teams"] = {"A_is": name["A"], "accuracy": max(same) / outfield, "boxes": outfield,
                    "table": {f"{t}|{s}": n for (t, s), n in sorted(votes.items())}}

    # ball
    raw = {}
    for r in sorted(read_csv(args.ball), key=lambda r: float(r["confidence"])):
        raw[int(r["frame_number"])] = (float(r["centre_x"]), float(r["centre_y"]))
    rows = read_csv(res / f"{stem}_ball.csv")
    path = {int(r["frame_number"]): (float(r["centre_x"]), float(r["centre_y"])) for r in rows}
    out["ball_raw"], out["ball_path"] = ball_score(raw, true_ball), ball_score(path, true_ball)

    # movement of labelled people, calculated in the same way
    feet = defaultdict(dict)
    for f, items in truth.items():
        xy = cams[f].to_pitch([((b[0] + b[2]) / 2, b[3]) for _, b in items])
        for (i, _), p in zip(items, xy):
            feet[i][f] = tuple(p)
    ref, ref_dist = {}, Counter()
    for i in feet:
        for frames, pos, speed, _ in movement(feet[i], fps):
            for f, p, v in zip(frames, pos, speed):
                if v <= MAX_SPEED:
                    ref_dist[i] += v / fps
                ref[int(f), i] = (*p, v)
    dv, dp, common = [], [], defaultdict(lambda: [0.0, 0.0])
    for r in read_csv(res / f"{stem}_positions.csv"):
        key = int(r["frame_number"]), int(r["track_id"])
        g = match.get(key)
        if g and (key[0], g) in ref and r["speed_kmh"]:
            x, y, v = ref[key[0], g]
            dv.append(float(r["speed_kmh"]) - v * 3.6)
            dp.append(np.hypot(float(r["x_m"]) - x, float(r["y_m"]) - y))
            common[g][0] += float(r["speed_kmh"]) / 3.6 / fps
            common[g][1] += min(v, MAX_SPEED) / fps
    c = np.array([v for v in common.values() if v[1] > 5])
    out["movement"] = {"boxes": len(dv), "position_median_m": float(np.median(dp)),
                       "position_p90_m": float(np.percentile(dp, 90)),
                       "speed_median_kmh": float(np.median(np.abs(dv))),
                       "speed_p90_kmh": float(np.percentile(np.abs(dv), 90)),
                       "people": len(c), "distance_median_error": float(np.median(np.abs(c[:, 0] / c[:, 1] - 1))),
                       "distance_total_system_m": float(c[:, 0].sum()), "distance_total_labels_m": float(c[:, 1].sum())}

    # possession: the same nearest-player rule on hand-made ball and boxes
    def owner(f):
        spot = cams[f].to_pitch([true_ball[f]])[0]
        near = nearest_player(spot, [(i, side[i], *feet[i][f]) for i, _ in truth[f] if side[i] != "referee"])
        return near[2] if near and near[0] <= TOUCH and near[2] in ("left", "right") else ""
    label = {f: owner(f) for f in true_ball if f in truth}
    system = {int(r["frame_number"]): name.get(r["team_with_ball"], "") for r in read_csv(res / f"{stem}_possession.csv")}
    both = [f for f in system if system[f] and label.get(f)]
    share = lambda d: {s: sum(v == s for v in d.values()) for s in ("left", "right")}
    out["possession"] = {"system_frames": share(system), "label_frames": share(label), "both_say_a_team": len(both),
                         "same_team": sum(system[f] == label[f] for f in both),
                         "system_says_team_label_does_not": sum(bool(system[f]) and not label.get(f) for f in system)}
    # second by second, for charts
    seconds = range(int(max(truth) / fps) + 1)
    hits = Counter(int(f / fps) for f, _ in match)
    total = Counter()
    for f, items in truth.items():
        total[int(f / fps)] += len(items)
    good = Counter(int(f / fps) for f, p in path.items()
                   if f in true_ball and np.hypot(*(np.array(p) - true_ball[f])) <= NEAR_PX)
    shown = Counter(int(f / fps) for f in path)
    out["per_second"] = {"people_found": [round(hits[s] / total[s], 4) for s in seconds],
                         "ball_right_frames": [good[s] for s in seconds],
                         "ball_wrong_frames": [shown[s] - good[s] for s in seconds]}
    out["possession"]["label_by_frame"] = "".join(
        {"left": "AB"[name["A"] != "left"], "right": "AB"[name["A"] != "right"]}.get(label.get(f), "-") for f in range(len(cams)))
    err = np.array([float(r["line_error_px"]) for r in read_csv(res / f"{stem}_camera.csv")])
    out["camera"] = {"line_error_median_px": float(np.nanmedian(err)), "line_error_p90_px": float(np.nanpercentile(err, 90)),
                     "pitch_length_m": info["pitch_length_m"], "pitch_width_m": info["pitch_width_m"]}
    (res / f"{stem}_evaluation.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=2, default=float))
    print(f"[OK] scores -> {res / f'{stem}_evaluation.json'}")


if __name__ == "__main__":
    main()
