"""
evaluate_tracking.py
--------------------
Compare tracked players with ground-truth labels (Member 2).

Usage (from the project root):
    python src/player_tracking/evaluate_tracking.py --gt gt.txt --pred clip_player_tracks.csv

--gt    MOT format, as exported by CVAT ("MOT 1.1"), one box per line:
            frame, id, x, y, width, height, conf, class, visibility
        Frames start at 1. Lines with conf 0 are ignored, as in MOT.
--pred  the CSV written by track_players.py (its frames start at 0; this is handled).

Only frames from the first to the last labelled frame are scored. Use
--exclude-ids to leave out labelled objects that are not players, e.g. referees
or the ball. Tracked boxes on ignored or excluded objects are not counted as false.

Metrics
    MOTA            1 - (missed + false boxes + ID switches) / labelled boxes
    IDF1            how consistently each player keeps one ID (0-100 %)
    ID switches     times a player's ID changes to a different one
    Fragmentations  times a player's track is interrupted and later continues
    Mostly tracked / mostly lost   players found in >= 80 % / <= 20 % of their frames
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "results" / "metrics" / "tracking_evaluation.txt"


def load_ground_truth(path, exclude_ids=()):
    """Return (players, ignored), each {frame: {id: (x1, y1, x2, y2)}}, frames from 1."""
    players, ignored = defaultdict(dict), defaultdict(dict)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for n, row in enumerate(csv.reader(fh), 1):
            if not row:
                continue
            try:
                frame, obj = int(float(row[0])), int(float(row[1]))
                x, y, w, h = map(float, row[2:6])
                skip = obj in exclude_ids or (len(row) > 6 and float(row[6]) == 0)
            except ValueError:
                raise ValueError(f"{path}, line {n}: not MOT format: {','.join(row)[:60]}")
            target = ignored if skip else players
            if obj in target[frame]:
                raise ValueError(f"{path}, line {n}: ID {obj} appears twice in frame {frame}")
            target[frame][obj] = (x, y, x + w, y + h)
    return dict(players), dict(ignored)


def load_predictions(path):
    """Return ({frame: {id: box}}, class names) with frames shifted to start at 1."""
    frames, classes = defaultdict(dict), set()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if "track_id" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: no track_id column (use the CSV from track_players.py)")
        for row in reader:
            box = tuple(float(row[c]) for c in ("x1", "y1", "x2", "y2"))
            frames[int(row["frame_number"]) + 1][int(row["track_id"])] = box
            classes.add(row["class_name"])
    return dict(frames), sorted(classes)


def iou_matrix(a, b):
    a, b = np.array(a, float).reshape(-1, 1, 4), np.array(b, float).reshape(1, -1, 4)
    size = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = size.prod(-1)
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def best_pairs(score):
    """One-to-one pairs with the highest total score."""
    if 0 in score.shape:
        return []
    from ultralytics.utils.ops import linear_sum_assignment
    rows, cols = linear_sum_assignment(-score)
    return list(zip(rows.tolist(), cols.tolist()))


def drop_ignored(gt, ignored, pred, min_iou=0.5):
    """Remove tracked boxes that belong to ignored objects rather than to a player."""
    kept = dict(pred)
    for frame in ignored.keys() & pred.keys():
        g, p_ids = list(gt.get(frame, {}).values()), list(pred[frame])
        iou = iou_matrix(g + list(ignored[frame].values()), list(pred[frame].values()))
        drop = {p_ids[c] for r, c in best_pairs(np.where(iou >= min_iou, 1000 + iou, 0))
                if iou[r, c] >= min_iou and r >= len(g)}
        kept[frame] = {i: box for i, box in pred[frame].items() if i not in drop}
    return kept


def evaluate(gt, pred, min_iou=0.5):
    first, last = min(gt), max(gt)
    n_gt, n_pred, together = Counter(), Counter(), Counter()
    found, fragments = Counter(), Counter()
    last_id, tracked_before = {}, {}      # per player: last matched ID, matched last time seen
    matches = switches = 0
    iou_sum = 0.0

    for frame in range(first, last + 1):
        g, p = gt.get(frame, {}), pred.get(frame, {})
        g_ids, p_ids = list(g), list(p)
        n_gt.update(g_ids)
        n_pred.update(p_ids)
        iou = iou_matrix([g[i] for i in g_ids], [p[i] for i in p_ids])
        for r, c in zip(*np.nonzero(iou >= min_iou)):
            together[g_ids[r], p_ids[c]] += 1

        # keep pairs that still overlap from before, then match the rest
        pairs = {}
        for r, i in enumerate(g_ids):
            if tracked_before.get(i) and last_id[i] in p:
                c = p_ids.index(last_id[i])
                if iou[r, c] >= min_iou and c not in pairs.values():
                    pairs[r] = c
        rest_r = [r for r in range(len(g_ids)) if r not in pairs]
        rest_c = [c for c in range(len(p_ids)) if c not in pairs.values()]
        sub = iou[np.ix_(rest_r, rest_c)]
        # +1000 puts the number of valid matches first, then the best overlap
        for r, c in best_pairs(np.where(sub >= min_iou, 1000 + sub, 0)):
            if sub[r, c] >= min_iou:
                pairs[rest_r[r]] = rest_c[c]

        for r, i in enumerate(g_ids):
            if r in pairs:
                new_id = p_ids[pairs[r]]
                if i in last_id:
                    switches += last_id[i] != new_id
                    fragments[i] += not tracked_before[i]
                last_id[i] = new_id
                found[i] += 1
                matches += 1
                iou_sum += iou[r, pairs[r]]
            tracked_before[i] = r in pairs

    total_gt, total_pred = sum(n_gt.values()), sum(n_pred.values())
    g_ids, p_ids = list(n_gt), list(n_pred)
    overlap = np.array([[together[g, p] for p in p_ids] for g in g_ids], float).reshape(len(g_ids), len(p_ids))
    id_matches = sum(int(overlap[r, c]) for r, c in best_pairs(overlap))
    coverage = {i: found[i] / n_gt[i] for i in g_ids}
    missed, false = total_gt - matches, total_pred - matches
    return {
        "frames": last - first + 1, "players": len(g_ids), "predicted_ids": len(p_ids),
        "gt_boxes": total_gt, "pred_boxes": total_pred,
        "mota": 1 - (missed + false + switches) / total_gt,
        "idf1": 2 * id_matches / (total_gt + total_pred),
        "id_switches": switches, "fragmentations": sum(fragments.values()),
        "missed": missed, "false": false,
        "mean_iou": iou_sum / matches if matches else 0.0,
        "mostly_tracked": sum(c >= 0.8 for c in coverage.values()),
        "mostly_lost": sum(c <= 0.2 for c in coverage.values()),
        "mean_coverage": sum(coverage.values()) / len(coverage),
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate player tracking against MOT ground truth")
    p.add_argument("--gt", required=True, help="ground-truth labels in MOT format (gt.txt)")
    p.add_argument("--pred", required=True, help="CSV from track_players.py")
    p.add_argument("--iou", type=float, default=0.5, help="overlap needed for a match (default: 0.5)")
    p.add_argument("--exclude-ids", default="", help="ground-truth IDs to ignore, e.g. 12,15")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="report file")
    args = p.parse_args()

    for path in (args.gt, args.pred):
        if not Path(path).is_file():
            sys.exit(f"[ERROR] File not found: {path}")
    if not 0 < args.iou <= 1:
        sys.exit("[ERROR] --iou must be above 0 and at most 1")
    try:
        exclude = {int(i) for i in args.exclude_ids.split(",") if i.strip()}
        gt, ignored = load_ground_truth(args.gt, exclude)
        pred, classes = load_predictions(args.pred)
    except ValueError as e:
        sys.exit(f"[ERROR] {e}")
    if not gt:
        sys.exit("[ERROR] No ground-truth boxes to evaluate")
    if not any(min(gt) <= f <= max(gt) for f in pred):
        sys.exit("[ERROR] No predictions in the labelled frames - are both from the same clip?")

    m = evaluate(gt, drop_ignored(gt, ignored, pred, args.iou), args.iou)
    report = "\n".join([
        "PLAYER TRACKING EVALUATION",
        "=" * 50,
        f"Ground truth:     {args.gt}",
        f"Predictions:      {args.pred}",
        f"Detected classes: {', '.join(classes)}"
        + ("  (standard model, not the player model)" if classes == ["person"] else ""),
        f"Frames scored:    {m['frames']} (labelled frames {min(gt)}-{max(gt)})",
        f"Match overlap:    IoU >= {args.iou}",
        "",
        f"MOTA:             {m['mota']:.1%}",
        f"IDF1:             {m['idf1']:.1%}",
        f"ID switches:      {m['id_switches']}",
        "",
        "Track continuity",
        f"  Fragmentations: {m['fragmentations']}",
        f"  Mostly tracked: {m['mostly_tracked']} of {m['players']} players",
        f"  Mostly lost:    {m['mostly_lost']} of {m['players']} players",
        f"  Mean coverage:  {m['mean_coverage']:.1%} of each player's frames",
        "",
        "Details",
        f"  Labelled boxes: {m['gt_boxes']} ({m['players']} players)",
        f"  Tracked boxes:  {m['pred_boxes']} ({m['predicted_ids']} IDs)",
        f"  Missed boxes:   {m['missed']}",
        f"  False boxes:    {m['false']}",
        f"  Mean overlap:   {m['mean_iou']:.2f} IoU for matched boxes",
        "",
    ])
    print(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"[OK] report -> {out}")


if __name__ == "__main__":
    main()
