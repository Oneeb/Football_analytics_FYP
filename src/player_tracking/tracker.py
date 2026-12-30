"""
tracker.py
----------
Gives detected players persistent IDs with BoT-SORT or ByteTrack (Member 2).

    tracker = PlayerTracker()
    for frame in video:                       # every frame, in order
        for p in tracker.update(detector.detect(frame), frame):
            print(p.track_id, p.detection.centre)

Both match players by position and motion, not by appearance. BoT-SORT (default)
also corrects for camera movement. Both use weak detections (between low_thresh
and high_thresh) to keep hold of players who are partly hidden, so run the
detector with conf <= low_thresh.

The default settings were tuned on SoccerNet clips SNMOT-068 and SNMOT-160 with
the trained player model. Tune them again when the player model changes.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from detector import Detection


@dataclass(frozen=True)
class TrackedPlayer:
    track_id: int
    detection: Detection


class PlayerTracker:
    def __init__(self, method="botsort", high_thresh=0.3, low_thresh=0.1,
                 new_track_thresh=0.4, track_buffer=30, match_thresh=0.95):
        """
        method:           "botsort" (corrects camera movement) or "bytetrack" (faster)
        high_thresh:      detections at or above this are matched first
        low_thresh:       weaker detections, down to this, can only continue a track
        new_track_thresh: confidence needed to start a new ID
        track_buffer:     frames a hidden player keeps their ID (30 = 1.2 s at 25 fps)
        match_thresh:     higher = more lenient position matching
        """
        if method not in ("botsort", "bytetrack"):
            raise ValueError(f"Unknown tracking method: {method}")
        self.method = method
        self.settings = SimpleNamespace(
            track_high_thresh=high_thresh, track_low_thresh=low_thresh,
            new_track_thresh=new_track_thresh, track_buffer=track_buffer,
            match_thresh=match_thresh, fuse_score=True,
            # BoT-SORT only; appearance matching is off because it scored lower in tuning
            gmc_method="sparseOptFlow", with_reid=False,
            proximity_thresh=0.5, appearance_thresh=0.8,
        )
        self.reset()

    def reset(self):
        """Forget all players and restart IDs at 1 (use for a new video)."""
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        self._tracker = (BOTSORT if self.method == "botsort" else BYTETracker)(self.settings)

    def update(self, detections, frame):
        """Process one BGR frame and its detections. Call it for every frame, even with none."""
        from ultralytics.engine.results import Boxes
        rows = [(d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id) for d in detections]
        boxes = Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), frame.shape[:2])
        # each output row: x1, y1, x2, y2, track_id, score, class, detection index
        tracks = self._tracker.update(boxes, frame)
        return [TrackedPlayer(int(t[4]), detections[int(t[7])]) for t in tracks]
