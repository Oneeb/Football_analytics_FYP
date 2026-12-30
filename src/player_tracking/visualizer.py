"""
visualizer.py
-------------
Draws tracked players: box, ID label and movement trail (Member 2).

    visualizer = TrackVisualizer()
    visualizer.draw(frame, players, frame_number)   # draws on frame in place

Each ID always gets the same colour, in every frame and every run. Trails follow
the players' feet in SCREEN position, so they also bend when the camera moves.
"""

import colorsys
from collections import defaultdict, deque

import cv2

MAX_GAP = 5  # frames; a longer gap leaves a break in the trail instead of a false line


def colour_for_id(track_id):
    """Return a fixed BGR colour for an ID, skipping greens that blend into the pitch."""
    step = (track_id * 0.618034) % 1.0           # golden ratio: nearby IDs look different
    hue = (170 + step * 250) % 360               # 170..420 degrees leaves out 60..170 (greens)
    value = 1.0 if track_id % 2 else 0.8
    r, g, b = colorsys.hsv_to_rgb(hue / 360, 0.85, value)
    return int(b * 255), int(g * 255), int(r * 255)


class TrackVisualizer:
    def __init__(self, trail_length=50):
        """trail_length: how many past frames each trail covers (50 = 2 s at 25 fps, 0 = off)."""
        self.trail_length = trail_length
        self._trails = defaultdict(deque)        # track_id -> (frame_number, (x, y))

    def draw(self, frame, players, frame_number):
        if self.trail_length > 0:
            self._update_trails(players, frame_number)
            for track_id, points in self._trails.items():
                self._draw_trail(frame, points, colour_for_id(track_id), frame_number)
        for p in players:
            self._draw_player(frame, p)
        return frame

    def _update_trails(self, players, frame_number):
        for p in players:
            d = p.detection
            feet = (int((d.x1 + d.x2) / 2), int(d.y2))
            self._trails[p.track_id].append((frame_number, feet))
        for track_id in list(self._trails):
            points = self._trails[track_id]
            while points and points[0][0] <= frame_number - self.trail_length:
                points.popleft()
            if not points:
                del self._trails[track_id]

    def _draw_trail(self, frame, points, colour, frame_number):
        points = list(points)
        for (f1, a), (f2, b) in zip(points, points[1:]):
            if f2 - f1 <= MAX_GAP:
                newness = 1 - (frame_number - f2) / self.trail_length
                cv2.line(frame, a, b, colour, 1 + round(2 * newness), cv2.LINE_AA)

    @staticmethod
    def _draw_player(frame, player):
        d = player.detection
        colour = colour_for_id(player.track_id)
        x, y = int(d.x1), int(d.y1)
        cv2.rectangle(frame, (x, y), (int(d.x2), int(d.y2)), colour, 2)

        text = f"ID {player.track_id}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x = max(0, min(x, frame.shape[1] - w - 6))    # keep the label inside the picture
        y = max(y, h + 6)
        b, g, r = colour
        text_colour = (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 130 else (255, 255, 255)
        cv2.rectangle(frame, (x, y - h - 6), (x + w + 6, y), colour, -1)
        cv2.putText(frame, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    text_colour, 1, cv2.LINE_AA)
