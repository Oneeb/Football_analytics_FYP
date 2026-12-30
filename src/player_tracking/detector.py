"""
detector.py
-----------
Reusable YOLO player detector (Member 2, player tracking).

    detector = PlayerDetector("models/trained/player_best.pt")
    for d in detector.detect(frame):        # frame = BGR image from OpenCV
        print(d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2)

The classes to keep are chosen by NAME, so the same code works with a
football model (player, goalkeeper, referee) and with the standard
pretrained YOLO model (person). A ball-only model is rejected.
"""

from dataclasses import dataclass
from pathlib import Path

# Model class names (lower case) that count as people to detect
PERSON_CLASSES = {"player", "players", "goalkeeper", "goalkeepers",
                  "referee", "referees", "person"}


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def centre(self):
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


class PlayerDetector:
    def __init__(self, weights, conf=0.25, iou=0.45, imgsz=1280, device="cpu"):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")

        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = dict(self.model.names)
        self.class_ids = [i for i, name in self.names.items()
                          if name.strip().lower() in PERSON_CLASSES]
        if not self.class_ids:
            raise ValueError(f"{weights.name} has no player class "
                             f"(its classes: {list(self.names.values())[:10]})")
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device

    def detect(self, frame):
        """Return a list of Detection for one BGR frame."""
        boxes = self.model.predict(
            frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, classes=self.class_ids, verbose=False,
            agnostic_nms=True,   # one box per person, e.g. not both "player" and "referee"
        )[0].boxes
        return [
            Detection(*(float(v) for v in xyxy), float(conf), int(cls), self.names[int(cls)])
            for xyxy, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
