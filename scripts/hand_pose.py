"""Offline single-hand inference and display filtering shared by demo and evaluation."""
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "runs/day1/trial/weights/best.pt"
FORMAL = ROOT / "runs/day1/formal/weights/best.pt"
SIDES = ("dorsum", "palm")
IDS = ((1, 2, 3), (4, 5))
HAND_CONF = .95
POINT_CONF = .90
ALPHA = .55
MODE = "dual"


def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


@dataclass
class Detection:
    side: int
    score: float
    box: list
    keypoints: list


def predict(model, frame, device):
    result = model.predict(frame, device=device, imgsz=512, conf=.10, max_det=1, verbose=False)[0].cpu()
    if not len(result.boxes):
        return None
    return Detection(int(result.boxes.cls[0]), float(result.boxes.conf[0]),
                     result.boxes.xyxy[0].tolist(), result.keypoints.data[0].tolist())


def visible(det, hand_conf, point_conf, mode):
    if det is None or det.score < hand_conf or (mode == "dorsum" and det.side != 0):
        return {}
    points = {n: tuple(det.keypoints[n-1]) for n in IDS[det.side]
              if det.keypoints[n-1][2] >= point_conf}
    if mode == "dorsum" and len(points) < 3:
        return {}
    return points


def same_hand(old, new):
    if old is None or old.side != new.side:
        return False
    a, b = old.box, new.box
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h
    if union <= 0 or w*h / union < .35:
        return False
    # A replacement can overlap the old box. Compare point layouts relative to its center.
    dx = (b[0]+b[2]-a[0]-a[2]) / 2
    dy = (b[1]+b[3]-a[1]-a[3]) / 2
    limit = .22 * max(b[2]-b[0], b[3]-b[1])
    for n in IDS[new.side]:
        x, y, q = old.keypoints[n-1]
        nx, ny, nq = new.keypoints[n-1]
        if min(q, nq) >= .65 and math.hypot(nx-x-dx, ny-y-dy) > limit:
            return False
    return True


class DisplayFilter:
    def __init__(self, hand_conf, point_conf, alpha, mode):
        self.hand_conf = hand_conf
        self.point_conf = point_conf
        self.alpha = alpha
        self.mode = mode
        self.previous = None
        self.points = {}

    def update(self, det, *, still=False):
        raw = visible(det, self.hand_conf, self.point_conf, self.mode)
        if not raw:
            self.previous = None
            self.points = {}
            return {}
        continuous = same_hand(self.previous, det)
        self.previous = det
        if not continuous:
            self.points = raw if still else {}
            return self.points
        # Missing IDs drop out immediately and restart at their raw location on return.
        filtered = {}
        for n, (x, y, score) in raw.items():
            px, py, _ = self.points.get(n, (x, y, score))
            filtered[n] = (px + self.alpha*(x-px), py + self.alpha*(y-py), score)
        self.points = filtered
        return filtered
