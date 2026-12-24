"""Evaluate mirrored COCO images. Default invocation reproduces the Day 1 check."""
import csv
import json
import math
from collections import Counter

import cv2

from demo import FONT, Labels, render
from hand_pose import IDS, ROOT, SIDES, TRIAL, load_model, predict, visible


def targets():
    for cls, side in enumerate(SIDES):
        folder = ROOT / "data/source" / (side + "_coco")
        coco = json.loads((folder / "val_coco.json").read_text())
        anns = {a["image_id"]: a for a in coco["annotations"]}
        for item in coco["images"]:
            a = anns[item["id"]]
            numbers = IDS[cls]
            points = {}
            for i, n in enumerate(numbers):
                x, y, v = a["keypoints"][3*i:3*i+3]
                if v:
                    points[n] = item["width"]-1-x, y
            yield cls, folder/"images"/item["file_name"], points, max(a["bbox"][2:])


def score_points(cls, truth, scale, side, points):
    for n, xy in truth.items():
        if cls != side or n not in points:
            yield n, None, "missing"
        else:
            distance = math.dist(xy, points[n][:2]) / scale
            yield n, distance, "hit" if distance <= .10 else "offset"


def main():
    out = ROOT / "runs/day1/trial/check"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(TRIAL)
    labels = Labels(FONT, {})
    counts = Counter()
    saved = Counter()
    with (out / "points.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "expected_side", "predicted_side", "id", "distance_over_box_long_side", "status"])
        for cls, path, truth, scale in targets():
            frame = cv2.flip(cv2.imread(str(path)), 1)
            det = predict(model, frame, "mps")
            points = visible(det, .25, .50, "dual")
            side = det.side if det and det.score >= .25 else None
            failed = False
            for n, dist, status in score_points(cls, truth, scale, side, points):
                counts[n, status] += 1
                failed |= status != "hit"
                writer.writerow([path.name, cls, side, n, dist, status])
            group = f"{SIDES[cls]}_{'failure' if failed else 'pass'}"
            if saved[group] < 3:
                canvas = render(frame, det, points, labels, False, "dual")
                if not cv2.imwrite(str(out / f"{group}_{path.name}"), canvas):
                    raise OSError(out)
                saved[group] += 1
    for n in range(1, 6):
        print(n, {s: counts[n, s] for s in ("hit", "missing", "offset")})


if __name__ == "__main__":
    main()
