"""Cache identical offline inputs for candidate comparison. Frame numbers start at zero."""
import argparse
import csv
import math
from collections import Counter, defaultdict
import json
from dataclasses import asdict

import cv2
import numpy as np

from check_predictions import score_points, targets
from demo import FONT, Labels, render

from hand_pose import (ALPHA, FORMAL, HAND_CONF, IDS, MODE, POINT_CONF, ROOT, SIDES, TRIAL,
                       Detection, DisplayFilter, load_model, predict, visible)

OUT = ROOT / "runs/day2"
CANDIDATES = {"trial": TRIAL, "best": FORMAL, "last": FORMAL.with_name("last.pt")}
CLIPS = {"camera": ROOT / "runs/day1/camera.mp4", "camera-palm": ROOT / "runs/day1/camera-palm.mp4",
         "clean": ROOT / "runs/对比视频.mov"}


def inputs():
    for side in SIDES:
        folder = ROOT / "data/source" / (side + "_coco")
        coco = json.loads((folder / "val_coco.json").read_text())
        for item in coco["images"]:
            path = folder / "images" / item["file_name"]
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(path)
            yield {"source": side, "id": item["file_name"]}, cv2.flip(frame, 1)
    for name, path in CLIPS.items():
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(path)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for i in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"{path}: unreadable frame {i}")
                yield {"source": name, "id": i}, frame
                if name == "clean" and i in (60, 300):
                    # Controlled changes to an actual frame, with unchanged ground-truth side.
                    yield {"source": "mirror", "id": i}, cv2.flip(frame, 1)
                    small = cv2.resize(frame, None, fx=.5, fy=.5)
                    far = frame.copy()
                    far[:] = (90, 90, 90)
                    h, w = small.shape[:2]
                    far[h//2:h//2+h, w//2:w//2+w] = small
                    yield {"source": "half-size", "id": i}, far
                if name == "clean" and (54 <= i <= 72 or 294 <= i <= 312):
                    blocked = frame.copy()
                    h, w = frame.shape[:2]
                    if 58 <= i <= 66 or 298 <= i <= 306:
                        blocked[h//3:4*h//5, w//4:3*w//4] = 90
                    yield {"source": "occluded", "id": i}, blocked
        finally:
            cap.release()


# Intervals manually reviewed on the source images, independent of prompts/predictions.
WINDOWS = {
    "camera": [(455, 530, 0), (565, 618, None)],
    "camera-palm": [(50, 105, 1), (205, 403, 0), (429, 500, 1), (530, 580, None)],
    "clean": [(5, 180, 0), (240, 411, 1), (445, 635, 0), (700, 728, None)],
}


def write_table(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def replay(detections, hc, pc, alpha):
    filt = DisplayFilter(hc, pc, alpha, MODE)
    return {i: filt.update(det) for i, det in detections.items()}


def summarize():
    point_rows, scene_rows, detail, motion, controls = [], [], [], [], []
    for name in CANDIDATES:
        data = defaultdict(dict)
        with (OUT / f"{name}.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                d = row["detection"]
                data[row["source"]][row["id"]] = Detection(**d) if d else None

        for hc, pc in ((.25, .50), (HAND_CONF, POINT_CONF)):
            counts = Counter()
            for cls, path, truth, scale in targets():
                det = data[SIDES[cls]][path.name]
                points = visible(det, hc, pc, MODE)
                side = det.side if det and det.score >= hc else None
                for n, distance, status in score_points(cls, truth, scale, side, points):
                    counts[n, status] += 1
                    detail.append((name, hc, pc, SIDES[cls], path.name, side, n, distance, status))
                    if name == "best" and hc == HAND_CONF and status == "offset":
                        img = cv2.flip(cv2.imread(str(path)), 1)
                        canvas = render(img, det, points, Labels(FONT, {}), True, MODE)
                        xy = tuple(map(round, truth[n]))
                        cv2.drawMarker(canvas, xy, (0, 0, 255), cv2.MARKER_CROSS, 26, 4)
                        if not cv2.imwrite(str(OUT / ("offset_" + path.name)), canvas):
                            raise OSError(path)
            for n in range(1, 6):
                hit, missing, offset = (counts[n, status] for status in ("hit", "missing", "offset"))
                total = hit + missing + offset
                point_rows.append((name, hc, pc, n, total, hit, missing, offset, hit/total, missing/total))

            for clip, windows in WINDOWS.items():
                displayed = replay(data[clip], hc, pc, ALPHA)
                for start, end, side in windows:
                    frames = [displayed[i] for i in range(start, end+1)]
                    expected = set(IDS[side]) if side is not None else set()
                    complete = sum(p.keys() == expected for p in frames)
                    wrong = sum(bool(p.keys() - expected) for p in frames)
                    scene_rows.append((name, hc, pc, clip, start, end, side, len(frames), complete, wrong))

        if name != "best":
            continue
        for source in ("mirror", "half-size", "occluded"):
            displayed = {}
            if source == "occluded":
                for start in (54, 294):
                    segment = {i: data[source][i] for i in range(start, start+19)}
                    displayed.update(replay(segment, HAND_CONF, POINT_CONF, ALPHA))
            for i, d in data[source].items():
                pts = displayed[i] if source == "occluded" else visible(d, HAND_CONF, POINT_CONF, MODE)
                controls.append((source, i, d.side if d else None, d.score if d else None, " ".join(map(str,pts))))

        # Use the same detections and continuity gate for A/B. Distances are input pixels.
        seq = data["clean"]
        raw = replay(seq, HAND_CONF, POINT_CONF, 1.)
        for alpha in (1., ALPHA):
            smoothed = replay(seq, HAND_CONF, POINT_CONF, alpha)
            for group, start, end in (("hold", 20, 180), ("move", 445, 500)):
                steps, gap, smooth_xy, raw_history = [], [], [], []
                for i in range(start, end+1):
                    for n in smoothed[i].keys() & smoothed[i-1].keys() & raw[i-1].keys() & raw[i-2].keys():
                        target = smoothed[i][n][:2]
                        steps.append(math.dist(target, smoothed[i-1][n][:2]))
                        gap.append(math.dist(target, raw[i][n][:2]))
                        smooth_xy.append(target)
                        raw_history.append([raw[i-k][n][:2] for k in range(3)])
                # Fit a delayed raw trajectory, interpolating in 0.05-frame increments.
                history = np.asarray(raw_history)
                delays = np.linspace(0, 2, 41)
                errors = []
                for delay in delays:
                    k = min(int(delay), 1)
                    t = delay-k
                    aligned = history[:, k]*(1-t) + history[:, k+1]*t
                    errors.append(np.linalg.norm(aligned - smooth_xy, axis=1).mean())
                lag = round(float(delays[np.argmin(errors)]), 2)
                motion.append((group, start, end, alpha, len(gap), np.percentile(steps, 95),
                               np.percentile(gap, 95), lag))
    write_table("validation.csv", ["model","hand_conf","point_conf","id","total","hit","missing","offset","pck","miss_rate"], point_rows)
    write_table("points.csv", ["model","hand_conf","point_conf","side","image","predicted_side","id","normalized_distance","status"], detail)
    write_table("scenes.csv", ["model","hand_conf","point_conf","clip","first","last","side","frames","all_expected","unexpected_ids"], scene_rows)
    write_table("motion.csv", ["scene","first","last","alpha","point_pairs","step_p95_px","gap_from_raw_p95_px","closest_raw_lag_frames"], motion)
    write_table("controls.csv", ["scenario","frame","detected_side","hand_conf","visible_ids"], controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--summary-only", action="store_true", help="Re-score saved predictions")
    args = parser.parse_args()
    if args.summary_only:
        summarize()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in CANDIDATES.items():
        model = load_model(path)
        output = OUT / f"{name}.jsonl"
        with output.with_suffix(".tmp").open("w") as f:
            for meta, frame in inputs():
                det = predict(model, frame, args.device)
                print(json.dumps(dict(**meta, detection=asdict(det) if det else None)), file=f)
        output.with_suffix(".tmp").replace(output)
        print(f"Saved {output}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
