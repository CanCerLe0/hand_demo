"""Offline hand pose preview for camera, video and still images."""
import argparse
import csv
import json
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hand_pose import ALPHA, FORMAL, HAND_CONF, MODE, POINT_CONF, SIDES, DisplayFilter, load_model, predict

FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")
GUIDE = (
    ("Get ready", 4), ("Palm - hold still", 6), ("Turn slowly to back", 4),
    ("Back - hold still", 6), ("Turn slowly to palm", 4), ("Palm - move sideways", 5),
    ("Remove hand", 5),
)
ACCEPTANCE = (
    ("准备，完整手部入镜", "Get ready", 5),
    ("手背静止", "Hold back still", 6), ("慢翻至掌面", "Turn to palm", 4),
    ("掌面静止", "Hold palm still", 6), ("慢翻至手背", "Turn to back", 4),
    ("手背静止", "Hold back still", 6), ("慢翻至掌面", "Turn to palm", 4),
    ("掌面轻移", "Move palm sideways", 5), ("短暂遮挡，再露出", "Cover briefly, then uncover", 5),
    ("手移出画面", "Remove hand", 5), ("持续运行，可自由演示", "Continue free demo", 250),
)


def prompt(elapsed):
    for label, seconds in GUIDE:
        if elapsed < seconds:
            return label
        elapsed -= seconds
    return None


def acceptance_prompt(elapsed, chinese):
    for zh, en, seconds in ACCEPTANCE:
        if elapsed < seconds:
            return zh if chinese else en
        elapsed -= seconds
    return None


class Labels:
    def __init__(self, font, mapping):
        try:
            self.font = ImageFont.truetype(str(font), 22)
        except OSError:
            self.font = None
        self.mapping = mapping

    @lru_cache(maxsize=128)
    def badge(self, text):
        left, top, right, bottom = self.font.getbbox(text)
        img = Image.new("RGB", (right-left+12, bottom-top+10), (29, 41, 52))
        ImageDraw.Draw(img).text((6-left, 5-top), text, font=self.font, fill="white")
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def put(self, frame, text, origin):
        h, w = frame.shape[:2]
        if self.font:
            badge = self.badge(text)[:h, :w]
            bh, bw = badge.shape[:2]
            x, y = max(0, min(w-bw, origin[0])), max(0, min(h-bh, origin[1]))
            frame[y:y+bh, x:x+bw] = badge
        else:
            (bw, bh), _ = cv2.getTextSize(text, 0, .65, 2)
            x, y = max(0, min(w-bw-6, origin[0])), max(0, min(h-bh-8, origin[1]))
            cv2.rectangle(frame, (x, y), (x+bw+6, y+bh+8), (52, 41, 29), -1)
            cv2.putText(frame, text, (x+3, y+bh+3), 0, .65, (255, 255, 255), 2, cv2.LINE_AA)

    def point(self, n):
        entry = self.mapping.get(str(n))
        if not entry:
            return f"#{n}"
        return f"#{n} {entry['name']} {entry['code']}" if self.font else f"#{n} {entry['code']}"


def render(frame, det, points, labels, confidence, mode, fps=None, phase=None, controls=False):
    canvas = frame.copy()
    status = ("手背模式" if mode == "dorsum" else "双面模式") if labels.font else mode
    if len(labels.mapping) < 5:
        status += " | 编号名称待复核" if labels.font else " | IDs - names pending review"
    if fps is not None:
        status += f" | {fps:.1f} FPS"
    if points:
        x1, y1, x2, y2 = map(round, det.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 210, 85), 2)
        side = ("手背", "掌面")[det.side] if labels.font else SIDES[det.side]
        labels.put(canvas, side + (f" {det.score:.2f}" if confidence else ""), (x1, max(38, y1-32)))
        # Give nearby point labels separate rows; lines end at the corresponding badge.
        used = []
        for n, (x, y, score) in sorted(points.items(), key=lambda pair: pair[1][1]):
            xy = round(x), round(y)
            lx = max(0, min(canvas.shape[1]-170, xy[0]+30))
            ly = max(40, min(canvas.shape[0]-32, xy[1]-34))
            for prev_x, prev_y in used:
                if abs(prev_x-lx) < 170 and abs(prev_y-ly) < 32:
                    ly = min(canvas.shape[0]-32, prev_y+32)
            used.append((lx, ly))
            cv2.line(canvas, xy, (lx+3, ly+12), (80, 240, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, xy, 6, (0, 215, 255), -1, cv2.LINE_AA)
            labels.put(canvas, labels.point(n) + (f" {score:.2f}" if confidence else ""), (lx, ly))
    labels.put(canvas, status, (8, 6))
    if phase:
        labels.put(canvas, phase, (8, 44))
    if controls:
        labels.put(canvas, "C 置信度 | 空格 暂停 | Q / Esc 退出" if labels.font else "C scores | Space pause | Q / Esc quit",
                   (8, canvas.shape[0]-36))
    return canvas


def probability(value):
    n = float(value)
    if not 0 <= n <= 1:
        raise argparse.ArgumentTypeError("expected 0..1")
    return n


def show(frame, det, points, labels, args, fps, phase, delay, still):
    paused = still
    paused_seconds = 0.
    while True:
        canvas = render(frame, det, points, labels, args.confidence, args.mode, fps, phase, controls=not args.no_window)
        if args.no_window:
            return canvas, False, 0.
        cv2.imshow("Hand pose", canvas)
        start = time.monotonic()
        key = cv2.waitKey(40 if paused else delay) & 0xff
        if paused:
            paused_seconds += time.monotonic() - start
        if key in (ord("q"), 27) or cv2.getWindowProperty("Hand pose", cv2.WND_PROP_VISIBLE) < 1:
            return canvas, True, paused_seconds
        if key == ord("c"):
            args.confidence = not args.confidence
        if key in (32, ord("p")) and not still:
            paused = not paused
        if not paused:
            return canvas, False, paused_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--source", type=Path, help="Local image or video")
    parser.add_argument("--weights", type=Path, default=FORMAL)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--mode", choices=("dual", "dorsum"), default=MODE)
    parser.add_argument("--hand-conf", type=probability, default=HAND_CONF)
    parser.add_argument("--point-conf", type=probability, default=POINT_CONF)
    parser.add_argument("--alpha", type=probability, default=ALPHA, help="EMA new sample weight; 1 disables smoothing")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, help="Default on for camera, off for files")
    parser.add_argument("--confidence", action="store_true", help="Show detection and point scores (C to toggle)")
    parser.add_argument("--font", type=Path, default=FONT)
    parser.add_argument("--labels", type=Path, help='Verified mapping JSON, e.g. {"1":{"name":"…","code":"…"}}')
    parser.add_argument("--record", type=Path, help="Save annotated MP4 for camera/video")
    parser.add_argument("--save-image", type=Path)
    parser.add_argument("--no-window", action="store_true", help="Process without opening a window")
    parser.add_argument("--guided", action="store_true", help="Timed camera test with CSV alongside --record")
    parser.add_argument("--acceptance-log", type=Path, help="Five-minute displayed-frame test; loop local video or guide a live camera, saving a new CSV")
    args = parser.parse_args()
    if args.hand_conf < .10 or args.alpha == 0:
        parser.error("--hand-conf must be >= 0.10 and --alpha must be > 0")
    if args.guided and (not args.record or args.source):
        parser.error("--guided requires a camera and --record")
    if args.source and not args.source.is_file():
        parser.error(f"Missing input {args.source}")
    if not args.weights.is_file():
        parser.error(f"Missing local weights {args.weights}")
    still = bool(args.source and cv2.haveImageReader(str(args.source)))
    if args.acceptance_log and (args.guided or still or args.no_window or args.record):
        parser.error("--acceptance-log requires a camera or video window without --guided or --record")
    if (args.save_image and not still) or (still and args.record):
        parser.error("Use --save-image for an image and --record for a stream")
    outputs = [p for p in (args.record, args.save_image) if p]
    if args.guided:
        outputs.append(args.record.with_suffix(".csv"))
    if args.acceptance_log:
        outputs.append(args.acceptance_log)
    if args.source and any(p.resolve() == args.source.resolve() for p in outputs):
        parser.error("Choose an output distinct from the input")
    for dest in outputs:
        dest.parent.mkdir(parents=True, exist_ok=True)

    labels = Labels(args.font, json.loads(args.labels.read_text()) if args.labels else {})
    filt = DisplayFilter(args.hand_conf, args.point_conf, args.alpha, args.mode)
    model = load_model(args.weights)
    mirror = args.source is None if args.mirror is None else args.mirror
    cap = writer = trace = None
    started = previous = None
    fps = 0.
    first_measured = last_measured = None
    measured = 0
    try:
        if args.acceptance_log:
            trace = args.acceptance_log.open("x", newline="")
            rows = csv.writer(trace)
            rows.writerow(["display_time_s", "prompt", "predicted_side", "visible_ids"])
        if not still:
            cap = cv2.VideoCapture(str(args.source)) if args.source else cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                raise SystemExit("无法打开输入。请检查视频文件或摄像头权限、设备编号。")
            source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.
        while True:
            tick = time.monotonic()
            if still:
                frame = cv2.imread(str(args.source))
            else:
                ok, frame = cap.read()
                if not ok and args.source and started is not None:
                    if not args.acceptance_log:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    if not ok:
                        raise SystemExit("无法循环读取验收视频。")
                    filt = DisplayFilter(args.hand_conf, args.point_conf, args.alpha, args.mode)
            if frame is None:
                raise SystemExit("输入没有可读取的图像帧。")
            if mirror:
                frame = cv2.flip(frame, 1)
            det = predict(model, frame, args.device)
            points = filt.update(det, still=still)
            if started is None:
                started = time.monotonic()
            elapsed = time.monotonic() - started
            phase = prompt(elapsed) if args.guided else None
            if args.guided and phase is None:
                break
            if args.acceptance_log and not args.source:
                phase = acceptance_prompt(elapsed, labels.font is not None)
            delay = max(1, round(1000*(1/source_fps - (time.monotonic()-tick)))) if args.source and not still else 1
            canvas, quit_now, pause = show(frame, det, points, labels, args, fps if args.source is None else None, phase, delay, still)
            started += pause
            now = time.monotonic()
            if previous is not None and now > previous + pause:
                current = 1 / (now-previous-pause)
                fps = .9*fps + .1*current if fps else current
            previous = now
            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, frame.shape[1::-1])
                    if not writer.isOpened():
                        raise SystemExit(f"无法创建录像 {args.record}")
                    if args.guided:
                        trace = args.record.with_suffix(".csv").open("w", newline="")
                        rows = csv.writer(trace)
                        rows.writerow(["display_time_s", "prompt", "predicted_side", "visible_ids"])
                writer.write(canvas)
            if trace:
                rows.writerow([round(now-started, 5), phase, SIDES[det.side] if det and det.score >= args.hand_conf else "",
                               " ".join(map(str, points))])
            if args.acceptance_log and now-started >= 5:
                if first_measured is None:
                    first_measured = now-started
                last_measured = now-started
                measured += 1
            if args.save_image and not cv2.imwrite(str(args.save_image), canvas):
                raise SystemExit(f"保存失败 {args.save_image}")
            if still or quit_now or (args.acceptance_log and now-started >= 300):
                break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if trace:
            trace.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    if args.acceptance_log and previous is not None:
        duration = previous-started
        print(f"已显示 {duration:.2f} 秒；输入为{'本地视频' if args.source else '实时摄像头'}。")
        if measured > 1:
            print(f"预热 5 秒后平均显示帧率 {(measured-1)/(last_measured-first_measured):.2f} FPS")
        if duration < 300:
            print("未完成 5 分钟，记录已保留。")


if __name__ == "__main__":
    main()
