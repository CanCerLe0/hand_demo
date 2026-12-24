"""Train offline on Apple Silicon and log resource samples at batch boundaries."""
import argparse
import csv
import os
import time
import hashlib

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import psutil
import torch
from ultralytics import YOLO
from check_env import ROOT, WEIGHTS, SHA256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["trial", "formal"])
    parser.add_argument("--batch", type=int, choices=[4, 8], default=8)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("Unexpected pretrained weights")
    model = YOLO(WEIGHTS)
    proc = psutil.Process()
    peaks = [0, 0]
    start = 0.

    def begin(trainer):
        nonlocal start
        start = time.monotonic()
        peaks[:] = [0, 0]

    def sample(trainer):
        peaks[0] = max(peaks[0], proc.memory_info().rss)
        peaks[1] = max(peaks[1], torch.mps.driver_allocated_memory())

    def finish(trainer):
        if trainer.epoch >= trainer.epochs:  # Ultralytics validates best.pt once more after training.
            return
        sample(trainer)
        path = trainer.save_dir / "resources.csv"
        with path.open("a") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["epoch", "seconds_with_val", "rss_sample_max_MiB", "mps_driver_sample_max_MiB"])
            writer.writerow([trainer.epoch+1, round(time.monotonic()-start, 2), *(round(p/2**20) for p in peaks)])

    model.add_callback("on_train_epoch_start", begin)
    model.add_callback("on_train_batch_end", sample)
    model.add_callback("on_fit_epoch_end", finish)
    model.train(data=str(ROOT/"data/pose/hand.yaml"), project=str(ROOT/"runs/day1"), name=args.stage,
                epochs=args.epochs or (3 if args.stage == "trial" else 50), batch=args.batch,
                device="mps", imgsz=512, workers=0, plots=False, amp=False, degrees=12,
                scale=.2, fliplr=.5, hsv_v=.2, mosaic=0, save=True)


if __name__ == "__main__":
    main()
