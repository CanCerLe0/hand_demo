"""在本机离线检查 MPS 和 YOLO Pose 推理，不访问摄像头。"""

import hashlib
import json
import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/yolo26n-pose.pt"
SHA256 = "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9"


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS 不可用，请检查是否在本机 Apple Silicon 环境中运行。")
    if not WEIGHTS.is_file() or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"请按 README 下载并核对官方权重：{WEIGHTS}")

    model = YOLO(WEIGHTS)
    for name in ("dorsum_coco", "palm_coco"):
        folder = ROOT / "data/source" / name
        labels = json.loads((folder / "val_coco.json").read_text(encoding="utf-8"))
        path = folder / "images" / labels["images"][0]["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"OpenCV 无法读取图片：{path}")
        (result,) = model.predict(image, device="mps", imgsz=512, rect=False, verbose=False)
        torch.mps.synchronize()
        if result.keypoints is None or result.keypoints.data.device.type != "mps":
            raise SystemExit("未在 MPS 上完成 Pose 推理。")
        print(f"{name}/{path.name} 推理通过，输出设备为 {result.keypoints.data.device}")

    print("环境检查通过。本次自检使用官方权重；穴位预测请运行 scripts/demo.py。")


if __name__ == "__main__":
    main()
