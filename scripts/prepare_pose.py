"""Convert the original COCO splits and compare raw, converted and mirrored samples."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/pose"
AUDIT = ROOT / "runs/day1/labels"


def preview(image, box, points, title):
    h, w = image.shape[:2]
    canvas = cv2.resize(image, (480, round(h * 480 / w)))
    sx, sy = 480 / w, canvas.shape[0] / h
    x, y, bw, bh = box
    cv2.rectangle(canvas, (round(x*sx), round(y*sy)), (round((x+bw)*sx), round((y+bh)*sy)), (0, 220, 0), 1)
    for number, (px, py, vis) in points.items():
        if vis:
            xy = round(px*sx), round(py*sy)
            cv2.circle(canvas, xy, 4, (0, 255, 255), -1)
            cv2.putText(canvas, str(number), (xy[0]+5, xy[1]), 0, .65, (0, 0, 220), 2)
    cv2.putText(canvas, title, (8, 24), 0, .6, (255, 255, 255), 2)
    return canvas


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        images = DEST / "images" / split
        labels = DEST / "labels" / split
        for path in (images, labels):
            path.mkdir(parents=True, exist_ok=True)
        expected = set()
        for cls, side in enumerate(("dorsum", "palm")):
            folder = ROOT / "data/source" / (side + "_coco")
            coco = json.loads((folder / f"{split}_coco.json").read_text())
            numbers = list(map(int, coco["categories"][0]["keypoints"]))
            assert numbers == ([1, 2, 3] if cls == 0 else [4, 5])
            anns = {a["image_id"]: a for a in coco["annotations"]}
            assert len(anns) == len(coco["annotations"]) == len(coco["images"])
            missing = 0
            for i, item in enumerate(coco["images"]):
                a = anns[item["id"]]
                assert a["category_id"] == 1
                w, h = item["width"], item["height"]
                x, y, bw, bh = a["bbox"]
                values = [(x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h]
                raw = np.array(a["keypoints"]).reshape(len(numbers), 3)
                points = dict(zip(numbers, raw))
                for n in range(1, 6):
                    px, py, v = points.get(n, (0, 0, 0))
                    values.extend((px/w, py/h, v) if v else (0, 0, 0))
                missing += sum(raw[:, 2] == 0)
                src = folder / "images" / item["file_name"]
                name = side + "_" + src.stem
                expected.add(name)
                img = cv2.imread(str(src))
                assert img.shape[:2] == (h, w)
                dst = images / (name + src.suffix)
                if not dst.is_symlink():
                    dst.symlink_to(src)
                assert dst.resolve() == src
                label = labels / (name + ".txt")
                label.write_text(f"{cls} " + " ".join(f"{v:.8f}" for v in values) + "\n")
                row = np.loadtxt(label)
                cx, cy, nw, nh = row[1:5]
                box = np.array([cx-nw/2, cy-nh/2, nw, nh])*[w,h,w,h]
                np.testing.assert_allclose(box, a["bbox"], atol=.001)
                decoded = dict(enumerate(row[5:].reshape(5,3)*[w,h,1], 1))
                for n, pt in decoded.items():
                    target = points.get(n, (0,0,0))
                    np.testing.assert_allclose(pt, target if target[2] else (0,0,0), atol=.001)
                if split == "val" and i in (0, len(anns)//2, len(anns)-1):
                    flipped = {n:(w-1-px, py, v) for n,(px,py,v) in decoded.items()}
                    panels = [preview(img,a["bbox"],points,"COCO "+name), preview(img,box,decoded,"YOLO"),
                              preview(cv2.flip(img,1),(w-1-x-bw,y,bw,bh),flipped,"Mirror")]
                    assert cv2.imwrite(str(AUDIT / (name+".jpg")), np.hstack(panels))
            print(split, side, len(anns), "missing applicable points", missing)
        for path, ext in ((images, "*.jpg"), (labels, "*.txt")):
            assert {p.stem for p in path.glob(ext)} == expected
    config = dict(path=str(DEST), train="images/train", val="images/val", names=["dorsum","palm"],
                  kpt_shape=[5,3], flip_idx=list(range(5)))
    (DEST / "hand.yaml").write_text("\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in config.items()) + "\n")


if __name__ == "__main__":
    main()
