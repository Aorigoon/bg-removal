"""Probe SAM's 3 masks per click: which pick rule works for BOTH the bag
(single small object) and the person (whole body)? Prints score, area,
connected-component count, largest-component fraction, bbox, fill ratio.
Run: OMP_NUM_THREADS=4 python probe_pick.py (needs SAM weights + CPU).
"""

import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam_detect import load_sam


def stats(masks, scores):
    out = []
    for m, s in zip(masks, scores):
        fg = m.astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(fg, 8)
        areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else []
        largest = int(areas.max()) if len(areas) else 0
        ys, xs = np.where(m)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        out.append({"score": round(float(s), 3), "area": int(m.sum()),
                    "ncomp": int(n - 1),
                    "largest_frac": round(largest / max(int(m.sum()), 1), 3),
                    "bbox": bbox,
                    "fill": round(float(m.sum()) / max(bw * bh, 1), 3)})
    return out


def main():
    pred = load_sam("../weights/sam_vit_b_01ec64.pth", device="cpu")
    cases = [("../test-images/05_person_street.jpg",
              [(300, 530, "bag"), (440, 400, "person")]),
             ("../test-images/01_hair_light_bg.jpg",
              [(600, 800, "person")])]
    for img_path, clicks in cases:
        image = np.array(Image.open(img_path).convert("RGB"))
        pred.set_image(image)
        for x, y, name in clicks:
            masks, scores, _ = pred.predict(
                point_coords=np.array([[x, y]]),
                point_labels=np.array([1]), multimask_output=True)
            print(f"{img_path} {name} click=({x},{y})")
            for i, st in enumerate(stats(masks, scores)):
                print(f"  mask{i}: {st}")


if __name__ == "__main__":
    main()
