"""Demo fill_hole_verified on the 05 bag removal (click 300, 530).

Standalone equivalent of remove_and_fill for one click: SAM detect ->
fill_mask_holes -> fill_hole_verified. Saves the filled image, a
3-way compare (original | old MI-GAN v2 result | new verified result),
a zoomed crop of the arm area, and report.json to
outputs-agentic/fill_demo/.

Usage: python agentic/demo_fill.py
"""
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs-agentic", "fill_demo")
IMG = os.path.join(ROOT, "test-images", "05_person_street.jpg")
SAM_W = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OLD = os.path.join(ROOT, "outputs-agentic", "05_remove_bag_v2",
                   "removed_filled.png")
CLICK = (300, 530)


def main():
    import sys
    sys.path.insert(0, HERE)
    from fill import fill_hole_verified
    from sam_detect import fill_mask_holes, load_sam, predict_point

    os.makedirs(OUT, exist_ok=True)
    image = np.array(Image.open(IMG).convert("RGB"))

    t0 = time.perf_counter()
    predictor = load_sam(SAM_W, device="cpu")
    predictor.set_image(image)
    region = fill_mask_holes(predict_point(predictor, *CLICK))
    t_sam = time.perf_counter() - t0
    print(f"SAM detect: {t_sam:.1f}s, mask area {int(region.sum())}")

    t0 = time.perf_counter()
    filled, report = fill_hole_verified(image, region)
    t_fill = time.perf_counter() - t0
    print(f"verified fill: {t_fill:.1f}s")
    print(json.dumps(report, indent=2))

    Image.fromarray(filled).save(os.path.join(OUT, "filled_verified.png"))
    old = np.array(Image.open(OLD).convert("RGB"))
    full = np.hstack([image, old, filled])  # original | old MI-GAN | verified
    Image.fromarray(full).save(os.path.join(OUT, "compare_3way.png"))
    x0, y0, x1, y1 = 200, 330, 420, 650  # zoom on the arm/bag area
    crop = np.hstack([image[y0:y1, x0:x1], old[y0:y1, x0:x1],
                      filled[y0:y1, x0:x1]])
    crop = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2),
                      interpolation=cv2.INTER_CUBIC)
    Image.fromarray(crop).save(os.path.join(OUT, "compare_crop.png"))

    report["timings"] = {"sam_detect_s": round(t_sam, 1),
                         "fill_verified_s": round(t_fill, 1)}
    report["click"] = list(CLICK)
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("outputs in", OUT)


if __name__ == "__main__":
    main()
