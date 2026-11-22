"""Test SAM click-to-detect on the wrapper's test images.

Usage (from this dir):
  ~/workspace/bg-removal-venv/bin/python test_sam.py

Clicks were picked by looking at the images first:
  05 (816x1024): bag body centre (300, 530); woman's back/torso (440, 400).
  01 (1000x1000): jacket torso (600, 800).
Saves *_highlight.png into ../outputs-agentic/ and prints mask stats +
CPU timings (embedding vs per-point decode, timed separately).
"""

import os
import time

import numpy as np
from PIL import Image

from sam_detect import highlight, load_sam, segment_at_point

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OUT = os.path.join(ROOT, "outputs-agentic")

TESTS = [
    ("05_person_street.jpg", 300, 530, "05_bag_highlight.png", "bag"),
    ("05_person_street.jpg", 440, 400, "05_person_highlight.png", "person"),
    ("01_hair_light_bg.jpg", 600, 800, "01_person_highlight.png", "person"),
]


def stats(mask):
    ys, xs = np.where(mask)
    return {"coverage": round(float(mask.mean()), 4),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                     int(ys.max()) + 1]}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    predictor = load_sam(WEIGHTS)
    print(f"load_sam: {time.time() - t0:.1f}s")

    cache = {}
    for fname, x, y, out_name, label in TESTS:
        if fname not in cache:
            cache[fname] = np.array(
                Image.open(os.path.join(ROOT, "test-images", fname)).convert("RGB"))
        image = cache[fname]
        # Time embedding and decode separately (segment_at_point does both).
        t0 = time.time()
        predictor.set_image(image)
        embed_s = time.time() - t0
        t0 = time.time()
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[x, y]]), point_labels=np.array([1]),
            multimask_output=True)
        decode_s = time.time() - t0
        mask = masks[int(np.argmax(scores))].astype(bool)
        # Sanity: the public API must agree with the manual call above.
        assert np.array_equal(mask, segment_at_point(predictor, image, x, y))
        Image.fromarray(highlight(image, mask)).save(os.path.join(OUT, out_name))
        print(f"{fname} click=({x},{y}) [{label}] scores="
              f"{[round(float(s), 3) for s in scores]} {stats(mask)} "
              f"embed={embed_s:.1f}s decode={decode_s:.2f}s -> {out_name}")


if __name__ == "__main__":
    main()
