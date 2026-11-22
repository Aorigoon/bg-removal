"""Demo: detail pass on the handbag strap (05_person_street.jpg).

Loads SAM once, embeds the image once, runs predict_point (old) vs
detect_with_details (new) on the bag click (300, 530) and the person
click (440, 400). Saves highlights + labelled side-by-side compares
(original | old | new) into ../outputs-agentic/detail_demo/.

Run: ~/workspace/bg-removal-venv/bin/python demo_detail.py
"""

import os
import time

import numpy as np
from PIL import Image, ImageDraw

from sam_detect import (detect_with_details, highlight, load_sam,
                        predict_point)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OUT = os.path.join(ROOT, "outputs-agentic", "detail_demo")

CASES = [
    ("bag", (300, 530)),
    ("person", (440, 400)),
]


def stats(mask):
    ys, xs = np.where(mask)
    return {"area": int(mask.sum()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                     int(ys.max()) + 1]}


def compare(image, old, new, path):
    """Original | old highlight | new highlight, with a label strip."""
    panels = [image, highlight(image, old), highlight(image, new)]
    labels = ["original", "old: predict_point", "new: detect_with_details"]
    h, w = image.shape[:2]
    strip = 28
    canvas = Image.new("RGB", (w * 3, h + strip), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(panel), (i * w, strip))
        draw.text((i * w + 10, 8), label, fill=(0, 0, 0))
    canvas.save(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    predictor = load_sam(WEIGHTS)
    print(f"load_sam: {time.time() - t0:.1f}s", flush=True)
    image = np.array(Image.open(
        os.path.join(ROOT, "test-images", "05_person_street.jpg")
    ).convert("RGB"))
    t0 = time.time()
    predictor.set_image(image)
    print(f"embed: {time.time() - t0:.1f}s", flush=True)

    for name, (x, y) in CASES:
        t0 = time.time()
        old = predict_point(predictor, x, y)
        old_s = time.time() - t0
        t0 = time.time()
        new = detect_with_details(predictor, image, x, y)
        new_s = time.time() - t0
        added = int((new & ~old).sum())
        print(f"{name} click=({x},{y}) old={stats(old)} {old_s:.2f}s | "
              f"new={stats(new)} {new_s:.2f}s | added={added}px "
              f"growth={new.sum() / max(old.sum(), 1):.2f}x", flush=True)
        Image.fromarray(highlight(image, old)).save(
            os.path.join(OUT, f"{name}_old_highlight.png"))
        Image.fromarray(highlight(image, new)).save(
            os.path.join(OUT, f"{name}_new_highlight.png"))
        compare(image, old, new, os.path.join(OUT, f"{name}_compare.png"))
        print(f"  -> {name}_old_highlight.png, {name}_new_highlight.png, "
              f"{name}_compare.png", flush=True)


if __name__ == "__main__":
    main()
