"""Probe 2: capture SAM's box-prompted candidates + handle point masks.

Re-embeds 05 once, then saves to /tmp/probe2/:
- box round-0 and round-1 candidate masks (all 3 each)
- handle point prompts at 8 points along the loop curve (all 3 masks each)
Analysis is done offline afterwards (no more SAM runs).

Run: ~/workspace/bg-removal-venv/bin/python probe_handles2.py
"""

import os
import time

import numpy as np
from PIL import Image

from probe_handles import patch_sam_attention
from sam_detect import load_sam, predict_point

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OUT = "/tmp/probe2"
os.makedirs(OUT, exist_ok=True)


def main():
    patch_sam_attention()
    t0 = time.time()
    predictor = load_sam(WEIGHTS)
    print(f"load_sam: {time.time() - t0:.1f}s", flush=True)
    image = np.array(Image.open(
        os.path.join(ROOT, "test-images", "05_person_street.jpg")
    ).convert("RGB"))
    t0 = time.time()
    predictor.set_image(image)
    print(f"embed: {time.time() - t0:.1f}s", flush=True)

    x, y = 300, 530
    base = predict_point(predictor, x, y)
    np.save(os.path.join(OUT, "bag_base.npy"), base)
    print(f"base area={int(base.sum())}", flush=True)

    h, w = base.shape
    ys, xs = np.where(base)
    bx0, by0 = int(xs.min()), int(ys.min())
    bx1, by1 = int(xs.max()) + 1, int(ys.max()) + 1
    step = max(25, int(0.5 * max(bx1 - bx0, by1 - by0)))
    box = [max(0, bx0 - step), max(0, by0 - step),
           min(w, bx1 + step), min(h, by1 + step)]
    for rnd in range(2):
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            box=np.array(box),
            multimask_output=True,
        )
        print(f"round {rnd} box={box} scores={np.round(scores, 2)} "
              f"areas={[int(m.sum()) for m in masks]}", flush=True)
        for mi, m in enumerate(masks):
            np.save(os.path.join(OUT, f"box_r{rnd}_c{mi}.npy"),
                    m.astype(bool))
        # expand up only (as the real loop does after round 0)
        box[1] = max(0, box[1] - step)

    print("--- handle point prompts (all 3 masks each) ---", flush=True)
    for hx, hy in [(230, 530), (222, 520), (225, 505), (240, 525),
                   (270, 515), (285, 505), (245, 490), (215, 540)]:
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[hx, hy]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        print(f" point ({hx},{hy}): scores={np.round(scores, 2)} "
              f"areas={[int(m.sum()) for m in masks]}", flush=True)
        for mi, m in enumerate(masks):
            np.save(os.path.join(OUT, f"pt_{hx}_{hy}_m{mi}.npy"),
                    m.astype(bool))
    print("saved to", OUT, flush=True)


if __name__ == "__main__":
    main()
