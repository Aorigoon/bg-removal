"""Verify the handle fix on 05_person_street.jpg (one SAM session).

Bag click (300,530): old predict_point vs new detect_with_details —
measures loop-handle coverage against the handle reference mask
(SAM point-prompt at (230,530): the handles alone, 1224px) and hand
damage against the hand reference (point-prompt at (240,510), 1575px).
Person click (440,400): new must be byte-identical to old (no
regression). Saves the compare image to
../outputs-agentic/detail_demo/bag_handles_compare.png.

Run: ~/workspace/bg-removal-venv/bin/python verify_handles.py
"""

import os
import time

import numpy as np
from PIL import Image, ImageDraw

from probe_handles import patch_sam_attention
from sam_detect import (detect_with_details, highlight, load_sam,
                        predict_point)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
OUT = os.path.join(ROOT, "outputs-agentic", "detail_demo")


def stats(mask):
    ys, xs = np.where(mask)
    return {"area": int(mask.sum()),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1,
                     int(ys.max()) + 1]}


def compare(image, old, new, path):
    """Original | old highlight | new highlight + zoomed hand crop row."""
    panels = [image, highlight(image, old), highlight(image, new)]
    labels = ["original", "old: predict_point",
              "new: detect_with_details (handles)"]
    h, w = image.shape[:2]
    strip = 28
    # zoom crop around the hand/handles, 2x
    zx0, zy0, zx1, zy1 = 150, 420, 380, 620
    zw, zh = (zx1 - zx0) * 2, (zy1 - zy0) * 2
    canvas = Image.new("RGB", (w * 3, h + strip + zh + strip),
                       (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(panel), (i * w, strip))
        draw.text((i * w + 10, 8), label, fill=(0, 0, 0))
    zoom_labels = ["zoom: original", "zoom: old", "zoom: new"]
    for i, panel in enumerate(panels):
        crop = Image.fromarray(panel[zy0:zy1, zx0:zx1])
        crop = crop.resize((zw, zh), Image.LANCZOS)
        # place the three zooms side by side under the first panel width
        canvas.paste(crop, (i * w + 10, h + strip + strip))
        draw.text((i * w + 10, h + strip + 8), zoom_labels[i],
                  fill=(0, 0, 0))
    canvas.save(path)


def main():
    os.makedirs(OUT, exist_ok=True)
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

    handle_ref = np.load("/tmp/probe/handle_pt_230_530.npy")
    hand_ref = np.load("/tmp/probe/handle_pt_240_510.npy")

    # --- bag ---
    x, y = 300, 530
    old = predict_point(predictor, x, y)
    new = detect_with_details(predictor, image, x, y)
    np.save("/tmp/probe2/bag_old.npy", old)
    np.save("/tmp/probe2/bag_new.npy", new)
    print(f"BAG old={stats(old)}", flush=True)
    print(f"BAG new={stats(new)} added={int((new & ~old).sum())}px "
          f"growth={new.sum() / max(old.sum(), 1):.2f}x", flush=True)
    for name, m in [("old", old), ("new", new)]:
        cov = (m & handle_ref).sum() / handle_ref.sum()
        dmg = int((m & hand_ref).sum())
        print(f"  {name}: handle coverage={cov:.1%} "
              f"({int((m & handle_ref).sum())}/{int(handle_ref.sum())}px), "
              f"hand pixels inside={dmg}", flush=True)
    Image.fromarray(highlight(image, new)).save(
        os.path.join(OUT, "bag_handles_highlight.png"))
    compare(image, old, new,
            os.path.join(OUT, "bag_handles_compare.png"))
    print("  -> bag_handles_compare.png, bag_handles_highlight.png",
          flush=True)

    # --- person (no-regression check) ---
    x, y = 440, 400
    old_p = predict_point(predictor, x, y)
    new_p = detect_with_details(predictor, image, x, y)
    np.save("/tmp/probe2/person_old.npy", old_p)
    np.save("/tmp/probe2/person_new.npy", new_p)
    identical = bool(np.array_equal(old_p, new_p))
    print(f"PERSON old area={int(old_p.sum())} new area={int(new_p.sum())} "
          f"byte-identical={identical} "
          f"diff={int((new_p ^ old_p).sum())}px", flush=True)
    print(f"PERSON bag excluded: {(new_p & new).sum()}px overlap with "
          f"bag mask (must be 0)", flush=True)


if __name__ == "__main__":
    main()
