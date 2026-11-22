"""Diagnose the 05 bag-removal arm damage: is the SAM mask too big (arm
pixels inside the hole), or is the mask bag-only and the MI-GAN fill
smeared? Saves mask + overlay + zoomed crops + numbers to
outputs-agentic/diagnosis_bag/.

Usage: python agentic/diagnose_bag.py
"""
import json
import os

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs-agentic", "diagnosis_bag")
IMG = os.path.join(ROOT, "test-images", "05_person_street.jpg")
SAM_W = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
V2 = os.path.join(ROOT, "outputs-agentic", "05_remove_bag_v2",
                  "removed_filled.png")
CLICK = (300, 530)

# Hand-drawn ROIs from the original photo (verified by eye):
# left hand holding the bag + forearm from elbow to hand.
HAND_BOX = (220, 450, 295, 510)      # x0, y0, x1, y1 — visible hand
FOREARM_BOX = (260, 380, 360, 480)   # x0, y0, x1, y1 — forearm band
# Strap: shoulder ring (~335, 350) down to the bag top (~345, 465).
STRAP_PTS = [(335 + int(10 * t), int(350 + 115 * t)) for t in np.linspace(0, 1, 12)]


def box_mask(shape, box):
    m = np.zeros(shape, dtype=bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


def main():
    import sys
    sys.path.insert(0, HERE)
    from sam_detect import fill_mask_holes, highlight, load_sam, predict_point

    os.makedirs(OUT, exist_ok=True)
    image = np.array(Image.open(IMG).convert("RGB"))
    h, w = image.shape[:2]
    print(f"image {w}x{h}")

    predictor = load_sam(SAM_W, device="cpu")
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[CLICK[0], CLICK[1]]]),
        point_labels=np.array([1]), multimask_output=True)
    print(f"SAM returned {len(masks)} masks, scores "
          f"{[round(float(s), 3) for s in scores]}")
    for i, m in enumerate(masks):
        Image.fromarray((m.astype(np.uint8) * 255), "L").save(
            os.path.join(OUT, f"mask_candidate_{i}.png"))
        ys, xs = np.where(m)
        print(f"  candidate {i}: area {int(m.sum())} "
              f"bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]")

    # The mask remove_and_fill actually used (pick="largest" + hole fill).
    mask = fill_mask_holes(predict_point(predictor, *CLICK))
    Image.fromarray((mask.astype(np.uint8) * 255), "L").save(
        os.path.join(OUT, "mask_raw.png"))
    Image.fromarray(highlight(image, mask)).save(
        os.path.join(OUT, "overlay.png"))
    ys, xs = np.where(mask)
    print(f"used mask: area {int(mask.sum())} "
          f"bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]")

    # (a) arm/hand pixels inside the mask?
    hand = box_mask((h, w), HAND_BOX)
    forearm = box_mask((h, w), FOREARM_BOX)
    hand_in = float((mask & hand).sum() / hand.sum())
    forearm_in = float((mask & forearm).sum() / forearm.sum())
    strap_in = sum(1 for x, y in STRAP_PTS if mask[y, x])
    print(f"hand box inside mask: {hand_in:.3f}")
    print(f"forearm box inside mask: {forearm_in:.3f}")
    print(f"strap points inside mask: {strap_in}/{len(STRAP_PTS)}")

    # (b) smear: compare the v2 MI-GAN result with the original.
    v2 = np.array(Image.open(V2).convert("RGB"))
    diff = np.abs(image.astype(np.float32) - v2.astype(np.float32)).mean(axis=2)
    # Ring just outside the hole (5-15 px out): the fill must not touch it.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    ring = cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask
    ring_diff = float(diff[ring].mean())
    hole_diff = float(diff[mask].mean())
    # Flatness inside the hole: gradient energy of the fill vs the original.
    gray_v2 = cv2.cvtColor(v2, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_orig = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_v2, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_v2, cv2.CV_32F, 0, 1, ksize=3)
    grad_v2 = float(np.hypot(gx, gy)[mask].mean())
    gx = cv2.Sobel(gray_orig, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_orig, cv2.CV_32F, 0, 1, ksize=3)
    grad_orig = float(np.hypot(gx, gy)[mask].mean())
    print(f"ring (outside hole) mean diff: {ring_diff:.3f}")
    print(f"hole interior mean diff: {hole_diff:.1f}")
    print(f"hole gradient energy: filled {grad_v2:.1f} vs original {grad_orig:.1f}")

    # Zoomed crop of the bag/arm area, original vs v2 side by side.
    crop = (200, 330, 420, 650)  # x0, y0, x1, y1
    x0, y0, x1, y1 = crop
    pair = np.hstack([image[y0:y1, x0:x1], v2[y0:y1, x0:x1]])
    pair = cv2.resize(pair, (pair.shape[1] * 2, pair.shape[0] * 2),
                      interpolation=cv2.INTER_NEAREST)
    Image.fromarray(pair).save(os.path.join(OUT, "crop_original_vs_v2.png"))

    numbers = {
        "click": list(CLICK), "image": [w, h],
        "sam_scores": [round(float(s), 3) for s in scores],
        "sam_areas": [int(m.sum()) for m in masks],
        "used_mask_area": int(mask.sum()),
        "used_mask_bbox": [int(xs.min()), int(ys.min()),
                           int(xs.max()) + 1, int(ys.max()) + 1],
        "hand_box_inside_mask_frac": round(hand_in, 3),
        "forearm_box_inside_mask_frac": round(forearm_in, 3),
        "strap_points_inside_mask": f"{strap_in}/{len(STRAP_PTS)}",
        "ring_outside_hole_mean_diff": round(ring_diff, 3),
        "hole_interior_mean_diff": round(hole_diff, 1),
        "hole_grad_energy_filled": round(grad_v2, 1),
        "hole_grad_energy_original": round(grad_orig, 1),
    }
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=2)
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
