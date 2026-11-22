#!/usr/bin/env python3
"""Step 0 / stage 2b: SAM + Detail object masks for jobs assigned
mask_type == "sam".

For each image: embed once with SAM vit-b (~40s on CPU), then try a 3x3
grid of candidate points. For each point SAM returns 3 masks; the
largest mask with area in 5-40% of the image wins. The winning point is
then run through detect_with_details() (our own pipeline — picks up
thin attached parts like straps). If the detailed mask leaves the
5-40% range, the base mask is used instead.

If no candidate point yields an in-range mask (e.g. a close-up with no
distinct object), a random mask is written instead and recorded as
mask_type "random_fallback" — every job ends up with exactly one mask.

Writes masks/<file-basename>.png and appends to mask_stats.jsonl.
Progress is logged every 10 images with an ETA. Resume-safe: skips
masks that already exist.

Usage: python3 03_sam_masks.py [--limit N] [--start N]
Long job: ~40-50s/image x 500 images = ~6h. Run detached with nohup.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMG_DIR = os.path.join(DATA, "images")
MASK_DIR = os.path.join(DATA, "masks")
os.makedirs(MASK_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(
    os.path.expanduser("~"), "workspace", "bg-removal-agentic", "agentic"))
sys.path.insert(0, HERE)
from sam_detect import load_sam, detect_with_details  # noqa: E402
from importlib import import_module  # noqa: E402

_rand = import_module("02_random_masks")
random_mask = _rand.random_mask

SAM_WEIGHTS = os.path.join(
    os.path.expanduser("~"), "workspace", "bg-removal-agentic",
    "weights", "sam_vit_b_01ec64.pth")

MIN_FRAC, MAX_FRAC = 0.05, 0.40
GRID = [0.25, 0.5, 0.75]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _frac(mask):
    return float(mask.mean())


def sam_mask_for_image(predictor, image_rgb):
    """(mask_bool, method) — method is 'sam', 'sam_detail' or None."""
    h, w = image_rgb.shape[:2]
    predictor.set_image(image_rgb)
    best = None  # (area, x, y, mask)
    for fy in GRID:
        for fx in GRID:
            x, y = int(fx * w), int(fy * h)
            masks, _scores, _ = predictor.predict(
                point_coords=np.array([[x, y]]),
                point_labels=np.array([1]),
                multimask_output=True,
            )
            for m in masks:
                m = m.astype(bool)
                frac = _frac(m)
                if MIN_FRAC <= frac <= MAX_FRAC:
                    area = int(m.sum())
                    if best is None or area > best[0]:
                        best = (area, x, y, m)
    if best is None:
        return None, None
    _area, x, y, base = best
    try:
        detailed = detect_with_details(predictor, image_rgb, x, y)
        if detailed.any():
            frac = _frac(detailed)
            if MIN_FRAC <= frac <= MAX_FRAC:
                return detailed, "sam_detail"
    except Exception as e:  # detail pass must never kill the job
        log(f"  detail pass failed ({e}); using base mask")
    return base, "sam"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--start", type=int, default=0,
                    help="skip first N sam jobs")
    args = ap.parse_args()
    with open(os.path.join(DATA, "jobs.json")) as f:
        jobs = json.load(f)
    jobs = [j for j in jobs if j["mask_type"] == "sam"]
    jobs = jobs[args.start:]
    if args.limit:
        jobs = jobs[:args.limit]
    stats_path = os.path.join(DATA, "mask_stats.jsonl")
    done = set()
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass
    todo = [j for j in jobs
            if j["file"] not in done
            or not os.path.exists(os.path.join(
                MASK_DIR, os.path.splitext(j["file"])[0] + ".png"))]
    log(f"SAM masks: {len(todo)} to do ({len(jobs) - len(todo)} already done)")
    if not todo:
        log("SAM MASKS DONE: nothing to do")
        return
    log("loading SAM vit-b...")
    predictor = load_sam(SAM_WEIGHTS, device="cpu")
    log("SAM loaded.")
    rng = np.random.default_rng(987)
    t0 = time.time()
    n_ok = n_fb = 0
    with open(stats_path, "a") as sf:
        for i, j in enumerate(todo):
            base = os.path.splitext(j["file"])[0]
            mpath = os.path.join(MASK_DIR, base + ".png")
            ipath = os.path.join(IMG_DIR, j["file"])
            if not os.path.exists(ipath):
                log(f"SKIP (no image yet): {j['file']}")
                continue
            img = np.array(Image.open(ipath).convert("RGB"))
            h, w = img.shape[:2]
            try:
                mask, method = sam_mask_for_image(predictor, img)
            except Exception as e:
                log(f"  SAM failed on {j['file']}: {e}")
                mask, method = None, None
            if mask is None:
                mask = random_mask(rng, h, w) > 0
                method = "random_fallback"
                n_fb += 1
            else:
                n_ok += 1
            cv2.imwrite(mpath, (mask.astype(np.uint8) * 255))
            frac = float(mask.mean())
            sf.write(json.dumps({"file": j["file"], "mask_type": method,
                                 "mask_frac": round(frac, 4)}) + "\n")
            sf.flush()
            if (i + 1) % 10 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                rate = el / (i + 1)
                left = rate * (len(todo) - i - 1)
                log(f"  sam {i + 1}/{len(todo)} ok={n_ok} fallback={n_fb} "
                    f"({el / 60:.1f}m elapsed, ~{left / 60:.0f}m left)")
    log(f"SAM MASKS DONE: {n_ok} sam + {n_fb} fallback "
        f"({(time.time() - t0) / 60:.1f}m)")


if __name__ == "__main__":
    main()
