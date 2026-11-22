#!/usr/bin/env python3
"""Step 0 / stage 2a: random inpainting masks (brush strokes, rectangles,
irregular blobs) for the jobs assigned mask_type == "random".

Mask area is forced into 5-40% of the image (spec §2.4): shapes are drawn
until the area is in range (max 30 tries), then the mask is dilated or
eroded to land inside the range if still outside.

Writes masks/<file-basename>.png (0/255, same size as the image) and
records mask stats in mask_stats.jsonl (one line per mask).

Resume-safe: skips masks that already exist.
Usage: python3 02_random_masks.py [--limit N] [--seed N]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMG_DIR = os.path.join(DATA, "images")
MASK_DIR = os.path.join(DATA, "masks")
os.makedirs(MASK_DIR, exist_ok=True)

MIN_FRAC, MAX_FRAC = 0.05, 0.40


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _brush(rng, mask, h, w):
    """A random-walk brush stroke."""
    n_pts = rng.integers(4, 10)
    xs = np.clip(np.cumsum(rng.normal(0, w * 0.08, n_pts)) + rng.uniform(0, w),
                 0, w - 1).astype(np.int32)
    ys = np.clip(np.cumsum(rng.normal(0, h * 0.08, n_pts)) + rng.uniform(0, h),
                 0, h - 1).astype(np.int32)
    pts = np.stack([xs, ys], axis=1)
    thick = int(rng.integers(max(4, w // 40), max(8, w // 12)))
    cv2.polylines(mask, [pts], False, 255, thick, cv2.LINE_AA)
    return mask


def _rect(rng, mask, h, w):
    rw, rh = int(rng.uniform(0.1, 0.45) * w), int(rng.uniform(0.1, 0.45) * h)
    x0 = int(rng.uniform(0, max(1, w - rw)))
    y0 = int(rng.uniform(0, max(1, h - rh)))
    cv2.rectangle(mask, (x0, y0), (x0 + rw, y0 + rh), 255, -1)
    return mask


def _blob(rng, mask, h, w):
    """Irregular blob: random polygon around a centre, smoothed."""
    cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    r0 = rng.uniform(0.08, 0.22) * max(w, h)
    angs = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(6, 11)))
    radii = r0 * rng.uniform(0.5, 1.4, len(angs))
    pts = np.stack([cx + radii * np.cos(angs),
                    cy + radii * np.sin(angs)], axis=1).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
    mask[:] = cv2.GaussianBlur(mask, (0, 0), 3)
    _, mask[:] = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return mask


def _ellipse(rng, mask, h, w):
    cx, cy = int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.2, 0.8) * h)
    ax, ay = int(rng.uniform(0.06, 0.25) * w), int(rng.uniform(0.06, 0.25) * h)
    ang = float(rng.uniform(0, 180))
    cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 255, -1, cv2.LINE_AA)
    return mask


_SHAPES = [_brush, _rect, _blob, _ellipse]


def random_mask(rng, h, w):
    mask = np.zeros((h, w), np.uint8)
    target = rng.uniform(0.08, 0.35)
    for _ in range(30):
        shape = _SHAPES[rng.integers(0, len(_SHAPES))]
        mask = shape(rng, mask, h, w)
        frac = mask.mean() / 255.0
        if frac >= target:
            break
    frac = mask.mean() / 255.0
    # Force into [MIN_FRAC, MAX_FRAC] by dilating/eroding.
    kernel = np.ones((7, 7), np.uint8)
    guard = 0
    while frac < MIN_FRAC and guard < 60:
        mask = cv2.dilate(mask, kernel)
        frac = mask.mean() / 255.0
        guard += 1
    guard = 0
    while frac > MAX_FRAC and guard < 60:
        mask = cv2.erode(mask, kernel)
        frac = mask.mean() / 255.0
        guard += 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    with open(os.path.join(DATA, "jobs.json")) as f:
        jobs = json.load(f)
    jobs = [j for j in jobs if j["mask_type"] == "random"]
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
    rng = np.random.default_rng(args.seed)
    t0, n = time.time(), 0
    with open(stats_path, "a") as sf:
        for j in jobs:
            base = os.path.splitext(j["file"])[0]
            mpath = os.path.join(MASK_DIR, base + ".png")
            if j["file"] in done and os.path.exists(mpath):
                continue
            ipath = os.path.join(IMG_DIR, j["file"])
            if not os.path.exists(ipath):
                log(f"SKIP (no image yet): {j['file']}")
                continue
            with Image.open(ipath) as im:
                w, h = im.size
            mask = random_mask(rng, h, w)
            cv2.imwrite(mpath, mask)
            frac = float(mask.mean() / 255.0)
            sf.write(json.dumps({"file": j["file"], "mask_type": "random",
                                 "mask_frac": round(frac, 4)}) + "\n")
            sf.flush()
            n += 1
            if n % 100 == 0:
                log(f"  random masks {n}/{len(jobs)} ({time.time() - t0:.0f}s)")
    log(f"RANDOM MASKS DONE: {n} new ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
