#!/usr/bin/env python3
"""Step 0 / stage 1: fetch the 1,000 training images for the diffusion LoRA.

- 500 P3M-10k train (HF `nobg/P3M-10K`, MIT) -> p3m_0000..p3m_0499.jpg
- 500 Unsplash (HF mirror `wtcherr/unsplash_10k`, Unsplash Licence)
  -> uns_0000..uns_0499.jpg

Images are resized to max 512 px on the long side (the LoRA trains at
512px) and saved as JPEG q90 into diffusion-data/images/.

Also writes jobs.json: the canonical interleaved order (p3m, uns, p3m,
uns, ...) with the mask assignment alternating SAM / random, so the
first 100 jobs are a balanced 50 P3M + 50 Unsplash, 50 SAM + 50 random.

Resume-safe: skips images that already exist.
Usage: python3 01_fetch.py [--p3m N] [--uns N]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMG_DIR = os.path.join(DATA, "images")
os.makedirs(IMG_DIR, exist_ok=True)

MAX_SIDE = 512


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_resized(pil_img, path):
    img = pil_img.convert("RGB")
    w, h = img.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if s < 1.0:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))),
                         resample=3)  # LANCZOS
    img.save(path, "JPEG", quality=90)
    return img.size


def fetch_p3m(n):
    from datasets import load_dataset
    log(f"streaming {n} P3M-10k train rows...")
    ds = load_dataset("nobg/P3M-10K", split="train", streaming=True)
    got, t0 = 0, time.time()
    for i, row in enumerate(ds):
        if got >= n:
            break
        name = f"p3m_{got:04d}.jpg"
        path = os.path.join(IMG_DIR, name)
        if not os.path.exists(path):
            save_resized(row["image"], path)
        got += 1
        if got % 100 == 0:
            log(f"  p3m {got}/{n} ({time.time() - t0:.0f}s)")
    log(f"p3m done: {got} images ({time.time() - t0:.0f}s)")
    return got


def fetch_unsplash(n):
    from datasets import load_dataset
    log(f"streaming {n} Unsplash rows (wtcherr/unsplash_10k)...")
    ds = load_dataset("wtcherr/unsplash_10k", split="train", streaming=True)
    got, t0 = 0, time.time()
    for row in ds:
        if got >= n:
            break
        name = f"uns_{got:04d}.jpg"
        path = os.path.join(IMG_DIR, name)
        if not os.path.exists(path):
            save_resized(row["image"], path)
        got += 1
        if got % 100 == 0:
            log(f"  uns {got}/{n} ({time.time() - t0:.0f}s)")
    log(f"unsplash done: {got} images ({time.time() - t0:.0f}s)")
    return got


def write_jobs(n_p3m, n_uns):
    jobs = []
    for k in range(max(n_p3m, n_uns)):
        for src, idx, total in (("p3m", k, n_p3m), ("uns", k, n_uns)):
            if idx < total:
                jobs.append({
                    "file": f"{src}_{idx:04d}.jpg",
                    "source": src,
                    "mask_type": "sam" if len(jobs) % 2 == 0 else "random",
                })
    with open(os.path.join(DATA, "jobs.json"), "w") as f:
        json.dump(jobs, f, indent=1)
    n_sam = sum(1 for j in jobs if j["mask_type"] == "sam")
    log(f"jobs.json: {len(jobs)} jobs ({n_sam} sam, "
        f"{len(jobs) - n_sam} random)")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3m", type=int, default=500)
    ap.add_argument("--uns", type=int, default=500)
    args = ap.parse_args()
    fetch_p3m(args.p3m)
    fetch_unsplash(args.uns)
    write_jobs(args.p3m, args.uns)
    log("FETCH DONE")


if __name__ == "__main__":
    main()
