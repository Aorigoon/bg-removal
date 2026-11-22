#!/usr/bin/env python3
"""Step 0 / stage 3: BLIP captions for each triple (Design A prompts).

For every job that has a mask: caption the FULL image (the training
prompt — it describes the complete image, which is what the model must
reconstruct). The region description is the caption of the mask-bbox
CROP — but only for SAM masks, where the crop is a real object. For
random masks the crop is an arbitrary blob region and BLIP hallucinates
on it (observed: "a couple kissing in the desert" for a cactus crop),
so the region is the full caption instead — and the crop BLIP call is
skipped, saving ~500 calls.

BLIP: Salesforce/blip-image-captioning-base (BSD-3-Clause, commercial
OK). Runs on CPU, batched (8). Appends to captions.jsonl, one line per
triple: file, source, caption, region, mask_type, mask_frac.

Watcher mode (default): rescans every 30s and captions newly-masked
images until all jobs are captioned, then exits. --once does a single
pass. Resume-safe: skips files already in captions.jsonl.

Usage: python3 04_caption.py [--once] [--limit N] [--batch N]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
IMG_DIR = os.path.join(DATA, "images")
MASK_DIR = os.path.join(DATA, "masks")
CAP_PATH = os.path.join(DATA, "captions.jsonl")

MODEL_ID = "Salesforce/blip-image-captioning-base"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_blip():
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor
        proc = BlipProcessor.from_pretrained(MODEL_ID)
        model = BlipForConditionalGeneration.from_pretrained(MODEL_ID)
    except Exception:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID)
    model.eval()
    return proc, model


def caption_batch(proc, model, images, max_length=30):
    # Greedy decoding (num_beams=1): ~2-3x faster than beam search on
    # CPU, and caption quality is fine for training prompts.
    inputs = proc(images, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=max_length, num_beams=1)
    return [proc.decode(o, skip_special_tokens=True).strip() for o in out]


def mask_crop(image, mask_path):
    """Crop of the image around the mask bbox (+10% padding)."""
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 0
    ys, xs = np.where(m)
    if len(xs) == 0:
        return image
    h, w = m.shape
    pad = 0.10
    x0 = max(0, int(xs.min() - pad * w))
    y0 = max(0, int(ys.min() - pad * h))
    x1 = min(w, int(xs.max() + pad * w))
    y1 = min(h, int(ys.max() + pad * h))
    if x1 - x0 < 32 or y1 - y0 < 32:  # too small to caption: use full image
        return image
    return image.crop((x0, y0, x1, y1))


def read_stats():
    stats = {}
    p = os.path.join(DATA, "mask_stats.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    stats[d["file"]] = d
                except Exception:
                    pass
    return stats


def read_captioned():
    done = set()
    if os.path.exists(CAP_PATH):
        with open(CAP_PATH) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sleep", type=int, default=30)
    args = ap.parse_args()
    with open(os.path.join(DATA, "jobs.json")) as f:
        jobs = json.load(f)
    if args.limit:
        jobs = jobs[:args.limit]
    log("loading BLIP...")
    proc, model = load_blip()
    log("BLIP loaded.")
    t0 = time.time()
    total_new = 0
    while True:
        stats = read_stats()
        done = read_captioned()
        pending = []
        for j in jobs:
            if j["file"] in done:
                continue
            base = os.path.splitext(j["file"])[0]
            if not os.path.exists(os.path.join(MASK_DIR, base + ".png")):
                continue
            if not os.path.exists(os.path.join(IMG_DIR, j["file"])):
                continue
            pending.append(j)
        # Cap each pass: a giant stale pending list would delay newly
        # masked jobs by a full pass (~1h). Re-scan after every 40.
        pending = pending[:40]
        if not pending:
            if len(done) >= len(jobs):
                log(f"CAPTIONS DONE: {len(done)}/{len(jobs)} "
                    f"({(time.time() - t0) / 60:.1f}m)")
                return
            if args.once:
                log(f"single pass done: {len(done)}/{len(jobs)} captioned, "
                    f"{len(jobs) - len(done)} still waiting for masks")
                return
            log(f"waiting for masks: {len(done)}/{len(jobs)} captioned")
            time.sleep(args.sleep)
            continue
        with open(CAP_PATH, "a") as cf:
            for k in range(0, len(pending), args.batch):
                batch = pending[k:k + args.batch]
                fulls, crops, crop_idx = [], [], []
                for bi, j in enumerate(batch):
                    img = Image.open(
                        os.path.join(IMG_DIR, j["file"])).convert("RGB")
                    fulls.append(img)
                    st = stats.get(j["file"], {})
                    if st.get("mask_type") in ("sam", "sam_detail"):
                        base = os.path.splitext(j["file"])[0]
                        crops.append(mask_crop(
                            img, os.path.join(MASK_DIR, base + ".png")))
                        crop_idx.append(bi)
                caps = caption_batch(proc, model, fulls)
                regs = caption_batch(proc, model, crops) if crops else []
                reg_by_bi = dict(zip(crop_idx, regs))
                for bi, j in enumerate(batch):
                    st = stats.get(j["file"], {})
                    reg = reg_by_bi.get(bi) or caps[bi]
                    cf.write(json.dumps({
                        "file": j["file"],
                        "source": j["source"],
                        "caption": caps[bi],
                        "region": reg,
                        "mask_type": st.get("mask_type", "?"),
                        "mask_frac": st.get("mask_frac"),
                    }) + "\n")
                cf.flush()
                total_new += len(batch)
                if total_new % 40 == 0 or k + args.batch >= len(pending):
                    log(f"  captions {len(done) + total_new}/{len(jobs)} "
                        f"({(time.time() - t0) / 60:.1f}m)")
        if args.once:
            log(f"single pass done: {len(read_captioned())}/{len(jobs)}")
            return
        if len(read_captioned()) >= len(jobs):
            log(f"CAPTIONS DONE: {len(jobs)}/{len(jobs)} "
                f"({(time.time() - t0) / 60:.1f}m)")
            return
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
