#!/usr/bin/env python3
"""Validate the real-watermark dataset: images + masks aligned, sizes
match, counts exact, manifest consistent. Prints pass/fail counts and
exits non-zero on any failure.

Usage: python3 validate_dataset.py --dataset real-watermark-dataset
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ds = Path(args.dataset)
    manifest = json.loads((ds / "manifest.json").read_text())

    checks = Counter()
    fails = []

    def check(name, ok, detail=""):
        checks["total"] += 1
        if ok:
            checks["pass"] += 1
        else:
            checks["fail"] += 1
            fails.append(f"{name}: {detail}")

    ids = [m["id"] for m in manifest]
    check("manifest non-empty", len(manifest) > 0)
    check("no duplicate ids", len(set(ids)) == len(ids),
          f"{len(ids) - len(set(ids))} duplicates")
    check("eval holdout == 30",
          sum(1 for m in manifest if m["split"] == "eval") == 30,
          f"eval={sum(1 for m in manifest if m['split'] == 'eval')}")

    for m in manifest:
        img_p = ds / "images" / f"{m['id']}.jpg"
        mask_p = ds / "masks" / f"{m['id']}.png"
        check(f"{m['id']} image exists", img_p.exists())
        check(f"{m['id']} mask exists", mask_p.exists())
        if not (img_p.exists() and mask_p.exists()):
            continue
        try:
            with Image.open(img_p) as im:
                w, h = im.size
                im.load()
            check(f"{m['id']} manifest size matches image",
                  (w, h) == (m["width"], m["height"]),
                  f"manifest {(m['width'], m['height'])} vs image {(w, h)}")
        except Exception as e:
            check(f"{m['id']} image loads", False, str(e))
            continue
        try:
            mask = np.asarray(Image.open(mask_p).convert("L"))
        except Exception as e:
            check(f"{m['id']} mask loads", False, str(e))
            continue
        check(f"{m['id']} mask size matches image",
              mask.shape == (h, w), f"mask {mask.shape} vs image {(h, w)}")
        vals = np.unique(mask)
        check(f"{m['id']} mask is binary 0/255",
              set(vals.tolist()) <= {0, 255}, f"values {vals[:8]}")
        frac = float((mask > 0).mean())
        check(f"{m['id']} manifest mask_frac matches",
              abs(frac - m["mask_frac"]) < 0.005,
              f"manifest {m['mask_frac']} vs actual {frac:.4f}")
        check(f"{m['id']} mask non-empty", frac > 0,
              "empty mask")
        check(f"{m['id']} mask not full-frame", frac < 1.0,
              "full-frame mask")

    # counts per source/split from files on disk vs manifest
    img_files = {p.stem for p in (ds / "images").glob("*.jpg")}
    mask_files = {p.stem for p in (ds / "masks").glob("*.png")}
    check("image files == manifest ids", img_files == set(ids),
          f"extra images {len(img_files - set(ids))}, missing {len(set(ids) - img_files)}")
    check("mask files == manifest ids", mask_files == set(ids),
          f"extra masks {len(mask_files - set(ids))}, missing {len(set(ids) - mask_files)}")

    print(f"entries: {len(manifest)}")
    print(f"per source: {dict(Counter(m['source'] for m in manifest))}")
    print(f"per split: {dict(Counter(m['split'] for m in manifest))}")
    print(f"per confidence: {dict(Counter(m['proposal_confidence'] for m in manifest))}")
    fracs = [m["mask_frac"] for m in manifest]
    print(f"mask frac: mean={sum(fracs)/len(fracs):.4f} "
          f"min={min(fracs):.4f} max={max(fracs):.4f}")
    print(f"CHECKS: {checks['pass']} passed, {checks['fail']} failed, "
          f"{checks['total']} total")
    for f in fails[:20]:
        print(f"  FAIL {f}")
    if len(fails) > 20:
        print(f"  ... and {len(fails) - 20} more")
    sys.exit(1 if checks["fail"] else 0)


if __name__ == "__main__":
    main()
