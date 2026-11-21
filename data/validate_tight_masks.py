#!/usr/bin/env python3
"""validate_tight_masks.py — checks for real-watermark-dataset-v2.

Checks:
  - 339 images / 339 masks; ids match v1 exactly
  - split preserved: 309 train / 30 eval; sources preserved
  - masks are binary (0/255) and match their image size
  - every tight mask is a SUBSET of its v1 loose mask (containment)
  - manifest mask_frac matches the computed tight-mask frac
  - per-source mean frac report (v1 vs v2)
  - method counts

Usage: python validate_tight_masks.py [--v1 PATH] [--v2 PATH]
Defaults: the real-watermark-dataset / real-watermark-dataset-v2 dirs
sitting next to this script (works in data-fix/ and in the repo's data/).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
V1 = _HERE / "real-watermark-dataset"
V2 = _HERE / "real-watermark-dataset-v2"

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))


def main():
    global V1, V2
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=str(V1))
    ap.add_argument("--v2", default=str(V2))
    args = ap.parse_args()
    V1, V2 = Path(args.v1), Path(args.v2)
    v1_man = json.load(open(V1 / "manifest.json"))
    v2_man = json.load(open(V2 / "manifest.json"))
    v1_by_id = {e["id"]: e for e in v1_man}
    v2_by_id = {e["id"]: e for e in v2_man}

    print("== counts ==")
    check("v2 manifest has 339 entries", len(v2_man) == 339, f"got {len(v2_man)}")
    check("v2 images/ has 339 files", len(list((V2 / "images").glob("*"))) == 339)
    check("v2 masks/ has 339 files", len(list((V2 / "masks").glob("*"))) == 339)
    check("v2 ids == v1 ids", set(v2_by_id) == set(v1_by_id))

    print("== split + sources preserved ==")
    v2_splits = Counter(e["split"] for e in v2_man)
    check("split 309 train", v2_splits.get("train") == 309, f"got {v2_splits.get('train')}")
    check("split 30 eval", v2_splits.get("eval") == 30, f"got {v2_splits.get('eval')}")
    v2_src = Counter(e["source"] for e in v2_man)
    v1_src = Counter(e["source"] for e in v1_man)
    check("sources preserved", v2_src == v1_src, f"got {dict(v2_src)}")
    mism = [i for i in v2_by_id
            if v2_by_id[i]["split"] != v1_by_id[i]["split"]
            or v2_by_id[i]["source"] != v1_by_id[i]["source"]]
    check("per-image split/source unchanged", not mism, f"mismatched: {mism[:5]}")

    print("== masks binary, sized, contained in v1 ==")
    bad_binary = []
    bad_size = []
    bad_contain = []
    bad_frac = []
    for e in v2_man:
        img_id = e["id"]
        m = np.asarray(Image.open(V2 / "masks" / f"{img_id}.png").convert("L"))
        vals = set(np.unique(m))
        if vals - {0, 255}:
            bad_binary.append(img_id)
        im = Image.open(V2 / "images" / f"{img_id}.jpg")
        if m.shape != (im.height, im.width):
            bad_size.append(img_id)
        loose = np.asarray(Image.open(V1 / "masks" / f"{img_id}.png").convert("L")) > 127
        if (m > 127).any() and ((m > 127) & ~loose).any():
            bad_contain.append(img_id)
        if abs(float((m > 127).mean()) - e["mask_frac"]) > 0.0002:
            bad_frac.append(img_id)
    check("all masks binary 0/255", not bad_binary, f"bad: {bad_binary[:5]}")
    check("all masks match image size", not bad_size, f"bad: {bad_size[:5]}")
    check("every tight mask is a subset of its v1 loose mask", not bad_contain,
          f"escaping: {bad_contain[:5]}")
    check("manifest mask_frac matches computed frac", not bad_frac, f"bad: {bad_frac[:5]}")

    print("== methods ==")
    methods = Counter(e["method"] for e in v2_man)
    print(f"  methods: {dict(methods)}")
    check("every entry has a method flag", all("method" in e for e in v2_man))
    check("dense image uses hand-box method",
          v2_by_id["dreamstime_103752677"]["method"] == "dog_tight_hand_box")

    print("== per-source mean frac (v1 -> v2) ==")
    for src in sorted(v1_src):
        f1 = np.mean([v1_by_id[i]["mask_frac"] for i in v1_by_id if v1_by_id[i]["source"] == src])
        f2 = np.mean([v2_by_id[i]["mask_frac"] for i in v2_by_id if v2_by_id[i]["source"] == src])
        print(f"  {src}: {f1:.4f} -> {f2:.4f}")
    f1 = np.mean([e["mask_frac"] for e in v1_man])
    f2 = np.mean([e["mask_frac"] for e in v2_man])
    print(f"  OVERALL: {f1:.4f} -> {f2:.4f}")
    check("overall mean frac dropped vs v1", f2 < f1)

    print()
    print(f"RESULT: {len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("FAILED CHECKS:")
        for f in FAILED:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
