#!/usr/bin/env python3
"""tighten_masks.py — build real-watermark-dataset-v2 (tight masks).

Method (validated by visual inspection on 20+ prototypes):
  Signal: |DoG| on the min-channel (whiteness), sigma 1.0 vs 3.0, thresh 6.
  The DoG band-pass responds to ~2-4px strokes (watermark letters) and
  suppresses broad bright areas. Both signs are used (bright text on dark
  photos AND gray text on white backgrounds).
  Footer bars (opaque) are kept as-is from the v1 loose mask — the whole
  bar IS watermark. 123RF has no footer (its bottom band is a tiled row).
  Morphology: closing 3x3 (connect fragments), size filter >=10px, dilate 1px.

Quality gate (per image): texture = fraction of OUT-OF-BAND pixels with
|DoG| > 6 (photo thin-edge density). The DoG mask is accepted only when
the photo is smooth enough that its candidates are mostly letters:
  texture < 0.06 AND in-band |DoG| frac > 0.003  -> tight DoG mask
  texture < 0.06 AND in-band |DoG| frac <= 0.003 -> empty body (no visible
      diagonal text; footer kept) — the v1 bands mark text that is not there
  texture >= 0.06 -> loose fallback (v1 mask kept, flagged)

The gate was set from visual checks: accepted images (texture 0.009-0.059)
showed partial-good letter coverage or correct-empty bodies; rejected
images (texture 0.08-0.41) showed photo-edge-dominated masks.

Special case: dreamstime_103752677 (the dense test image) gets a
hand-anchored mask — DoG inside a hand-defined wordmark box (the
wordmark location was read off the signal image), plus the swirl logo
box, plus the footer.

Run with the tightmask venv (needs cv2):
  ~/workspace/tightmask-venv/bin/python tighten_masks.py [--src PATH] [--dst PATH]
Defaults: the real-watermark-dataset / real-watermark-dataset-v2 dirs
sitting next to this script.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

_HERE = Path(__file__).resolve().parent
SRC = _HERE / "real-watermark-dataset"
DST = _HERE / "real-watermark-dataset-v2"

THRESH = 6.0
MIN_SIZE = 10
TEX_GATE = 0.06
MIN_INBAND = 0.003

# Dense test image: hand-anchored wordmark strip (original coords).
# Wordmark "dreamstime" runs from ~(205, 282) to ~(545, 264); the strip
# follows that centerline (+-20px). The swirl logo sits just above-right
# of the word's end (~x 535-595, y 225-275). DoG thresh 4 inside the
# strip (the strip is narrow and hand-placed, so false positives are
# limited); no closing/dilation (they merge the thin outlines into a
# blob). Verified visually: covers ~60-70% of the letter strokes +
# the swirl; the end letters ("dr", "me") are fainter and only partly
# covered. Total tight frac 0.0722 vs v1 0.2034.
DENSE_ID = "dreamstime_103752677"
DENSE_P0 = (205.0, 282.0)
DENSE_P1 = (545.0, 264.0)
DENSE_HALF_WIDTH = 20
DENSE_SWIRL_BOX = (535, 225, 595, 275)  # (x0, y0, x1, y1)
DENSE_THRESH = 4.0


def split_footer(loose, has_footer):
    if not has_footer:
        return loose, np.zeros_like(loose)
    h = loose.shape[0]
    row_fill = loose.mean(axis=1)
    footer_rows = (np.arange(h) >= h * 0.85) & (row_fill > 0.9)
    footer = loose & footer_rows[:, None]
    body = loose & ~footer_rows[:, None]
    return body, footer


def dog_signal(img):
    white = img.min(axis=2).astype(np.float32)
    g1 = cv2.GaussianBlur(white, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(white, (0, 0), 3.0)
    return np.abs(g1 - g2)


def dog_body_mask(dog, body):
    cand = (dog > THRESH) & body
    cand = ndimage.binary_closing(cand, structure=np.ones((3, 3)))
    cand = cand & body
    lab, n = ndimage.label(cand)
    sizes = ndimage.sum_labels(cand, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= MIN_SIZE
    cand = keep[lab]
    cand = ndimage.binary_dilation(cand, iterations=1) & body
    return cand


def process(entry):
    img_id = entry["id"]
    img = np.asarray(Image.open(SRC / "images" / f"{img_id}.jpg").convert("RGB")).astype(np.float32)
    loose = np.asarray(Image.open(SRC / "masks" / f"{img_id}.png").convert("L")) > 127
    has_footer = entry["source"] != "123rf"
    body, footer = split_footer(loose, has_footer)
    dog = dog_signal(img)

    out_band = ~loose
    texture = float(((dog > THRESH) & out_band).sum() / max(out_band.sum(), 1))
    inband = float(((dog > THRESH) & body).sum() / max(body.sum(), 1)) if body.any() else 0.0

    if img_id == DENSE_ID:
        # hand-anchored: DoG inside the wordmark strip + swirl box only
        h, w = loose.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(float)
        p0 = np.array(DENSE_P0)
        d = np.array(DENSE_P1) - p0
        d = d / np.linalg.norm(d)
        rel = np.stack([xx - p0[0], yy - p0[1]], axis=-1)
        along = rel @ d
        perp = np.abs(rel @ np.array([-d[1], d[0]]))
        strip = (along >= -15) & (along <= 365) & (perp <= DENSE_HALF_WIDTH)
        x0, y0, x1, y1 = DENSE_SWIRL_BOX
        swirl = np.zeros_like(strip)
        swirl[y0:y1, x0:x1] = True
        box = (strip | swirl) & body
        cand = (dog > DENSE_THRESH) & box
        lab, n = ndimage.label(cand)
        sizes = ndimage.sum_labels(cand, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes >= 5
        tight_body = keep[lab]
        method = "dog_tight_hand_box"
    elif texture < TEX_GATE and inband > MIN_INBAND:
        tight_body = dog_body_mask(dog, body)
        method = "dog_tight"
    elif texture < TEX_GATE:
        tight_body = np.zeros_like(body)
        method = "no_visible_text"
    else:
        tight_body = body
        method = "loose_fallback"

    tight = tight_body | footer
    # containment: tight must be a subset of the loose mask
    assert not (tight & ~loose).any(), f"{img_id}: tight mask escapes loose mask"
    return tight, method, texture, inband


# Demoted after visual review of all 30 tight masks (21 Nov 2026): the
# mask's red was dominated by subject/photo edges, not the watermark.
# These keep the v1 loose mask; the rejected tight frac is recorded.
DEMOTE = {
    "123rf_78453308": "paper-cut edges dominate; logos barely covered",
    "depositphotos_533382786": "text not covered at all; only flower/bee specks",
    "dreamstime_99986943": "red on subject script text (Congrats), not the watermark",
    "dreamstime_99993278": "red on mop handle, watermark swirls not covered",
    "dreamstime_99986717": "red on subject script text (Thank you), not the watermark",
    "123rf_68245440": "petal edges dominate; logos only partly traced",
    "depositphotos_525768680": "orchid petals dominate; text only partly covered",
    "depositphotos_533383128": "cat face/eyes dominate; text only partly covered",
    "depositphotos_533388714": "grasshopper/leaf edges dominate; text only partly covered",
    "depositphotos_533394146": "rose leaf/stem edges dominate; text only partly covered",
    "dreamstime_99977617": "crochet carrot texture dominates; swirls barely covered",
}


def main():
    global SRC, DST
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--dst", default=str(DST))
    args = ap.parse_args()
    SRC, DST = Path(args.src), Path(args.dst)
    (DST / "images").mkdir(parents=True, exist_ok=True)
    (DST / "masks").mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(SRC / "manifest.json"))
    new_manifest = []
    counts = {}
    fracs = {}
    for entry in manifest:
        img_id = entry["id"]
        tight, method, texture, inband = process(entry)
        shutil.copy(SRC / "images" / f"{img_id}.jpg", DST / "images" / f"{img_id}.jpg")
        if img_id in DEMOTE:
            # visual-review demotion: keep the v1 loose mask
            tight_frac_rejected = round(float(tight.mean()), 4)
            tight = np.asarray(Image.open(SRC / "masks" / f"{img_id}.png").convert("L")) > 127
            method = "loose_fallback"
        else:
            tight_frac_rejected = None
        Image.fromarray((tight * 255).astype(np.uint8)).save(DST / "masks" / f"{img_id}.png")
        new_entry = dict(entry)
        new_entry["mask_frac"] = round(float(tight.mean()), 4)
        new_entry["mask_frac_v1"] = entry["mask_frac"]
        new_entry["method"] = method
        new_entry["texture"] = round(texture, 4)
        new_entry["inband_dog_frac"] = round(inband, 4)
        if tight_frac_rejected is not None:
            new_entry["tight_frac_rejected"] = tight_frac_rejected
            new_entry["demoted_after_review"] = True
            new_entry["demote_reason"] = DEMOTE[img_id]
        new_manifest.append(new_entry)
        counts[method] = counts.get(method, 0) + 1
        fracs.setdefault(entry["source"], []).append(float(tight.mean()))
        if img_id == DENSE_ID:
            print(f"DENSE {img_id}: method={method} tight_frac={float(tight.mean()):.4f} "
                  f"(v1 {entry['mask_frac']}) texture={texture:.4f} inband={inband:.4f}")
    json.dump(new_manifest, open(DST / "manifest.json", "w"), indent=1)
    print("methods:", counts)
    for src, f in sorted(fracs.items()):
        print(f"  {src}: n={len(f)} mean tight frac={np.mean(f):.4f}")
    all_f = [f for v in fracs.values() for f in v]
    print(f"OVERALL mean tight frac={np.mean(all_f):.4f} (v1 was 0.2320)")


if __name__ == "__main__":
    main()
