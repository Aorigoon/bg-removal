#!/usr/bin/env python3
"""Extract REAL watermark templates by align + average (Google 2017 trick).

WHY: v17/v18 failed on real stock photos because the model trains on a
generic DejaVu font rendered by a script, but the real test is the
actual "dreamstime" wordmark / "shutterstock" tiled text. Automatic
tight-mask extraction (v2) also failed (only 19/339 tight). This
script extracts the real watermark AS A TEMPLATE: average many comps
from one source (same watermark placement) — the photo content is
random and averages out to a blur, the consistently placed watermark
survives. The template is then pasted on clean images
(template_synth.py) with realistic blending, giving tight masks AND
the exact real watermark appearance.

NO TEST LEAKAGE: the dense test image (dreamstime_103752677) and ALL
30 eval-split images are EXCLUDED from every average. Verified in code
(assert) and reported. The model learns the watermark style from OTHER
images only.

KEY DESIGN POINT (learned from the first run): requiring an EXACT
pixel size leaves only 2 Dreamstime /b/ images — useless. Instead,
all train images of a source (one orientation) are aligned to a
common frame by RESIZE (task's stated method) or, for the single
centred wordmark, by CENTRE-CROP to the common overlap (no distortion
at all: the wordmark keeps its original scale and angle in every
image). Both are tried for Dreamstime /b/ and the sharper one wins.

Method per source:
  1. Select train images (url/orientation filters), exclude test+eval.
  2. Align to a common frame (resize or centre-crop), average (mean).
  3. Background = heavy Gaussian blur of the average (sigma ~25px at
     800px width) — removes the watermark's high-frequency text.
  4. alpha = clip((avg - bg) / (white - bg), 0, 1) in luminance:
     comp = photo*(1-a) + white*a, so (avg-bg)/(255-bg) recovers a.
     Sanity: a real watermark peaks at ~0.10-0.35; a peak near 1.0
     means photo content leaked through (too few images).
  5. Clean up: threshold tiny alpha, drop speckles, constrain to the
     v1 loose-mask region (union over the averaged images).
  6. Save RGBA template (white RGB, alpha = extracted alpha) + JSON.

Outputs (~/workspace/bg-removal-colab/data-fix/templates/):
  <source>_template.png + <source>_template.json
Work files (averages, diffs) go to data-fix/template-work/ (NOT pushed).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
DATA = HERE / "real-watermark-dataset"
IMG_DIR = DATA / "images"
MASK_DIR = DATA / "masks"
OUT = HERE / "templates"
WORK = HERE / "template-work"

DENSE_TEST_ID = "dreamstime_103752677"


def load_manifest():
    return json.loads((DATA / "manifest.json").read_text())


def exclusion_set(manifest):
    """Ids that must NEVER enter an average: the dense test image + all
    30 eval-split images."""
    ex = {DENSE_TEST_ID}
    ex |= {e["id"] for e in manifest if e["split"] == "eval"}
    return ex


def select(manifest, source, exclude, url_contains=None, orientation=None,
           size_filter=None):
    """All train images of one source (url/orientation/size filters)."""
    pool = [e for e in manifest
            if e["source"] == source and e["split"] == "train"
            and e["id"] not in exclude]
    if url_contains:
        pool = [e for e in pool if url_contains in e["url"]]
    if orientation == "landscape":
        pool = [e for e in pool if e["width"] > e["height"]]
    elif orientation == "portrait":
        pool = [e for e in pool if e["height"] > e["width"]]
    if size_filter is not None:
        pool = [e for e in pool
                if (e["width"], e["height"]) == size_filter]
    assert pool, (f"no images for {source} (url={url_contains}, "
                  f"ori={orientation}, size={size_filter})")
    return pool


def load_image(entry):
    return Image.open(IMG_DIR / f"{entry['id']}.jpg").convert("RGB")


def load_mask(entry):
    return Image.open(MASK_DIR / f"{entry['id']}.png").convert("L")


def align_resize(im, size):
    return im.resize(size, Image.LANCZOS)


def align_centre_crop(im, size):
    """Centre-crop to size (must fit inside the image). No distortion."""
    w, h = im.size
    tw, th = size
    assert tw <= w and th <= h, f"crop {size} does not fit in {im.size}"
    x0, y0 = (w - tw) // 2, (h - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def average_images(entries, size, align="resize", method="mean"):
    fn = align_resize if align == "resize" else align_centre_crop
    stack = np.stack([np.asarray(fn(load_image(e), size), dtype=np.float32)
                      for e in entries])
    if method == "median":
        return np.median(stack, axis=0)
    return stack.mean(axis=0)


def mask_union(entries, size, align="resize"):
    fn = align_resize if align == "resize" else align_centre_crop
    masks = np.stack([np.asarray(fn(load_mask(e), size), dtype=np.float32)
                      for e in entries])
    return ((masks.max(axis=0) > 127).astype(np.float32))


def extract_alpha(avg, blur_sigma, mask_region=None):
    """Recover the watermark alpha from the average image."""
    bg_img = Image.fromarray(np.clip(avg, 0, 255).astype(np.uint8))
    bg_img = bg_img.filter(ImageFilter.GaussianBlur(blur_sigma))
    bg = np.asarray(bg_img, dtype=np.float32)
    avg_lum = avg.mean(axis=2)
    bg_lum = bg.mean(axis=2)
    denom = np.maximum(255.0 - bg_lum, 30.0)
    alpha = np.clip((avg_lum - bg_lum) / denom, 0.0, 1.0)
    if mask_region is not None:
        alpha = alpha * mask_region
    return alpha, bg, avg_lum - bg_lum


def cleanup_alpha(alpha, thresh=0.02):
    """Threshold tiny alpha; drop isolated speckles (3x3 neighbour vote)."""
    a = np.where(alpha >= thresh, alpha, 0.0).astype(np.float32)
    for _ in range(2):
        p = np.pad((a > 0).astype(np.float32), 1)
        neigh = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
                 p[1:-1, :-2] + p[1:-1, 2:] +
                 p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])
        a = np.where(neigh >= 2, a, 0.0).astype(np.float32)
    return a


def crop_to_content(alpha, margin=8):
    """Crop an alpha map to the bounding box of its positive pixels
    (+ margin). Returns (cropped_alpha, (x0, y0, x1, y1)) or the input
    unchanged if there is nothing positive."""
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        return alpha, (0, 0, alpha.shape[1], alpha.shape[0])
    x0, x1 = max(0, xs.min() - margin), min(alpha.shape[1], xs.max() + margin + 1)
    y0, y1 = max(0, ys.min() - margin), min(alpha.shape[0], ys.max() + margin + 1)
    return alpha[y0:y1, x0:x1], (int(x0), int(y0), int(x1), int(y1))


def save_template(name, alpha, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    h, w = alpha.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0:3] = 255
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(OUT / f"{name}_template.png")
    (OUT / f"{name}_template.json").write_text(json.dumps(meta, indent=2))
    print(f"  saved {name}_template.png ({w}x{h}) + json")


def run_source(name, source, exclude, url_contains=None, orientation=None,
               size=None, align="resize", blur_sigma=25.0, thresh=0.02,
               use_mask_region=True, size_filter=None, avg_method="mean",
               crop_content=False):
    """Full pipeline for one source. Returns (alpha, meta)."""
    group = select(manifest_global, source, exclude,
                   url_contains=url_contains, orientation=orientation,
                   size_filter=size_filter)
    assert all(e["id"] not in exclude for e in group), "LEAKAGE"
    assert all(e["split"] == "train" for e in group), "non-train id in group"
    if size is None:
        # Default common size: median aspect, width capped at 800.
        aspects = sorted(e["width"] / e["height"] for e in group)
        ar = aspects[len(aspects) // 2]
        size = (800, max(64, int(round(800 / ar))))
    if align == "centre-crop":
        # Common overlap: min width x min height over the group.
        size = (min(e["width"] for e in group),
                min(e["height"] for e in group))
    print(f"\n== {name}: {len(group)} images, align={align}, size={size}, "
          f"blur={blur_sigma}, avg={avg_method}, mask={use_mask_region}")
    avg = average_images(group, size, align=align, method=avg_method)
    mask_region = None
    if use_mask_region:
        mask_region = mask_union(group, size, align=align)
        print(f"  mask region frac: {mask_region.mean():.3f}")
    alpha, bg, diff = extract_alpha(avg, blur_sigma, mask_region)
    alpha = cleanup_alpha(alpha, thresh=thresh)
    bbox = None
    if crop_content:
        alpha, bbox = crop_to_content(alpha, margin=8)
        print(f"  cropped to content bbox {bbox}")
    pos = alpha > 0
    print(f"  alpha: peak={alpha.max():.3f} mean={alpha.mean():.4f} "
          f"frac>0={pos.mean():.4f} "
          f"mean|a>0|={alpha[pos].mean() if pos.any() else 0:.3f}")
    WORK.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(avg, 0, 255).astype(np.uint8)).save(
        WORK / f"{name}_average.jpg", quality=90)
    Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(
        WORK / f"{name}_background.jpg", quality=90)
    dv = np.clip((diff - diff.min()) / max(diff.max() - diff.min(), 1e-6)
                 * 255, 0, 255).astype(np.uint8)
    Image.fromarray(dv, "L").save(WORK / f"{name}_diff.png")
    av = np.clip(alpha / max(alpha.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(av, "L").save(WORK / f"{name}_alpha.png")
    meta = {
        "source": source,
        "style": url_contains or "all",
        "orientation": orientation or "all",
        "align": align,
        "n_images": len(group),
        "image_ids": [e["id"] for e in group],
        "template_size": list(size),
        "content_bbox": list(bbox) if bbox else None,
        "blur_sigma": blur_sigma,
        "alpha_thresh": thresh,
        "alpha_peak": round(float(alpha.max()), 4),
        "alpha_mean_over_positive": round(float(alpha[pos].mean()), 4) if pos.any() else 0.0,
        "alpha_frac_positive": round(float(pos.mean()), 4),
        "n_excluded": len(exclude),
        "exclusion_verified": True,
    }
    save_template(name, alpha, meta)
    return alpha, meta


manifest_global = None


def main():
    global manifest_global
    manifest_global = load_manifest()
    exclude = exclusion_set(manifest_global)
    print(f"exclusion set: {len(exclude)} ids "
          f"(dense test + {len(exclude) - 1} eval)")
    assert DENSE_TEST_ID in exclude
    assert len(exclude) == 31, f"expected 31 excluded, got {len(exclude)}"

    # 1. Dreamstime /b/ — big centred diagonal wordmark (dense-test
    #    style). Only 10 usable train images. Try mean AND median over
    #    ALL 10 (portrait ones resized too — the wordmark is centred
    #    in all). Mask region ON (the wordmark is in the stripe).
    #    Crop to content so the template is the wordmark sprite.
    run_source("dreamstime_b_mean10", "dreamstime", exclude,
               url_contains="/b/", orientation=None,
               size=(800, 533), align="resize",
               blur_sigma=25.0, thresh=0.02, avg_method="mean",
               use_mask_region=True, crop_content=True)
    run_source("dreamstime_b_med10", "dreamstime", exclude,
               url_contains="/b/", orientation=None,
               size=(800, 533), align="resize",
               blur_sigma=25.0, thresh=0.02, avg_method="median",
               use_mask_region=True, crop_content=True)
    # 2. Dreamstime /z/ — small tiled swirls + text + blue footer.
    #    NO mask constraint: the tiled marks cover the whole frame,
    #    not just the v1 stripe (the stripe was designed for /b/).
    run_source("dreamstime_z", "dreamstime", exclude,
               url_contains="/z/", orientation="landscape",
               size=(800, 579), align="resize",
               blur_sigma=25.0, thresh=0.02, avg_method="mean",
               use_mask_region=False)
    # 3. Depositphotos — tiled diagonal text rows + dark footer.
    #    NO mask constraint (tiled across the frame).
    run_source("depositphotos", "depositphotos", exclude,
               orientation="landscape",
               size=(800, 584), align="resize",
               blur_sigma=25.0, thresh=0.02, avg_method="mean",
               use_mask_region=False)
    # 4. 123RF — tiled small logos. Square 1300x1300 only (6 images);
    #    median (robust to the one busy photo that dominated the mean).
    run_source("123rf", "123rf", exclude,
               orientation=None, size_filter=(1300, 1300),
               size=(800, 800), align="resize",
               blur_sigma=25.0, thresh=0.02, avg_method="median",
               use_mask_region=False)
    # 5. Shutterstock — tiled text + footer (faint, small images).
    #    NO mask constraint.
    run_source("shutterstock", "shutterstock", exclude,
               orientation=None,
               size=(400, 280), align="resize",
               blur_sigma=12.0, thresh=0.02, avg_method="mean",
               use_mask_region=False)

    print("\nDone. Templates in", OUT)
    print("Work files (averages/diffs) in", WORK)


if __name__ == "__main__":
    main()
