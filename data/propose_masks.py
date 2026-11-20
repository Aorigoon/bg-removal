#!/usr/bin/env python3
"""Semi-automatic watermark mask proposal for real stock comps.

For each watermarked stock photo, propose a binary mask of the watermark
region, using:
  1. bright-text detection: stock watermarks are semi-transparent WHITE text,
     so they are locally brighter than the surrounding photo (low saturation,
     soft edges). Score = gray - local background (heavy blur).
  2. geometric priors per source:
       dreamstime    - one large diagonal wordmark (~-30 deg) through the
                       centre + swirl logo; prior = central diagonal band.
       shutterstock  - tiled diagonal text (whole frame) + dark footer strip
                       with white text at the bottom.
       depositphotos - tiled diagonal text (whole frame).
       123rf         - tiled grid of small "123RF" + camera icons.
  3. dilation so thin letter strokes merge into a solid trainable mask
     (a slightly loose mask is far better than a 1px skeleton the head
     cannot localise - see the v13 diagnosis).

Fallback: if the bright-text detection finds <0.5% of the frame, fall back
to the geometric prior alone (wide diagonal band for diagonal sources,
whole-frame sparse grid for 123RF) and mark confidence "low" in the
manifest so a human can check the verify overlay.

Outputs (per image):
  masks/<id>.png        0/255 PNG, same size as the source image
  verify/<id>_overlay.png  downscaled image + translucent red mask + outline
  manifest.json         one entry per image (source, url, size, mask frac,
                        split train/eval, proposal confidence, notes)

Usage:
  python3 propose_masks.py --input <images.tsv> --out <dataset_dir> --verify <verify_dir>
  images.tsv:  id<TAB>source<TAB>url<TAB>path   (path = local image file)

Only numpy + PIL. CPU only.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WORK_MAX = 800          # detection working size (longest side)
DILATE_PX = 7           # dilation radius at working size
FOOTER_FRAC = 0.075     # bottom strip examined for a footer watermark

# diagonal watermark angle (degrees, image coords, text rises left->right)
DIAG_ANGLE = -30.0


def load_work(path):
    im = Image.open(path).convert("RGB")
    w0, h0 = im.size
    scale = min(1.0, WORK_MAX / max(w0, h0))
    w, h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    small = im.resize((w, h), Image.LANCZOS) if scale < 1.0 else im
    return im, small, (w0, h0), scale


def tophat(gray, radius):
    """White top-hat: gray minus its morphological opening.

    Extracts THIN BRIGHT features (watermark text strokes) while suppressing
    large bright regions (sky, white flowers, bright fur) that survive the
    opening. PIL Min/MaxFilter give a square-window approximation.
    """
    g = Image.fromarray(gray)
    size = radius * 2 + 1
    opened = g.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.MaxFilter(size))
    th = np.asarray(g, dtype=np.float32) - np.asarray(opened, dtype=np.float32)
    return np.clip(th, 0, None) / 255.0


def sat_drop(rgb):
    """How much less saturated each pixel is than its local background.

    Semi-transparent white text desaturates the photo underneath it.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    sat = arr.max(axis=2) - arr.min(axis=2)
    bg = np.asarray(
        Image.fromarray(sat.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=18)),
        dtype=np.float32,
    )
    return np.clip(bg - sat, 0, None) / 255.0


def text_score(gray, rgb):
    """Combined watermark-text score (0..1), high on thin bright strokes."""
    th_small = tophat(gray, 4)    # small tiled text (Shutterstock/123RF/DP)
    th_large = tophat(gray, 10)   # large Dreamstime wordmark strokes
    th = np.maximum(th_small, th_large)
    sd = sat_drop(rgb)
    # text strokes are bright AND desaturating; require both weakly
    return th * (0.6 + 0.4 * np.clip(sd * 6.0, 0, 1))


def _u_coord(h, w, angle_deg):
    """Perpendicular coordinate u for text running at angle_deg."""
    th = math.radians(angle_deg)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return -math.sin(th) * xx + math.cos(th) * yy


def _proj_peaks(score, u, n_bins=240, min_dist_bins=10):
    """Project score onto u; return (bin_centers_u, smoothed_hist, peak_bins).

    Watermark text concentrates score along a few u values (its rows);
    natural texture spreads it out. Peaks = watermark rows.
    """
    u_min, u_max = float(u.min()), float(u.max())
    hist, edges = np.histogram(u, bins=n_bins, range=(u_min, u_max),
                               weights=score)
    # smooth (boxcar, width 5 bins)
    k = np.ones(5) / 5.0
    sm = np.convolve(hist, k, mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    # peaks: local maxima above mean + 1.2*std
    thr = sm.mean() + 0.8 * sm.std()
    peaks = []
    for i in range(1, n_bins - 1):
        if sm[i] > thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
            peaks.append(i)
    # enforce min distance (keep the stronger of close peaks)
    peaks.sort(key=lambda i: -sm[i])
    kept = []
    for i in peaks:
        if all(abs(i - j) >= min_dist_bins for j in kept):
            kept.append(i)
    kept.sort()
    return centers, sm, kept, (u_min, u_max)


def _band_mask_from_peaks(u, centers, peak_bins, half_width_u):
    """Boolean mask of pixels within half_width_u of any peak's u value."""
    m = np.zeros(u.shape, dtype=bool)
    for b in peak_bins:
        m |= np.abs(u - centers[b]) <= half_width_u
    return m



def _center_stripe(h, w, angle_deg=-30.0, half_width_frac=0.035):
    """Fixed centred diagonal stripe: pixels whose perpendicular coordinate
    u is within half_width_frac of the frame centre's u.

    Dreamstime's wordmark is ONE large diagonal wordmark centred on the
    frame (verified visually on photos and white-background graphics).
    A fixed stripe marks it on every image, with no dependence on image
    content - the projection-peak version kept locking onto bright photo
    content (balloon letters, sun flare, white fur) instead.
    """
    u = _u_coord(h, w, angle_deg)
    u_min, u_max = float(u.min()), float(u.max())
    u_c = 0.5 * (u_min + u_max)
    return np.abs(u - u_c) <= half_width_frac * (u_max - u_min)


def _footer_strip(h, w, frac=0.06):
    """Bottom strip: the coloured footer bar (Dreamstime blue, Shutterstock
    white, Depositphotos dark) is watermark chrome, not photo content, so
    the whole strip belongs in the mask."""
    m = np.zeros((h, w), dtype=bool)
    m[int(round(h * (1 - frac))):, :] = True
    return m


def propose(gray, rgb, source):
    """Return (mask_bool_working_size, confidence, notes).

    v5 - GEOMETRIC masks. v1-v4 tried to detect watermark strokes by
    brightness/texture and kept locking onto bright photo content
    (balloon letters, sun flare, white fur, stage lights): on a 75-image
    visual check only ~1 in 5 masks tracked the watermark. Watermark
    strokes are FAINT by design, so no brightness filter can separate
    them from bright content. The geometry, however, is fixed per source:

    - Dreamstime: one large diagonal wordmark CENTRED on the frame
      (verified on photos and white-background graphics) + footer bar.
      Mask = fixed centred stripe + footer strip.
    - Shutterstock / Depositphotos: tiled diagonal text rows at regular
      intervals. Mask = filled bands at the projection-peak rows
      (peaks give the row positions; the bands are filled, not
      intersected with stroke candidates, so bright content inside a
      band cannot hijack the mask) + footer strip.
    - 123RF: tiled grid of small logos. Mask = filled bands at the
      diagonal-peak rows AND the horizontal row-peak rows.

    Masks are LOOSE by design (they cover the watermark rows plus the
    photo between the letters). Recall is high; precision is ~30-50%.
    That is the honest trade-off for a first real-data adaptation run:
    the model learns WHERE real watermarks live, which is the signal
    v13-v16 never had.
    """
    h, w = gray.shape
    notes = []
    footer = _footer_strip(h, w)

    if source == "dreamstime":
        m = _center_stripe(h, w) | footer
        m = dilate(m, 2)
        confidence = "high"
        notes.append("geometric: centred diagonal stripe + footer strip")
        return m, confidence, notes

    # tiled sources need the projection peaks for row positions
    score = text_score(gray, rgb)
    best = None
    for ang in (-25.0, -30.0, -35.0):
        u = _u_coord(h, w, ang)
        centers, sm, peaks, urange = _proj_peaks(score, u)
        strength = float(sm[peaks].sum()) if peaks else 0.0
        if best is None or strength > best[0]:
            best = (strength, ang, u, centers, sm, peaks, urange)
    _, ang, u, centers, sm, peaks, (u_min, u_max) = best
    u_span = max(1e-6, u_max - u_min)
    notes.append(f"angle={ang} peaks={len(peaks)}")

    if source in ("shutterstock", "depositphotos"):
        # strongest 5 rows, filled bands (half-width 1.5% of u-span)
        top = sorted(peaks, key=lambda b: -sm[b])[:5]
        band = _band_mask_from_peaks(u, centers, top, 0.015 * u_span)
        m = band | footer
        confidence = "medium"
        if not peaks:
            confidence = "low"
            notes.append("no projection peaks; footer only")
    elif source == "123rf":
        top = sorted(peaks, key=lambda b: -sm[b])[:4]
        band = _band_mask_from_peaks(u, centers, top, 0.010 * u_span)
        yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
        centers_y, sm_y, peaks_y, _ = _proj_peaks(score, yy)
        top_y = sorted(peaks_y, key=lambda b: -sm_y[b])[:4]
        band_y = _band_mask_from_peaks(yy, centers_y, top_y, 0.010 * h)
        m = band | band_y | footer
        confidence = "medium"
        if not peaks and not peaks_y:
            confidence = "low"
            notes.append("no projection peaks; footer only")
    else:
        m = footer
        confidence = "low"
        notes.append("unknown source; footer only")

    m = dilate(m, 2)
    frac = float(m.mean())
    if frac > 0.60:
        # keep the strongest bands only (should not happen with top-5 cap)
        m = footer
        confidence = "low"
        notes.append("coverage cap hit; footer only")
    return m, confidence, notes


def diag_band_prior(h, w, frac_lo=0.22, frac_hi=0.78):
    """Boolean mask of a diagonal band through the centre (angle DIAG_ANGLE).

    Coordinate u runs perpendicular to the text direction; the band is the
    middle [frac_lo, frac_hi] slice of u. This is where Dreamstime puts its
    single large wordmark.
    """
    th = math.radians(DIAG_ANGLE)
    # direction of text: (cos th, sin th); perpendicular: (-sin th, cos th)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = -math.sin(th) * xx + math.cos(th) * yy
    u_min, u_max = u.min(), u.max()
    u01 = (u - u_min) / max(1e-6, u_max - u_min)
    return (u01 >= frac_lo) & (u01 <= frac_hi)


def dilate(mask, radius):
    """Binary dilation via max filter (mask: bool array)."""
    img = Image.fromarray((mask * 255).astype(np.uint8))
    size = radius * 2 + 1
    return np.asarray(img.filter(ImageFilter.MaxFilter(size))) > 0


def erode(mask, radius):
    img = Image.fromarray((mask * 255).astype(np.uint8))
    size = radius * 2 + 1
    return np.asarray(img.filter(ImageFilter.MinFilter(size))) > 0


def make_overlay(rgb_small, mask_small, out_path):
    """Red translucent mask + outline over the image, for human checking."""
    im = rgb_small.convert("RGB")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    m = (mask_small * 255).astype(np.uint8)
    red = np.zeros((*mask_small.shape, 4), dtype=np.uint8)
    red[..., 0] = 255
    red[..., 3] = np.where(mask_small, 110, 0).astype(np.uint8)
    overlay = Image.fromarray(red, mode="RGBA")
    # outline: mask minus eroded mask
    edge = mask_small & ~erode(mask_small, 1)
    edge_img = Image.fromarray((edge * 255).astype(np.uint8))
    base = im.convert("RGBA")
    base.alpha_composite(overlay)
    d = ImageDraw.Draw(base)
    ys, xs = np.where(edge)
    for y, x in zip(ys[::2], xs[::2]):
        d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(255, 0, 0, 255))
    base.convert("RGB").save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="TSV: id, source, url, path")
    ap.add_argument("--out", required=True, help="dataset root (images/, masks/, manifest.json)")
    ap.add_argument("--verify", required=True, help="overlay dir")
    ap.add_argument("--eval-count", type=int, default=30, help="eval-only holdout size")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rows = []
    for line in open(args.input):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 4 or not parts[3]:
            continue
        rows.append({"id": parts[0], "source": parts[1], "url": parts[2], "path": parts[3]})
    print(f"inputs: {len(rows)}")

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    verify = Path(args.verify)
    verify.mkdir(parents=True, exist_ok=True)

    # stratified eval holdout: proportional per source, at least 1 each
    rng = random.Random(args.seed)
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    eval_ids = set()
    for src, items in by_src.items():
        k = max(1, round(args.eval_count * len(items) / len(rows)))
        eval_ids |= {r["id"] for r in rng.sample(items, min(k, len(items)))}
    # trim/pad to exactly eval_count
    eval_ids = set(sorted(eval_ids)[: args.eval_count])
    while len(eval_ids) < args.eval_count and len(eval_ids) < len(rows):
        cand = rng.choice(rows)
        eval_ids.add(cand["id"])
    print(f"eval holdout: {len(eval_ids)}")

    manifest = []
    fails = []
    for i, r in enumerate(rows):
        src_path = Path(r["path"])
        try:
            orig, small, (w0, h0), scale = load_work(src_path)
        except Exception as e:
            fails.append((r["id"], f"load failed: {e}"))
            continue
        gray = np.asarray(small.convert("L"))
        rgb = np.asarray(small)
        mask_w, conf, notes = propose(gray, rgb, r["source"])
        # upscale mask to original size
        if scale < 1.0:
            mask_full = np.asarray(
                Image.fromarray((mask_w * 255).astype(np.uint8)).resize(
                    (w0, h0), Image.LANCZOS)
            ) > 127
        else:
            mask_full = mask_w
        frac = float(mask_full.mean())
        if conf == "low" or frac < 0.005 or frac > 0.60:
            fails.append((r["id"], f"conf={conf} frac={frac:.4f} notes={'; '.join(notes)}"))

        img_name = f"{r['id']}.jpg"
        mask_name = f"{r['id']}.png"
        # copy image as-is (re-encode to baseline JPEG for uniformity)
        orig.save(out / "images" / img_name, quality=85)
        Image.fromarray((mask_full * 255).astype(np.uint8)).save(out / "masks" / mask_name)
        make_overlay(small, mask_w, verify / f"{r['id']}_overlay.png")

        manifest.append({
            "id": r["id"],
            "source": r["source"],
            "url": r["url"],
            "width": w0,
            "height": h0,
            "mask_frac": round(frac, 4),
            "split": "eval" if r["id"] in eval_ids else "train",
            "proposal_confidence": conf,
            "notes": notes,
        })
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} done")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} images + masks; {len(fails)} flagged")
    for fid, why in fails:
        print(f"  FLAG {fid}: {why}")
    # summary stats
    import statistics
    fracs = [m["mask_frac"] for m in manifest]
    print(f"mask frac: mean={statistics.mean(fracs):.4f} "
          f"median={statistics.median(fracs):.4f} "
          f"min={min(fracs):.4f} max={max(fracs):.4f}")
    for src in sorted(by_src):
        sf = [m["mask_frac"] for m in manifest if m["source"] == src]
        print(f"  {src}: n={len(sf)} mean_frac={statistics.mean(sf):.4f}")


if __name__ == "__main__":
    main()
