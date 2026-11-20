#!/usr/bin/env python3
"""Validator for realistic_blend.py (bg-removal data fix, deliverable 2).

Re-runs the checks and prints pass/fail counts:
  1. module imports
  2. apply_realistic_watermark runs end-to-end on a dummy clip
     (all three styles + style=None + jpeg on/off)
  3. outputs finite, right shapes/dtypes, mask in [0, 1], non-empty
  4. 20 sample pairs (clean + watermarked + mask) exist under
     blend-samples/ (generated here from blend-samples/clean/*.jpg;
     if the clean photos are missing, synthetic photo-like frames
     are used as fallback, as in the v16 visibility check)
  5. mean |watermarked - clean| over the dilated mask within [8, 25]
     (target ~10-20/255: clearly visible but with texture showing
     through — NOT the old v13 faint 4-6, NOT opaque pasted text)

Also writes blend-samples/contact_sheet.png (grid of clean /
watermarked / mask triplets) and blend-samples/metrics.json
(per-sample + per-style mean |delta| and mask fracs).

Exit code 0 if all checks pass, 1 otherwise. CPU only.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import realistic_blend as rb  # noqa: E402

SAMPLES = HERE / "blend-samples"
CLEAN = SAMPLES / "clean"
N_SAMPLES = 20
SIZE = 512
DELTA_LO, DELTA_HI = 8.0, 25.0
SEED = 1234
# Mixed styles: 8 diagonal / 8 tiled / 4 footer, shuffled by SEED.
STYLE_PLAN = (["diagonal"] * 8 + ["tiled"] * 8 + ["footer"] * 4)

CHECKS = []  # (name, passed, detail)


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))


def synthetic_photo(seed, size=SIZE):
    """Photo-like fallback frame: smooth random blobs + noise (same idea
    as the v16 visibility check). Used only if the Picsum clean photos
    are missing."""
    rng = np.random.default_rng(seed)
    small = rng.random((size // 32, size // 32, 3))
    img = np.array(Image.fromarray((small * 255).astype(np.uint8)).resize(
        (size, size), Image.BICUBIC), dtype=np.float32)
    img += rng.normal(0, 18, (size, size, 3))
    # A few soft bright/dark regions so the watermark sits on varied tones.
    for _ in range(6):
        cy, cx = rng.integers(0, size, 2)
        r = rng.integers(40, 160)
        yy, xx = np.mgrid[0:size, 0:size]
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
        img += g[..., None] * rng.uniform(-60, 60)
    return img.clip(0, 255).astype(np.uint8)


def load_clean_photos():
    """Return a list of (name, uint8 [512, 512, 3]) clean photos."""
    photos = []
    if CLEAN.is_dir():
        for p in sorted(CLEAN.glob("*.jpg")) + sorted(CLEAN.glob("*.png")):
            try:
                with Image.open(p) as im:
                    arr = np.array(im.convert("RGB").resize(
                        (SIZE, SIZE), Image.BILINEAR))
                photos.append((p.stem, arr))
            except OSError as e:
                print(f"  WARNING: could not read {p}: {e}")
            if len(photos) >= N_SAMPLES:
                break
    if len(photos) < N_SAMPLES:
        print(f"  NOTE: only {len(photos)} clean photos found — "
              f"synthesizing {N_SAMPLES - len(photos)} photo-like frames "
              f"as fallback")
        for i in range(len(photos), N_SAMPLES):
            photos.append((f"synthetic-{i + 1:02d}",
                           synthetic_photo(1000 + i)))
    return photos[:N_SAMPLES]


def mean_delta_over_mask(wm, clean, mask):
    """Mean |wm - clean| (mean over channels) over mask > 0.5 pixels."""
    m = mask > 0.5
    if not m.any():
        return 0.0
    d = np.abs(wm.astype(np.float32) - clean.astype(np.float32)).mean(axis=2)
    return float(d[m].mean())


def main():
    print("== realistic_blend validator ==")

    # 1. Module imports (if we got here, it imported).
    check("module imports", True, f"{rb.__file__}")

    # 2+3. Dummy clip end-to-end, all styles + jpeg on/off.
    rng = random.Random(7)
    dummy = np.stack([synthetic_photo(42, size=256),
                      synthetic_photo(43, size=256)])
    dummy_ok = True
    dummy_detail = []
    for style in ("diagonal", "tiled", "footer", None):
        try:
            wm, mask = rb.apply_realistic_watermark(
                dummy, rng, style=style, jpeg=(style != "footer"))
        except Exception as e:  # noqa: BLE001
            dummy_ok = False
            dummy_detail.append(f"{style}: {e!r}")
            continue
        ok = (wm.shape == dummy.shape and wm.dtype == np.uint8
              and mask.shape == dummy.shape[:3] and mask.dtype == np.float32
              and np.isfinite(wm.astype(np.float32)).all()
              and np.isfinite(mask).all()
              and mask.min() >= 0.0 and mask.max() <= 1.0
              and 0.0 < float(mask.mean()) < 0.9)
        if not ok:
            dummy_ok = False
            dummy_detail.append(
                f"{style}: bad output (wm {wm.shape} {wm.dtype}, "
                f"mask {mask.shape} {mask.dtype}, "
                f"mask_mean {float(mask.mean()):.4f})")
    check("dummy clip end-to-end (4 style calls)",
          dummy_ok, "; ".join(dummy_detail) or "all styles ok")
    check("outputs finite, shapes/dtypes/mask range ok", dummy_ok,
          "checked in the dummy-clip run above")

    # 4. Generate the 20 sample pairs.
    photos = load_clean_photos()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    styles = STYLE_PLAN.copy()
    random.Random(SEED).shuffle(styles)
    rng = random.Random(SEED)
    metrics = {"samples": [], "per_style": {}, "overall": {}}
    thumbs = []  # (label, clean_thumb, wm_thumb, mask_thumb)
    for i, ((name, clean), style) in enumerate(zip(photos, styles)):
        wm, mask = rb.apply_realistic_watermark(
            clean[None], rng, style=style)
        wm, mask = wm[0], mask[0]
        stem = f"sample-{i + 1:02d}_{style}"
        Image.fromarray(clean).save(SAMPLES / f"{stem}_clean.png")
        Image.fromarray(wm).save(SAMPLES / f"{stem}_wm.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            SAMPLES / f"{stem}_mask.png")
        md = mean_delta_over_mask(wm, clean, mask)
        mf = float((mask > 0.5).mean())
        metrics["samples"].append({
            "sample": i + 1, "style": style, "source": name,
            "mean_abs_delta": round(md, 2), "mask_frac": round(mf, 4),
        })
        t = 96
        thumbs.append((
            f"{i + 1:02d} {style}",
            np.array(Image.fromarray(clean).resize((t, t), Image.BILINEAR)),
            np.array(Image.fromarray(wm).resize((t, t), Image.BILINEAR)),
            np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (t, t), Image.BILINEAR)),
        ))
    n_clean = len(list(SAMPLES.glob("sample-*_clean.png")))
    n_wm = len(list(SAMPLES.glob("sample-*_wm.png")))
    n_mask = len(list(SAMPLES.glob("sample-*_mask.png")))
    check("20 sample pairs exist",
          n_clean == N_SAMPLES and n_wm == N_SAMPLES
          and n_mask == N_SAMPLES,
          f"clean={n_clean} wm={n_wm} mask={n_mask}")

    # 5. Mean |delta| overall + per style; mask fracs.
    for style in ("diagonal", "tiled", "footer"):
        rows = [s for s in metrics["samples"] if s["style"] == style]
        metrics["per_style"][style] = {
            "n": len(rows),
            "mean_abs_delta": round(float(np.mean(
                [r["mean_abs_delta"] for r in rows])), 2),
            "mask_frac": round(float(np.mean(
                [r["mask_frac"] for r in rows])), 4),
        }
    overall_delta = float(np.mean(
        [s["mean_abs_delta"] for s in metrics["samples"]]))
    overall_frac = float(np.mean(
        [s["mask_frac"] for s in metrics["samples"]]))
    metrics["overall"] = {
        "n": N_SAMPLES,
        "mean_abs_delta": round(overall_delta, 2),
        "mask_frac": round(overall_frac, 4),
        "delta_range": [DELTA_LO, DELTA_HI],
    }
    (SAMPLES / "metrics.json").write_text(json.dumps(metrics, indent=2))
    check(f"mean |delta| overall within [{DELTA_LO}, {DELTA_HI}]",
          DELTA_LO <= overall_delta <= DELTA_HI,
          f"overall mean |delta| = {overall_delta:.2f}/255")

    # Contact sheet: 4 cols x 5 rows of (clean | wm | mask) triplets.
    cols, rows_n, t, label_h = 4, 5, 96, 14
    sheet = Image.new("RGB", (cols * 3 * t, rows_n * (t + label_h)),
                      (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (label, ct, wt, mt) in enumerate(thumbs):
        cx, cy = (i % cols) * 3 * t, (i // cols) * (t + label_h)
        d.text((cx + 2, cy + 2), label, fill=(0, 0, 0))
        sheet.paste(Image.fromarray(ct), (cx, cy + label_h))
        sheet.paste(Image.fromarray(wt), (cx + t, cy + label_h))
        sheet.paste(Image.fromarray(mt).convert("RGB"),
                    (cx + 2 * t, cy + label_h))
    sheet.save(SAMPLES / "contact_sheet.png")

    print("\n-- per-style results --")
    for style, row in metrics["per_style"].items():
        print(f"  {style:9s} n={row['n']:2d}  mean |delta| = "
              f"{row['mean_abs_delta']:5.2f}/255  mask frac = "
              f"{row['mask_frac']:.4f}")
    print(f"  {'OVERALL':9s} n={N_SAMPLES:2d}  mean |delta| = "
          f"{overall_delta:5.2f}/255  mask frac = {overall_frac:.4f}")

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"\n== {passed}/{len(CHECKS)} checks passed ==")
    if passed != len(CHECKS):
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  FAILED: {name} — {detail}")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
