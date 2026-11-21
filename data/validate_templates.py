#!/usr/bin/env python3
"""Validate the extracted watermark templates + template_synth.py.

Checks (honest, with eyes + numbers):
  1. Each template as an image — is the wordmark/text readable?
  2. Contact sheets: 12 generated pairs (watermarked + mask overlay)
     next to real comps from the same source — do the generated ones
     look like real stock comps?
  3. Quantitative: mean |Δ| between clean and watermarked over the
     mask (target ~10-20/255, the real range from the blend
     validation). Also mask frac (tight masks should be small).

Outputs (template-work/):
  validate_templates_sheet.jpg — contact sheet (generated vs real)
  validate_templates_metrics.json — per-pair numbers
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
WORK = HERE / "template-work"
CLEAN = WORK / "clean"
DATA = HERE / "real-watermark-dataset"

import template_synth as ts

# Real comps for side-by-side comparison (train images, same source).
REAL = {
    "dreamstime_b": ["dreamstime_171550052", "dreamstime_94139303"],
    "dreamstime_z": ["dreamstime_140474070", "dreamstime_99980423"],
    "depositphotos": ["depositphotos_518800508", "depositphotos_525769560"],
}


def mask_overlay(img, mask):
    """Red overlay where mask > 0 (50% blend)."""
    out = np.array(img).astype(np.float32)
    m = (mask > 0)[..., None]
    red = np.zeros_like(out)
    red[..., 0] = 255
    return Image.fromarray(
        np.clip(np.where(m, out * 0.5 + red * 0.5, out), 0, 255
                ).astype(np.uint8))


def main():
    rng = random.Random(7)
    cleans = sorted(CLEAN.glob("clean_*.jpg"))
    assert len(cleans) >= 6, f"need clean images in {CLEAN}"
    templates = ["dreamstime_b", "dreamstime_z", "depositphotos"]
    metrics = []
    # Contact sheet: 3 template rows x (2 generated pairs + 1 real).
    # Each cell: watermarked (top) + mask overlay (bottom), 400x267.
    CW, CH = 400, 267
    cols, rows = 3, 3
    sheet = Image.new("RGB", (CW * cols, CH * 2 * rows + 30 * rows),
                      (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, name in enumerate(templates):
        tpl = ts.load_template(name)
        y0 = r * (CH * 2 + 30)
        d.text((8, y0 + 4), f"{name}  (peak alpha {tpl.peak:.2f})",
               fill=(0, 0, 0))
        for c in range(2):
            clean = np.array(Image.open(cleans[(r * 2 + c) % len(cleans)]
                                        ).convert("RGB"))
            wm, mask = ts.generate(clean, tpl, rng)
            # Metrics: mean|Δ| over the mask, AND text-only (excluding
            # the opaque footer bar, whose |Δ| is legitimately huge —
            # it replaces the photo). The text-only number is the one
            # comparable to the blend validation's real range (10-20).
            delta = np.abs(wm.astype(np.float32)
                           - clean.astype(np.float32)).mean(axis=2)
            mpos = mask > 0
            mean_d = float(delta[mpos].mean()) if mpos.any() else 0.0
            fh = clean.shape[0]
            footer_h = 0
            if tpl.footer:
                footer_h = int(round(fh * tpl.footer["height_frac"]))
            text_mask = mpos.copy()
            if footer_h:
                text_mask[fh - footer_h:, :] = False
            mean_dt = float(delta[text_mask].mean()) if text_mask.any() else 0.0
            metrics.append({
                "template": name,
                "clean": cleans[(r * 2 + c) % len(cleans)].name,
                "mean_abs_delta_over_mask": round(mean_d, 2),
                "mean_abs_delta_text_only": round(mean_dt, 2),
                "mask_frac": round(float(mpos.mean()), 4),
            })
            print(f"{name} on {cleans[(r*2+c) % len(cleans)].name}: "
                  f"mean|Δ|={mean_d:.2f} text-only={mean_dt:.2f} "
                  f"mask_frac={mpos.mean():.4f}")
            wm_im = Image.fromarray(wm).resize((CW, CH))
            ov_im = mask_overlay(Image.fromarray(clean), mask
                                 ).resize((CW, CH))
            sheet.paste(wm_im, (c * CW, y0 + 30))
            sheet.paste(ov_im, (c * CW, y0 + 30 + CH))
        # Real comp for comparison (right column, full height).
        real_id = REAL[name][0]
        real = Image.open(DATA / "images" / f"{real_id}.jpg").convert("RGB")
        real.thumbnail((CW, CH * 2))
        sheet.paste(real, (2 * CW + (CW - real.width) // 2,
                           y0 + 30 + (CH * 2 - real.height) // 2))
        d.text((2 * CW + 8, y0 + 4), f"REAL {real_id}", fill=(0, 0, 0))
    sheet.save(WORK / "validate_templates_sheet.jpg", quality=88)
    (WORK / "validate_templates_metrics.json").write_text(
        json.dumps(metrics, indent=2))
    print(f"\nsheet: {WORK / 'validate_templates_sheet.jpg'}")
    print(f"metrics: {WORK / 'validate_templates_metrics.json'}")
    md = [m["mean_abs_delta_over_mask"] for m in metrics]
    print(f"mean|Δ| overall: {np.mean(md):.2f} (target 10-20) "
          f"range {min(md):.1f}-{max(md):.1f}")
    mf = [m["mask_frac"] for m in metrics]
    print(f"mask frac overall: {np.mean(mf):.4f} "
          f"range {min(mf):.4f}-{max(mf):.4f}")


if __name__ == "__main__":
    main()
