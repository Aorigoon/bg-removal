# Real watermark templates (bg-removal data fix)

Extracted from the real stock comps themselves (align + average over
the train images — the Google 2017 trick), so training pairs pasted
with these carry the EXACT real watermark appearance, not a generic
script font. Each template is a white-on-transparent RGBA PNG (alpha
= real opacity) plus a JSON with its provenance.

## Templates

| File | Source | Quality | Notes |
|---|---|---|---|
| dreamstime_b_template.png | Dreamstime /b/ (big diagonal wordmark) | GOOD | Assembled from the /z/ average's REAL font + swirl sprites (direct extraction failed — only 10 train images). Swirl above the word at 72% along, word at -14 deg. Minor lattice fragments at the edges. No footer (real /b/ comps have none). |
| dreamstime_z_template.png | Dreamstime /z/ (tiled swirls + text) | GOOD | 137-image mean average. Full-frame: 12 swirls + diagonal "dreamstime" text + diamond lattice (REAL — confirmed in the Sydney comp) + blue footer bar. Thresholded at 0.05 to drop the noise floor. |
| depositphotos_template.png | Depositphotos (tiled text) | GOOD | 31-image mean average. Full-frame tiled "depositphotos" text + dark footer bar. Thresholded at 0.08 + connected-component cleanup (dropped 1567 speckle components < 10px). |

## Failed sources (NOT shipped — reported honestly)

- **Shutterstock**: tiled text NOT recovered (too faint / tile phase varies); footer blurred by position variation across sizes (even a same-size 260x280 subset gave a blurred footer). No usable template.
- **123RF**: only 6 train images (square only); the average is dominated by photo content. No usable template.

## No test leakage

Every template average EXCLUDES (a) the dense test image
dreamstime_103752677 and (b) ALL 30 eval-split images from the v1
manifest. 31 ids excluded, asserted in code (see
extract_templates.py and each template's JSON:
`exclusion_verified: true`).

## Generator

`../template_synth.py` — `generate(clean_image_np, template, rng)`
pastes a template at random position/scale/rotation/opacity (mean
alpha sampled 0.12-0.22, the real range), proper alpha blending
(texture shows through), footer bar drawn in the source's colour,
JPEG recompression q75-90. Returns (watermarked uint8, tight mask
float32). `generate_clip` pastes one static watermark on a whole
clip (real watermarks do not move).

## Validation (validate_templates.py, seed 7)

6 generated pairs (2 per template) on clean photos, next to real
comps from the same source — see validate_templates_sheet.jpg.
Text-only mean |Δ| over the mask (the number comparable to the
blend validation's real range 10-20/255):

| Template | mean |Δ| (text-only) | mask frac |
|---|---|---|
| dreamstime_b | 18.17 / 5.74* | 0.013-0.014 |
| dreamstime_z | 13.28 / 10.36 | 0.29 |
| depositphotos | 11.89 / 11.04 | 0.118 |

\* 5.74 is on a bright photo (mean lum 175) — the same alpha gives a
smaller |Δ| on bright photos; physics, not a bug. The overall
mean|Δ| including the footer bar is higher (the bar is opaque and
replaces the photo — correct behaviour).

The /z/ mask frac (0.29) is high because the /z/ pattern IS dense
(tiled swirls + text + lattice + footer over the whole frame); the
mask follows the actual watermark pixels (tight), not a loose band.
The /b/ mask (0.013) is letter-tight.

## Limits

- The /b/ template is ASSEMBLED (not a direct average) — the font
  and swirl are real, but their composition is my reconstruction
  from the measured geometry (rise -14 deg, swirl at 72% along).
- The footer IDs are blurred averages (each real comp has a
  different ID); the generator pastes the template's blurred ID
  text. The constant parts (site name, logo) are crisp.
- Shutterstock and 123RF have NO template — v19 training covers
  Dreamstime (both styles) + Depositphotos only.
