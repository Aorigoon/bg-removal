# Real Watermark Dataset v3 — TIGHT masks on REAL images

**Built:** 21 Nov 2026. **Train images:** 308 (train split only).
**Builder:** `data-fix/build_v3.py` (run with `~/workspace/tightmask-venv/bin/python`).
**Validator:** `data-fix/validate_v3.py` — 16/16 checks passed.

## Why v3

v19/v20 proved template-synthetic data works at 256px but the model still
fails the real dense test at 512px (v20 letter coverage @512 = 0.066,
worse than v19's 0.158). The real train images are the only data with the
TRUE watermark appearance, but they were NOT trained on (REAL_BATCH_FRAC
0.0 in v19/v20) because their v1 masks are LOOSE bands that taught broad
firing (v17/v18). v3 puts TIGHT masks on the real images by aligning each
source's extracted template to the image's actual watermark. v21 will
train on real images with these tight masks.

## No test leakage

- The dense test image `dreamstime_103752677` is **EXCLUDED** from v3
  (no image, no mask). It is in the v1 train split, but the dense test
  must stay held-out. (v17/v18 already weakly contaminated it by training
  on real clips that included it with a loose mask; v21 must not repeat
  this.)
- The 30 v1 eval images are also excluded (train only).
- The exclusion is asserted in code (`build_v3.py` and `validate_v3.py`).
- Final count: 309 v1 train − 1 dense test = **308**.

## Method (per source)

| Source | Style | n | Method | Template |
|---|---|---|---|---|
| Dreamstime | /b/ (big wordmark) | 10 | hand-placed (see below) | dreamstime_b |
| Dreamstime | /z/ (tiled) | 190 | FFT phase alignment | dreamstime_z |
| Depositphotos | tiled | 50 | FFT phase alignment | depositphotos |
| Shutterstock | — | 39 | v1 loose mask kept | none |
| 123RF | — | 19 | v1 loose mask kept | none |

**Tiled (/z/ + Depositphotos):** the template is resized to the image,
then cross-correlated with the image's DoG signal (min-channel,
σ1 vs σ3) via FFT; the peak shift is the tile phase and the template
body is rolled to it. Only the body rolls — the footer stays. The mask
is template alpha > 0.02, 1px-dilated, binary 0/255. Validated visually
on 13 /z/ + 8 DP overlays (incl. the lowest-prominence images): the red
mask tracks the swirls + text in every case. Gate: prominence < 1.0 →
loose fallback. **No image tripped the gate** (batch minimum prominence
was 1.82 for /z/, 2.33 for DP). Prominence is recorded per image in the
manifest (`prominence` field) for reference.

**/b/ (big wordmark, 10 images):** HAND-PLACED. The automatic correlation
search FAILED for /b/ (the single sprite's correlation locks onto photo
content, not the faint wordmark), and the naive stripe-centroid placement
is off by up to 80px (the wordmark sits BELOW the stripe centroid). Each
template was placed at the wordmark's visually measured centre/scale
(measured by the builder from contrast-enhanced images; see the
`B_HAND` table in `build_v3.py`). The template's text centre (153.5,
123) is the anchor. One image, `dreamstime_229867419` (white worksheet),
has a wordmark that is not visible even when enhanced — it was placed at
the stripe centroid + mean offset with the mean scale and is flagged
`hand_placed_estimated` in the manifest. All 10 /b/ overlays were
reviewed by eye: 9/10 the red text covers the grey wordmark, 1/10
unverified (the estimated one).

**Shutterstock + 123RF:** no template exists (extraction failed), so the
v1 loose mask is kept and marked `no_template_loose`. No fake tight mask.

**Footer bars:** the v1 footer mask is kept for all sources except 123RF
(no footer) — the footer is opaque, so the whole bar is watermark.

**Images:** the v3 images are byte-identical copies of the v1 images.
They are NOT pushed to GitHub (they already live in
`data/real-watermark-dataset/images/`); load them from there or from the
v1 Kaggle dataset and pair them with the v3 masks by id.

## Mean mask frac (v1 → v3)

| Source / style | n | v1 frac | v3 frac | Note |
|---|---|---|---|---|
| Dreamstime /b/ | 10 | 0.1874 | 0.0729 | much tighter (wordmark only) |
| Dreamstime /z/ | 190 | 0.1918 | 0.2388 | denser — correctly covers the full tiled pattern (v1's stripe missed most tiles) |
| Depositphotos | 50 | 0.3109 | 0.1154 | much tighter (text rows only) |
| Shutterstock | 39 | 0.3120 | 0.3120 | loose kept (no template) |
| 123RF | 19 | 0.2874 | 0.2874 | loose kept (no template) |
| **Overall** | **308** | **~0.2320** | **0.2256** | |

## Per-image manifest fields

Every manifest entry carries the v1 fields plus: `mask_frac` (v3),
`mask_frac_v1`, `source`, `style` (`b` / `z` / `all`), `method`
(`template_phase_aligned` / `template_hand_placed` /
`hand_placed_estimated` / `no_template_loose` / `loose_fallback`),
`template`, and for phase-aligned images `phase_shift` [dy, dx] and
`prominence`; for hand-placed images `placement` {cx, cy, scale}.

## Known limits

1. The /z/ template is a 137-image average: the tile pattern is real,
   but individual tiles vary slightly per image (the template is the
   average tile). The 1px dilation absorbs small mismatches.
2. The /b/ template is a reconstruction (font + swirl from /z/, assembled
   at the measured geometry) — the strokes are real, the composition is
   measured, not extracted whole. One /b/ placement is estimated, not
   measured (see above).
3. Shutterstock (39) + 123RF (19) still have LOOSE masks. v21 should
   either exclude them or weight them down — do not treat them as tight.
4. The dense test image is excluded from v3, but v17/v18 already trained
   on it with a loose mask, so the dense test was weakly contaminated
   before v3 existed. v21 must not re-contaminate it.
5. The tiled alignment was validated on 21 overlays + 7 prototype
   images; the remaining ~220 phase-aligned images were not individually
   eyeballed. The prominence distribution (min 1.82) and the spot checks
   suggest the alignment is robust, but a bad phase on a few images
   cannot be ruled out. The contact sheets under `verify-sheets-v3/`
   (and the per-image overlays in `data-fix/verify-v3/overlays/`, local
   only) are the review record.

## Validation contact sheets

`verify-sheets-v3/sheet_b.jpg` (10 /b/), `sheet_z.jpg` (13 /z/),
`sheet_dp.jpg` (8 DP) — overlays with the tight mask in red. The
per-image overlays for all 308 images live in
`data-fix/verify-v3/overlays/` (local only, not pushed).
