# real-watermark-dataset v2 — tight letter-level masks

**Built:** 21 Nov 2026. **Source:** `real-watermark-dataset/` (v1, 339 images,
309 train / 30 eval). v1 is untouched; v2 is a new directory.

## What changed

| | v1 (loose region masks) | v2 |
|---|---|---|
| Overall mean mask_frac | 0.2320 | **0.2228** |
| 123RF (21) | 0.2877 | 0.2496 |
| Depositphotos (55) | 0.3134 | 0.2972 |
| Dreamstime (221) | 0.1916 | 0.1879 |
| Shutterstock (42) | 0.3101 | 0.2952 |

Methods (per-image `method` field in manifest.json):

| method | count | meaning |
|---|---|---|
| `dog_tight` | 18 | tight DoG mask, accepted by the gate AND by visual review |
| `dog_tight_hand_box` | 1 | dense test image, hand-anchored wordmark strip |
| `loose_fallback` | 320 | v1 loose mask kept (gate rejected, or demoted after review) |

11 images were demoted from `dog_tight` to `loose_fallback` after visual
review (flagged `demoted_after_review: true`, reason in `demote_reason`,
rejected frac kept in `tight_frac_rejected`).

## Method

Signal: **|DoG| (difference of Gaussians) on the min-channel** (whiteness),
sigma 1.0 vs 3.0, threshold 6. The band-pass responds to ~2–4px strokes
(watermark letters) and suppresses broad bright areas. Both signs are used:
bright text on dark photos AND gray text on white backgrounds. Restricted
to the v1 loose band (body only). Morphology: closing 3×3, component size
filter ≥10px, dilate 1px. **Footer bars are kept as-is** from v1 (the whole
bar IS watermark — Dreamstime/Shutterstock/Depositphotos; 123RF has no
footer).

Quality gate (per image): `texture` = fraction of OUT-OF-BAND pixels with
|DoG| > 6 (photo thin-edge density). Tight mask accepted only if
`texture < 0.06` AND in-band |DoG| frac > 0.003. Otherwise loose fallback.

**Dense test image** (`dreamstime_103752677`, Lago Antorno): hand-anchored
rotated strip along the wordmark centerline (205,282)→(545,264), ±20px,
plus a swirl-logo box, DoG threshold 4, no closing/dilation. Tight frac
**0.0722** (v1 0.2034). Verified visually: covers ~60–70% of the letter
strokes plus the swirl; the end letters ("dr", "me") are fainter and only
partly covered.

## Honest verdict (visual review of all 30 tight masks)

- **Shutterstock (5 tight): GOOD.** 4 are correct-empty bodies (the v1 bands
  marked text that is not there — smooth gradients/textures); 1 (dark velvet)
  is uncertain — red follows the folds, may be faint text or false positives.
- **123RF (3 tight kept): PARTIAL-GOOD.** Night-sky images: camera logos
  outlined well, moon crescent is a false positive. Damask pattern: logos
  partial, pattern noise present. 2 demoted (petals / paper-cut edges).
- **Depositphotos (4 tight kept): PARTIAL-GOOD on smooth backgrounds.**
  Sky/sunset/fog images: the "depositphotos" text is caught. 5 demoted —
  flowers, cat face, grasshopper, rose leaves: subject edges dominate.
- **Dreamstime (7 tight kept incl. dense): PARTIAL.** The swirl logo is
  usually caught; the wordmark text on white backgrounds is mostly missed
  (faint gray on white, near the threshold), while subject edges (script
  text, objects, body parts) fire strongly. 4 demoted. Dense image: good.
- **Loose fallback (320):** unchanged v1 masks — the broad-band problem
  remains for 94% of the dataset.

## Limits — read before training v19

1. **v2 does NOT fix the training target.** Only 19/339 masks are tight;
   the model will still see mostly loose masks. The mean frac barely moved
   (0.232 → 0.223). Training on v2 as-is will likely still teach broad
   firing. The 19 tight masks are useful as a *diagnostic/eval* signal and
   as a small tight subset, not as a fixed training set.
2. **Automatic tight extraction hits a ceiling on real photos.** The
   watermark strokes are 1–3px, semi-transparent, and often fainter than
   the photo's own thin edges (fur, leaves, fabric, branches). Per-pixel
   contrast, whiteness, DoG, MSER, row profiles, and template matching were
   all tried — DoG was the best and it still fails on textured photos.
   The texture gate is imperfect: it measures out-of-band edges, but the
   subject's edges are usually *inside* the band.
3. **Some v1 bands are wrong.** Several Shutterstock/Depositphotos images
   have no visible diagonal text at all (the tight mask correctly shows an
   empty body). Some Dreamstime vectors have tiled small watermarks, not
   the single diagonal wordmark the v1 geometry assumes.
4. **The real fix for v19 is hand-labeling** (or a learned detector trained
   on the 19 tight + synthetic data). Tight masks for all 339 by hand is
   the reliable path; the DoG method can pre-fill candidates for a human
   to correct.

## Files

- `images/` — same 339 JPEGs as v1 (copied).
- `masks/` — 339 binary PNGs (0/255), same filenames/ids as v1.
- `manifest.json` — same 339 entries, split and sources preserved;
  updated `mask_frac`, plus `mask_frac_v1`, `method`, `texture`,
  `inband_dog_frac`, and demotion fields where applicable.
- `tighten_masks.py` (in `data-fix/`, not in this dir) — the builder.
- `validate_tight_masks.py` (in `data-fix/`, not in this dir) — 15 checks,
  all passing (counts, split, ids, binary masks, containment in v1,
  frac consistency, per-source report).
- `verify-v2/` (in `data-fix/`, NOT pushed to GitHub) — red overlays for
  31 images (19 tight + 12 fallback) + 8 contact sheets.
