# Real-Watermark Dataset (bg-removal data fix)

339 real watermarked stock comps with proposal masks, for adapting the
from-scratch logo-removal model to REAL watermarks. Built 20-21 Nov 2026.

## Contents

- `images/` — 339 watermarked comp images (JPEG, original sizes, re-encoded q85)
- `masks/` — 339 binary masks (PNG, same size as the image; 255 = watermark region)
- `manifest.json` — one entry per image: id, source, URL, size, split,
  mask_frac, proposal_confidence, notes

## Sources (339 total)

| source | n | watermark style |
|---|---|---|
| Dreamstime | 221 | one large diagonal wordmark (centred) + tiled swirl logos + blue footer bar |
| Depositphotos | 55 | tiled diagonal text rows + dark footer bar |
| Shutterstock | 42 | tiled diagonal text rows + white footer strip |
| 123RF | 21 | tiled grid of small "123RF" logos + camera icons |

Split: 309 train, 30 eval (eval images are held out — never train on them).

## How the masks were made (v5 — geometric)

Versions 1-4 tried to DETECT watermark strokes by brightness/texture
(bright-vs-blur, white top-hat, projection peaks + stroke candidates).
On a 75-image visual check only ~1 in 5 masks tracked the watermark:
watermark strokes are FAINT by design, so every brightness filter locked
onto bright photo content instead (balloon letters, sun flare, white fur,
stage lights, bright flowers). No brightness threshold can separate a
faint watermark from bright content.

v5 uses the GEOMETRY, which is fixed per source and verified visually:

- **Dreamstime:** the wordmark is one large diagonal wordmark CENTRED on
  the frame (verified on photos and on white-background graphics, where
  the wordmark is nearly invisible but still centred). Mask = fixed
  centred diagonal stripe (-30 degrees, half-width 3.5% of the diagonal
  span) + the full footer bar (bottom 6%).
- **Shutterstock / Depositphotos:** tiled diagonal text rows. Mask =
  filled bands at the 5 strongest projection-peak rows (peaks give the
  row positions; bands are FILLED, not intersected with stroke
  candidates, so bright content inside a band cannot hijack the mask)
  + footer strip.
- **123RF:** tiled grid. Mask = filled bands at the 4 strongest diagonal
  peaks + the 4 strongest horizontal row peaks + footer strip.

Test-12 visual check (incl. the 4 worst v3 failures): all 12 masks
correctly placed — Dreamstime stripes cover the wordmark on every image,
tiled bands track the text rows.

## KNOWN LIMITS (read before training)

1. **Masks are LOOSE REGION masks, not stroke masks.** They cover the
   watermark ROWS/BANDS plus the photo between the letters. Mean coverage
   ~0.20-0.25 of the frame vs true text ~0.05. Recall is high (the band
   almost always contains the watermark); precision is ~30-50%. The
   model learns WHERE real watermarks live — the signal v13-v16 never
   had — but the masks are not tight enough for pixel-exact IoU scoring.
   Score real progress on the DENSE test (frac>0.5) and visual legibility,
   not on mask IoU against these proposals.
2. **Dreamstime swirl logos are NOT masked.** The small tiled swirls
   (outside the centred stripe) are unmarked. The wordmark is the
   dominant watermark; swirls are a second-order gap.
3. **No clean counterparts.** These are watermarked images only — there
   is no clean version of any of them. Training uses them for DETECTION
   (mask prediction); the inpainting target comes from the realistic-
   blended synthetic pairs (see `realistic_blend.py`), not from these.
4. **Illustration share.** ~25% of the Shutterstock/123RF images are
   illustrations, vectors or patterns rather than photos (artefact of
   the aggregator pages they were discovered on). Content is still varied
   (landscapes, city, people, animals, objects, food).
5. **Dreamstime-heavy mix** (221/339). The other sources are smaller
   because their sitemaps/listings are bot-blocked.
6. **Licence.** These are stock-site comp/thumbnail images downloaded
   from public comp URLs for research/training use. They are NOT
   redistributable as a public dataset; the repo is private.

## Verification overlays

`data-fix/verify/` (on the build VM, not in git) holds one overlay PNG
per image (input + mask outline in red). The repo carries contact sheets
of the overlays under `data/real-watermark-dataset/verify-sheets/`
(25 per sheet) for a quick visual pass.

## Regenerating

`propose_masks.py --input dataset_input.tsv --out real-watermark-dataset
--verify verify --eval-count 30` (CPU, ~17 min for 339 images).
