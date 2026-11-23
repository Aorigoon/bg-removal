# Diffusion LoRA training data — image + mask + caption triples

Built 2026-11-22 (Step 0 of the full training plan,
`../FULL_TRAINING_PLAN.md` §2.4). Serves both designs: image+caption
pairs train the Design A domain LoRA; masks serve the Design B
mask-conditioned inpainting LoRA.

## Status

- **Complete triples: 1000 / 1000**
- By source: {'p3m': 500, 'uns': 500}
- By mask type: {'sam_detail': 231, 'random': 500, 'sam': 266, 'random_fallback': 3}
- Images present: 1000, masks present: 1000, captions present: 1000

## Layout

- `images/` — original images, JPEG, max 512 px long side
  (`p3m_NNNN.jpg` = P3M-10k, `uns_NNNN.jpg` = Unsplash).
- `masks/` — one PNG per image (same basename, 0/255, same size).
- `captions.jsonl` — one JSON line per triple: file, source, caption
  (full image), region (mask-bbox crop caption for SAM masks; the full
  caption for random masks, whose crop is an arbitrary blob BLIP
  hallucinates on), mask_type, mask_frac.
- `mask_stats.jsonl` — mask type + area fraction per image.
- `jobs.json` — canonical interleaved order (p3m, uns, p3m, uns, ...)
  with the mask assignment. The assignment is balanced per source:
  250 SAM + 250 random for P3M and the same for Unsplash (see
  `scripts/06_rebalance.py`). The first 100 jobs are the smoke-test set:
  50 P3M + 50 Unsplash, 50 SAM + 50 random.
- `manifest.json` — all triples + summary counts (regenerate with
  `scripts/05_manifest.py`).
- `scripts/` — the prep pipeline (01 fetch, 02 random masks, 03 SAM
  masks, 04 BLIP captions, 05 this manifest builder, 06 one-off
  mask-assignment rebalance).
- `logs/` — run logs for each stage.

## Known issues

- **First-100 subset is mask-type-correlated by source:** the smoke set
  was built before the rebalance, so its 50 P3M jobs are all SAM and its
  50 Unsplash jobs are all random. The full 1,000 is balanced (250/250
  per source). Design A (image+caption only) is unaffected either way.
- **A few SAM masks cover a background region instead of the object:**
  e.g. `p3m_0020` masked the boat deck rather than the person (the
  largest-mask pick). These are still coherent, in-range inpainting
  regions with clean boundaries; spot-checks put the rate at ~1 in 5
  SAM masks at most.

## Sources and licences (all commercial, no user limit)

| Source | Licence | Role |
|---|---|---|
| P3M-10k train, HF `nobg/P3M-10K` (500) | MIT | Portraits |
| Unsplash, HF mirror `wtcherr/unsplash_10k` (500) | Unsplash Licence | Street + indoor scenes |
| SAM vit-b masks (our `agentic/sam_detect.py`) | Apache-2.0 (model) | Object masks |
| BLIP captions (`Salesforce/blip-image-captioning-base`) | BSD-3-Clause | Captions |

NOT used: DIS5K, SA-1B, LAION, COCO, DAVIS, klein-9B (per plan §2.4).

## Mask rules

- 50% SAM + Detail object masks (a real object: person, bag, chair...),
  50% random masks (brush strokes, rectangles, blobs).
- Every mask covers 5–40% of its image. SAM jobs where no candidate
  point yielded an in-range mask fell back to a random mask and are
  recorded as `random_fallback` in `mask_stats.jsonl`.

## Resume / extend

Every stage is resume-safe (skips finished work):

```
python3 scripts/01_fetch.py        # images (done)
python3 scripts/02_random_masks.py # random masks (done)
python3 scripts/03_sam_masks.py    # SAM masks (~40-50s/image, ~6h for 500)
python3 scripts/04_caption.py      # BLIP captions (watcher; exits when done)
python3 scripts/05_manifest.py     # rebuild this manifest + README
```
