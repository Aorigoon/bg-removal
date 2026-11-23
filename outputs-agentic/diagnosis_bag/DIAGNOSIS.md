# Diagnosis: 05 bag removal — why the arm is damaged

Date: 2026-11-22. Image: `test-images/05_person_street.jpg` (816x1024),
click (300, 530) on the black handbag. Re-ran SAM vit-b on this VM;
numbers in `numbers.json`, mask in `mask_raw.png`, overlay in
`overlay.png`, zoomed crop in `crop_original_vs_v2.png`.

## Verdict: (b) — the mask is bag-only; the MI-GAN fill is the damage

The mask is NOT too big. The fill cannot reconstruct anatomy, and the
strap was never masked at all. Two separate failures:

### 1. Mask: bag body only, hand and strap outside it

- Used mask (SAM best-scored candidate + hole fill): area 12,285 px,
  bbox x[263,371] y[424,608] — the bag body, nothing else.
- Hand box (x[220,295] y[450,510], the visible hand holding the bag):
  only **5.3%** inside the mask. The hand is essentially outside.
- Forearm box (x[260,360] y[380,480]): **19.4%** inside — the mask's
  left edge nibbles the forearm where the bag overlaps it, but the arm
  is not swallowed by the mask.
- Strap (12 sample points, shoulder ring y=350 down to bag top y=465):
  only **4/12** inside the mask. The upper strap + gold rings were
  never removed, so the strap dangles in the filled result.
- No SAM candidate covers the strap: candidate 0 (largest, 25,917 px)
  leaked into the shopfront (46 components, bbox y[5,706]) and was
  correctly rejected by `_is_clean`; candidate 1 (14,450 px) also has
  only 4/12 strap points; candidate 2 (12,200 px, score 0.864) is the
  clean bag body that was used.

### 2. Fill: MI-GAN paints background texture where the arm should be

- Ring just outside the hole (5–15 px out): mean diff vs original
  **2.9** — the fill did not damage surrounding pixels (the 3 px
  dilation band accounts for it; MI-GAN hard-cuts at the hole edge).
- Hole interior mean diff **57.1** — the bag is really gone.
- Hole gradient energy: filled **106.1** vs original bag **76.1** —
  the fill is NOT a flat smear; it has texture, but it is the WRONG
  texture. Seen by eye in `crop_original_vs_v2.png` (right half):
  MI-GAN filled the hole with shopfront/pavement mush — a grey blob
  with a pinkish patch at the top — instead of reconstructing the
  navy jacket side, the bent left arm and the relaxed hand. MI-GAN is
  a Places2 background inpainter; it has no notion of a person or
  posture, so behind an object that overlaps a body it can only ever
  paint background.

## What fixes it

- **Mask side:** the strap needs a second click (or a mask that
  includes the strap) — a single bag click never covers it. Not this
  agent's scope; the coordinator owns the click strategy.
- **Fill side:** only a model that understands posture can rebuild
  the arm — that is the FLUX.2-klein-4B diffusion fill (Colab
  notebook: `finetune/flux_fill_bag_demo.ipynb`). The Telea/MI-GAN
  fallback in `fill.py` (`fill_hole_verified`) can only pick the
  less-bad background fill; it cannot invent an arm.
