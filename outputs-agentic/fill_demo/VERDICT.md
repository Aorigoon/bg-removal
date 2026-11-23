# Demo verdict: fill_hole_verified on the 05 bag removal

Date: 2026-11-22. Demo: `agentic/demo_fill.py`, click (300, 530).

## Verdict: SAME as the old MI-GAN result — the fallback did NOT visibly help here

`filled_verified.png` is **pixel-identical** to the old
`05_remove_bag_v2/removed_filled.png` (max diff 0). The middle and
right panels of `compare_crop.png` are the same image: the same grey
shopfront smear where the arm should be, the same pinkish patch, the
same dangling strap.

## Why

The checker passed MI-GAN on the first try, so no retry happened:

- ring_damage **0.0** (MI-GAN hard-cuts at the hole edge; it never
  touches outside pixels),
- flat_ratio **1.747** (the fill is textured, not flat — it is the
  WRONG texture, background instead of an arm, which no pixel
  statistic can tell),
- seam **0.0**, penalty **0.0**, ok **true**.

The Fill Checker guards against *mechanical* damage — leaked pixels
outside the hole, flat smears, hard seams. It cannot judge *semantic*
wrongness: a fill that paints convincing shopfront where a person's
arm belongs passes every pixel test. That is exactly this case, and
it is why the diffusion fill (Colab notebook
`finetune/flux_fill_bag_demo.ipynb`) is the real fix for Zain's
complaint, not the checker.

## Timings (this VM, CPU)

- SAM detect (embed + predict): 68.1 s
- Verified fill (MI-GAN, 1 attempt): 4.0 s
