# Colab — v4 training + full eval (current)

`bg_removal_v4_colab.ipynb` runs the v4 video logo-removal run on Google
Colab. v3 (Colab T4, 3000 steps) FAILED — PSNR 20.06 (bar >25), mask IoU
0.047 (bar >0.3): the detection head never fired on held-out clips. v4 is
the Phase 1 report's own contingency: detection-head pretraining first.

## What v4 does

1. GPU check + deps (imageio for the MP4 demo).
2. Downloads DAVIS 2017 trainval 480p (794 MB, ETH Zurich). Real
   LogoDet-3K crops come from an uploaded `/content/logodet3k_crops.zip`
   (prepared from the Kaggle data-kernel output) — the v3 direct
   download was too slow (~100MB of 3GB in 25 min), so it was dropped.
   Procedural-logo fallback if the zip is absent.
3. Phase A — detection pretraining: 1500 steps, mask loss only
   (BCE pos_weight 20 + Dice), decoder frozen. Val IoU logged every
   250 steps (healthy: > 0.2). Checkpoints every 500 steps.
4. Phase B — joint training: 3000 steps, lr 2e-4, pos_weight 20, mask
   weight 1.0, thresholded (>0.5) + detached decoder mask (v3's fix,
   kept). Starts from the Phase A weights. Checkpoints every 1000 steps.
5. FULL EVAL on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also @0.3),
   flicker, 5 contact sheets.
6. Demo video `demo_v4.mp4` (3 clips, watermarked | cleaned).
7. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
   then zips everything into `bg_removal_v4_outputs.zip` (includes the
   pretrain checkpoint).

Expected runtime: ~10 min setup + ~20 min Phase A + ~40 min Phase B +
~10 min eval/demo ≈ 80 min on a T4 (v3 ran 3000 steps in 39.7 min).

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU. Upload `logodet3k_crops.zip`
to `/content/` via the Files panel, then Runtime > Run all.
No secrets needed — the notebook contains no tokens or keys.

## Rebuilding

`build_notebook_v4.py` regenerates the notebook from the Kaggle v3 kernel
(`~/workspace/kaggle-kernels/train-v3/kernel_train_v3.py`) plus the repo
SSIM code, reusing the v3 builder's cells where unchanged. Run it, then
re-push. It validates (nbformat), compile-checks every code cell, and
scans for secrets / `/kaggle/` paths / the dead LogoDet-3K direct URL.

---

# Colab — v3 training + full eval (superseded by v4)

`bg_removal_v3_colab.ipynb` runs the v3 video logo-removal run on Google
Colab (Kaggle's weekly GPU quota was exhausted, so v3 moved to Colab).

## What it does

1. GPU check + deps (imageio for the MP4 demo).
2. Downloads DAVIS 2017 trainval 480p (794 MB, ETH Zurich) and LogoDet-3K
   (2.87 GB, official server, 25-min cap with procedural-logo fallback).
3. Trains v3 from scratch: 3000 steps, lr 2e-4, pos_weight 10, mask
   weight 0.5, fixed architecture (thresholded + detached decoder mask).
   Intermediate checkpoints every 1000 steps; re-running the training
   cell resumes from the latest one.
4. FULL EVAL on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also @0.3),
   flicker, 5 contact sheets.
5. Demo video `demo_v3.mp4` (3 clips, watermarked | cleaned).
6. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
   then zips everything into `bg_removal_v3_outputs.zip`.

Expected runtime: ~15 min setup + ~2 h training (T4) + ~10 min eval/demo.

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU, then Runtime > Run all.
No secrets needed — the notebook contains no tokens or keys.

## Rebuilding

`build_notebook.py` regenerates the notebook from the Kaggle v3 kernel
(`~/workspace/kaggle-kernels/train-v3/kernel_train_v3.py`) plus the repo
SSIM code. Run it, then re-push. It validates (nbformat), compile-checks
every code cell, and scans for secrets / `/kaggle/` paths.
