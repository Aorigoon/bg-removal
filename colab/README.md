# Colab — v3 training + full eval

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
