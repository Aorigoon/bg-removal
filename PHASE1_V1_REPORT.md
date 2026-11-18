# Phase 1 v1 Report — Video Logo Removal

Built overnight 18-19 Nov 2026. Status: **pipeline complete and verified
end to end on GPU; model trains but needs a longer run to actually remove
logos** (see "Honest limits").

## What was built

A from-scratch video logo-removal model (no pretrained backbones, no
third-party weights) plus the full data pipeline. Everything is in this
repo; Kaggle kernels are self-contained mirrors of the repo modules.

### Model — `video/models/video_logo_removal.py`

| Item | Value |
|---|---|
| Parameters | **22.33M** (target 22-30M) |
| Architecture | Encoder (4 stages, residual blocks) + ConvGRU temporal memory at the bottleneck + logo detection head (FPN-lite) + LaMa-style FFC inpainting decoder |
| Input | Video frames, one at a time, hidden state carried across frames |
| Single images | Yes — `forward_image()` runs with a zero hidden state |
| Detection head | Shared with the image logo model via `shared/logo_detection.py` |
| Speed (untrained) | 1000 ms/frame on VM CPU @256px; GPU speed TBD after optimisation |

### Data pipeline — `video/data/`

| Source | Status | Numbers |
|---|---|---|
| LogoDet-3K (Kaggle `lyly99/logodet3k`) | ✅ loaded | 158,654 XML files found; 4,071 images scanned; **3,000 logo crops saved**; 1,945 boxes skipped (too small/too big) |
| Procedural logos (`synth_logos.py`) | ✅ generated | **300** transparent logos (text watermarks, geometric marks, TV channel bugs) |
| DAVIS 2017 (Kaggle `lennelenne/davis2017`) | ✅ loaded | **90 videos** (full trainval set, 480p) |
| Total logo bank | ✅ | **3,300 logos** |
| Sample clips | ✅ verified by eye | **30 clips** (16 frames, 256px), 1-2 logos each, static + moving (linear/bounce/wander), opacity 0.3-1.0 |

The generator overlays logos on clean clips and returns
(watermarked, clean, mask) triples. Training generates pairs on the fly,
so every step sees fresh placements — effectively unlimited data from
the 90 videos + 3,300 logos.

Sample clips + contact sheets: Kaggle kernel output
`zainislamicstudio/bg-removal-data-v1` (v2 run). Two sheets were
visually verified: logos and masks align and move correctly across
frames (DAVIS "cows" and "kite-surf" clips).

### Smoke test — `video/smoke_test.py` (VM CPU, no external data)

- Param count: 22.33M ✅
- 3 training steps @128px: total loss 1.8184 → 1.5387 → 1.4301 (decreasing) ✅
- Forward-only @256px × 5 frames: 5.0s ✅
- Single-image mode: works ✅
- Samples saved and visually checked ✅

## Training run v1 (Kaggle GPU, Tesla T4)

Kernel `zainislamicstudio/bg-removal-train-v1`, version 1.
Config: 200 steps, clip_len 8, 256px, batch 2, lr 2e-4, on-the-fly data
(1500 LogoDet-3K crops + 200 synth logos + 90 DAVIS videos).

| Metric | Start | End (step 200) |
|---|---|---|
| Total loss | 1.8134 | 1.1655 |
| Mask loss | 1.573 | 1.082 |
| L1 (reconstruction) | 0.1967 | 0.0685 |
| Temporal loss | 0.0845 | 0.0293 |
| Time | — | 437s (7.3 min), ~2.2s/step |

Eval (10 fresh clips): **PSNR 22.07, mask IoU 0.0, mask F1 0.0,
flicker 0.0035.**

### The IoU 0.0 diagnosis (verified, not a guess)

The sample sheets show the model output is a blurry copy of the scene
with the logos still visible, and the predicted mask is empty everywhere.
The mask loss plateaued at ~1.08, which is exactly the value of the lazy
optimum "predict 0 everywhere" (BCE ~0.06 + Dice 1.0 for a ~1%-positive
target). The detection head converged to predicting nothing because
plain BCE barely punishes missing a tiny logo.

Fix applied (repo `video/train.py` + kernel v2):
- BCE with **pos_weight 20** — missing a logo pixel now costs 20x.
  Verified numerically: lazy model mask loss 2.437 vs 0.323 for a model
  that finds the logo (was 1.06 vs ~1.0 before — no incentive).
- Hole loss **normalised by mask area** (was diluted ~100x by averaging
  over the whole frame).

## Training run v2 (in progress at time of writing)

Kernel `zainislamicstudio/bg-removal-train-v1`, version 2.
Same config, **1500 steps**, fixed losses, mask-mean/max logging, and
IoU/F1 also reported at threshold 0.3. Expected ~1 hour on T4.
Results to be appended here when it completes.

## Checkpoints

- v1 (200 steps, T4): `/tmp/ktrain1/checkpoint.pt` on the VM (256 MB,
  model + optimizer) and in the Kaggle kernel output
  `zainislamicstudio/bg-removal-train-v1` v1.
  NOTE: v1 does not remove logos (IoU 0.0) — it is a pipeline proof,
  not a usable model.
- v2 checkpoint will be in the same kernel's v2 output.

## Honest limits

1. **The v1 model does not remove logos yet.** After 200 steps it
   reconstructs the scene (blurry) and predicts an empty mask. The loss
   fix + longer run (v2) directly targets this; if v2 still shows
   IoU ~0, the next step is a detection-head pretraining phase on
   LogoDet-3K boxes before joint training.
2. **PSNR 22.07 is below "just copy the input".** The model blurs the
   background after only 200 steps. Sharpness comes with training time.
3. **Speed target (80-90 ms) not yet measured on GPU.** CPU is 1000
   ms/frame (untrained, unoptimised). TensorRT/ONNX optimisation is a
   later step, after the model actually works.
4. **Provenance is a placeholder.** `shared/provenance.py` uses LSB
   steganography (fragile — any re-encode destroys it). A robust
   frequency-domain watermark is a v1.1 item.
5. **LogoDet-3K licence.** Research dataset; images were crawled from
   Google search. Commercial use of a model trained on it needs a
   licence review before launch (tracked in PLAN.md).
6. **Kaggle GPU quota.** The v1 run used ~12 min of T4. Quota was ~1.8h
   on 17 Nov and refreshes Sat 21 Nov 05:00 PKT. Longer runs must be
   budgeted against the weekly 30h.

## What failed along the way (recorded honestly)

1. **Data kernel v1 crashed in 2 seconds.** Script kernels pushed via
   the API mount datasets at `/kaggle/input/datasets/<owner>/<slug>/`,
   not `/kaggle/input/<slug>/`. The code assumed the notebook layout,
   found 0 videos, and crashed on `rng.choice([])`. Fixed with a
   layout-searching helper (`video/data/paths.py`, mirrored in both
   kernels). v2 completed fully.
2. **`kaggle kernels output` is slow for thousands of files** (per-file
   downloads, ~1-2s each). Solved by calling the Python API with a
   `file_pattern` regex to fetch only the files needed.

## Next steps

1. Collect v2 results (1500 steps, fixed losses). If mask IoU > 0.3,
   the model is learning detection — continue to a full run
   (5-10k steps, ~4-8h T4, split across sessions).
2. If v2 IoU is still ~0: pretrain the detection head alone on
   LogoDet-3K boxes, then joint-train.
3. Longer run on Kaggle/Colab rotation; add LPIPS + real watermarked
   videos to eval.
4. ONNX/TensorRT export + GPU latency measurement (80-90 ms target).
5. Robust invisible watermark (replace LSB placeholder).
6. Then: image background removal (v2) with the same video-style
   architecture family.
