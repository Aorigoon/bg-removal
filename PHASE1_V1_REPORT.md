# Phase 1 v1 Report — Video Logo Removal

Built overnight 18-19 Nov 2026. Status: **pipeline complete and verified
end to end on GPU; two training runs done; the model detects logos now
(IoU 0.135) but does not yet remove them cleanly — the v2 run exposed a
real architecture flaw (noisy mask corrupting the decoder), which is
fixed in the code; the confirming run (v3) is staged and blocked only on
Kaggle's weekly GPU quota (refreshes Sat 21 Nov 05:00 PKT).**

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

## Training run v2 (Kaggle GPU, Tesla T4) — COMPLETE

Kernel `zainislamicstudio/bg-removal-train-v1`, version 2.
Config: **1500 steps**, clip_len 8, 256px, batch 2, lr 2e-4, fixed losses
(BCE pos_weight 20, area-normalised hole loss). Same data as v1.

| Metric | v1 (200 steps) | v2 (1500 steps) |
|---|---|---|
| Total loss | 1.8134 → 1.1655 | 2.9729 → 1.571 |
| Mask loss | 1.573 → 1.082 | 1.6358 → 1.0107 |
| L1 (reconstruction) | 0.1967 → 0.0685 | 0.1967 → 0.086 |
| Hole loss (area-normalised) | — (diluted, ~0.0002) | 0.5491 → 0.2225 |
| Mask max confidence | ~0.25 | **0.998** |
| Time | 437s | 2192.7s (36.5 min), ~2.2s/step |

Eval (10 fresh clips, same seed as v1):

| Metric | v1 | v2 |
|---|---|---|
| PSNR | 22.07 | **18.4** (worse) |
| Mask IoU | 0.0 | **0.135** |
| Mask F1 | 0.0 | **0.23** |
| Mask IoU @0.3 | — | 0.078 |
| Flicker | 0.0035 | **0.0** |

### What v2 proved — and the new problem it exposed

The loss fix WORKED for detection: the head woke up (mask max 0.998,
IoU 0.0 → 0.135, F1 0.23). The sample sheets show red mask blobs on and
near the real logos.

But reconstruction got WORSE (PSNR 22.07 → 18.4), and the sample sheets
show why: the v2 output is desaturated grey blur, far worse than v1's
blurry-but-coloured output. Diagnosis (verified from the sheets + the
loss curves):

- The predicted mask OVER-predicts (mean 0.09 vs ~1% true logo pixels)
  and is noisy.
- v2 fed that raw noisy mask straight into the inpainting decoder.
  The decoder could no longer tell what was logo and what was content,
  so it hedged toward the mean colour everywhere → grey blur.
- In v1 the mask was ~0 everywhere, so the decoder ignored the mask
  input and just learned to copy (blurry but colour-correct).

**Architecture fix applied** (repo `video/models/video_logo_removal.py`,
mirrored in the v3 kernel): the decoder now gets a THRESHOLDED (>0.5)
+ DETACHED mask — it only trusts confident detections, and its
gradients never flow back into the detection head. Smoke test re-run
after the fix: PASSED (losses decrease, shapes correct).

## Training run v3 — STAGED, blocked on GPU quota

Kernel `zainislamicstudio/bg-removal-train-v3` (code in
`kaggle/kernel_train_v3.py`, staged in `~/workspace/kaggle-kernels/train-v3/`).
Fresh run (v2's decoder weights learned the corrupted behaviour):
3000 steps, lr 2e-4, pos_weight 10, mask weight 0.5, fixed architecture.
Expected ~2h on T4.

**BLOCKED: Kaggle's weekly GPU quota (30h) is exhausted** — the v3 push
was rejected with "Maximum weekly GPU quota of 30.00 hours reached."
Quota refreshes **Saturday 21 Nov 2026 05:00 PKT**. Run v3 then with:
`kaggle kernels push -p ~/workspace/kaggle-kernels/train-v3`
(The v1+v2 runs used ~1h; the rest of the 30h went to other projects.)

## Checkpoints

- v1 (200 steps, T4): `~/workspace/bg-removal-checkpoints/v1-checkpoint.pt`
  (256 MB) + Kaggle kernel output `zainislamicstudio/bg-removal-train-v1` v1.
  Pipeline proof only — does not remove logos (IoU 0.0).
- v2 (1500 steps, T4): `~/workspace/bg-removal-checkpoints/v2-checkpoint.pt`
  (256 MB) + same kernel's v2 output. Detection works (IoU 0.135) but
  reconstruction is corrupted (see above) — not a usable model either.
  Both checkpoints load into the repo model (verified on the VM).
- v3 checkpoint will be in `zainislamicstudio/bg-removal-train-v3` output
  after the quota refresh.

## Honest limits

1. **No usable model yet.** v1 predicts an empty mask (IoU 0.0); v2
   detects logos (IoU 0.135) but its reconstruction is desaturated grey
   blur (PSNR 18.4). The architecture fix (thresholded/detached decoder
   mask) directly targets the v2 failure; v3 (after the quota refresh)
   is the run that should produce the first genuinely working model.
2. **PSNR 18.4 is below "just copy the input".** See the v2 diagnosis
   above. Sharpness + colour come from the fixed architecture and more
   training, not from more steps of the broken one.
3. **Speed target (80-90 ms) not yet measured on GPU.** CPU is ~1000
   ms/frame (untrained, unoptimised). TensorRT/ONNX optimisation is a
   later step, after the model actually works.
4. **Provenance is a placeholder.** `shared/provenance.py` uses LSB
   steganography (fragile — any re-encode destroys it). A robust
   frequency-domain watermark is a v1.1 item.
5. **LogoDet-3K licence.** Research dataset; images were crawled from
   Google search. Commercial use of a model trained on it needs a
   licence review before launch (tracked in PLAN.md).
6. **Kaggle GPU quota exhausted.** 30h/week is used up (v1+v2 took ~1h;
   the rest went to other projects). Refreshes Sat 21 Nov 05:00 PKT.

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
3. **`/tmp` filled up (512 MB tmpfs).** The v2 checkpoint download died
   at 173/268 MB with "No space left on device". Fixed by moving
   checkpoints to `~/workspace/bg-removal-checkpoints/` (durable disk)
   and downloading only small files to /tmp.
4. **GPU quota exhausted.** The v3 push was rejected (30h/week reached).
   Nothing to fix — wait for the Saturday 05:00 PKT refresh.

## Next steps

1. **Saturday 21 Nov (after 05:00 PKT): run v3** — `kaggle kernels push
   -p ~/workspace/kaggle-kernels/train-v3` (3000 steps, fixed
   architecture, ~2h T4). Success bar: mask IoU > 0.3 AND PSNR > 25.
2. If v3's mask is still noisy: pretrain the detection head alone on
   LogoDet-3K boxes, then joint-train.
3. Longer run on Kaggle/Colab rotation; add LPIPS + real watermarked
   videos to eval.
4. ONNX/TensorRT export + GPU latency measurement (80-90 ms target).
5. Robust invisible watermark (replace LSB placeholder).
6. Then: image background removal (v2) with the same video-style
   architecture family.
