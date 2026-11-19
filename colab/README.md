# Colab — v9 rebalanced detection-head-only fine-tune from v7 (current, DRIVE-FIRST)

`bg_removal_v9_colab.ipynb` fine-tunes the v7 final checkpoint
(`checkpoint_v7.pt`, restored from Drive `MyDrive/bg-removal-v7/`)
on Google Colab — NOT from v8 (v8's head is corrupted by over-firing).
v7 under-fired on faint real watermarks (mask 0.1–0.5 over the wordmark
strokes, frac>0.5 just 3.35% on the dense Dreamstime test), so only
0–20% of the diagonal wordmark was removed. v8 (BCE pos_weight 50 +
amplitude penalty) overshot the other way: the mask fires ~0.47 mean
EVERYWHERE (frac>0.1 = 1.0 on every real image), synthetic IoU collapsed
to 0.060, PSNR fell to 28.48, and the dense wordmark is still readable.
The decoder is PROVEN good (its raw generated frame has the wordmark
GONE), so v9 rebalances ONLY the detection head to land in the middle —
strong on watermark strokes, silent elsewhere. DRIVE-FIRST as always:
Drive is mounted before any training, and every checkpoint is copied to
Drive (`MyDrive/bg-removal-v9/`) immediately after creation. The
notebook fails fast if Drive is not mounted (cell 1 needs the phone tap
on the OAuth prompt). Resume logic restores the latest checkpoint from
Drive if the local copy is gone.

## What v9 does

1. GPU check + **Drive mount + assert** (`DRIVE_OK` line, writable-probe).
   stdout/stderr are tee'd to `training_log.txt` in the Drive v9 folder
   from the config cell on (the standalone script tees from main()), so
   a failed run can be diagnosed from the log alone.
2. Downloads DAVIS 2017 trainval 480p (794 MB). Real LogoDet-3K crops
   from an uploaded `/content/logodet3k_crops.zip` (FULL 1500 crops).
   Procedural fallback if the zip is absent.
3. **Detection head ONLY trains** — encoder + ConvGRU + decoder frozen
   (0.47M trainable / 21.86M frozen). Mask-only loss, REBALANCED: BCE
   pos_weight 10 (down from v8's 50) + Dice x2 + amplitude penalty x1
   (kept) + NEW false-positive penalty x2 = mean(mask^2) over
   GT-negative pixels (punishes firing where there is no logo — the key
   new term that fixes v8's over-firing). No reconstruction loss —
   VGG16 is NOT loaded (saves the 528 MB download).
4. **Mix:** 50% tiled faint watermarks (opacity 0.05–0.20, weighted to
   the faintest, rotation −30..−45°), 20% pasted logos, 30% CLEAN
   frames as hard negatives (mask target all zeros — up from v8's 20%).
5. **Single-frame emphasis kept from v7/v8:** clip_len randomized per
   batch, 70% 1-frame (still images, hidden=None) and 30% 8-frame
   clips, half of the 8-frame batches STATIC (one frame repeated 8x,
   logo still) so detection must work from appearance alone.
6. Fine-tune: 2500 steps, lr 5e-5. Checkpoints every 500 steps, each
   copied to Drive.
7. FULL EVAL (a) on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also
   @0.3), flicker, 5 contact sheets. Eval JSONs + sheets copied to Drive.
   (A clean clip with no false positives scores IoU 1.0 — empty/empty
   is perfect agreement.)
8. FULL EVAL (b) — REAL-IMAGE acceptance test: the 3 Shutterstock comps
   (Lake Fusine, Chicago skyline, Perth night skyline) at 256 AND 512
   PLUS the dense Dreamstime image (Lago Antorno 103752677) at 512;
   input/output/mask/compare saved to `output/real-test/` AND Drive
   `bg-removal-v9/real-test/`. Acceptance bar: dense frac>0.5 >= 0.10
   AND real mask_mean <= 0.30 (v8 was ~0.47 — the guard against
   over-firing) AND the wordmark visually illegible in the compare image.
9. Demo video `demo_v9.mp4` (3 clips, watermarked | cleaned), copied
   to Drive.
10. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
    printing the v8 baseline (PSNR 28.48, SSIM 0.951, IoU 0.060,
    F1 0.089) and the real-image results, then zips everything into
    `bg_removal_v9_outputs.zip` (also copied to Drive).

Expected runtime: ~10 min setup + ~15–20 min fine-tune + ~10 min
eval/demo ≈ 30–40 min on a T4.

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU. Upload `logodet3k_crops.zip`
(29.6 MB, 1500 crops) to `/content/` via the Files panel, then
Runtime > Run all. **Cell 1 mounts Drive — approve the OAuth prompt
on the phone (Yes + number) or the run fails fast by design.**
The v7 source checkpoint must be in Drive `MyDrive/bg-removal-v7/`
(it is — 1.6 GB from the v7 run). No secrets needed — the
notebook contains no tokens or keys.

`v9_train.py` is the standalone fine-tune script (same recipe as the
notebook, for re-runs): `%run v9_train.py` in a Colab runtime with a
T4. It also mounts Drive first.

## Rebuilding

`build_notebook_v9.py` regenerates the notebook from the v8 notebook
with asserted string replacements (fails loudly if any anchor drifts);
the model/generator/loss cells are sliced verbatim from `v9_train.py`,
so the two cannot drift apart. `build_v9_train.py` regenerates
`v9_train.py` from `v8_train.py` the same way. Run, verify (nbformat +
compile + secret scan + CPU smoke test), then re-push.

## Kaggle CPU kernel (v9, overnight run)

`kaggle_train_v9.py` is the same v9 recipe as a Kaggle CPU kernel —
no Drive, no mounts, no permission taps, so it can run unattended
overnight. Colab GPU is limited on all 3 accounts and Kaggle GPU is
0h; Kaggle CPU needs no quota and the 12h session fits the ~3.5h run.

- Outputs to `/kaggle/working/v9/` (checkpoints every 500 steps +
  final `checkpoint_v9.pt` + eval + real-test + `training_log.txt` +
  zip) — downloadable from the kernel's Output tab. stdout/stderr are
  tee'd to `training_log.txt` from the start of main(), so a failed
  run can be diagnosed from the CLI via `kaggle kernels output`.
- v7 checkpoint from the Kaggle input dataset
  `zainislamicstudio/checkpoint-v7`
  (`/kaggle/input/checkpoint-v7/checkpoint_v7.pt`, 124.8 MB, verified:
  step 3000, loads cleanly into the model with 0 missing/unexpected
  keys). Fail-fast if missing or under 100 MB. NO Drive link, NO
  gdown (Zain's rule: no public Drive links for Kaggle runs).
- Crops from `zainislamicstudio/logodet3k-crops` — 1500 loose PNGs
  (a `logodet3k_crops.zip` there is also accepted and extracted).
- DAVIS from `lennelenne/davis2017` (extracted frames,
  `DAVIS/JPEGImages/480p/<video>/*.jpg`; a zip is also accepted).
- Same recipe (2500 steps, head-only, same loss/mix), same eval +
  real-image acceptance (3 Shutterstock + dense Dreamstime at 512),
  same acceptance bar. `DEVICE=cpu`, no GPU assert anywhere.

Push (from `~/workspace/bg-removal-colab/`, after the datasets exist):
`kaggle kernels push` — the kernel is `zainislamicstudio/bg-removal-v9-cpu`
(see `kernel-metadata.json`). Do NOT push a kernel from a subagent.

`kaggle_train_v9_tpu.py` is the same script adapted for Kaggle TPU
(torch_xla: `xm.xla_device()`, `xm.optimizer_step`, `xm.mark_step`,
`xm.save`, CPU-side checkpoint loads) — UNTESTED, for a later run,
not tonight. Batches are built on the fly by `make_batch` (no torch
DataLoader), so `parallel_loader` has nothing to wrap and is
deliberately unused. The earlier TPU smoke test failed with
non-finite loss — run a short 10-step TPU test first.

`build_kaggle_v9.py` regenerates both Kaggle scripts + the metadata
from `v9_train.py` with asserted replacements. `smoke_kaggle_v9.py`
is the CPU smoke test (37 checks: paths, setup_data layouts,
checkpoint fail-fast, tee, source hygiene, loss, metadata).

---

# Colab — v8 detection-head-only fine-tune from v7 (superseded by v9)

`bg_removal_v8_colab.ipynb` fine-tunes the v7 final checkpoint
(`checkpoint_v7.pt`, restored from Drive `MyDrive/bg-removal-v7/`)
on Google Colab. v7 (PSNR 35.25, SSIM 0.979 on synthetic eval) fixed
detection on Shutterstock comps (Fusine frac>0.5 0.0533, up 10x from
v6) and kept the rest of the image pixel-perfect — but on the dense
Dreamstime test (Lago Antorno 103752677) it removed only 0-20% of the
diagonal wordmark: the mask fired only 0.1-0.5 over the text strokes
(frac>0.5 just 3.35%), so the composite blended the watermarked input
back in. The sharpening test proved the decoder is NOT the bottleneck
— the raw generated frame has the wordmark GONE — so v8 retrains only
the detection head. DRIVE-FIRST as always: Drive is mounted before any
training, and every checkpoint is copied to Drive
(`MyDrive/bg-removal-v8/`) immediately after creation. The notebook
fails fast if Drive is not mounted (cell 1 needs the phone tap on the
OAuth prompt). Resume logic restores the latest checkpoint from Drive
if the local copy is gone.

## What v8 does

1. GPU check + **Drive mount + assert** (`DRIVE_OK` line, writable-probe).
2. Downloads DAVIS 2017 trainval 480p (794 MB). Real LogoDet-3K crops
   from an uploaded `/content/logodet3k_crops.zip` (FULL 1500 crops).
   Procedural fallback if the zip is absent.
3. **Detection head ONLY trains** — encoder + ConvGRU + decoder frozen
   (0.47M trainable / 21.86M frozen). Mask-only loss: BCE pos_weight 50
   + Dice x2 + amplitude penalty mean((1-mask)^2) over GT-positive
   pixels (punishes hedged ~0.3 predictions). No reconstruction loss —
   VGG16 is NOT loaded (saves the 528 MB download).
4. **Faint-heavy mix:** 60% tiled faint watermarks (opacity 0.05–0.20,
   weighted to the faintest, rotation −30..−45°), 20% pasted logos, 20%
   CLEAN frames as hard negatives (mask target all zeros — v7's mask
   fired >0.5 falsely in sky/texture).
5. **Single-frame emphasis kept from v7:** clip_len randomized per
   batch, 70% 1-frame (still images, hidden=None) and 30% 8-frame
   clips, half of the 8-frame batches STATIC (one frame repeated 8x,
   logo still) so detection must work from appearance alone.
6. Fine-tune: 2500 steps, lr 5e-5. Checkpoints every 500 steps, each
   copied to Drive.
7. FULL EVAL (a) on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also
   @0.3), flicker, 5 contact sheets. Eval JSONs + sheets copied to Drive.
   (A clean clip with no false positives scores IoU 1.0 — empty/empty
   is perfect agreement.)
8. FULL EVAL (b) — REAL-IMAGE acceptance test: the 3 Shutterstock comps
   (Lake Fusine, Chicago skyline, Perth night skyline) at 256 AND 512
   PLUS the dense Dreamstime image (Lago Antorno 103752677) at 512;
   input/output/mask/compare saved to `output/real-test/` AND Drive
   `bg-removal-v8/real-test/`. Acceptance bar: dense frac>0.5 >= 0.10
   (v7: 0.0335) AND the wordmark visually illegible in the compare image.
9. Demo video `demo_v8.mp4` (3 clips, watermarked | cleaned), copied
   to Drive.
10. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
    printing the v7 baseline (PSNR 35.25, SSIM 0.979, IoU 0.232,
    F1 0.320) and the real-image results, then zips everything into
    `bg_removal_v8_outputs.zip` (also copied to Drive).

Expected runtime: ~10 min setup + ~15–20 min fine-tune + ~10 min
eval/demo ≈ 30–40 min on a T4.

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU. Upload `logodet3k_crops.zip`
(29.6 MB, 1500 crops) to `/content/` via the Files panel, then
Runtime > Run all. **Cell 1 mounts Drive — approve the OAuth prompt
on the phone (Yes + number) or the run fails fast by design.**
The v7 source checkpoint must be in Drive `MyDrive/bg-removal-v7/`
(it is — 1.6 GB from the v7 run). No secrets needed — the
notebook contains no tokens or keys.

`v8_train.py` is the standalone fine-tune script (same recipe as the
notebook, for re-runs): `%run v8_train.py` in a Colab runtime with a
T4. It also mounts Drive first.

## Rebuilding

`build_notebook_v8.py` regenerates the notebook from the v7 notebook
with asserted string replacements (fails loudly if any anchor drifts);
the model/generator/loss cells are sliced verbatim from `v8_train.py`,
so the two cannot drift apart. `build_v8_train.py` regenerates
`v8_train.py` from `v7_train.py` the same way. Run, verify (nbformat +
compile + secret scan + CPU smoke test), then re-push.

---

# Colab — v7 fine-tune from v6 (superseded by v8)

`bg_removal_v7_colab.ipynb` fine-tunes the v6 final checkpoint
(`checkpoint_v6_ft.pt`, restored from Drive `MyDrive/bg-removal-v6/`)
on Google Colab. v6 (PSNR 22.76, IoU 0.577 on synthetic eval) FAILED
on a real Shutterstock image — the faint diagonal tiled watermark was
essentially not detected (mask 0.53% of pixels) and the decoder blurred
the whole frame. Diagnostic (19 Nov): v6's detector barely fires on a
SINGLE still frame at all (even a strong opaque logo was only ~12%
detected) because detection leans on ConvGRU temporal memory built over
8-frame clips. v7 fixes the causes. DRIVE-FIRST as always: Drive is
mounted before any training, and every checkpoint is copied to Drive
(`MyDrive/bg-removal-v7/`) immediately after creation. The notebook
fails fast if Drive is not mounted (cell 1 needs the phone tap on the
OAuth prompt). Resume logic restores the latest checkpoint from Drive
if the local copy is gone.

## What v7 does

1. GPU check + **Drive mount + assert** (`DRIVE_OK` line, writable-probe).
2. Downloads DAVIS 2017 trainval 480p (794 MB). Real LogoDet-3K crops
   from an uploaded `/content/logodet3k_crops.zip` (FULL 1500 crops).
   Procedural fallback if the zip is absent.
3. **Compositing** in `VideoLogoRemoval.forward`: the returned frame is
   input*(1-mask_soft) + generated*mask_soft (raw sigmoid mask, NOT
   thresholded), so untouched areas stay pixel-perfect. The decoder's
   thresholded-mask input is unchanged.
4. **Tiled faint watermark** augmentation (Shutterstock-style diagonal
   repeated text, opacity 0.05–0.35, rotation −30..−45°);
   `generate_clip` mix ~40% tiled only, ~40% pasted logos, ~20% both.
5. **Single-frame training (the critical fix):** clip_len randomized
   per batch, 70% 1-frame (still images, hidden=None) and 30% 8-frame
   clips, half of the 8-frame batches STATIC (one frame repeated 8x,
   logo still) so detection must work from appearance alone.
6. Fine-tune: encoder + ConvGRU frozen, detection head + decoder train,
   3000 steps, lr 1e-4, mask loss back ON (BCE pos_weight 20 + Dice,
   weight 1.0) + L1 + 2*hole + 0.5*temp + 0.1*VGG perceptual (guarded).
   Checkpoints every 500 steps, each copied to Drive.
7. FULL EVAL (a) on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also
   @0.3), flicker, 5 contact sheets. Eval JSONs + sheets copied to Drive.
8. FULL EVAL (b) — REAL-IMAGE acceptance test: 3 genuine watermarked
   Shutterstock comps (Lake Fusine, Chicago skyline, Perth night
   skyline) at 256 AND 512; input/output/mask/compare saved to
   `output/real-test/` AND Drive `bg-removal-v7/real-test/`. v6 managed
   mask frac>0.5 = 0.53% on Fusine; the soft acceptance bar is >= 2% on
   all 3 images at 256px, with the compare images as final judgement.
9. Demo video `demo_v7.mp4` (3 clips, watermarked | cleaned), copied
   to Drive.
10. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
    printing the v6 baseline (PSNR 22.76, SSIM 0.783, IoU 0.577,
    F1 0.679) and the real-image results, then zips everything into
    `bg_removal_v7_outputs.zip` (also copied to Drive).

Expected runtime: ~10 min setup + ~20–25 min fine-tune + ~10 min
eval/demo ≈ 45–60 min on a T4.

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU. Upload `logodet3k_crops.zip`
(29.6 MB, 1500 crops) to `/content/` via the Files panel, then
Runtime > Run all. **Cell 1 mounts Drive — approve the OAuth prompt
on the phone (Yes + number) or the run fails fast by design.**
The v6 source checkpoint must be in Drive `MyDrive/bg-removal-v6/`
(it is — 36 files, ~7.2 GB from the v6 run). No secrets needed — the
notebook contains no tokens or keys.

`v7_train.py` is the standalone fine-tune script (same recipe as the
notebook, for re-runs): `%run v7_train.py` in a Colab runtime with a
T4. It also mounts Drive first.

## Rebuilding

`build_notebook_v7.py` regenerates the notebook from the v6 notebook
with asserted string replacements (fails loudly if any anchor drifts);
the model/generator/loss cells are sliced verbatim from `v7_train.py`,
so the two cannot drift apart. `build_v7_train.py` regenerates
`v7_train.py` from `v6_train.py` the same way. Run, verify (nbformat +
compile + secret scan + CPU smoke test), then re-push.

---

# Colab — v6 training + full eval (superseded by v7)

`bg_removal_v6_colab.ipynb` runs the v6 video logo-removal run on Google
Colab: a fresh full run (v4 recipe + improvements). v4+v5 trained fine
twice overnight but their checkpoints were LOST when the Colab runtime
recycled — the files lived only in `/content`. v6 fixes that first:
**Drive is mounted before any training, and every checkpoint is copied to
Drive (`MyDrive/bg-removal-v6/`) immediately after creation.** The notebook
fails fast if Drive is not mounted (cell 1 needs the phone tap on the
OAuth prompt). Resume logic restores the latest checkpoint from Drive if
the local copy is gone.

## What v6 does

1. GPU check + **Drive mount + assert** (`DRIVE_OK` line, writable-probe).
2. Downloads DAVIS 2017 trainval 480p (794 MB). Real LogoDet-3K crops
   from an uploaded `/content/logodet3k_crops.zip` — now the FULL 1500
   crops (was 647 in v4/v5). Procedural fallback if the zip is absent.
3. Phase A — detection pretraining: **2500 steps** (was 1500), mask loss
   only (BCE pos_weight 20 + Dice), decoder frozen. Val IoU every 250
   steps. Checkpoints every 500 steps, each copied to Drive.
4. Phase B — joint training: 3000 steps, lr 2e-4, pos_weight 20, mask
   weight 1.0, thresholded (>0.5) + detached decoder mask. Checkpoints
   every 1000 steps, each copied to Drive.
5. Phase C — decoder-only fine-tune: **6000 steps** (was v5's 4000),
   lr 1e-4, L1 + 2*hole + 0.5*temp + **0.1*VGG perceptual** (guarded —
   falls back to L1-only if the weights can't download). Detection
   frozen. Checkpoints every 500 steps, each copied to Drive.
6. FULL EVAL on 20 held-out clips: PSNR, SSIM, mask IoU/F1 (also @0.3),
   flicker, 5 contact sheets. Eval JSONs + sheets copied to Drive.
7. Demo video `demo_v6.mp4` (3 clips, watermarked | cleaned), copied
   to Drive.
8. PASS/FAIL summary against the bar (mask IoU > 0.3 AND PSNR > 25),
   printing the v5 baseline (PSNR 21.77, SSIM 0.741, IoU 0.246,
   F1 0.339), then zips everything into `bg_removal_v6_outputs.zip`
   (also copied to Drive).

Expected runtime: ~10 min setup + ~28 min Phase A + ~40 min Phase B +
~70 min Phase C + ~10 min eval/demo ≈ 2.5 h on a T4.

## How to run

Upload the .ipynb to Colab (or open it from this repo), set
Runtime > Change runtime type > T4 GPU. Upload `logodet3k_crops.zip`
(29.6 MB, 1500 crops) to `/content/` via the Files panel, then
Runtime > Run all. **Cell 1 mounts Drive — approve the OAuth prompt
on the phone (Yes + number) or the run fails fast by design.**
No secrets needed — the notebook contains no tokens or keys.

`v6_train.py` is the standalone Phase C script (same recipe as the
notebook's Phase C, for re-runs): `%run v6_train.py` in the runtime
where Phase B finished. It also mounts Drive first.

## Rebuilding

`build_notebook_v6.py` regenerates the notebook from the v4 notebook
with asserted string replacements (fails loudly if any anchor drifts).
`build_v6_train.py` regenerates `v6_train.py` from `v5_train.py` the
same way. Run, verify (nbformat + compile + secret scan), then re-push.

---

# Colab — v4 training + full eval (superseded by v6)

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
