# BiRefNet Fine-Tune Plan — hair/edge quality

Prepared 2026-11-22. **Status: PREPARATION ONLY — no kernel pushed, no kernel launched.**
The kernel script + metadata are ready; launching needs user approval (parent agent decides).

## 0. Quota — READ THIS FIRST (measured 2026-11-22 ~10:15 PKT)

Account: **zainislamicstudio** (auth verified via `kaggle datasets list` + `kaggle kernels list --mine`).

| Resource | Used | Remaining | Total | Refresh |
|----------|------|-----------|-------|---------|
| **GPU** | 24.22 h | **5.78 h** | 30 h | **2026-11-28 00:00 UTC** |
| TPU | 0.68 h | 19.32 h | 20 h | 2026-11-28 00:00 UTC |

⚠️ **The brief said ~21.5 h GPU left. The real number is 5.78 h.** Other jobs
(face-blur v2, TS1 run 6, bg-removal probes) have used most of the quota.
Consequences:
- The **smoke run (~0.3–0.5 GPU-h) fits** comfortably and leaves ~5.3 h.
- A **full run does NOT fit** before the 28 Nov refresh (needs ~13–26 GPU-h,
  see §5). Full run waits for the refresh, or for a reduced-scope decision.

## 1. What the repo says (read-only review of `../birefnet/`)

- **Entry point:** `train.py` — single/multi-GPU (DDP or `--use_accelerate`),
  `--resume <pth>` to fine-tune from existing weights, `--epochs`, `--ckpt_dir`.
  Checkpoints only save in the last `save_last` epochs (from `train.sh`).
- **Dataset layout:** `{sys_home_dir}/datasets/dis/{TASK}/{DATASET}/im/` +
  `.../gt/` — image and mask share the same basename. `dataset.py:MyData`
  pairs them by filename; multiple datasets join with `+`.
- **Config:** `config.py:Config`. Default task `DIS5K`, backbone `swin_v1_l`
  (Swin-Large, ~220M params), size 1024×1024, batch 8, `torch.compile` on,
  lr 1e-4 (DIS) / 1e-5 (other tasks), AdamW. Task `General` auto-discovers
  every folder under `datasets/dis/General/` except the test sets — so a
  custom folder just needs to be dropped in. `train.sh` sets epochs per task
  (`General` = 200, save last 50, step 5); `Config` parses `train.sh`, so the
  task name must exist there.
- **Loss (`loss.py:PixLoss`):** multi-scale sum of BCE (×30) + IoU (×0.5) +
  MAE (×100 for General/Matting) + SSIM (×10), plus a gradient (GDT) BCE term
  when `out_ref` is on. For matting-style soft alpha, MAE + SSIM carry the
  edge quality; the `Matting` task preset drops IoU entirely.
- **Weights:** official general checkpoint `BiRefNet-general-epoch_244.pth`
  (also on HF as `ZhengPeng7/BiRefNet` / `model.safetensors`, 885 MB, MIT).
  The repo README notes training at 1024, batch 2, needs ~23.5 GB FP16 with
  compile on — a Kaggle T4/P100 (16 GB) needs smaller images and/or batch.
- **Fine-tune guide (README):** put data in the layout above, switch the
  task name, adapt `lambdas_pix_last`, and `--resume` the general weights.
  Note: `--resume` continues the epoch counter from the weights filename
  (epoch 244), so "50 more epochs" = `--epochs 294`.

## 2. Data choice

### Recommendation: **P3M-10k subset (500 images) for the smoke run**

| Dataset | Images | Size (approx) | Licence | Hair/edge? | Verdict |
|---------|--------|---------------|---------|------------|---------|
| **P3M-10k** (train 9,421) | 10,421 | ~2 GB full | **MIT** (release agreement; images from free-use-license sites, copyright stays with original owners) | ✅ Real portraits, hand-labelled alpha mattes, real hair | **USE — smoke + full run** |
| AIM-500 | 500 | ~0.5 GB | **MIT** (readme.txt) | ✅ Soft alpha, 100 portraits + 200 animals | **USE as eval set** (authors published it as a test set) |
| schirrmacher/humans | 7,000+ | Google Drive | ⚠️ **Not clearly stated** on the HF page ("for developing the best fully open-source background remover"); synthetic (LayerDiffuse + IC-Light) | Synthetic humans, varied hair | Hold — verify licence before use |
| **DIS5K** | 5,470 | ~8–10 GB | 🚫 **NON-COMMERCIAL, research/educational use only** (its own Terms of Use PDF) | Meticulous objects, few humans | **DO NOT USE for a commercial model** |
| VideoMatte240K | 240,709 frames | ~100+ GB | Not verified (research dataset, green-screen video frames) | Human video frames | Too big for smoke; licence unverified |
| Distinctions-646 / AM-2k | 646 / 2,000 | small | Research datasets, licences not verified here | Matting | Optional later, verify first |

Why P3M-10k:
- **Hair-focused by design** — portraits with hand-labelled alpha mattes; hair
  is the hard part of portrait matting, and this is the dataset BiRefNet's own
  portrait/matting weights were trained on.
- **MIT licence** — the cleanest licence of any real-hair matting dataset.
  (Caveat, not hidden: the agreement says image copyright stays with the
  original owners; the images were collected from free-use-license websites.)
- **Small and Kaggle-friendly** — available on Hugging Face as
  `nobg/P3M-10K` (`image` + `mask` columns, splits `train` 9,421 /
  `P3M_500_P` / `P3M_500_NP`), so the kernel can stream just the rows it needs
  instead of downloading a multi-GB archive.
- **BiRefNet-native** — the repo's `General`/`Matting` test sets already
  reference `TE-P3M-500-NP`, so eval on P3M-500-NP is directly comparable.

Why not DIS5K (the dataset BiRefNet was originally trained on): its Terms of
Use allow **non-commercial research or educational use only**. A model
fine-tuned on it cannot be shipped in a commercial product. Flagged, not hidden.

## 3. Smoke-run config (the prepared kernel)

Script: `kaggle_birefnet_smoke.py` + `kernel-metadata.json` (this folder).

| Setting | Value | Why |
|---------|-------|-----|
| Data | P3M-10k train, first **500** images (streamed) | Smallest useful hair set; ~3–5 min to fetch |
| Start weights | `ZhengPeng7/BiRefNet` general, `model.safetensors` (885 MB), fallback `1038lab/BiRefNet` `BiRefNet-general.safetensors` | Official MIT weights; fallback is a verified mirror |
| Image size | 512×512 | Fits Kaggle T4/P100 16 GB (README: 1024/batch-2 needs ~23.5 GB) |
| Batch | 2 | Same reason |
| Steps | 80 (≈160 samples) | Proves the pipeline end-to-end, not a quality run |
| LR / optimiser | 1e-5, AdamW | Repo's fine-tune LR for non-DIS tasks |
| Precision | bf16 autocast, `compile=False` | T4-safe; compile adds warm-up time and risk |
| Loss | Repo's own `PixLoss` (BCE 30 + IoU 0.5 + MAE 100 + SSIM 10) + GDT term | Same loss as `train.py`, single-GPU loop |
| Loss guard | **Abort (exit 2) on NaN/inf loss**, log written first | Per `external_training_runs` skill |
| Checkpoints | Step 40 + step 80 → `/kaggle/working/ckpts/birefnet-smoke/*.pth` (+ `train_log.json`) | Kaggle output dir; downloadable after the run |

**Expected cost: ~0.3–0.5 GPU-hours** (setup/downloads ~10–15 min, training
~3–5 min). Leaves ~5.3 GPU-h after the smoke run.

**Success criteria:** kernel reaches step 80, loss is finite and trending
down (or at least stable — 80 steps on 500 images will not move quality
much), checkpoint files exist in the output, `train_log.json` shows the
loss curve. If loss is NaN → guard aborts; that is a *pipeline* failure to
debug, not a model result.

## 4. How the kernel script works (so the parent can review it)

1. `pip install` the BiRefNet deps (timm, kornia, einops, safetensors,
   datasets, …). Torch comes with the Kaggle image.
2. Fresh `git clone --depth 1` of `ZhengPeng7/BiRefNet` **inside the kernel**
   (the local clone under `../birefnet/` is never executed, per the safety
   constraint — this is a separate in-kernel action for the parent to approve).
3. Patches the *cloned* `config.py` by string replacement: home dir →
   `/kaggle/working`, task → `General`, size → 512, batch → 2, compile → off.
   (Asserts each pattern exists, so a changed upstream repo fails loudly
   instead of silently training with the wrong config.)
4. Streams 500 P3M-10k rows → `datasets/dis/General/TR-P3M-SMOKE/{im,gt}/`.
5. Downloads general weights from HF, loads with `safetensors`, tolerates a
   `module.` prefix, aborts if >20 keys are missing (weights/code mismatch).
6. Custom short training loop mirroring `train.py::_train_batch` (same loss,
   same model call, incl. the `out_ref` gradient term), AdamW, bf16.
7. Loss guard + checkpoints + `train_log.json` summary.

Known risks / mitigations:
- HF `model.safetensors` key names might differ from the repo's `.pth`
  state dict → handled with `strict=False` + missing-key count + abort
  threshold; the log shows the first 10 missing/unexpected keys.
- Kaggle GPU is a T4/P100 (16 GB) → 512×512 + batch 2 + no compile is
  sized for that; if OOM still occurs, drop to batch 1 / 384×384.
- Kaggle kernels have a 12 h max runtime and no guarantee of GPU type —
  the smoke run is minutes, so this only matters for the full run.

## 5. Full-run plan (after the 28 Nov quota refresh)

| Setting | Value |
|---------|-------|
| Data | Full P3M-10k train (9,421 images) + AIM-500 held out as eval |
| Start weights | Same general weights |
| Image size | 1024×1024 (repo default; hair detail needs it) |
| Batch | 4 (2 per step × grad-accum 2 if 16 GB is tight; or batch 2) |
| Epochs | 10 (≈23,500 steps at batch 4) |
| LR | 1e-5 with cosine/step decay (repo: `lr_decay_epochs`) |
| Loss preset | `Matting` lambdas (BCE 30 + MAE 100 + SSIM 10, IoU 0) — soft alpha, not binary |
| Checkpoints | Every epoch, keep last 3 + best-on-AIM-500 |
| Eval | AIM-500 (MAD/MSE on alpha) + P3M-500-NP, before/after comparison vs. base weights |

**Expected cost: ~13–26 GPU-hours** (23,500 steps × ~2–4 s/step at 1024 on a
T4/P100; the wide range is GPU-type uncertainty — measure the real
s/step from the smoke run's 512 timing and scale ×4 for 1024 before
committing). That is **more than the 5.78 h left now** and more than half
of a fresh 30 h quota, so:
- **Do not start the full run before 28 Nov.**
- After refresh, run it in one 12 h-max kernel session if the estimate
  allows, otherwise split into 2 sessions with `--resume` from the last
  checkpoint (the repo supports resume natively).
- Reduced alternative if quota stays tight: 5 epochs at 768×768, batch 4
  (~12,000 steps × ~1.5 s ≈ 5 h) — still needs the refresh.

## 6. Exact commands to push / launch (ONLY after approval)

```bash
# Kaggle CLI (verified working 2026-11-22)
KAGGLE=~/workspace/stt-project/.venv/bin/kaggle

# 1. Re-check quota right before launching
$KAGGLE quota

# 2. Push the kernel (from the finetune folder; metadata id is
#    zainislamicstudio/birefnet-smoke-finetune, GPU + internet enabled)
cd ~/workspace/bg-removal-agentic/finetune
$KAGGLE kernels push -p .

# 3. Watch it (kernel is "started" only when the first log lines appear —
#    per external_training_runs, a pushed/queued kernel is NOT "started")
$KAGGLE kernels status zainislamicstudio/birefnet-smoke-finetune
$KAGGLE kernels output zainislamicstudio/birefnet-smoke-finetune

# 4. After it completes, download the output (checkpoints + train_log.json)
$KAGGLE kernels output zainislamicstudio/birefnet-smoke-finetune \
    -p ~/workspace/bg-removal-agentic/finetune/output-smoke
```

## 7. Files in this folder

- `kaggle_birefnet_smoke.py` — self-contained kernel script (setup → data →
  weights → 80-step train → checkpoints + log).
- `kernel-metadata.json` — Kaggle kernel metadata (private, GPU, internet).
- `FINETUNE_PLAN.md` — this file.

## 8. What was NOT done (by design)

- No kernel pushed, no kernel launched, no BiRefNet code executed locally.
- No `git` or package-manager command run inside `../birefnet/`; its files
  were only read with plain file viewing.
- `~/workspace/bg-removal-colab/` untouched.
- No dataset downloaded locally (P3M-10k is fetched inside the kernel only).
