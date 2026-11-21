#!/usr/bin/env python3
"""build_v18_gpu_train.py — build kaggle_train_v18_gpu.py from
kaggle_train_v17_gpu.py by changing ONLY the multi-scale training
(each batch randomly 256px or 512px, 50/50) and the base checkpoint
(v17 first, v7 fallback), plus the v17 -> v18 renames. Everything
else is v17 GPU EXACTLY: full unfreeze (backbone 21.86M @ 5e-5,
head 0.47M @ 5e-5), 6000 steps, batch 2, loss BCE pos_weight 25 +
Dice x2 + amp x1 + FP x1 + recon L1 + 2x hole + 0.5x temporal, mix
25% tiled / 25% large-diagonal / 20% pasted / 30% clean,
REAL_BATCH_FRAC 0.30 (real clips mask-loss only), 70% single-frame
/ 30% 8-frame clips, same eval + real acceptance + diagnostic
eval (c) + same bar.

WHY (parent's diagnosis, verified from the v17 run): v17 — synthetic
IoU 0.433 PASS, PSNR 39.95 PASS, but dense Dreamstime frac>0.5 @512
= 0.0152 FAIL (bar 0.10), real mask_mean 0.3224 FAIL (bar 0.30),
wordmark still legible. The key pattern: at 256px the model
OVER-fires on real images (mask_mean 0.76 on Shutterstock) but at
512px it barely fires (0.018-0.11) — trained at 256px only, the
512px watermark scale is out-of-distribution. The diagnostic
real-mask eval on 30 held-out real images scored IoU 0.626 — the
model CAN find real watermarks; the gap is SCALE, not capability.
So v18 fixes scale, nothing else.

Every replacement below is exact-text with an assert on the number
of occurrences, so a drifted v17 script fails loudly instead of
silently producing a wrong v18 script. Order matters: BLOCK
replacements run FIRST (using the original v17 text), then the
GLOBAL renames (counts adjusted for what the blocks already
changed — only "V17_CKPT" drops 8 -> 7, because the definition
block already renames the definition line).

Also writes kernel-metadata-v18-gpu.json (GPU on, TPU off, 5 dataset
sources — checkpoint-v17 IS a source now: the dataset exists,
verified via the Kaggle API before building).

Usage: python build_v18_gpu_train.py
"""
import difflib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v17_gpu.py"
DST = HERE / "kaggle_train_v18_gpu.py"
META = HERE / "kernel-metadata-v18-gpu.json"

# --- BLOCK replacements (old, new, expected_count, label) ---
# Each old string must occur EXACTLY expected_count times in the
# ORIGINAL v17 GPU script.
BLOCKS = [
    # --- docstring: title + base ---
    ('"""Kaggle GPU kernel: bg-removal v17 — FULL-UNFREEZE fine-tune from\n'
     'checkpoint_v16.pt (fallback: checkpoint_v7.pt), with the DATA FIX:',
     '"""Kaggle GPU kernel: bg-removal v18 — FULL-UNFREEZE fine-tune from\n'
     'checkpoint_v17.pt (fallback: checkpoint_v7.pt), with MULTI-SCALE\n'
     'training (each batch 256px or 512px) on top of the v17 DATA FIX:',
     1, "docstring title + base"),
    # --- docstring: history line (v13-v17 now) ---
    ('v13-v16 all failed the same way: synthetic IoU climbed\n'
     '(0.119 -> 0.286 -> 0.533 -> 0.663) while the real dense test stayed\n'
     '~0 (dense frac>0.5 0.0226 -> 0.0001 -> 0.0042 -> 0.0013) — the model',
     'v13-v17 all failed the same way: synthetic IoU climbed\n'
     '(0.119 -> 0.286 -> 0.533 -> 0.663 -> 0.433) while the real dense test stayed\n'
     '~0 (dense frac>0.5 0.0226 -> 0.0001 -> 0.0042 -> 0.0013 -> 0.0152) — the model',
     1, "docstring history line"),
    # --- docstring: "v17 fixes" -> "v17 fixed" (history now) ---
    ('image) but real watermarks are BLENDED INTO the photo. v17 fixes\n'
     'the DATA, not the model: (1) ~300 hand-labeled real stock comps',
     'image) but real watermarks are BLENDED INTO the photo. v17 fixed\n'
     'the DATA, not the model: (1) ~300 hand-labeled real stock comps',
     1, "docstring v17 fixed"),
    # --- docstring: recipe paragraph -> v17 EXACTLY + MULTI-SCALE ---
    ('fallback. Recipe is otherwise v16 EXACTLY: full unfreeze (backbone\n'
     '21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, 256px, loss',
     'fallback. Recipe is otherwise v17 EXACTLY, PLUS MULTI-SCALE\n'
     'training: each batch is randomly 256px or 512px (50/50) — v17\n'
     'trained at 256px only, so the 512px watermark scale was\n'
     'out-of-distribution (256px over-fired on real images, mask_mean\n'
     '0.76, while 512px barely fired, 0.018-0.11). The model is fully\n'
     'convolutional, so no architecture change; every pipeline component\n'
     'resizes to the batch size. Full unfreeze (backbone\n'
     '21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, loss',
     1, "docstring recipe paragraph"),
    # --- docstring: datasets paragraph (checkpoint-v17 IS a source now) ---
    ('procedural-crops fallback. Datasets: lennelenne/davis2017,\n'
     'zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n'
     'zainislamicstudio/real-watermark-dataset. (checkpoint-v16 is NOT a\n'
     'kernel source — the dataset does not exist yet; the script still\n'
     'tries find_input_file("checkpoint_v16.pt") first and falls back\n'
     'to v7 if it is missing.)',
     'procedural-crops fallback. Datasets: lennelenne/davis2017,\n'
     'zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n'
     'zainislamicstudio/checkpoint-v17,\n'
     'zainislamicstudio/real-watermark-dataset. (The script tries\n'
     'find_input_file("checkpoint_v17.pt") first and falls back\n'
     'to v7 if it is missing.)',
     1, "docstring datasets paragraph"),
    # --- docstring: footer (v17 checkpoint facts) ---
    ('v16 checkpoint: ~256 MB (with optimizer state), step 6000, from the\n'
     'Colab v16 run (PSNR 43.54, IoU 0.663, dense frac 0.0013).',
     'v17 checkpoint: ~256 MB (with optimizer state), step 6000, from the\n'
     'Kaggle v17 GPU run (PSNR 39.95, IoU 0.433, dense frac 0.0152,\n'
     'real mask_mean 0.3224).',
     1, "docstring footer"),
    # --- realistic-blend import comment ---
    ('# v17: realistic-blending synthetic watermarks (data-fix module).',
     '# v18: realistic-blending synthetic watermarks (data-fix module, kept from v17).',
     1, "realistic-blend comment"),
    # --- config: STEPS comment ---
    ('STEPS = 6000            # v17: full-unfreeze fine-tune steps from v16 (same count as v15/v16)',
     'STEPS = 6000            # v18: full-unfreeze fine-tune steps from v17 (same count as v15/v16/v17)',
     1, "STEPS comment"),
    # --- config: LR_BACKBONE comment ---
    ('LR_BACKBONE = 5e-5        # v17: encoder + ConvGRU + decoder LR (kept from v15/v16 — 5e-5 lets the backbone adapt; head keeps 5e-5)',
     'LR_BACKBONE = 5e-5        # v18: encoder + ConvGRU + decoder LR (kept from v15/v16/v17 — 5e-5 lets the backbone adapt; head keeps 5e-5)',
     1, "LR_BACKBONE comment"),
    # --- config: LR_HEAD comment ---
    ('LR_HEAD = 5e-5            # v17: detection-head LR (same as v15/v16 / v9-v12 head LR)',
     'LR_HEAD = 5e-5            # v18: detection-head LR (same as v15/v16/v17 / v9-v12 head LR)',
     1, "LR_HEAD comment"),
    # --- config: SIZE -> eval size + TRAIN_SIZES + MAX_TRAIN_SIZE ---
    ('SIZE = 256              # same as v4',
     'SIZE = 256              # v18 EVAL size (kept from v17 — synthetic eval + diagnostic eval stay at 256 so the numbers compare with v17; training uses TRAIN_SIZES below)\n'
     'TRAIN_SIZES = (256, 512)  # v18 MULTI-SCALE: each training batch is randomly 256px or 512px (50/50)\n'
     'MAX_TRAIN_SIZE = 512    # v18: real-watermark dataset is loaded at this size and resized per batch in real_clip',
     1, "SIZE + TRAIN_SIZES + MAX_TRAIN_SIZE"),
    # --- config: CKPT_EVERY comment prefix only (path handled by global rename) ---
    ('CKPT_EVERY = 1500        # v17 (kept from v15/v16): checkpoints',
     'CKPT_EVERY = 1500        # v18 (kept from v15/v16/v17): checkpoints',
     1, "CKPT_EVERY comment"),
    # --- config: REAL_BATCH_FRAC comment prefix ---
    ('REAL_BATCH_FRAC = 0.30   # v17: fraction of batches',
     'REAL_BATCH_FRAC = 0.30   # v18: fraction of batches',
     1, "REAL_BATCH_FRAC comment"),
    # --- config: FULL UNFREEZE header ---
    ('# v17 FULL UNFREEZE: no frozen parameters (kept from v13-v16).',
     '# v18 FULL UNFREEZE: no frozen parameters (kept from v13-v17).',
     1, "FULL UNFREEZE header"),
    # --- config: source-checkpoint constants block (v16 -> v17 source, v17 -> v18 output) ---
    ('# v7 checkpoint (FALLBACK base): Kaggle input dataset\n'
     '# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if the v16\n'
     '# checkpoint is missing. No Drive link, no download.\n'
     'V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")\n'
     '# v16 source checkpoint (preferred base): Kaggle input dataset\n'
     '# zainislamicstudio/checkpoint-v16. Resolved at runtime via\n'
     '# find_input_file (nested mount); v7 is the fallback if it is\n'
     '# missing or too small. Fail fast if NEITHER exists.\n'
     'V16_CKPT = Path("/kaggle/input/checkpoint-v16/checkpoint_v16.pt")\n'
     'V17_CKPT = WORK / "checkpoint_v17.pt"  # v13 OUTPUT',
     '# v7 checkpoint (FALLBACK base): Kaggle input dataset\n'
     '# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if the v17\n'
     '# checkpoint is missing. No Drive link, no download.\n'
     'V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")\n'
     '# v17 source checkpoint (preferred base): Kaggle input dataset\n'
     '# zainislamicstudio/checkpoint-v17. Resolved at runtime via\n'
     '# find_input_file (nested mount); v7 is the fallback if it is\n'
     '# missing or too small. Fail fast if NEITHER exists.\n'
     'V17_SRC_CKPT = Path("/kaggle/input/checkpoint-v17/checkpoint_v17.pt")\n'
     'V18_CKPT = WORK / "checkpoint_v18.pt"  # v18 OUTPUT',
     1, "source-checkpoint constants"),
    # --- v17 baseline block (appended after V16_REAL_MEAN) ---
    ('V16_REAL_MEAN = 0.0144',
     'V16_REAL_MEAN = 0.0144\n'
     '# v17 baseline (most recent run, Kaggle GPU, FULL UNFREEZE + DATA FIX —\n'
     '# FAILED the full bar): PSNR 39.95, IoU 0.433, dense frac>0.5 0.0152,\n'
     '# real mask_mean 0.3224. The key pattern: at 256px the model OVER-fires\n'
     '# on real images (mask_mean 0.76 on Shutterstock) but at 512px it barely\n'
     '# fires (0.018-0.11) — trained at 256px only, the 512px watermark scale\n'
     '# is out-of-distribution. The diagnostic real-mask eval scored IoU\n'
     '# 0.626 on 30 held-out real images — the model CAN find real\n'
     '# watermarks; the gap is SCALE, not capability. v18 fixes scale.\n'
     'V17_BASELINE = {"psnr": 39.95, "mask_iou": 0.433}\n'
     'V17_DENSE_FRAC = 0.0152\n'
     'V17_REAL_MEAN = 0.3224',
     1, "V17 baseline block"),
    # --- v17_losses -> v18_losses (def + call + docstring mentions) ---
    ('def v17_losses(out, batch):',
     'def v18_losses(out, batch):',
     1, "v18_losses def"),
    ('loss, parts = v17_losses(out, batch)',
     'loss, parts = v18_losses(out, batch)',
     1, "v18_losses call"),
    ('v17_losses gates',
     'v18_losses gates',
     2, "v18_losses docstring mentions"),
    ('recon gated off in v17_losses',
     'recon gated off in v18_losses',
     1, "v18_losses config comment"),
    ('"""v17 losses: v16\'s loss terms UNCHANGED',
     '"""v18 losses: v17\'s loss terms UNCHANGED',
     1, "v18_losses docstring"),
    ('# v17 (kept from v16) MONITOR FIX: positive-only Dice/IoU.',
     '# v18 (kept from v14-v17) MONITOR FIX: positive-only Dice/IoU.',
     1, "v18_losses monitor comment"),
    # --- generate_clip mix comment ---
    ('# v17 mix (kept from v16): 25% tiled + 25% LARGE DIAGONAL',
     '# v18 mix (kept from v16/v17): 25% tiled + 25% LARGE DIAGONAL',
     1, "generate_clip mix comment"),
    # --- make_batch docstring ---
    ('"""Build a batch. v17: REAL_BATCH_FRAC of batches carry ONE',
     '"""Build a batch. v18: REAL_BATCH_FRAC of batches carry ONE',
     1, "make_batch docstring"),
    # --- overlay_watermark_synth docstring ---
    ('"""Synthetic watermark overlay for v17: if the data-fix',
     '"""Synthetic watermark overlay for v18: if the data-fix',
     1, "overlay_watermark_synth docstring"),
    # --- real_clip: resize loaded (512) sample to the batch size ---
    ('    img, mk = rng.choice(real_train)  # (uint8 [S,S,3], float32 [S,S])\n'
     '    wm = np.repeat(img[None], clip_len, axis=0)',
     '    img, mk = rng.choice(real_train)  # (uint8 [512,512,3], float32 [512,512])\n'
     '    # v18 MULTI-SCALE: real_train is loaded at MAX_TRAIN_SIZE (512);\n'
     '    # resize to this batch\'s size (256 or 512) — image LANCZOS, mask\n'
     '    # NEAREST to keep it binary.\n'
     '    if img.shape[0] != size:\n'
     '        img = np.asarray(Image.fromarray(img).resize((size, size), Image.LANCZOS),\n'
     '                         dtype=np.uint8)\n'
     '        mk = np.asarray(Image.fromarray((mk * 255).astype(np.uint8)).resize(\n'
     '            (size, size), Image.NEAREST), dtype=np.float32) / 255.0\n'
     '    wm = np.repeat(img[None], clip_len, axis=0)',
     1, "real_clip resize"),
    # --- load_real_watermark_dataset docstring (size is the argument) ---
    ('SIZE (image LANCZOS, mask NEAREST to keep it binary). Eval is',
     'the given size (image LANCZOS, mask NEAREST to keep it binary). Eval is',
     1, "loader docstring size"),
    # --- setup_data comment (v17 -> v18 data fix) ---
    ('    # v17 DATA FIX: hand-labeled real-watermark dataset (manifest.json\n'
     '    # + images/ + masks/). Fail fast — v17\'s whole point is real\n'
     '    # watermarks in training; without this dataset there is no v17.',
     '    # v18 DATA FIX (kept from v17): hand-labeled real-watermark dataset\n'
     '    # (manifest.json + images/ + masks/). Fail fast — real watermarks\n'
     '    # in training are v17/v18\'s whole point; without this dataset\n'
     '    # there is no v18.',
     1, "setup_data comment"),
    # --- main: real dataset loads (train at 512, eval at 256) ---
    ('    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)',
     '    # v18 MULTI-SCALE: the real-watermark train split is loaded at\n'
     '    # MAX_TRAIN_SIZE (512) and resized per batch in real_clip (256 or\n'
     '    # 512); the eval split is loaded at SIZE (256) so the diagnostic\n'
     '    # real-mask eval (c) stays exactly comparable with v17 (IoU 0.626).\n'
     '    real_train, _ = load_real_watermark_dataset(REAL_DIR, MAX_TRAIN_SIZE)\n'
     '    _, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)',
     1, "main real dataset loads"),
    # --- main: base checkpoint resolution (v17 first, v7 fallback) ---
    ('    # --- Base checkpoint: v16 first, v7 fallback + FULL UNFREEZE (v17) ------\n'
     '    v16_found = find_input_file("checkpoint_v16.pt")\n'
     '    if v16_found is not None and v16_found.stat().st_size >= 100_000_000:\n'
     '        BASE_CKPT = v16_found\n'
     '        BASE_NAME = "v16"\n'
     '        _base = V16_BASELINE\n'
     '        print(f"base checkpoint: v16 final ({BASE_CKPT}, "\n'
     '              f"{v16_found.stat().st_size / 1e6:.0f} MB)")\n'
     '    else:\n'
     '        if v16_found is not None:\n'
     '            print(f"checkpoint_v16.pt found but too small "\n'
     '                  f"({v16_found.stat().st_size} bytes) — falling back to v7")\n'
     '        else:\n'
     '            print("checkpoint_v16.pt not found in /kaggle/input — "\n'
     '                  "falling back to v7")',
     '    # --- Base checkpoint: v17 first, v7 fallback + FULL UNFREEZE (v18) ------\n'
     '    v17_found = find_input_file("checkpoint_v17.pt")\n'
     '    if v17_found is not None and v17_found.stat().st_size >= 100_000_000:\n'
     '        BASE_CKPT = v17_found\n'
     '        BASE_NAME = "v17"\n'
     '        _base = V17_BASELINE\n'
     '        print(f"base checkpoint: v17 final ({BASE_CKPT}, "\n'
     '              f"{v17_found.stat().st_size / 1e6:.0f} MB)")\n'
     '    else:\n'
     '        if v17_found is not None:\n'
     '            print(f"checkpoint_v17.pt found but too small "\n'
     '                  f"({v17_found.stat().st_size} bytes) — falling back to v7")\n'
     '        else:\n'
     '            print("checkpoint_v17.pt not found in /kaggle/input — "\n'
     '                  "falling back to v7")',
     1, "base checkpoint resolution"),
    # --- main: NO frozen parameters comment ---
    ('    # v17: NO frozen parameters — every param trains (encoder +',
     '    # v18: NO frozen parameters — every param trains (encoder +',
     1, "NO frozen parameters comment"),
    ('    # backbone 5e-5 (v15/v16 recipe kept — 5e-5 lets the backbone',
     '    # backbone 5e-5 (v15/v16/v17 recipe kept — 5e-5 lets the backbone',
     1, "backbone recipe comment"),
    # --- training loop: per-batch size choice ---
    ('            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN\n'
     '            static = clip_len == CLIP_LEN and rng.random() < 0.5\n'
     '            batch = {k: v.to(DEVICE) for k, v in\n'
     '                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,\n'
     '                                static=static, real_train=real_train).items()}',
     '            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN\n'
     '            static = clip_len == CLIP_LEN and rng.random() < 0.5\n'
     '            # v18 MULTI-SCALE: each batch is randomly 256px or 512px\n'
     '            # (50/50). The model is fully convolutional (every size\n'
     '            # derives from the input shape), so no architecture change;\n'
     '            # every pipeline component (DAVIS frames, logo crops, real\n'
     '            # images+masks, synthetic generators) resizes to the batch\n'
     '            # size via make_batch\'s `size` argument. 512px batches are\n'
     '            # ~4x slower than 256px, so 6000 mixed steps take ~70-90\n'
     '            # min on a T4 (v17\'s 256px-only 6000 steps took 53 min).\n'
     '            batch_size_px = 512 if rng.random() < 0.5 else 256\n'
     '            batch = {k: v.to(DEVICE) for k, v in\n'
     '                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, batch_size_px,\n'
     '                                static=static, real_train=real_train).items()}',
     1, "training loop multi-scale"),
    # --- history: record the batch size ---
    ('            history.append({"step": step, "clip_len": clip_len, "static": static,',
     '            history.append({"step": step, "clip_len": clip_len, "static": static,\n'
     '                            "size": batch_size_px,',
     1, "history size field"),
    # --- log line: print the batch size ---
    ('                print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "',
     '                print(f"step {step}/{STEPS} size {batch_size_px} total {parts[\'total\']:.4f} "',
     1, "log line size"),
    # --- resume print: v17 -> v18 ---
    ('            print(f"v17 fine-tune checkpoint already complete ({V17_CKPT}) — skipping to eval")',
     '            print(f"v18 fine-tune checkpoint already complete ({V18_CKPT}) — skipping to eval")',
     1, "resume print"),
    # --- train done print: v17 -> v18 ---
    ('        print(f"v17 fine-tune done in {train_time / 60:.1f} min")',
     '        print(f"v18 fine-tune done in {train_time / 60:.1f} min")',
     1, "train done print"),
    # --- final checkpoint config: size + loss string ---
    ('                               "size": SIZE, "batch": BATCH_SIZE,',
     '                               "size": "multi-scale 256/512 per batch", "eval_size": SIZE, "batch": BATCH_SIZE,',
     1, "checkpoint config size"),
    ('                               "loss": "v17 data-fix fine-tune (6000 steps, "',
     '                               "loss": "v18 multi-scale fine-tune (6000 steps, "',
     1, "checkpoint config loss string"),
    # --- eval monitor comment ---
    ('            # v17 (kept from v16) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips',
     '            # v18 (kept from v14-v17) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips',
     1, "eval monitor comment"),
    # --- log headline comment ---
    ('                # v17: headline Dice/IoU are POSITIVE-only (dice_pos /',
     '                # v18: headline Dice/IoU are POSITIVE-only (dice_pos /',
     1, "log headline comment"),
    # --- diagnostic eval (c) comment ---
    ('    # --- FULL EVAL (c): REAL-MASK diagnostic (v17, held-out hand-labeled) ---',
     '    # --- FULL EVAL (c): REAL-MASK diagnostic (v18, held-out hand-labeled) ---',
     1, "diagnostic eval comment"),
    # --- summary header ---
    ('    print("VIDEO LOGO REMOVAL — v17 DATA-FIX FINE-TUNE RESULTS")',
     '    print("VIDEO LOGO REMOVAL — v18 MULTI-SCALE FINE-TUNE RESULTS")',
     1, "summary header"),
    # --- summary ft time line ---
    ('    print(f"  v17 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")',
     '    print(f"  v18 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")',
     1, "summary ft time"),
    # --- summary PSNR line (add v17) ---
    (', v16: {V16_BASELINE[\'psnr\']}]")',
     ', v16: {V16_BASELINE[\'psnr\']}, v17: {V17_BASELINE[\'psnr\']}]")',
     1, "summary PSNR v17"),
    # --- summary IoU line (add v17) ---
    (', v16: {V16_BASELINE[\'mask_iou\']}] (positive-only)")',
     ', v16: {V16_BASELINE[\'mask_iou\']}, v17: {V17_BASELINE[\'mask_iou\']}] (positive-only)")',
     1, "summary IoU v17"),
    # --- summary real-acceptance line (add v17 dense) ---
    ('v16 dense 0.0013):")',
     'v16 dense 0.0013, v17 dense 0.0152):")',
     1, "summary real acceptance v17"),
    # --- summary JSON: v17 baseline ---
    ('"v16_baseline": V16_BASELINE,',
     '"v16_baseline": V16_BASELINE, "v17_baseline": V17_BASELINE,',
     1, "summary JSON v17 baseline"),
    # --- summary JSON: v17 dense frac + real mean ---
    ('"v16_dense_frac": V16_DENSE_FRAC,',
     '"v16_dense_frac": V16_DENSE_FRAC, "v17_dense_frac": V17_DENSE_FRAC, "v17_real_mean": V17_REAL_MEAN,',
     1, "summary JSON v17 dense"),
    # --- summary JSON data: train sizes ---
    ('"real_batch_frac": REAL_BATCH_FRAC}},',
     '"real_batch_frac": REAL_BATCH_FRAC, "train_sizes": list(TRAIN_SIZES)}},',
     1, "summary JSON train sizes"),
    # --- final banner (path handled by global rename) ---
    ('    print("KAGGLE v17 RUN COMPLETE — outputs in /kaggle/working/v17 "',
     '    print("KAGGLE v18 RUN COMPLETE — outputs in /kaggle/working/v17 "',
     1, "final banner"),
]

# --- GLOBAL renames (old, new, expected_count, label) ---
# Counts are on the text AFTER the block replacements above:
# "V17_CKPT" drops 8 -> 6 (its definition line was renamed by the
# constants block, and the resume print by its own block). Every
# other count is the original v17 count.
GLOBALS = [
    ("V17_CKPT", "V18_CKPT", 6, "output checkpoint var"),
    ("/kaggle/working/v17", "/kaggle/working/v18", 8, "working dir"),
    ("training_curves_v17", "training_curves_v18", 4, "training curves file"),
    ("eval_results_v17", "eval_results_v18", 2, "eval results file"),
    ("results_summary_v17", "results_summary_v18", 2, "results summary file"),
    ("demo_v17", "demo_v18", 3, "demo file"),
    ("checkpoint_v17_step", "checkpoint_v18_step", 3, "intermediate checkpoints"),
    ("v17_step{step}.png", "v18_step{step}.png", 1, "sample file"),
    ("kaggle_train_v17_gpu", "kaggle_train_v18_gpu", 1, "script name in docstring"),
    ("kernel-metadata-v17-gpu", "kernel-metadata-v18-gpu", 1, "metadata name in docstring"),
]

META_JSON = {
    "code_file": "kaggle_train_v18_gpu.py",
    "competition_sources": [],
    "dataset_sources": [
        "lennelenne/davis2017",
        "zainislamicstudio/logodet3k-crops",
        "zainislamicstudio/checkpoint-v7",
        "zainislamicstudio/checkpoint-v17",
        "zainislamicstudio/real-watermark-dataset",
    ],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": "zainislamicstudio/bg-removal-v18-gpu",
    "is_private": True,
    "kernel_sources": [],
    "kernel_type": "script",
    "language": "python",
    "title": "bg-removal v18 gpu",
}

# Recipe markers that must survive the transformation untouched.
RECIPE_MARKERS = [
    "STEPS = 6000", "LR_BACKBONE = 5e-5", "LR_HEAD = 5e-5",
    "BATCH_SIZE = 2", "SIZE = 256", "CLIP_LEN = 8",
    "CKPT_EVERY = 1500", "REAL_BATCH_FRAC = 0.30",
    "POS_WEIGHT = 25", "DICE_WEIGHT = 2.0", "AMP_WEIGHT = 1.0",
    "FP_WEIGHT = 1.0", "def v18_losses", "v18_losses(out, batch)",
    "load_real_watermark_dataset", "def real_mask_eval",
    "def real_clip", "def overlay_watermark_synth",
    "mode < 0.25", "0.08 + 0.37 * rng.random()",
    "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
    "rng.randint(48, 90)", "make_large_diagonal_watermark",
    "overlay_large_diagonal_watermark", "dice_pos", "iou_pos",
    "real_frac", "eval_results_v18.json", "results_summary_v18.json",
    "real_mask_eval.json", "zainislamicstudio/real-watermark-dataset",
    "zainislamicstudio/checkpoint-v17",
    "checkpoint_v17.pt", "V17_SRC_CKPT", "V17_BASELINE",
    "TRAIN_SIZES = (256, 512)", "MAX_TRAIN_SIZE = 512",
    "batch_size_px = 512 if rng.random() < 0.5 else 256",
    '"base_checkpoint_name": BASE_NAME',
    "from realistic_blend import apply_realistic_watermark",
    "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
    "Kaggle GPU kernel", "kernel-metadata-v18-gpu.json",
    "torch.cuda.is_available()", "opt.step()",
    "torch.save({",
]

# Strings that must NOT survive in the v18 script.
STALE = [
    "checkpoint_v16", "checkpoint-v16", "V16_CKPT",
    "v17_losses", "V17_CKPT", "/kaggle/working/v17",
    "training_curves_v17", "eval_results_v17", "results_summary_v17",
    "demo_v17", "checkpoint_v17_step", "v17_step",
    "kaggle_train_v17_gpu", "kernel-metadata-v17-gpu",
    "torch_xla", "xm.", "xla_device", "Kaggle TPU",
]


def main():
    src = SRC.read_text()
    out = src
    for old, new, expected, label in BLOCKS:
        n = out.count(old)
        assert n == expected, \
            f"BLOCK {label}: expected {expected}, found {n}: {old[:70]!r}"
        out = out.replace(old, new)
        print(f"  replaced block ({label})")
    for old, new, expected, label in GLOBALS:
        n = out.count(old)
        assert n == expected, \
            f"GLOBAL {label}: expected {expected}, found {n}: {old[:70]!r}"
        out = out.replace(old, new)
        print(f"  replaced global ({label})")
    # --- no stale v16/v17 identifiers may survive ---
    for s in STALE:
        assert s not in out, f"stale string survived: {s!r}"
    # "V17_CKPT" must be gone as a word — "V17_SRC_CKPT" is fine
    import re
    assert re.search(r"\bV17_CKPT\b", out) is None, "V17_CKPT word survived"
    assert re.search(r"\btpu\b", out, re.I) is None, "TPU survived"
    assert re.search(r"\bxla\b", out, re.I) is None, "XLA survived"
    # --- the v17 source file is referenced exactly 6 times: docstring
    # title (1) + docstring datasets (1) + base-resolution block
    # find_input_file (1) + its two prints (2) + V17_SRC_CKPT path (1) ---
    assert out.count("checkpoint_v17.pt") == 6, \
        f"checkpoint_v17.pt count wrong: {out.count('checkpoint_v17.pt')}"
    # --- recipe intact ---
    for mk in RECIPE_MARKERS:
        assert mk in out, f"recipe marker lost: {mk!r}"
    assert out.count("torch.save({") == 2, \
        f"torch.save count wrong: {out.count('torch.save({')}"
    compile(out, str(DST), "exec")
    DST.write_text(out)
    META.write_text(json.dumps(META_JSON))
    diff = list(difflib.unified_diff(src.splitlines(), out.splitlines(),
                                     lineterm=""))
    n_add = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
    n_del = sum(1 for d in diff if d.startswith("-") and not d.startswith("---"))
    print(f"wrote {DST} ({len(out.encode())} bytes, {len(out.splitlines())} lines)")
    print(f"wrote {META} ({len(json.dumps(META_JSON))} bytes)")
    print(f"diff vs v17 GPU script: +{n_add} / -{n_del} lines")


if __name__ == "__main__":
    main()
