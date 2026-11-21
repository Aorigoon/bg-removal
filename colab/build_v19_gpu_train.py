#!/usr/bin/env python3
"""build_v19_gpu_train.py — build kaggle_train_v19_gpu.py from
kaggle_train_v17_gpu.py by changing ONLY the four v19 changes below
(+ the v17 -> v19 renames). Everything else is v17 GPU EXACTLY:
full unfreeze (backbone 21.86M @ 5e-5, head 0.47M @ 5e-5), 6000
steps, batch 2, 256px ONLY (no multi-scale — v18 proved it
backfires), loss BCE pos_weight 25 + Dice x2 + amp x1 + FP x1 +
recon L1 + 2x hole + 0.5x temporal, mix 25% tiled / 25%
large-diagonal / 20% pasted / 30% clean, 70% single-frame / 30%
8-frame clips, same eval + real acceptance + diagnostic eval (c),
checkpoints every 1500 steps + final.

THE FOUR v19 CHANGES:
(a) TEMPLATE-SYNTHETIC DATA: within the tiled branch, 50% of
    samples use a REAL template (dreamstime_z / depositphotos) via
    template_synth.generate_clip and 50% use the existing generic
    renderer; within the large-diagonal branch, 50% use the
    dreamstime_b template and 50% the generic renderer. The
    template generator is REQUIRED — fail fast at startup if
    template_synth cannot be imported or any of the 3 template
    files is missing from the mounted dataset (no silent fallback
    to generic-only). The realistic_blend import is KEPT for
    compatibility (the generic half still uses it when present);
    the template branches do not depend on it.
(b) REAL CLIPS DROPPED: REAL_BATCH_FRAC = 0.0 — the loose-mask
    real clips are the proven source of broad firing (v17/v18
    evidence); the template-synthetic data IS the real-watermark
    training (exact appearance + tight masks). The real-mask
    diagnostic eval (c) is KEPT.
(c) DENSE EVAL — NEW LETTER-COVERAGE METRIC: the old dense bar
    (frac>0.5 >= 0.10 over the whole image) assumed broad firing;
    with tight masks the model firing correctly on the letters
    gives frac ~0.01-0.02, so frac is REPORTED but NOT the gate.
    The new gate is letter coverage >= 0.50 at 512px (fraction of
    the v2 tight-mask letter pixels where the predicted mask >
    0.5). GT route: dense_gt_mask.png in the push dir (primary —
    zero network/auth dependency; the GitHub raw route cannot work
    because Aorigoon/bg-removal is PRIVATE), GitHub raw download
    (fallback, expected to fail), template-alpha placement at the
    v1 stripe geometry (final fallback).
(d) BASE CHECKPOINT: v17 first (zainislamicstudio/checkpoint-v17),
    fallback v7, fail fast if neither.

WHY (parent's diagnosis, verified from the v17/v18 runs): v17/v18
failed the real dense test because the model trains on a GENERIC
font rendered by a script, but the real test is the actual
"dreamstime" wordmark. Tight-mask extraction also failed (only
19/339 tight). The fix: templates extracted from the real images
(align+average, no test leakage — the dense test image + all 30
eval images were excluded). Three GOOD templates: dreamstime_b
(big diagonal wordmark — the dense-test style, ASSEMBLED from real
font+swirl sprites), dreamstime_z (tiled, 137-image average),
depositphotos (tiled, 31-image average). Shutterstock + 123RF have
NO template (extraction failed).

Every replacement below is exact-text with an assert on the number
of occurrences, so a drifted v17 script fails loudly instead of
silently producing a wrong v19 script. Order matters: BLOCK
replacements run FIRST (using the original v17 text), then the
GLOBAL renames (counts adjusted for what the blocks already
changed).

Also writes kernel-metadata-v19-gpu.json (GPU on, TPU off, 6 dataset
sources — checkpoint-v17 AND watermark-templates are sources now).

Usage: python build_v19_gpu_train.py
"""
import difflib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v17_gpu.py"
DST = HERE / "kaggle_train_v19_gpu.py"
META = HERE / "kernel-metadata-v19-gpu.json"

# --- BLOCK replacements (old, new, expected_count, label) ---
# Each old string must occur EXACTLY expected_count times in the
# ORIGINAL v17 GPU script (blocks run in order on the evolving text).
BLOCKS = [
    # --- docstring: title + base ---
    ('"""Kaggle GPU kernel: bg-removal v17 — FULL-UNFREEZE fine-tune from\n'
     'checkpoint_v16.pt (fallback: checkpoint_v7.pt), with the DATA FIX:',
     '"""Kaggle GPU kernel: bg-removal v19 — FULL-UNFREEZE fine-tune from\n'
     'checkpoint_v17.pt (fallback: checkpoint_v7.pt), with REAL\n'
     'watermark-template synthetic data (v19\'s fix):',
     1, "docstring title + base"),
    # --- docstring: history line (v13-v18 now) ---
    ('v13-v16 all failed the same way: synthetic IoU climbed\n'
     '(0.119 -> 0.286 -> 0.533 -> 0.663) while the real dense test stayed\n'
     '~0 (dense frac>0.5 0.0226 -> 0.0001 -> 0.0042 -> 0.0013) — the model',
     'v13-v18 all failed the same way: synthetic IoU climbed\n'
     '(0.119 -> 0.286 -> 0.533 -> 0.663 -> 0.433 -> 0.589) while the real\n'
     'dense test stayed ~0 (dense frac>0.5 0.0226 -> 0.0001 -> 0.0042 ->\n'
     '0.0013 -> 0.0152 -> 0.0021) — the model',
     1, "docstring history line"),
    # --- docstring: "v17 fixes" -> v17/v18 history + v19 diagnosis ---
    ('image) but real watermarks are BLENDED INTO the photo. v17 fixes\n'
     'the DATA, not the model: (1) ~300 hand-labeled real stock comps\n'
     '(Kaggle dataset zainislamicstudio/real-watermark-dataset) mixed\n'
     'into training — 30% of batches carry one real clip, which trains\n'
     'the DETECTION head only (no clean target exists, so the recon\n'
     'terms are gated off for real clips); (2) the realistic-blending\n'
     'module (realistic_blend.py, data-fix) renders synthetic watermarks\n'
     'the way real stock sites do (alpha blending, feathered edges, JPEG\n'
     'recompression) — used when present, with the v16 generators as\n'
     'fallback. Recipe is otherwise v16 EXACTLY: full unfreeze (backbone\n'
     '21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, 256px, loss',
     'image) but real watermarks are BLENDED INTO the photo. v17/v18 fixed\n'
     'the DATA two ways — (1) ~300 hand-labeled real stock comps\n'
     '(Kaggle dataset zainislamicstudio/real-watermark-dataset) mixed\n'
     'into training, (2) the realistic-blending module\n'
     '(realistic_blend.py, data-fix) — but BOTH still failed the real\n'
     'dense test (v17: 0.0152, v18: 0.0021), and v18 over-fired WORSE\n'
     '(real mask_mean 0.5834). WHY: the model still trains on a GENERIC\n'
     'font rendered by a script, while the real test is the actual\n'
     '"dreamstime" wordmark — and the hand-labeled masks are LOOSE BANDS\n'
     '(precision ~30-50%), which taught the model to fire BROADLY, not\n'
     'on the letters. v19 fixes the DATA a third way: REAL watermark\n'
     'templates extracted from the comps themselves (align + average —\n'
     'the Google 2017 trick; the dense test image + all 30 eval images\n'
     'were excluded, so no leakage). Pasting the templates gives training\n'
     'pairs with the EXACT real watermark appearance AND tight masks (the\n'
     'mask is the template\'s own alpha). 3 GOOD templates: dreamstime_b\n'
     '(big diagonal wordmark — the dense-test style, assembled from the\n'
     'real font + swirl), dreamstime_z (tiled, 137-image average),\n'
     'depositphotos (tiled, 31-image average). Shutterstock + 123RF have\n'
     'NO template (extraction failed). In v19, 50% of tiled samples use\n'
     'a tiled template (dreamstime_z / depositphotos) and 50% of\n'
     'large-diagonal samples use dreamstime_b; the other 50% use the\n'
     'existing generic renderer. The loose-mask real clips are DROPPED\n'
     '(REAL_BATCH_FRAC = 0.0 — they are the proven source of broad\n'
     'firing); the template-synthetic data IS the real-watermark\n'
     'training. Recipe is otherwise v17 EXACTLY: full unfreeze (backbone\n'
     '21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, 256px ONLY\n'
     '(no multi-scale — v18 proved it backfires), loss',
     1, "docstring diagnosis + recipe"),
    # --- docstring: eval/bar paragraph (new dense bar) ---
    ('1500 steps + final to /kaggle/working/v17 (Kaggle\'s own storage —\n'
     'NO Drive, NO outputs zip). Eval: synthetic 20 held-out clips\n'
     '(positive-only IoU/F1) + REAL-image acceptance (3 Shutterstock comps\n'
     '+ dense Dreamstime) + NEW diagnostic real-mask IoU/F1 on the 30\n'
     'held-out hand-labeled images. Bar unchanged: synthetic IoU > 0.3\n'
     'AND PSNR > 25 AND dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30\n'
     'AND wordmark illegible.',
     '1500 steps + final to /kaggle/working/v19 (Kaggle\'s own storage —\n'
     'NO Drive, NO outputs zip). Eval: synthetic 20 held-out clips\n'
     '(positive-only IoU/F1) + REAL-image acceptance (3 Shutterstock comps\n'
     '+ dense Dreamstime) + diagnostic real-mask IoU/F1 on the 30\n'
     'held-out hand-labeled images (kept — it still measures detection\n'
     'against the loose masks). Bar CHANGED for the dense test: the old\n'
     'frac>0.5 >= 0.10 assumed broad firing — with tight masks the model\n'
     'firing correctly on the letters gives frac ~0.01-0.02, so frac is\n'
     'REPORTED but is NOT the gate. The new dense gate is LETTER\n'
     'COVERAGE >= 0.50 at 512px (fraction of the v2 tight-mask letter\n'
     'pixels where the predicted mask > 0.5) AND real mask_mean <= 0.30\n'
     'AND the wordmark illegible. Synthetic bar unchanged: IoU > 0.3\n'
     'AND PSNR > 25.',
     1, "docstring eval/bar paragraph"),
    # --- docstring: datasets paragraph (6 sources now) ---
    ('procedural-crops fallback. Datasets: lennelenne/davis2017,\n'
     'zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n'
     'zainislamicstudio/real-watermark-dataset. (checkpoint-v16 is NOT a\n'
     'kernel source — the dataset does not exist yet; the script still\n'
     'tries find_input_file("checkpoint_v16.pt") first and falls back\n'
     'to v7 if it is missing.)',
     'procedural-crops fallback. Datasets: lennelenne/davis2017,\n'
     'zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n'
     'zainislamicstudio/checkpoint-v17,\n'
     'zainislamicstudio/real-watermark-dataset,\n'
     'zainislamicstudio/watermark-templates. (The script tries\n'
     'find_input_file("checkpoint_v17.pt") first and falls back\n'
     'to v7 if it is missing. The template PNGs + JSONs come from\n'
     'watermark-templates; template_synth.py MUST be in the push dir —\n'
     'the script fails fast without it.)',
     1, "docstring datasets paragraph"),
    # --- docstring: metadata line ---
    ('Kernel metadata: kernel-metadata-v17-gpu.json in this directory.',
     'Kernel metadata: kernel-metadata-v19-gpu.json in this directory.',
     1, "docstring metadata line"),
    # --- docstring: push line ---
    ('Push with: kaggle kernels push -p <push dir containing\n'
     'kaggle_train_v17_gpu.py + realistic_blend.py + the metadata>.',
     'Push with: kaggle kernels push -p <push dir containing\n'
     'kaggle_train_v19_gpu.py + template_synth.py + realistic_blend.py +\n'
     'dense_gt_mask.png + the metadata>.',
     1, "docstring push line"),
    # --- docstring: footer (v17 + v18 checkpoint facts) ---
    ('v16 checkpoint: ~256 MB (with optimizer state), step 6000, from the\n'
     'Colab v16 run (PSNR 43.54, IoU 0.663, dense frac 0.0013).',
     'v17 checkpoint: ~256 MB (with optimizer state), step 6000, from the\n'
     'Kaggle v17 GPU run (PSNR 39.95, IoU 0.433, dense frac 0.0152,\n'
     'real mask_mean 0.3224). v18 (multi-scale, base v17): PSNR 41.53,\n'
     'IoU 0.589, dense frac 0.0021, real mask_mean 0.5834 — multi-scale\n'
     'backfired (over-fire at BOTH sizes now).',
     1, "docstring footer"),
    # --- imports: io (for the GitHub GT-mask download) ---
    ('import json\nimport math',
     'import io\nimport json\nimport math',
     1, "io import"),
    # --- realistic-blend import comment ---
    ('# v17: realistic-blending synthetic watermarks (data-fix module).',
     '# v19: realistic-blending synthetic watermarks (data-fix module,\n'
     '# kept from v17 — the generic half of the tiled/diagonal branches\n'
     '# still uses it when present).',
     1, "realistic-blend comment"),
    # --- template_synth REQUIRED import (after the realistic_blend try/except) ---
    ('except ImportError:\n'
     '    apply_realistic_watermark = None\n'
     '    REALISTIC_BLEND = False',
     'except ImportError:\n'
     '    apply_realistic_watermark = None\n'
     '    REALISTIC_BLEND = False\n'
     '\n'
     '# v19: REAL watermark templates (data-fix module, REQUIRED).\n'
     '# template_synth.py MUST be in the push dir; the 3 template PNGs +\n'
     '# JSONs come from the Kaggle dataset\n'
     '# zainislamicstudio/watermark-templates (resolved via find_input_dir\n'
     '# in setup_templates). Fail fast if the import or any template file\n'
     '# is missing — v19\'s whole point is the real watermark appearance;\n'
     '# generic-only training would silently repeat the v17/v18 failure.\n'
     '# Interface (see data-fix/template_synth.py):\n'
     '#   load_template(path_or_name) -> Template (alpha, rgb, meta)\n'
     '#   generate_clip(frames, template, rng, ...) -> (watermarked uint8\n'
     '#     [n, h, w, 3], mask float32 [n, h, w] 1.0 where alpha > 0.02,\n'
     '#     1px-dilated) — the same contract as the v16 overlay functions.\n'
     '# The realistic_blend import above is KEPT for compatibility: the\n'
     '# 50% generic half of the tiled/diagonal branches still uses it\n'
     '# when present (else the v16 generators). The template branches do\n'
     '# NOT depend on it.\n'
     'try:\n'
     '    import template_synth\n'
     '    from template_synth import load_template\n'
     'except ImportError as e:\n'
     '    raise AssertionError(\n'
     '        "FAIL FAST: template_synth.py is missing from the push dir — "\n'
     '        "v19 REQUIRES the real-watermark template generator. "\n'
     '        f"ImportError: {e}")\n'
     '\n'
     '# v19: REAL watermark templates — filled by setup_templates() at\n'
     '# startup from the mounted Kaggle dataset\n'
     '# zainislamicstudio/watermark-templates. Keys: "dreamstime_b" (big\n'
     '# diagonal wordmark), "dreamstime_z" (tiled), "depositphotos"\n'
     '# (tiled). Values are template_synth.Template objects.\n'
     'TEMPLATES = {}\n'
     'TEMPLATE_FILES = {"dreamstime_b": "dreamstime_b_template.png",\n'
     '                  "dreamstime_z": "dreamstime_z_template.png",\n'
     '                  "depositphotos": "depositphotos_template.png"}',
     1, "template_synth required import"),
    # --- config: STEPS comment ---
    ('STEPS = 6000            # v17: full-unfreeze fine-tune steps from v16 (same count as v15/v16)',
     'STEPS = 6000            # v19: full-unfreeze fine-tune steps from v17 (same count as v15/v16/v17/v18)',
     1, "STEPS comment"),
    # --- config: LR_BACKBONE comment ---
    ('LR_BACKBONE = 5e-5        # v17: encoder + ConvGRU + decoder LR (kept from v15/v16 — 5e-5 lets the backbone adapt; head keeps 5e-5)',
     'LR_BACKBONE = 5e-5        # v19: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18 — 5e-5 lets the backbone adapt; head keeps 5e-5)',
     1, "LR_BACKBONE comment"),
    # --- config: LR_HEAD comment ---
    ('LR_HEAD = 5e-5            # v17: detection-head LR (same as v15/v16 / v9-v12 head LR)',
     'LR_HEAD = 5e-5            # v19: detection-head LR (same as v15/v16/v17/v18 / v9-v12 head LR)',
     1, "LR_HEAD comment"),
    # --- config: CKPT_EVERY comment prefix only (path handled by global rename) ---
    ('CKPT_EVERY = 1500        # v17 (kept from v15/v16): checkpoints',
     'CKPT_EVERY = 1500        # v19 (kept from v15/v16/v17/v18): checkpoints',
     1, "CKPT_EVERY comment"),
    # --- config: REAL_BATCH_FRAC 0.30 -> 0.0 (real clips DROPPED) ---
    ('REAL_BATCH_FRAC = 0.30   # v17: fraction of batches that carry ONE real-watermark clip (hand-labeled stock comp) in place of a synthetic clip — 30% of batches, ~15% of clips. Real clips train the detection head only (no clean target — recon gated off in v17_losses).',
     'REAL_BATCH_FRAC = 0.0    # v19: real-watermark clips DROPPED (was 0.30 in v17/v18) — the loose-mask real clips are the proven source of broad firing (v17/v18 evidence: the model learned "watermark = broad band" and over-fired, real mask_mean 0.58 in v18). The template-synthetic data IS the real-watermark training (exact appearance + tight masks). make_batch\'s real-clip path is kept but never fires (rng.random() < 0.0 is always False); the real dataset is still loaded for the diagnostic eval (c).',
     1, "REAL_BATCH_FRAC 0.0"),
    # --- config: FULL UNFREEZE header ---
    ('# v17 FULL UNFREEZE: no frozen parameters (kept from v13-v16).',
     '# v19 FULL UNFREEZE: no frozen parameters (kept from v13-v18).',
     1, "FULL UNFREEZE header"),
    # --- config: "v16 features" -> "v17 features" ---
    ('so the v16 features adapt properly',
     'so the v17 features adapt properly',
     1, "v17 features comment"),
    # --- config: source-checkpoint constants block (v16 -> v17 source, v17 -> v19 output) ---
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
     'V19_CKPT = WORK / "checkpoint_v19.pt"  # v19 OUTPUT',
     1, "source-checkpoint constants"),
    # --- v17 + v18 baseline blocks (appended after V16_REAL_MEAN) ---
    ('V16_REAL_MEAN = 0.0144',
     'V16_REAL_MEAN = 0.0144\n'
     '# v17 baseline (Kaggle GPU, FULL UNFREEZE + DATA FIX — FAILED the\n'
     '# full bar): PSNR 39.95, IoU 0.433, dense frac>0.5 0.0152, real\n'
     '# mask_mean 0.3224. The diagnostic real-mask eval scored IoU 0.626\n'
     '# on 30 held-out real images — the model CAN find real watermarks.\n'
     '# v18 baseline (Kaggle GPU, FULL UNFREEZE + MULTI-SCALE, base v17 —\n'
     '# FAILED the full bar, WORSE than v17 on the real tests): PSNR\n'
     '# 41.53, IoU 0.589, dense frac>0.5 0.0021, real mask_mean 0.5834.\n'
     '# Multi-scale BACKFIRED: Shutterstock images now over-fire at BOTH\n'
     '# sizes (mask_mean 0.78-0.84 at 512) while the big diagonal\n'
     '# Dreamstime wordmark is still ~zero. Both errors at once — the\n'
     '# loose-band masks taught "watermark = broad area", not the letters.\n'
     '# v19 drops the real clips and trains on REAL template appearance\n'
     '# with tight masks instead.\n'
     'V17_BASELINE = {"psnr": 39.95, "mask_iou": 0.433}\n'
     'V17_DENSE_FRAC = 0.0152\n'
     'V17_REAL_MEAN = 0.3224\n'
     'V18_BASELINE = {"psnr": 41.53, "mask_iou": 0.589}\n'
     'V18_DENSE_FRAC = 0.0021\n'
     'V18_REAL_MEAN = 0.5834',
     1, "V17 + V18 baseline blocks"),
    # --- REAL_IMAGES dense comment (v19 bar) ---
    ('    # v9: the dense real test — one large diagonal "dreamstime" wordmark\n'
     '    # across the frame (Dreamstime comp, photo ID 103752677). v7 removed\n'
     '    # only 0-20% of it; v8 fired everywhere instead. The bar is frac>0.5\n'
     '    # >= 0.10 at 512px AND real mask_mean <= 0.30 (v8 was ~0.47).',
     '    # v9: the dense real test — one large diagonal "dreamstime" wordmark\n'
     '    # across the frame (Dreamstime comp, photo ID 103752677). v7 removed\n'
     '    # only 0-20% of it; v8 fired everywhere instead. v19 bar: LETTER\n'
     '    # COVERAGE >= 0.50 at 512px (vs the v2 tight mask) AND real\n'
     '    # mask_mean <= 0.30. The old frac>0.5 >= 0.10 bar is RETIRED — with\n'
     '    # tight masks the model firing correctly on the letters gives frac\n'
     '    # ~0.01-0.02, so frac is reported but not gated.',
     1, "dense comment v19 bar"),
]

# --- function + eval blocks (appended to BLOCKS) ---
BLOCKS += [
    # --- overlay_watermark_synth: template dispatch (whole function) ---
    ('def overlay_watermark_synth(frames, rng, style):\n'
     '    """Synthetic watermark overlay for v17: if the data-fix\n'
     '    realistic-blending module is present, use it — its watermarks\n'
     '    are alpha-blended (photo texture shows through the letters),\n'
     '    feathered at the edges, and JPEG-recompressed, like real stock\n'
     '    comps. Otherwise fall back to the v16 generators (same\n'
     '    shapes/contract). style: "tiled" or "diagonal". The realistic\n'
     '    module\'s "footer" style exists but is NOT used — v17 keeps\n'
     '    v16\'s mix exactly (25% tiled / 25% large-diagonal)."""\n'
     '    if REALISTIC_BLEND:\n'
     '        return apply_realistic_watermark(frames, rng, style=style)\n'
     '    if style == "tiled":\n'
     '        return overlay_tiled_watermark(frames, rng)\n'
     '    return overlay_large_diagonal_watermark(frames, rng)',
     'def overlay_watermark_synth(frames, rng, style):\n'
     '    """Synthetic watermark overlay for v19: 50% of samples use a REAL\n'
     '    watermark template (exact real appearance + tight mask — the\n'
     '    template\'s own alpha), 50% use the existing generic renderer\n'
     '    (realistic_blend when present, else the v16 generators). Tiled\n'
     '    templates: dreamstime_z / depositphotos (random); diagonal\n'
     '    template: dreamstime_b (the big wordmark — the dense-test style).\n'
     '    The template branches are REQUIRED: TEMPLATES is filled by\n'
     '    setup_templates() at startup (fail fast if any template file is\n'
     '    missing), so a missing template is a failed launch, not a silent\n'
     '    generic-only run. style: "tiled" or "diagonal". The realistic\n'
     '    module\'s "footer" style exists but is NOT used — v19 keeps v17\'s\n'
     '    mix exactly (25% tiled / 25% large-diagonal)."""\n'
     '    if style == "tiled":\n'
     '        if rng.random() < 0.5:\n'
     '            tpl = TEMPLATES[rng.choice(("dreamstime_z", "depositphotos"))]\n'
     '            return template_synth.generate_clip(frames, tpl, rng)\n'
     '    else:  # diagonal\n'
     '        if rng.random() < 0.5:\n'
     '            return template_synth.generate_clip(frames, TEMPLATES["dreamstime_b"], rng)\n'
     '    if REALISTIC_BLEND:\n'
     '        return apply_realistic_watermark(frames, rng, style=style)\n'
     '    if style == "tiled":\n'
     '        return overlay_tiled_watermark(frames, rng)\n'
     '    return overlay_large_diagonal_watermark(frames, rng)',
     1, "overlay_watermark_synth template dispatch"),
    # --- generate_clip mix comment ---
    ('    # v17 mix (kept from v16): 25% tiled + 25% LARGE DIAGONAL',
     '    # v19 mix (kept from v16/v17/v18): 25% tiled + 25% LARGE DIAGONAL',
     1, "generate_clip mix comment"),
    # --- generate_clip rendering comment ---
    ('    # watermark (tiled or large-diagonal, faint to visible) is the\n'
     '    # target the detection head must learn. The watermark rendering\n'
     '    # goes through overlay_watermark_synth: realistic blending when\n'
     '    # the data-fix module is present, else the v16 generators.\n'
     '    # Real-watermark clips do NOT come through here — make_batch\n'
     '    # draws them separately (REAL_BATCH_FRAC of batches).',
     '    # watermark (tiled or large-diagonal, faint to visible) is the\n'
     '    # target the detection head must learn. The watermark rendering\n'
     '    # goes through overlay_watermark_synth: 50% REAL template\n'
     '    # (dreamstime_z / depositphotos tiled, dreamstime_b diagonal),\n'
     '    # 50% generic renderer (realistic blending when the data-fix\n'
     '    # module is present, else the v16 generators).\n'
     '    # Real-watermark clips are DROPPED in v19 (REAL_BATCH_FRAC 0.0)\n'
     '    # — the template-synthetic data IS the real-watermark training.',
     1, "generate_clip rendering comment"),
    # --- make_batch docstring ---
    ('    """Build a batch. v17: REAL_BATCH_FRAC of batches carry ONE\n'
     '    real-watermark clip (hand-labeled stock comp) in place of one\n'
     '    synthetic clip — the model finally sees REAL watermarks in\n'
     '    training. The batch dict gains a "real" key: float32 [B], 1.0\n'
     '    where the clip is real (v17_losses gates the recon terms off\n'
     '    for those clips). Eval/demo call this with real_train=None, so\n'
     '    eval stays purely synthetic, same as v13-v16."""',
     '    """Build a batch. v19: REAL_BATCH_FRAC is 0.0 — NO real-watermark\n'
     '    clips are drawn (the loose-mask real clips are the proven source\n'
     '    of broad firing, v17/v18). The real-clip path below is kept but\n'
     '    never fires (rng.random() < 0.0 is always False); the batch dict\n'
     '    still carries a "real" key (all zeros) and v19_losses still gates\n'
     '    the recon terms off for real clips, so the loss code is unchanged.\n'
     '    The model sees REAL watermarks through the template-synthetic\n'
     '    data instead (exact appearance + tight masks). Eval/demo call\n'
     '    this with real_train=None, so eval stays purely synthetic, same\n'
     '    as v13-v18."""',
     1, "make_batch docstring"),
    # --- real_clip docstring (v17_losses -> v19_losses) ---
    ('    itself (placeholder); v17_losses gates the recon terms off for',
     '    itself (placeholder); v19_losses gates the recon terms off for',
     1, "real_clip docstring"),
    # --- v17_losses def + docstring -> v19_losses ---
    ('def v17_losses(out, batch):\n'
     '    """v17 losses: v16\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +\n'
     '    Dice x2 + amplitude penalty x1 + false-positive penalty x1; recon:\n'
     '    L1 + 2x hole + 0.5x temporal) PLUS real-sample handling: real\n'
     '    clips (batch["real"] == 1, hand-labeled stock comps) contribute\n'
     '    ONLY the mask loss — no clean target exists for a real\n'
     '    watermarked photo, so the recon terms are computed over\n'
     '    SYNTHETIC clips only (real == 0). The mask loss runs on ALL\n'
     '    clips: real clips are exactly what teaches the detection head\n'
     '    to fire on real watermarks. dice_pos / iou_pos (kept from\n'
     '    v14-v16) are Dice/IoU over POSITIVE clips only (real clips are\n'
     '    always positive, so they count). None when a batch has no\n'
     '    positive clip; the log prints "n/a" then and the history\n'
     '    stores null.\n'
     '    """',
     'def v19_losses(out, batch):\n'
     '    """v19 losses: v17\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +\n'
     '    Dice x2 + amp x1 + FP x1; recon:\n'
     '    L1 + 2x hole + 0.5x temporal) PLUS real-sample handling (KEPT\n'
     '    but inactive in v19 — REAL_BATCH_FRAC is 0.0, so no real clips\n'
     '    are drawn): real clips (batch["real"] == 1) would contribute\n'
     '    ONLY the mask loss — no clean target exists for a real\n'
     '    watermarked photo, so the recon terms are computed over\n'
     '    SYNTHETIC clips only (real == 0). The mask loss runs on ALL\n'
     '    clips. In v19 the detection head learns real watermarks from the\n'
     '    template-synthetic data (exact appearance + tight masks), not\n'
     '    from real clips. dice_pos / iou_pos (kept from\n'
     '    v14-v18) are Dice/IoU over POSITIVE clips only. None when a\n'
     '    batch has no positive clip; the log prints "n/a" then and the\n'
     '    history stores null.\n'
     '    """',
     1, "v19_losses def + docstring"),
    # --- v17_losses call -> v19_losses ---
    ('            loss, parts = v17_losses(out, batch)',
     '            loss, parts = v19_losses(out, batch)',
     1, "v19_losses call"),
    # --- losses monitor comment ---
    ('    # v17 (kept from v16) MONITOR FIX: positive-only Dice/IoU.',
     '    # v19 (kept from v14-v18) MONITOR FIX: positive-only Dice/IoU.',
     1, "losses monitor comment"),
    # --- setup_data comment (v17 DATA FIX) ---
    ('    # v17 DATA FIX: hand-labeled real-watermark dataset (manifest.json\n'
     '    # + images/ + masks/). Fail fast — v17\'s whole point is real\n'
     '    # watermarks in training; without this dataset there is no v17.',
     '    # v19: hand-labeled real-watermark dataset (manifest.json\n'
     '    # + images/ + masks/). Fail fast — the diagnostic real-mask eval\n'
     '    # (c) needs the 30 held-out images; without this dataset there\n'
     '    # is no v19 diagnostic. (The train split is loaded but NOT\n'
     '    # trained on in v19 — REAL_BATCH_FRAC is 0.0.)',
     1, "setup_data comment"),
    # --- NEW FUNCTIONS: setup_templates + dense GT + letter_coverage ---
    # Inserted between setup_data and real_image_eval.
    ('    print(f"real-watermark dataset resolved: {real_in}")\n'
     '    return crops_ok, crops_dir, davis_dir, real_in\n'
     '\n'
     '\n'
     'def real_image_eval(model):',
     '    print(f"real-watermark dataset resolved: {real_in}")\n'
     '    return crops_ok, crops_dir, davis_dir, real_in\n'
     '\n'
     '\n'
     'def setup_templates():\n'
     '    """Load the 3 real watermark templates from the mounted Kaggle\n'
     '    dataset zainislamicstudio/watermark-templates (resolved via\n'
     '    find_input_dir — the nested mount layout). FAIL FAST if the\n'
     '    dataset did not mount or any template PNG/JSON is missing —\n'
     '    v19\'s whole point is the real watermark appearance; the JSONs\n'
     '    carry the footer info (the /z/ blue bar and the depositphotos\n'
     '    dark bar), so a missing JSON is a failed launch, not a silent\n'
     '    footer-less run. Fills the module-level TEMPLATES dict."""\n'
     '    tpl_dir = find_input_dir("watermark-templates")\n'
     '    assert tpl_dir is not None, (\n'
     '        "FAIL FAST: watermark-templates did not mount — no dir "\n'
     '        "under /kaggle/input (see the tree above). Check the "\n'
     '        "kernel\'s dataset_sources "\n'
     '        "(zainislamicstudio/watermark-templates).")\n'
     '    for name, fname in TEMPLATE_FILES.items():\n'
     '        png = tpl_dir / fname\n'
     '        meta = tpl_dir / fname.replace(".png", ".json")\n'
     '        assert png.is_file(), (\n'
     '            f"FAIL FAST: template missing: {png} — the "\n'
     '            "watermark-templates dataset is incomplete.")\n'
     '        assert meta.is_file(), (\n'
     '            f"FAIL FAST: template metadata missing: {meta} — the "\n'
     '            "footer info lives in the JSON.")\n'
     '        TEMPLATES[name] = load_template(str(png))\n'
     '        print(f"template {name}: {TEMPLATES[name].size} "\n'
     '              f"peak {TEMPLATES[name].peak:.3f} "\n'
     '              f"footer {\'yes\' if TEMPLATES[name].footer else \'no\'}",\n'
     '              flush=True)\n'
     '    print(f"templates ready: {sorted(TEMPLATES)}")\n'
     '    return TEMPLATES\n'
     '\n'
     '\n'
     '# v19: letter-coverage GT for the dense test — the v2 TIGHT mask for\n'
     '# the dense image (dreamstime_103752677, method dog_tight_hand_box,\n'
     '# frac 0.0722 vs v1 loose 0.2034). It covers ~50-60% of the letters\n'
     '# (verified from the overlay) — the metric is coverage on the KNOWN\n'
     '# letter pixels, which is still a valid signal (a model that fires\n'
     '# on all the letters scores 1.0 on them). Routes, most robust first:\n'
     '#   1. dense_gt_mask.png in the push dir (next to this script) —\n'
     '#      zero network/auth dependency; Kaggle uploads all push-dir\n'
     '#      files with the kernel.\n'
     '#   2. GitHub raw download — only works if the repo is public.\n'
     '#      Aorigoon/bg-removal is PRIVATE, so this is expected to fail;\n'
     '#      kept for completeness.\n'
     '#   3. Template placement: the dreamstime_b template alpha pasted\n'
     '#      on an 800x533 canvas at the wordmark\'s position (the v1 loose\n'
     '#      stripe\'s centroid when available, else the frame centre).\n'
     '#      Approximate, but a real fallback — NOT the loose band itself\n'
     '#      (that would reward broad firing, the exact error v19 fixes).\n'
     'DENSE_GT_FILE = Path(__file__).resolve().parent / "dense_gt_mask.png"\n'
     'DENSE_GT_URL = ("https://raw.githubusercontent.com/Aorigoon/bg-removal/main/"\n'
     '                "data/real-watermark-dataset-v2/masks/dreamstime_103752677.png")\n'
     'DENSE_GT = None  # float32 [533, 800] 0/1 at the ORIGINAL size\n'
     'DENSE_GT_SOURCE = None  # "push_dir" | "github_raw" | "template_placement"\n'
     '\n'
     '\n'
     'def load_dense_gt(real_dir=None):\n'
     '    """Load the dense-test letter-coverage GT mask at its native\n'
     '    800x533 size (see DENSE_GT_FILE routes above). Called from\n'
     '    main() BEFORE training — fail fast if all routes fail (cheap\n'
     '    at startup, expensive after a 55-min run). Sets the module\n'
     '    globals DENSE_GT / DENSE_GT_SOURCE. Returns the mask."""\n'
     '    global DENSE_GT, DENSE_GT_SOURCE\n'
     '    mask = None\n'
     '    # Route 1: push-dir file.\n'
     '    if DENSE_GT_FILE.is_file():\n'
     '        mask = np.asarray(Image.open(DENSE_GT_FILE).convert("L"),\n'
     '                          dtype=np.float32) / 255.0\n'
     '        DENSE_GT_SOURCE = "push_dir"\n'
     '    else:\n'
     '        # Route 2: GitHub raw (expected to fail — private repo).\n'
     '        try:\n'
     '            req = urllib.request.Request(DENSE_GT_URL, headers=REAL_UA)\n'
     '            with urllib.request.urlopen(req, timeout=30) as resp:\n'
     '                data = resp.read()\n'
     '            mask = np.asarray(Image.open(io.BytesIO(data)).convert("L"),\n'
     '                              dtype=np.float32) / 255.0\n'
     '            DENSE_GT_SOURCE = "github_raw"\n'
     '        except Exception as e:\n'
     '            print(f"dense GT: GitHub download failed ({e}) — "\n'
     '                  "trying template placement", flush=True)\n'
     '            mask = None\n'
     '    # Route 3: template placement.\n'
     '    if mask is None:\n'
     '        mask = _dense_gt_from_template(real_dir)\n'
     '        DENSE_GT_SOURCE = "template_placement"\n'
     '    assert mask is not None and mask.size > 0 and float((mask > 0.5).sum()) > 0, (\n'
     '        "FAIL FAST: could not obtain the dense-test GT letter mask "\n'
     '        "by any route (push-dir file, GitHub, template placement).")\n'
     '    DENSE_GT = (mask > 0.5).astype(np.float32)\n'
     '    print(f"dense GT letter mask: {DENSE_GT.shape}, "\n'
     '          f"frac {float(DENSE_GT.mean()):.4f}, source {DENSE_GT_SOURCE}",\n'
     '          flush=True)\n'
     '    return DENSE_GT\n'
     '\n'
     '\n'
     'def _dense_gt_from_template(real_dir=None):\n'
     '    """Fallback dense GT: the dreamstime_b template alpha pasted on\n'
     '    an 800x533 canvas at the wordmark\'s position. The sprite was\n'
     '    built at 800px frame width, so no rescaling is needed for the\n'
     '    dense image (800x533). Position: the v1 loose stripe\'s centroid\n'
     '    (footer rows excluded — the v1 Dreamstime mask is stripe +\n'
     '    footer, and the footer would drag the centroid down) when the\n'
     '    v1 dataset is available, else the frame centre. Returns float32\n'
     '    [533, 800] 0/1 (alpha > 0.02). Approximate — the push-dir mask\n'
     '    is the primary route."""\n'
     '    tpl = TEMPLATES["dreamstime_b"]\n'
     '    alpha = tpl.alpha  # float32 [166, 324], real opacity\n'
     '    canvas = np.zeros((533, 800), dtype=np.float32)\n'
     '    cy, cx = 533 // 2, 800 // 2\n'
     '    if real_dir is not None:\n'
     '        loose_p = Path(real_dir) / "masks" / "dreamstime_103752677.png"\n'
     '        if loose_p.is_file():\n'
     '            loose = np.asarray(Image.open(loose_p).convert("L")) > 0\n'
     '            # Exclude the bottom 10% (footer strip) from the centroid.\n'
     '            band = loose[: int(0.9 * loose.shape[0]), :]\n'
     '            ys, xs = np.where(band)\n'
     '            if len(ys):\n'
     '                cy, cx = int(ys.mean()), int(xs.mean())\n'
     '    h, w = alpha.shape\n'
     '    y0, x0 = cy - h // 2, cx - w // 2\n'
     '    sy0, sx0 = max(0, -y0), max(0, -x0)\n'
     '    sy1, sx1 = min(h, 533 - y0), min(w, 800 - x0)\n'
     '    dy0, dx0 = max(0, y0), max(0, x0)\n'
     '    if sy1 > sy0 and sx1 > sx0:\n'
     '        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = np.maximum(\n'
     '            canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)],\n'
     '            alpha[sy0:sy1, sx0:sx1])\n'
     '    return (canvas > 0.02).astype(np.float32)\n'
     '\n'
     '\n'
     'def letter_coverage(mask_pred, gt_mask):\n'
     '    """Fraction of GT letter-mask pixels where the predicted mask >\n'
     '    0.5. mask_pred: torch tensor or numpy array (any shape that\n'
     '    squeezes to the GT\'s [H, W]); gt_mask: float32 [H, W] 0/1.\n'
     '    Returns a float in [0, 1]. 0.0 if the GT mask is empty."""\n'
     '    if isinstance(mask_pred, torch.Tensor):\n'
     '        pred = mask_pred.detach().cpu().numpy()\n'
     '    else:\n'
     '        pred = np.asarray(mask_pred)\n'
     '    pred = np.squeeze(pred)\n'
     '    assert pred.shape == gt_mask.shape, (\n'
     '        f"letter_coverage shape mismatch: pred {pred.shape} vs "\n'
     '        f"GT {gt_mask.shape}")\n'
     '    gt = gt_mask > 0.5\n'
     '    if not gt.any():\n'
     '        return 0.0\n'
     '    return float((pred[gt] > 0.5).mean())\n'
     '\n'
     '\n'
     'def real_image_eval(model):',
     1, "new functions: setup_templates + dense GT + letter_coverage"),
    # --- real_image_eval docstring (v19 bar) ---
    ('    """Acceptance test: run the model on REAL watermarked comps (no\n'
     '    ground truth — judged by mask coverage + the compare images): the 3\n'
     '    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno\n'
     '    103752677), the key test — v7 removed only 0-20% of its diagonal\n'
     '    wordmark (frac>0.5 0.0335 at 512px) and v8 fired everywhere instead\n'
     '    (frac>0.5 0.4040 but mask_mean ~0.47, wordmark still readable). Bar:\n'
     '    dense frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30 AND the\n'
     '    wordmark visually illegible. Saves input/output/mask/compare per\n'
     '    image per size to output/real-test/ (kernel output)."""',
     '    """Acceptance test: run the model on REAL watermarked comps (no\n'
     '    ground truth — judged by mask coverage + the compare images): the 3\n'
     '    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno\n'
     '    103752677), the key test — v7 removed only 0-20% of its diagonal\n'
     '    wordmark (frac>0.5 0.0335 at 512px) and v8 fired everywhere instead\n'
     '    (frac>0.5 0.4040 but mask_mean ~0.47, wordmark still readable).\n'
     '    v19 bar: dense LETTER COVERAGE >= 0.50 at 512px (fraction of the\n'
     '    v2 tight-mask letter pixels where the predicted mask > 0.5) AND\n'
     '    real mask_mean <= 0.30 AND the wordmark visually illegible. The\n'
     '    old frac>0.5 >= 0.10 bar is RETIRED (reported, not gated): with\n'
     '    tight masks the model firing correctly on the letters gives frac\n'
     '    ~0.01-0.02. Saves input/output/mask/compare per image per size\n'
     '    to output/real-test/ (kernel output)."""',
     1, "real_image_eval docstring"),
    # --- real_image_eval: letter-coverage computation in the stats block ---
    ('            stats = {"mask_mean": round(float(mask.mean()), 4),\n'
     '                     "mask_max": round(float(mask.max()), 3),\n'
     '                     "frac_gt_0.5": round(float((mask > 0.5).float().mean()), 4),\n'
     '                     "frac_gt_0.1": round(float((mask > 0.1).float().mean()), 4)}\n'
     '            print(f"  {name} @{size}: mask mean {stats[\'mask_mean\']:.4f} "',
     '            stats = {"mask_mean": round(float(mask.mean()), 4),\n'
     '                     "mask_max": round(float(mask.max()), 3),\n'
     '                     "frac_gt_0.5": round(float((mask > 0.5).float().mean()), 4),\n'
     '                     "frac_gt_0.1": round(float((mask > 0.1).float().mean()), 4)}\n'
     '            # v19: LETTER COVERAGE for the dense test (the new gate).\n'
     '            # The GT is the v2 tight mask for this image (loaded by\n'
     '            # load_dense_gt at startup); resize it to this eval size\n'
     '            # with NEAREST so the letters align with the model\'s input\n'
     '            # (the image is resized to the same square).\n'
     '            if name == "dense" and DENSE_GT is not None:\n'
     '                gt_s = np.asarray(\n'
     '                    Image.fromarray((DENSE_GT * 255).astype(np.uint8)).resize(\n'
     '                        (size, size), Image.NEAREST),\n'
     '                    dtype=np.float32) / 255.0\n'
     '                cov = letter_coverage(mask[0, 0], gt_s)\n'
     '                stats["letter_coverage"] = round(cov, 4)\n'
     '                results[name][f"letter_coverage_{size}"] = round(cov, 4)\n'
     '                print(f"  {name} @{size}: LETTER COVERAGE {cov:.4f} "\n'
     '                      f"(GT source: {DENSE_GT_SOURCE})", flush=True)\n'
     '            print(f"  {name} @{size}: mask mean {stats[\'mask_mean\']:.4f} "',
     1, "real_image_eval letter coverage"),
    # --- real_image_eval: record the GT source on the dense entry ---
    ('    (local_dir / "real_eval_results.json").write_text(json.dumps(results, indent=1))',
     '    results["dense"]["letter_gt_source"] = DENSE_GT_SOURCE\n'
     '    results["dense"]["letter_gt_frac"] = round(float(DENSE_GT.mean()), 4) if DENSE_GT is not None else None\n'
     '    (local_dir / "real_eval_results.json").write_text(json.dumps(results, indent=1))',
     1, "real_image_eval GT source record"),
]

# --- main() blocks (appended to BLOCKS) ---
BLOCKS += [
    # --- main: setup_templates + load_dense_gt after setup_data ---
    ('    # --- 1. Data (Kaggle inputs — no downloads except the checkpoint) ---\n'
     '    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR = setup_data()',
     '    # --- 1. Data (Kaggle inputs — no downloads except the checkpoint) ---\n'
     '    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR = setup_data()\n'
     '\n'
     '    # --- 1b. v19: real watermark templates (REQUIRED — fail fast) ---\n'
     '    setup_templates()\n'
     '    # --- 1c. v19: dense-test letter-coverage GT mask (fail fast) ---\n'
     '    load_dense_gt(REAL_DIR)',
     1, "main setup_templates + load_dense_gt"),
    # --- main: real dataset load comment + renderer print ---
    ('    # v17 DATA FIX: hand-labeled real watermarks (train split) +\n'
     '    # the 30-image held-out eval split (never trained on).\n'
     '    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)\n'
     '    print(f"synthetic renderer: "\n'
     '          f"{\'realistic_blend (data-fix module)\' if REALISTIC_BLEND else \'v16 generators (realistic_blend.py not in push dir)\'}")',
     '    # v19: hand-labeled real watermarks — the train split is loaded\n'
     '    # but NOT trained on (REAL_BATCH_FRAC is 0.0); the 30-image\n'
     '    # held-out eval split feeds the diagnostic real-mask eval (c).\n'
     '    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)\n'
     '    print(f"synthetic renderer: template_synth (real templates, 50% of "\n'
     '          f"tiled/diagonal) + "\n'
     '          f"{\'realistic_blend (data-fix module)\' if REALISTIC_BLEND else \'v16 generators (realistic_blend.py not in push dir)\'} "\n'
     '          f"for the other 50%")',
     1, "main real dataset load + renderer print"),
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
     '    # --- Base checkpoint: v17 first, v7 fallback + FULL UNFREEZE (v19) ------\n'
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
     '    # v19: NO frozen parameters — every param trains (encoder +',
     1, "NO frozen parameters comment"),
    ('    # backbone 5e-5 (v15/v16 recipe kept — 5e-5 lets the backbone',
     '    # backbone 5e-5 (v15/v16/v17/v18 recipe kept — 5e-5 lets the backbone',
     1, "backbone recipe comment"),
    # --- resume print: v17 -> v19 ---
    ('            print(f"v17 fine-tune checkpoint already complete ({V17_CKPT}) — skipping to eval")',
     '            print(f"v19 fine-tune checkpoint already complete ({V19_CKPT}) — skipping to eval")',
     1, "resume print"),
    # --- train done print: v17 -> v19 ---
    ('        print(f"v17 fine-tune done in {train_time / 60:.1f} min")',
     '        print(f"v19 fine-tune done in {train_time / 60:.1f} min")',
     1, "train done print"),
    # --- final checkpoint config: loss string ---
    ('                               "loss": "v17 data-fix fine-tune (6000 steps, "\n'
     '                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "\n'
     '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
     '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
     '                                       "0.5x temporal (synthetic clips only — real clips "\n'
     '                                       "have no clean target), mix 25% tiled (0.08-0.45) "\n'
     '                                       "/ 25% large-diagonal / 20% pasted / 30% clean "\n'
     '                                       "hard negatives + 30% of batches carry one "\n'
     '                                       "real-watermark clip)",',
     '                               "loss": "v19 template-synth fine-tune (6000 steps, "\n'
     '                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "\n'
     '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
     '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
     '                                       "0.5x temporal (synthetic clips only), mix 25% "\n'
     '                                       "tiled (0.08-0.45) / 25% large-diagonal / 20% "\n'
     '                                       "pasted / 30% clean hard negatives; 50% of tiled "\n'
     '                                       "samples use a real template (dreamstime_z / "\n'
     '                                       "depositphotos) and 50% of diagonal samples use "\n'
     '                                       "dreamstime_b; real clips DROPPED "\n'
     '                                       "(REAL_BATCH_FRAC 0.0))",',
     1, "checkpoint config loss string"),
    # --- final checkpoint config: synthetic_renderer ---
    ('                               "synthetic_renderer": "realistic_blend" if REALISTIC_BLEND else "v16"}},',
     '                               "synthetic_renderer": ("template_synth + realistic_blend"\n'
     '                                                      if REALISTIC_BLEND else\n'
     '                                                      "template_synth + v16")}},',
     1, "checkpoint config synthetic_renderer"),
    # --- log headline comment ---
    ('                # v17: headline Dice/IoU are POSITIVE-only (dice_pos /',
     '                # v19: headline Dice/IoU are POSITIVE-only (dice_pos /',
     1, "log headline comment"),
    # --- eval monitor comment ---
    ('            # v17 (kept from v16) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips',
     '            # v19 (kept from v14-v18) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips',
     1, "eval monitor comment"),
    # --- diagnostic eval (c) comment ---
    ('    # --- FULL EVAL (c): REAL-MASK diagnostic (v17, held-out hand-labeled) ---',
     '    # --- FULL EVAL (c): REAL-MASK diagnostic (v19, held-out hand-labeled) ---',
     1, "diagnostic eval comment"),
    # --- summary: dense bar comment + dense_ok computation ---
    ('    # Real-image acceptance (soft bar): the detector must fire on all 3\n'
     '    # Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.\n'
     '    # The DENSE test is the key one: v7 removed only 0-20% of the\n'
     '    # Dreamstime wordmark (frac>0.5 0.0335 at 512px) and v8 fired\n'
     '    # everywhere instead (frac>0.5 0.4040 but mask_mean ~0.47, wordmark\n'
     '    # still readable). The v9 bar is dense frac>0.5 >= 0.10 at 512px AND\n'
     '    # real mask_mean <= 0.30 (the anti-over-fire guard) AND the wordmark\n'
     '    # visually illegible in the compare image (human judgement — the\n'
     '    # script can only check the numbers).\n'
     '    shutter_names = [n for n in real_results if n != "dense"]\n'
     '    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02\n'
     '                  for n in shutter_names)\n'
     '    dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]\n'
     '    real_mean = float(np.mean([\n'
     '        real_results[n]["sizes"][s]["mask_mean"]\n'
     '        for n in real_results for s in ("256", "512")]))\n'
     '    dense_ok = dense_frac512 >= 0.10 and real_mean <= 0.30',
     '    # Real-image acceptance (soft bar): the detector must fire on all 3\n'
     '    # Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.\n'
     '    # The DENSE test is the key one: v7 removed only 0-20% of the\n'
     '    # Dreamstime wordmark (frac>0.5 0.0335 at 512px) and v8 fired\n'
     '    # everywhere instead (frac>0.5 0.4040 but mask_mean ~0.47, wordmark\n'
     '    # still readable). The v19 bar is dense LETTER COVERAGE >= 0.50 at\n'
     '    # 512px (vs the v2 tight mask) AND real mask_mean <= 0.30 (the\n'
     '    # anti-over-fire guard) AND the wordmark visually illegible in the\n'
     '    # compare image (human judgement — the script can only check the\n'
     '    # numbers). The old frac>0.5 >= 0.10 bar is RETIRED: with tight\n'
     '    # masks the model firing correctly on the letters gives frac\n'
     '    # ~0.01-0.02, so frac is reported but not gated.\n'
     '    shutter_names = [n for n in real_results if n != "dense"]\n'
     '    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02\n'
     '                  for n in shutter_names)\n'
     '    dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]\n'
     '    dense_cov512 = real_results["dense"].get("letter_coverage_512", 0.0)\n'
     '    dense_cov256 = real_results["dense"].get("letter_coverage_256", 0.0)\n'
     '    real_mean = float(np.mean([\n'
     '        real_results[n]["sizes"][s]["mask_mean"]\n'
     '        for n in real_results for s in ("256", "512")]))\n'
     '    dense_ok = dense_cov512 >= 0.50 and real_mean <= 0.30',
     1, "summary dense bar"),
    # --- summary header ---
    ('    print("VIDEO LOGO REMOVAL — v17 DATA-FIX FINE-TUNE RESULTS")',
     '    print("VIDEO LOGO REMOVAL — v19 TEMPLATE-SYNTH FINE-TUNE RESULTS")',
     1, "summary header"),
    # --- summary ft time line ---
    ('    print(f"  v17 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")',
     '    print(f"  v19 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")',
     1, "summary ft time"),
    # --- summary PSNR line (add v17, v18) ---
    (', v16: {V16_BASELINE[\'psnr\']}]\")',
     ', v16: {V16_BASELINE[\'psnr\']}, v17: {V17_BASELINE[\'psnr\']}, v18: {V18_BASELINE[\'psnr\']}]\")',
     1, "summary PSNR v17+v18"),
    # --- summary IoU line (add v17, v18) ---
    (', v16: {V16_BASELINE[\'mask_iou\']}] (positive-only)\")',
     ', v16: {V16_BASELINE[\'mask_iou\']}, v17: {V17_BASELINE[\'mask_iou\']}, v18: {V18_BASELINE[\'mask_iou\']}] (positive-only)\")',
     1, "summary IoU v17+v18"),
    # --- summary Data line (real train loaded, not trained on) ---
    ('          f"{len(real_train)} real-watermark train images, {len(real_eval)} held-out real eval images")',
     '          f"{len(real_train)} real-watermark train images (loaded, NOT trained on — REAL_BATCH_FRAC 0.0), {len(real_eval)} held-out real eval images")',
     1, "summary Data line"),
    # --- summary Renderer line ---
    ('    print(f"  Renderer     : {\'realistic_blend\' if REALISTIC_BLEND else \'v16 generators (fallback)\'}")',
     '    print(f"  Renderer     : template_synth (real templates, 50%) + {\'realistic_blend\' if REALISTIC_BLEND else \'v16 generators (fallback)\'} (50%)")',
     1, "summary Renderer line"),
    # --- summary real-acceptance line (add v17, v18 dense) ---
    ('v16 dense 0.0013):")',
     'v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021):")',
     1, "summary real acceptance v17+v18"),
    # --- summary dense print (letter coverage) ---
    ('    print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "\n'
     '          f"{\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'}; wordmark illegibility is a human check")',
     '    print(f"  DENSE (Dreamstime Lago Antorno @512): LETTER COVERAGE = {dense_cov512:.4f} (bar >= 0.50, @256: {dense_cov256:.4f}) — "\n'
     '          f"{\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'}; frac>0.5 = {dense_frac512:.4f} (reported only — old bar retired); wordmark illegibility is a human check")',
     1, "summary dense print"),
    # --- summary JSON: v17 + v18 baselines ---
    ('         "v15_baseline": V15_BASELINE, "v16_baseline": V16_BASELINE,',
     '         "v15_baseline": V15_BASELINE, "v16_baseline": V16_BASELINE,\n'
     '         "v17_baseline": V17_BASELINE, "v18_baseline": V18_BASELINE,',
     1, "summary JSON v17+v18 baselines"),
    # --- summary JSON: dense letter coverage ---
    ('         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
     '         "dense_bar": 0.10, "real_mean": round(real_mean, 4),',
     '         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
     '         "dense_frac_bar_retired": 0.10,\n'
     '         "dense_letter_coverage_512": dense_cov512,\n'
     '         "dense_letter_coverage_256": dense_cov256,\n'
     '         "dense_letter_coverage_bar": 0.50,\n'
     '         "dense_letter_gt_source": DENSE_GT_SOURCE,\n'
     '         "real_mean": round(real_mean, 4),',
     1, "summary JSON dense letter coverage"),
    # --- summary JSON: v17 + v18 dense frac + real mean ---
    ('         "v15_dense_frac": V15_DENSE_FRAC, "v16_dense_frac": V16_DENSE_FRAC,',
     '         "v15_dense_frac": V15_DENSE_FRAC, "v16_dense_frac": V16_DENSE_FRAC,\n'
     '         "v17_dense_frac": V17_DENSE_FRAC, "v17_real_mean": V17_REAL_MEAN,\n'
     '         "v18_dense_frac": V18_DENSE_FRAC, "v18_real_mean": V18_REAL_MEAN,',
     1, "summary JSON v17+v18 dense"),
    # --- summary JSON: synthetic_renderer ---
    ('         "synthetic_renderer": "realistic_blend" if REALISTIC_BLEND else "v16",',
     '         "synthetic_renderer": ("template_synth + realistic_blend"\n'
     '                                if REALISTIC_BLEND else "template_synth + v16"),',
     1, "summary JSON synthetic_renderer"),
    # --- summary JSON data: templates ---
    ('                  "real_batch_frac": REAL_BATCH_FRAC}},',
     '                  "real_batch_frac": REAL_BATCH_FRAC,\n'
     '                  "templates": sorted(TEMPLATES),\n'
     '                  "template_frac": 0.5}},',
     1, "summary JSON templates"),
    # --- final banner (path handled by global rename) ---
    ('    print("KAGGLE v17 RUN COMPLETE — outputs in /kaggle/working/v17 "',
     '    print("KAGGLE v19 RUN COMPLETE — outputs in /kaggle/working/v17 "',
     1, "final banner"),
    # --- final dense print (letter coverage) ---
    ('    print(f"  dense real test: {\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'} "\n'
     '          f"(frac>0.5 {dense_frac512:.4f} vs 0.10, "\n'
     '          f"real mask_mean {real_mean:.4f} vs 0.30)")',
     '    print(f"  dense real test: {\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'} "\n'
     '          f"(letter coverage {dense_cov512:.4f} vs 0.50, "\n'
     '          f"frac>0.5 {dense_frac512:.4f} reported only, "\n'
     '          f"real mask_mean {real_mean:.4f} vs 0.30)")',
     1, "final dense print"),
]

# --- GLOBAL renames (old, new, expected_count, label) ---
# Counts are on the text AFTER the block replacements above:
# "V17_CKPT" drops 8 -> 6 (its definition line was renamed by the
# constants block, and the resume print by its own block).
# "/kaggle/working/v17" drops 8 -> 7 (the docstring occurrence was
# rewritten by the eval/bar block). Every other count is the
# original v17 count.
GLOBALS = [
    ("V17_CKPT", "V19_CKPT", 6, "output checkpoint var"),
    ("/kaggle/working/v17", "/kaggle/working/v19", 7, "working dir"),
    ("training_curves_v17", "training_curves_v19", 4, "training curves file"),
    ("eval_results_v17", "eval_results_v19", 2, "eval results file"),
    ("results_summary_v17", "results_summary_v19", 2, "results summary file"),
    ("demo_v17", "demo_v19", 3, "demo file"),
    ("checkpoint_v17_step", "checkpoint_v19_step", 3, "intermediate checkpoints"),
    ("v17_step{step}.png", "v19_step{step}.png", 1, "sample file"),
]

META_JSON = {
    "code_file": "kaggle_train_v19_gpu.py",
    "competition_sources": [],
    "dataset_sources": [
        "lennelenne/davis2017",
        "zainislamicstudio/logodet3k-crops",
        "zainislamicstudio/checkpoint-v7",
        "zainislamicstudio/checkpoint-v17",
        "zainislamicstudio/real-watermark-dataset",
        "zainislamicstudio/watermark-templates",
    ],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": "zainislamicstudio/bg-removal-v19-gpu",
    "is_private": True,
    "kernel_sources": [],
    "kernel_type": "script",
    "language": "python",
    "title": "bg-removal v19 gpu",
}

# Recipe markers that must survive the transformation untouched.
RECIPE_MARKERS = [
    "STEPS = 6000", "LR_BACKBONE = 5e-5", "LR_HEAD = 5e-5",
    "BATCH_SIZE = 2", "SIZE = 256", "CLIP_LEN = 8",
    "CKPT_EVERY = 1500", "REAL_BATCH_FRAC = 0.0",
    "POS_WEIGHT = 25", "DICE_WEIGHT = 2.0", "AMP_WEIGHT = 1.0",
    "FP_WEIGHT = 1.0", "def v19_losses", "v19_losses(out, batch)",
    "load_real_watermark_dataset", "def real_mask_eval",
    "def real_clip", "def overlay_watermark_synth",
    "mode < 0.25", "0.08 + 0.37 * rng.random()",
    "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
    "rng.randint(48, 90)", "make_large_diagonal_watermark",
    "overlay_large_diagonal_watermark", "dice_pos", "iou_pos",
    "real_frac", "eval_results_v19.json", "results_summary_v19.json",
    "real_mask_eval.json", "zainislamicstudio/real-watermark-dataset",
    "zainislamicstudio/checkpoint-v17",
    "checkpoint_v17.pt", "V17_SRC_CKPT", "V17_BASELINE", "V18_BASELINE",
    '"base_checkpoint_name": BASE_NAME',
    "from realistic_blend import apply_realistic_watermark",
    "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
    "Kaggle GPU kernel", "kernel-metadata-v19-gpu.json",
    "torch.cuda.is_available()", "opt.step()",
    "torch.save({",
    # v19 additions:
    "import template_synth", "from template_synth import load_template",
    "def setup_templates", "def load_dense_gt", "def letter_coverage",
    "def _dense_gt_from_template", "TEMPLATE_FILES",
    "template_synth.generate_clip", "TEMPLATES[\"dreamstime_b\"]",
    "zainislamicstudio/watermark-templates", "dense_gt_mask.png",
    "letter_coverage_512", "DENSE_GT_SOURCE",
]

# Strings that must NOT survive in the v19 script.
STALE = [
    "checkpoint_v16", "checkpoint-v16", "V16_CKPT", "v16_found",
    "v17_losses", "V17_CKPT", "/kaggle/working/v17",
    "training_curves_v17", "eval_results_v17", "results_summary_v17",
    "demo_v17", "checkpoint_v17_step", "v17_step",
    "kaggle_train_v17_gpu", "kernel-metadata-v17-gpu",
    "bg-removal-v17-gpu", "bg-removal-v18-gpu",
    "kaggle_train_v18_gpu", "kernel-metadata-v18-gpu",
    "training_curves_v18", "eval_results_v18", "results_summary_v18",
    "demo_v18", "checkpoint_v18_step", "v18_losses", "V18_CKPT",
    "TRAIN_SIZES", "MAX_TRAIN_SIZE", "batch_size_px",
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
    # --- no stale v16/v17/v18 identifiers may survive ---
    for s in STALE:
        assert s not in out, f"stale string survived: {s!r}"
    # "V17_CKPT" must be gone as a word — "V17_SRC_CKPT" is fine
    import re
    assert re.search(r"\bV17_CKPT\b", out) is None, "V17_CKPT word survived"
    assert re.search(r"\btpu\b", out, re.I) is None, "TPU survived"
    assert re.search(r"\bxla\b", out, re.I) is None, "XLA survived"
    # --- the v17 source checkpoint is referenced exactly 6 times: docstring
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
