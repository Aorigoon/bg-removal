#!/usr/bin/env python3
"""Build kaggle_train_v20_gpu.py from kaggle_train_v19_gpu.py (v19.1).

v20 = v19.1 recipe + MULTI-SCALE training (each batch 256px or 512px,
50/50) + base v19 (fallback v17, then v7). Everything else = v19.1
exactly. The v19.1 script is self-contained (template_synth INLINED)
because Kaggle's kernels push uploads ONLY the code file — this
builder never reintroduces a required local-file import (proven by
the v19 failure at 10s + the v17/v18 logs).

Method (same as the v18/v19 builders): exact-text replacements with
occurrence asserts, then stale checks + marker checks + compile.
The module docstring is replaced by boundary (first triple-quote
block).
"""
import py_compile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v19_gpu.py"
DST = HERE / "kaggle_train_v20_gpu.py"

NEW_DOCSTRING = '''"""Kaggle GPU kernel: bg-removal v20 — FULL-UNFREEZE fine-tune from
checkpoint_v19.pt (fallback: checkpoint_v17.pt, then
checkpoint_v7.pt), with MULTI-SCALE training (each batch 256px or
512px) on top of the v19.1 recipe (REAL watermark-template
synthetic data):
v19 FULL-BAR FAIL — dense letter coverage @512 = 0.1579 (bar
0.50), @256 = 0.4748 (nearly at bar). The template data WORKS at
the training size (256) but does not generalize to 512 — a scale
gap. Real mask_mean 0.2653 PASSED (first pass since v15). The
wordmark is still legible at both sizes. v18 tried multi-scale
and over-fired, BUT v18 used loose-mask real clips + generic
fonts; v20 uses the v19 recipe (real templates + tight masks +
NO real clips), so multi-scale gets one clean test with the
fixed data.
Recipe is otherwise v19.1 EXACTLY: full unfreeze (backbone
21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, loss
BCE pos_weight 25 + Dice x2 + amp x1 + FP x1 + recon L1 + 2x hole
+ 0.5x temporal, mix 25% tiled / 25% large-diagonal / 20% pasted /
30% clean, 70% single-frame / 30% 8-frame clips, template mix
(50% of tiled samples use a real template, 50% of diagonal
samples use dreamstime_b), REAL_BATCH_FRAC 0.0 (real clips
dropped), checkpoints every 1500 steps + final to
/kaggle/working/v20 (Kaggle's own storage — NO Drive, NO outputs
zip). Eval stays EXACTLY as v19: synthetic 20 held-out clips at
256 (positive-only IoU/F1) + REAL-image acceptance (3 Shutterstock
comps + dense Dreamstime at 256 AND 512) + diagnostic real-mask
IoU/F1 on the 30 held-out hand-labeled images at 256. Only
TRAINING is multi-scale. Bar: synthetic IoU > 0.3 AND PSNR > 25;
dense letter coverage >= 0.50 at 512px AND real mask_mean <= 0.30
AND the wordmark illegible. The old dense frac>0.5 >= 0.10 bar is
RETIRED (reported, not gated).

Input discovery: v11's recursive /kaggle/input search is KEPT
(v9/v10 failed because datasets did not mount at their documented
slugs; the v17 smoke test verified the nested layout
/kaggle/input/datasets/<owner>/<slug>/). setup_data FAILS FAST if
ANY dataset is missing — no DAVIS download fallback, no
procedural-crops fallback. Datasets: lennelenne/davis2017,
zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,
zainislamicstudio/checkpoint-v17, zainislamicstudio/checkpoint-v19,
zainislamicstudio/real-watermark-dataset,
zainislamicstudio/watermark-templates. (The script tries
find_input_file("checkpoint_v19.pt") first, falls back to v17,
then v7. The template PNGs + JSONs come from
watermark-templates. The template generator
(data-fix/template_synth.py) is INLINED in this script — Kaggle
kernels push uploads ONLY the code file, so the helper .py file
never arrived (v19 failed at 10s with ModuleNotFoundError).
No push-dir helper file is needed for the templates.)
DEVICE = torch.device("cuda") (Kaggle GPU — CUDA).

Kernel metadata: kernel-metadata-v20-gpu.json in this directory.
Push with: kaggle kernels push -p <push dir containing
kaggle_train_v20_gpu.py + the metadata>. (The push dir holds ONLY
the script + metadata — Kaggle uploads just the code file; the
script is self-contained.)

v19 checkpoint: ~256 MB (with optimizer state), step 6000, from the
Kaggle v19 GPU run (PSNR 38.78, IoU 0.447, dense letter coverage
@512 0.1579, @256 0.4748, real mask_mean 0.2653, dense frac>0.5
@512 0.029). v18 (multi-scale, base v17): PSNR 41.53, IoU 0.589,
dense frac 0.0021, real mask_mean 0.5834 — multi-scale backfired
with loose-mask data (over-fire at BOTH sizes).
"""'''


def main():
    src = SRC.read_text()

    # --- 1. Docstring by boundary -------------------------------------
    start = src.index('"""Kaggle GPU kernel')
    end = src.index('"""', start + 3) + 3
    old_doc = src[start:end]
    assert "v19.1" in old_doc, "docstring does not look like v19.1"
    assert "v20" not in old_doc, "docstring already mentions v20?"
    src = src[:start] + NEW_DOCSTRING + src[end:]

    # --- 2. Exact-text replacements -----------------------------------
    def rep(old, new, n=1):
        nonlocal src
        c = src.count(old)
        assert c == n, (f"expected {n} occurrence(s) of "
                        f"{old[:70]!r}, found {c}")
        src = src.replace(old, new)

    # --- config constants ---
    rep("STEPS = 6000            # v19: full-unfreeze fine-tune steps from v17 (same count as v15/v16/v17/v18)",
        "STEPS = 6000            # v20: full-unfreeze fine-tune steps from v19 (same count as v15/v16/v17/v18/v19)")
    rep("LR_BACKBONE = 5e-5        # v19: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18 — 5e-5 lets the backbone adapt; head keeps 5e-5)",
        "LR_BACKBONE = 5e-5        # v20: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18/v19 — 5e-5 lets the backbone adapt; head keeps 5e-5)")
    rep("LR_HEAD = 5e-5            # v19: detection-head LR (same as v15/v16/v17/v18 / v9-v12 head LR)",
        "LR_HEAD = 5e-5            # v20: detection-head LR (same as v15/v16/v17/v18/v19 / v9-v12 head LR)")
    rep("SIZE = 256              # same as v4",
        "SIZE = 256              # v20 EVAL size (kept from v19 — synthetic eval + diagnostic eval stay at 256 so the numbers compare with v19; training uses TRAIN_SIZES below)\n"
        "TRAIN_SIZES = (256, 512)  # v20 MULTI-SCALE: each training batch is randomly 256px or 512px (50/50)\n"
        "MAX_TRAIN_SIZE = 512    # v20: real-watermark dataset is loaded at this size and resized per batch in real_clip")
    rep("CKPT_EVERY = 1500        # v19 (kept from v15/v16/v17/v18): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v19 dir is the kernel output)",
        "CKPT_EVERY = 1500        # v20 (kept from v15/v16/v17/v18/v19): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v20 dir is the kernel output)")
    rep("REAL_BATCH_FRAC = 0.0    # v19: real-watermark clips DROPPED",
        "REAL_BATCH_FRAC = 0.0    # v20 (kept from v19): real-watermark clips DROPPED")

    # --- paths + base checkpoint vars ---
    rep("# Kaggle paths: NO Drive — everything lives in /kaggle/working/v19 (the\n"
        "# kernel's output directory, downloadable when the run finishes). No\n"
        "# permission taps, no mounts — the kernel runs unattended overnight.\n"
        "WORK = Path(\"/kaggle/working/v19\")",
        "# Kaggle paths: NO Drive — everything lives in /kaggle/working/v20 (the\n"
        "# kernel's output directory, downloadable when the run finishes). No\n"
        "# permission taps, no mounts — the kernel runs unattended overnight.\n"
        "WORK = Path(\"/kaggle/working/v20\")")
    rep("# v7 checkpoint (FALLBACK base): Kaggle input dataset\n"
        "# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if the v17\n"
        "# checkpoint is missing. No Drive link, no download.\n"
        "V7_CKPT = Path(\"/kaggle/input/checkpoint-v7/checkpoint_v7.pt\")\n"
        "# v17 source checkpoint (preferred base): Kaggle input dataset\n"
        "# zainislamicstudio/checkpoint-v17. Resolved at runtime via\n"
        "# find_input_file (nested mount); v7 is the fallback if it is\n"
        "# missing or too small. Fail fast if NEITHER exists.\n"
        "V17_SRC_CKPT = Path(\"/kaggle/input/checkpoint-v17/checkpoint_v17.pt\")\n"
        "V19_CKPT = WORK / \"checkpoint_v19.pt\"  # v19 OUTPUT",
        "# v7 checkpoint (LAST-RESORT base): Kaggle input dataset\n"
        "# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if BOTH the\n"
        "# v19 and v17 checkpoints are missing. No Drive link, no download.\n"
        "V7_CKPT = Path(\"/kaggle/input/checkpoint-v7/checkpoint_v7.pt\")\n"
        "# v19 source checkpoint (preferred base): Kaggle input dataset\n"
        "# zainislamicstudio/checkpoint-v19. Resolved at runtime via\n"
        "# find_input_file (nested mount); v17 is the fallback, then v7.\n"
        "# Fail fast if NONE exists.\n"
        "V19_SRC_CKPT = Path(\"/kaggle/input/checkpoint-v19/checkpoint_v19.pt\")\n"
        "# v17 source checkpoint (fallback base): Kaggle input dataset\n"
        "# zainislamicstudio/checkpoint-v17.\n"
        "V17_SRC_CKPT = Path(\"/kaggle/input/checkpoint-v17/checkpoint_v17.pt\")\n"
        "V20_CKPT = WORK / \"checkpoint_v20.pt\"  # v20 OUTPUT")
    rep("# v19 FULL UNFREEZE: no frozen parameters (kept from v13-v18).",
        "# v20 FULL UNFREEZE: no frozen parameters (kept from v13-v19).")
    rep("# LRs (backbone 5e-5, head 5e-5) so the v17 features adapt properly",
        "# LRs (backbone 5e-5, head 5e-5) so the v19 features adapt properly")

    # --- v19 baseline ---
    rep("V18_BASELINE = {\"psnr\": 41.53, \"mask_iou\": 0.589}\n"
        "V18_DENSE_FRAC = 0.0021\n"
        "V18_REAL_MEAN = 0.5834",
        "V18_BASELINE = {\"psnr\": 41.53, \"mask_iou\": 0.589}\n"
        "V18_DENSE_FRAC = 0.0021\n"
        "V18_REAL_MEAN = 0.5834\n"
        "# v19 baseline (Kaggle GPU, FULL UNFREEZE + REAL template-synthetic\n"
        "# data, base v17 — FAILED the full bar): PSNR 38.78, IoU 0.447,\n"
        "# dense letter coverage @512 0.1579 (bar 0.50), @256 0.4748 (nearly\n"
        "# at bar), real mask_mean 0.2653 (PASS — first pass since v15).\n"
        "# The template data WORKS at the training size (256) but does not\n"
        "# generalize to 512 — a SCALE gap. v18's multi-scale over-fired,\n"
        "# but v18 used loose-mask real clips + generic fonts; v20 gives\n"
        "# multi-scale one clean test with the fixed v19 data.\n"
        "V19_BASELINE = {\"psnr\": 38.78, \"mask_iou\": 0.447}\n"
        "V19_DENSE_COV512 = 0.1579\n"
        "V19_DENSE_COV256 = 0.4748\n"
        "V19_REAL_MEAN = 0.2653")

    # --- dense-test bar comments (current bar, kept from v19) ---
    rep("v19 bar: LETTER", "v20 bar (kept from v19): LETTER")
    rep("    v19 bar: dense LETTER COVERAGE >= 0.50 at 512px (fraction of the",
        "    v20 bar (kept from v19): dense LETTER COVERAGE >= 0.50 at 512px (fraction of the")
    rep("    # still readable). The v19 bar is dense LETTER COVERAGE >= 0.50 at",
        "    # still readable). The v20 bar (kept from v19) is dense LETTER COVERAGE >= 0.50 at")

    # --- save_to_drive helpers ---
    rep("# Kaggle: no Drive — /kaggle/working/v19 IS the output. The save/restore",
        "# Kaggle: no Drive — /kaggle/working/v20 IS the output. The save/restore")
    rep('    """No-op on Kaggle: files already live in /kaggle/working/v19."""',
        '    """No-op on Kaggle: files already live in /kaggle/working/v20."""')

    # --- overlay_watermark_synth docstring ---
    rep('    """Synthetic watermark overlay for v19: 50% of samples use a REAL',
        '    """Synthetic watermark overlay for v20: 50% of samples use a REAL')
    rep('    module\'s "footer" style exists but is NOT used — v19 keeps v17\'s',
        '    module\'s "footer" style exists but is NOT used — v20 keeps v19\'s')

    # --- generate_clip comments ---
    rep("    # v19 mix (kept from v16/v17/v18): 25% tiled + 25% LARGE DIAGONAL",
        "    # v20 mix (kept from v16/v17/v18/v19): 25% tiled + 25% LARGE DIAGONAL")
    rep("    # Real-watermark clips are DROPPED in v19 (REAL_BATCH_FRAC 0.0)",
        "    # Real-watermark clips are DROPPED in v20 (kept from v19; REAL_BATCH_FRAC 0.0)")

    # --- make_batch docstring ---
    rep('    """Build a batch. v19: REAL_BATCH_FRAC is 0.0 — NO real-watermark',
        '    """Build a batch. v20 (kept from v19): REAL_BATCH_FRAC is 0.0 — NO real-watermark')
    rep('    still carries a "real" key (all zeros) and v19_losses still gates',
        '    still carries a "real" key (all zeros) and v20_losses still gates')
    rep("    this with real_train=None, so eval stays purely synthetic, same\n"
        "    as v13-v18.\"\"\"",
        "    this with real_train=None, so eval stays purely synthetic, same\n"
        "    as v13-v19.\"\"\"")

    # --- real_clip: multi-scale resize (v18 pattern) ---
    rep("    itself (placeholder); v19_losses gates the recon terms off for",
        "    itself (placeholder); v20_losses gates the recon terms off for")
    rep("    img, mk = rng.choice(real_train)  # (uint8 [S,S,3], float32 [S,S])\n"
        "    wm = np.repeat(img[None], clip_len, axis=0)",
        "    img, mk = rng.choice(real_train)  # (uint8 [512,512,3], float32 [512,512])\n"
        "    # v20 MULTI-SCALE: real_train is loaded at MAX_TRAIN_SIZE (512);\n"
        "    # resize to this batch's size (256 or 512) — image LANCZOS, mask\n"
        "    # NEAREST to keep it binary.\n"
        "    if img.shape[0] != size:\n"
        "        img = np.asarray(Image.fromarray(img).resize((size, size), Image.LANCZOS),\n"
        "                         dtype=np.uint8)\n"
        "        mk = np.asarray(Image.fromarray((mk * 255).astype(np.uint8)).resize(\n"
        "            (size, size), Image.NEAREST), dtype=np.float32) / 255.0\n"
        "    wm = np.repeat(img[None], clip_len, axis=0)")

    # --- loader docstring ---
    rep("    SIZE (image LANCZOS, mask NEAREST to keep it binary). Eval is",
        "    the given size (image LANCZOS, mask NEAREST to keep it binary). Eval is")

    # --- losses rename ---
    rep("def v19_losses(out, batch):", "def v20_losses(out, batch):")
    rep('    """v19 losses: v17\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +',
        '    """v20 losses: v19\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +')
    rep("    but inactive in v19 — REAL_BATCH_FRAC is 0.0, so no real clips",
        "    but inactive in v20 (kept from v19) — REAL_BATCH_FRAC is 0.0, so no real clips")
    rep("    clips. In v19 the detection head learns real watermarks from the",
        "    clips. In v20 the detection head learns real watermarks from the")
    rep("    v14-v18) are Dice/IoU over POSITIVE clips only. None when a",
        "    v14-v19) are Dice/IoU over POSITIVE clips only. None when a")
    rep("            loss, parts = v19_losses(out, batch)",
        "            loss, parts = v20_losses(out, batch)")

    # --- setup_data comment ---
    rep("    # v19: hand-labeled real-watermark dataset (manifest.json\n"
        "    # + images/ + masks/). Fail fast — the diagnostic real-mask eval\n"
        "    # (c) needs the 30 held-out images; without this dataset there\n"
        "    # is no v19 diagnostic. (The train split is loaded but NOT\n"
        "    # trained on in v19 — REAL_BATCH_FRAC is 0.0.)",
        "    # v20 (kept from v19): hand-labeled real-watermark dataset\n"
        "    # (manifest.json + images/ + masks/). Fail fast — the diagnostic\n"
        "    # real-mask eval (c) needs the 30 held-out images; without this\n"
        "    # dataset there is no v20 diagnostic. (The train split is loaded\n"
        "    # but NOT trained on in v20 — REAL_BATCH_FRAC is 0.0.)")

    # --- main(): real dataset loading (v18 multi-scale pattern) ---
    rep("    # v19: hand-labeled real watermarks — the train split is loaded\n"
        "    # but NOT trained on (REAL_BATCH_FRAC is 0.0); the 30-image\n"
        "    # held-out eval split feeds the diagnostic real-mask eval (c).\n"
        "    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)",
        "    # v20 MULTI-SCALE (kept from v18): the real-watermark train split\n"
        "    # is loaded at MAX_TRAIN_SIZE (512) and resized per batch in\n"
        "    # real_clip (256 or 512); the eval split is loaded at SIZE (256)\n"
        "    # so the diagnostic real-mask eval (c) stays exactly comparable\n"
        "    # with v19 (IoU 0.227 — tight firing vs loose band masks).\n"
        "    # The train split is loaded but NOT trained on (REAL_BATCH_FRAC\n"
        "    # is 0.0); the 30-image held-out eval split feeds the diagnostic\n"
        "    # real-mask eval (c).\n"
        "    real_train, _ = load_real_watermark_dataset(REAL_DIR, MAX_TRAIN_SIZE)\n"
        "    _, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)")

    # --- base checkpoint resolution: v19 first, v17 fallback, v7 fallback ---
    rep("    # --- Base checkpoint: v17 first, v7 fallback + FULL UNFREEZE (v19) ------\n"
        "    v17_found = find_input_file(\"checkpoint_v17.pt\")\n"
        "    if v17_found is not None and v17_found.stat().st_size >= 100_000_000:\n"
        "        BASE_CKPT = v17_found\n"
        "        BASE_NAME = \"v17\"\n"
        "        _base = V17_BASELINE\n"
        "        print(f\"base checkpoint: v17 final ({BASE_CKPT}, \"\n"
        "              f\"{v17_found.stat().st_size / 1e6:.0f} MB)\")\n"
        "    else:\n"
        "        if v17_found is not None:\n"
        "            print(f\"checkpoint_v17.pt found but too small \"\n"
        "                  f\"({v17_found.stat().st_size} bytes) — falling back to v7\")\n"
        "        else:\n"
        "            print(\"checkpoint_v17.pt not found in /kaggle/input — \"\n"
        "                  \"falling back to v7\")\n"
        "        check_v7_checkpoint()  # fail-fast\n"
        "        BASE_CKPT = V7_CKPT\n"
        "        BASE_NAME = \"v7\"\n"
        "        _base = V7_BASELINE\n"
        "        print(f\"base checkpoint: v7 final fallback ({BASE_CKPT})\")",
        "    # --- Base checkpoint: v19 first, v17 fallback, v7 fallback + FULL UNFREEZE (v20) ------\n"
        "    v19_found = find_input_file(\"checkpoint_v19.pt\")\n"
        "    v17_found = find_input_file(\"checkpoint_v17.pt\")\n"
        "    if v19_found is not None and v19_found.stat().st_size >= 100_000_000:\n"
        "        BASE_CKPT = v19_found\n"
        "        BASE_NAME = \"v19\"\n"
        "        _base = V19_BASELINE\n"
        "        print(f\"base checkpoint: v19 final ({BASE_CKPT}, \"\n"
        "              f\"{v19_found.stat().st_size / 1e6:.0f} MB)\")\n"
        "    elif v17_found is not None and v17_found.stat().st_size >= 100_000_000:\n"
        "        if v19_found is not None:\n"
        "            print(f\"checkpoint_v19.pt found but too small \"\n"
        "                  f\"({v19_found.stat().st_size} bytes) — falling back to v17\")\n"
        "        else:\n"
        "            print(\"checkpoint_v19.pt not found in /kaggle/input — \"\n"
        "                  \"falling back to v17\")\n"
        "        BASE_CKPT = v17_found\n"
        "        BASE_NAME = \"v17\"\n"
        "        _base = V17_BASELINE\n"
        "        print(f\"base checkpoint: v17 fallback ({BASE_CKPT}, \"\n"
        "              f\"{v17_found.stat().st_size / 1e6:.0f} MB)\")\n"
        "    else:\n"
        "        if v19_found is not None:\n"
        "            print(f\"checkpoint_v19.pt found but too small \"\n"
        "                  f\"({v19_found.stat().st_size} bytes) — falling back to v7\")\n"
        "        elif v17_found is not None:\n"
        "            print(f\"checkpoint_v17.pt found but too small \"\n"
        "                  f\"({v17_found.stat().st_size} bytes) — falling back to v7\")\n"
        "        else:\n"
        "            print(\"checkpoint_v19.pt and checkpoint_v17.pt not found in \"\n"
        "                  \"/kaggle/input — falling back to v7\")\n"
        "        check_v7_checkpoint()  # fail-fast\n"
        "        BASE_CKPT = V7_CKPT\n"
        "        BASE_NAME = \"v7\"\n"
        "        _base = V7_BASELINE\n"
        "        print(f\"base checkpoint: v7 final fallback ({BASE_CKPT})\")")

    # --- main(): NO-frozen comment ---
    rep("    # v19: NO frozen parameters — every param trains (encoder +\n"
        "    # ConvGRU + decoder + detection head). Differential LRs:\n"
        "    # backbone 5e-5 (v15/v16/v17/v18 recipe kept — 5e-5 lets the backbone\n"
        "    # adapt; head keeps 5e-5).",
        "    # v20: NO frozen parameters — every param trains (encoder +\n"
        "    # ConvGRU + decoder + detection head). Differential LRs:\n"
        "    # backbone 5e-5 (v15/v16/v17/v18/v19 recipe kept — 5e-5 lets the backbone\n"
        "    # adapt; head keeps 5e-5).")

    # --- resume / skip logic ---
    rep("    if V19_CKPT.exists():", "    if V20_CKPT.exists():")
    rep("        ck9 = torch.load(V19_CKPT, map_location=\"cpu\")",
        "        ck9 = torch.load(V20_CKPT, map_location=\"cpu\")")
    rep("            print(f\"v19 fine-tune checkpoint already complete ({V19_CKPT}) — skipping to eval\")",
        "            print(f\"v20 fine-tune checkpoint already complete ({V20_CKPT}) — skipping to eval\")")
    rep("            curves = OUT / \"training_curves_v19.json\"",
        "            curves = OUT / \"training_curves_v20.json\"")
    rep("        ckpts = sorted(OUT.glob(\"checkpoint_v19_step*.pt\"))",
        "        ckpts = sorted(OUT.glob(\"checkpoint_v20_step*.pt\"))")

    # --- training loop: MULTI-SCALE batch size ---
    rep("            batch = {k: v.to(DEVICE) for k, v in\n"
        "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,\n"
        "                                static=static, real_train=real_train).items()}",
        "            # v20 MULTI-SCALE: each batch is randomly 256px or 512px\n"
        "            # (50/50). The model is fully convolutional (every size\n"
        "            # derives from the input shape), so no architecture change;\n"
        "            # every pipeline component (DAVIS frames, logo crops, real\n"
        "            # images+masks, template + generic synthetic generators)\n"
        "            # resizes to the batch size via make_batch's `size`\n"
        "            # argument. 512px batches are ~4x slower than 256px, so\n"
        "            # 6000 mixed steps take ~110-120 min on a T4 (v18's\n"
        "            # multi-scale 6000 steps took 116.6 min).\n"
        "            batch_size_px = 512 if rng.random() < 0.5 else 256\n"
        "            batch = {k: v.to(DEVICE) for k, v in\n"
        "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, batch_size_px,\n"
        "                                static=static, real_train=real_train).items()}")
    rep("            history.append({\"step\": step, \"clip_len\": clip_len, \"static\": static,",
        "            history.append({\"step\": step, \"clip_len\": clip_len, \"static\": static,\n"
        "                            \"size\": batch_size_px,")
    rep("                # v19: headline Dice/IoU are POSITIVE-only (dice_pos /",
        "                # v20: headline Dice/IoU are POSITIVE-only (dice_pos /")
    rep("                print(f\"step {step}/{STEPS} total {parts['total']:.4f} \"",
        "                print(f\"step {step}/{STEPS} size {batch_size_px} total {parts['total']:.4f} \"")
    rep("                (OUT / \"training_curves_v19.json\").write_text(json.dumps(history))",
        "                (OUT / \"training_curves_v20.json\").write_text(json.dumps(history))")
    rep("                save_contact_sheet(wm, co, mk, OUT / \"samples\" / f\"v19_step{step}.png\")",
        "                save_contact_sheet(wm, co, mk, OUT / \"samples\" / f\"v20_step{step}.png\")")
    rep("                            \"history\": history}, OUT / f\"checkpoint_v19_step{step}.pt\")",
        "                            \"history\": history}, OUT / f\"checkpoint_v20_step{step}.pt\")")
    rep("                save_to_drive(OUT / f\"checkpoint_v19_step{step}.pt\")",
        "                save_to_drive(OUT / f\"checkpoint_v20_step{step}.pt\")")
    rep("        print(f\"v19 fine-tune done in {train_time / 60:.1f} min\")",
        "        print(f\"v20 fine-tune done in {train_time / 60:.1f} min\")")

    # --- final checkpoint config + save ---
    rep("                               \"size\": SIZE, \"batch\": BATCH_SIZE,",
        "                               \"size\": \"multi-scale 256/512 per batch\", \"eval_size\": SIZE, \"batch\": BATCH_SIZE,")
    rep("                               \"loss\": \"v19 template-synth fine-tune (6000 steps, \"",
        "                               \"loss\": \"v20 multi-scale template-synth fine-tune (6000 steps, \"")
    rep("                   V19_CKPT)", "                   V20_CKPT)")
    rep("        (OUT / \"training_curves_v19.json\").write_text(json.dumps(history))",
        "        (OUT / \"training_curves_v20.json\").write_text(json.dumps(history))")
    rep("        save_to_drive(V19_CKPT)", "        save_to_drive(V20_CKPT)")
    rep("        save_to_drive(OUT / \"training_curves_v19.json\")",
        "        save_to_drive(OUT / \"training_curves_v20.json\")")
    rep("        print(f\"checkpoint saved: {V19_CKPT}\")",
        "        print(f\"checkpoint saved: {V20_CKPT}\")")

    # --- eval (a) + (c) + demo ---
    rep("            # v19 (kept from v14-v18) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips",
        "            # v20 (kept from v14-v19) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips")
    rep("    (OUT / \"eval_results_v19.json\").write_text(",
        "    (OUT / \"eval_results_v20.json\").write_text(")
    rep("    save_to_drive(OUT / \"eval_results_v19.json\")",
        "    save_to_drive(OUT / \"eval_results_v20.json\")")
    rep("    # --- FULL EVAL (c): REAL-MASK diagnostic (v19, held-out hand-labeled) ---",
        "    # --- FULL EVAL (c): REAL-MASK diagnostic (v20, held-out hand-labeled) ---")
    rep("    imageio.mimsave(str(WORK / \"demo_v19.mp4\"), demo_frames, fps=8,",
        "    imageio.mimsave(str(WORK / \"demo_v20.mp4\"), demo_frames, fps=8,")
    rep("    save_to_drive(WORK / \"demo_v19.mp4\")",
        "    save_to_drive(WORK / \"demo_v20.mp4\")")
    rep("    print(f\"demo saved: {WORK / 'demo_v19.mp4'} \"",
        "    print(f\"demo saved: {WORK / 'demo_v20.mp4'} \"")

    # --- results header + summary ---
    rep("    print(\"VIDEO LOGO REMOVAL — v19 TEMPLATE-SYNTH FINE-TUNE RESULTS\")",
        "    print(\"VIDEO LOGO REMOVAL — v20 MULTI-SCALE TEMPLATE-SYNTH FINE-TUNE RESULTS\")")
    rep("    print(f\"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}, v17: {V17_BASELINE['psnr']}, v18: {V18_BASELINE['psnr']}]\")",
        "    print(f\"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}, v17: {V17_BASELINE['psnr']}, v18: {V18_BASELINE['psnr']}, v19: {V19_BASELINE['psnr']}]\")")
    rep("    print(f\"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}, v17: {V17_BASELINE['mask_iou']}, v18: {V18_BASELINE['mask_iou']}] (positive-only)\")",
        "    print(f\"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}, v17: {V17_BASELINE['mask_iou']}, v18: {V18_BASELINE['mask_iou']}, v19: {V19_BASELINE['mask_iou']}] (positive-only)\")")
    rep("    print(f\"  v19 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})\")",
        "    print(f\"  v20 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})\")")
    rep("    print(\"  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021):\")",
        "    print(\"  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021, v19 dense 0.029):\")")
    rep("    (OUT / \"results_summary_v19.json\").write_text(json.dumps(",
        "    (OUT / \"results_summary_v20.json\").write_text(json.dumps(")
    rep("         \"v17_baseline\": V17_BASELINE, \"v18_baseline\": V18_BASELINE,",
        "         \"v17_baseline\": V17_BASELINE, \"v18_baseline\": V18_BASELINE,\n"
        "         \"v19_baseline\": V19_BASELINE,")
    rep("         \"v17_dense_frac\": V17_DENSE_FRAC, \"v17_real_mean\": V17_REAL_MEAN,\n"
        "         \"v18_dense_frac\": V18_DENSE_FRAC, \"v18_real_mean\": V18_REAL_MEAN,",
        "         \"v17_dense_frac\": V17_DENSE_FRAC, \"v17_real_mean\": V17_REAL_MEAN,\n"
        "         \"v18_dense_frac\": V18_DENSE_FRAC, \"v18_real_mean\": V18_REAL_MEAN,\n"
        "         \"v19_dense_cov512\": V19_DENSE_COV512,\n"
        "         \"v19_dense_cov256\": V19_DENSE_COV256, \"v19_real_mean\": V19_REAL_MEAN,")
    rep("                  \"real_batch_frac\": REAL_BATCH_FRAC,\n"
        "                  \"templates\": sorted(TEMPLATES),",
        "                  \"real_batch_frac\": REAL_BATCH_FRAC,\n"
        "                  \"train_sizes\": list(TRAIN_SIZES),\n"
        "                  \"templates\": sorted(TEMPLATES),")
    rep("    # every deliverable is already in /kaggle/working/v19 individually;",
        "    # every deliverable is already in /kaggle/working/v20 individually;")
    rep("    save_to_drive(OUT / \"results_summary_v19.json\")",
        "    save_to_drive(OUT / \"results_summary_v20.json\")")
    rep("    print(\"KAGGLE v19 RUN COMPLETE — outputs in /kaggle/working/v19 \"",
        "    print(\"KAGGLE v20 RUN COMPLETE — outputs in /kaggle/working/v20 \"")
    rep("    print(f\"  checkpoint: {V19_CKPT}\")",
        "    print(f\"  checkpoint: {V20_CKPT}\")")

    # --- 3. Stale checks (functional v19 identifiers must be gone) ------
    # NOTE: plain "v19" legitimately remains — V19_BASELINE, V19_SRC_CKPT,
    # and historical comments ("kept from v19", "v19 failed at 10s").
    for s in ["V19_CKPT", "v19_losses", "training_curves_v19",
              "checkpoint_v19_step", "results_summary_v19",
              "eval_results_v19", "demo_v19", "/kaggle/working/v19",
              "kernel-metadata-v19", "kaggle_train_v19_gpu.py",
              "v19_step", "import template_synth",
              "from template_synth"]:
        assert s not in src, f"stale {s!r} left in the built script"

    # --- 4. Marker checks ------------------------------------------------
    for mk in ["TRAIN_SIZES = (256, 512)", "MAX_TRAIN_SIZE = 512",
               "batch_size_px = 512 if rng.random() < 0.5 else 256",
               "V20_CKPT = WORK / \"checkpoint_v20.pt\"",
               "V19_SRC_CKPT = Path(\"/kaggle/input/checkpoint-v19/checkpoint_v19.pt\")",
               "V19_BASELINE = {\"psnr\": 38.78, \"mask_iou\": 0.447}",
               "def v20_losses(out, batch):",
               "\"size\": \"multi-scale 256/512 per batch\"",
               "INLINED template_synth", "ts_generate_clip",
               "find_input_file(\"checkpoint_v19.pt\")",
               "find_input_file(\"checkpoint_v17.pt\")",
               "real_train, _ = load_real_watermark_dataset(REAL_DIR, MAX_TRAIN_SIZE)",
               "_, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)",
               "\"train_sizes\": list(TRAIN_SIZES)"]:
        assert mk in src, f"marker missing: {mk!r}"

    # --- 5. Compile + write ---------------------------------------------
    compile(src, str(DST), "exec")
    DST.write_text(src)
    py_compile.compile(str(DST), doraise=True)
    print(f"built {DST} ({len(src)} bytes, {src.count(chr(10)) + 1} lines)")


if __name__ == "__main__":
    main()
