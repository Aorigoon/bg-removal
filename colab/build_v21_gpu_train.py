#!/usr/bin/env python3
"""Build kaggle_train_v21_gpu.py from kaggle_train_v19_gpu.py (v19.1).

v21 = v19.1 recipe (256px ONLY — NO multi-scale; multi-scale
backfired twice, v18 + v20) + REAL clips with the v3 TIGHT masks +
base v19 (fallback v17, then v7). Everything else = v19.1 exactly.
The v19.1 script is self-contained (template_synth INLINED)
because Kaggle's kernels push uploads ONLY the code file — this
builder never reintroduces a required local-file import (proven by
the v19 failure at 10s + the v17/v18 logs).

Method (same as the v18/v19/v20 builders): exact-text replacements
with occurrence asserts, then stale checks + marker checks +
compile. The module docstring is replaced by boundary (first
triple-quote block).
"""
import py_compile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v19_gpu.py"
DST = HERE / "kaggle_train_v21_gpu.py"

NEW_DOCSTRING = '''"""Kaggle GPU kernel: bg-removal v21 — FULL-UNFREEZE fine-tune from
checkpoint_v19.pt (fallback: checkpoint_v17.pt, then
checkpoint_v7.pt), with REAL clips from the v3 TIGHT-mask dataset
on top of the v19.1 recipe (REAL watermark-template synthetic data),
256px ONLY:
v19 FULL-BAR FAIL — dense letter coverage @512 = 0.1579 (bar 0.50),
@256 = 0.4748 (nearly at bar); real mask_mean 0.2653 PASSED. v20
(multi-scale, base v19) FULL-BAR FAIL — WORSE on the real test:
dense letter coverage @512 = 0.0658, @256 = 0.4694, real mask_mean
0.191 (PASS), synthetic IoU 0.498 / PSNR 40.40 (PASS). Multi-scale
backfired TWICE (v18 + v20): 512px training collapses the dense
coverage instead of fixing it. v21 goes back to 256px ONLY and
fixes the DATA again: the real train images are the only data with
the TRUE watermark appearance, but they were NOT trained on in
v19/v20 (REAL_BATCH_FRAC 0.0) because their v1 masks are LOOSE
bands that taught broad firing (v17/v18). v3 puts TIGHT masks on
the real images (template phase-aligned to each image's actual
watermark): 250 tight-mask images (template_phase_aligned 240 +
template_hand_placed 9 + hand_placed_estimated 1); the 58
no_template_loose images (Shutterstock 39 + 123RF 19) are EXCLUDED
— loose masks are the proven broad-firing source. The dense test
image + all 30 eval images are NOT in v3 (excluded at build time —
no leakage). v21 trains on real clips (30% of batches, mask-loss
only — no clean target exists for a real comp) PLUS the v19
template-synthetic data.
Recipe is otherwise v19.1 EXACTLY: full unfreeze (backbone 21.86M
@ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, 256px ONLY, loss
BCE pos_weight 25 + Dice x2 + amp x1 + FP x1 + recon L1 + 2x hole
+ 0.5x temporal, mix 25% tiled / 25% large-diagonal / 20% pasted /
30% clean, 70% single-frame / 30% 8-frame clips, template mix
(50% of tiled samples use a real template, 50% of diagonal
samples use dreamstime_b), REAL_BATCH_FRAC 0.30 (v3 tight pool),
checkpoints every 1500 steps + final to /kaggle/working/v21
(Kaggle's own storage — NO Drive, NO outputs zip). Eval stays
EXACTLY as v19: synthetic 20 held-out clips at 256 (positive-only
IoU/F1) + REAL-image acceptance (3 Shutterstock comps + dense
Dreamstime at 256 AND 512) + diagnostic real-mask IoU/F1 on the
30 held-out hand-labeled images at 256. Bar: synthetic IoU > 0.3
AND PSNR > 25; dense letter coverage >= 0.50 at 512px AND real
mask_mean <= 0.30 AND the wordmark illegible. The old dense
frac>0.5 >= 0.10 bar is RETIRED (reported, not gated).

Input discovery: v11's recursive /kaggle/input search is KEPT
(v9/v10 failed because datasets did not mount at their documented
slugs; the v17 smoke test verified the nested layout
/kaggle/input/datasets/<owner>/<slug>/). setup_data FAILS FAST if
ANY dataset is missing — no DAVIS download fallback, no
procedural-crops fallback. Datasets: lennelenne/davis2017,
zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,
zainislamicstudio/checkpoint-v17, zainislamicstudio/checkpoint-v19,
zainislamicstudio/real-watermark-dataset (v1 — diagnostic eval +
dense-GT centroid), zainislamicstudio/real-watermark-dataset-v3
(v3 — the 250-image tight-mask TRAINING pool),
zainislamicstudio/watermark-templates. (The script tries
find_input_file("checkpoint_v19.pt") first, falls back to v17,
then v7. The template PNGs + JSONs come from
watermark-templates. The template generator
(data-fix/template_synth.py) is INLINED in this script — Kaggle
kernels push uploads ONLY the code file, so the helper .py file
never arrived (v19 failed at 10s with ModuleNotFoundError).
No push-dir helper file is needed for the templates.)
DEVICE = torch.device("cuda") (Kaggle GPU — CUDA).

Kernel metadata: kernel-metadata-v21-gpu.json in this directory.
Push with: kaggle kernels push -p <push dir containing
kaggle_train_v21_gpu.py + the metadata>. (The push dir holds ONLY
the script + metadata — Kaggle uploads just the code file; the
script is self-contained.)

v20 checkpoint: ~256 MB (with optimizer state), step 6000, from the
Kaggle v20 GPU run (PSNR 40.40, IoU 0.498, dense letter coverage
@512 0.0658, @256 0.4694, real mask_mean 0.191, dense frac>0.5
@512 0.012). v19 (base v17): PSNR 38.78, IoU 0.447, dense letter
coverage @512 0.1579, @256 0.4748, real mask_mean 0.2653, dense
frac>0.5 @512 0.029.
"""'''

# The new v3 tight-mask loader, inserted after
# load_real_watermark_dataset (the v1 loader, kept for the
# diagnostic eval). It filters the v3 manifest by `method` and
# asserts the pool is exactly 250.
V3_LOADER = '''

def load_real_watermark_dataset_v3(real_dir, size):
    """Load the v3 TIGHT-mask real-watermark dataset (data-fix):
    manifest.json + images/<id>.jpg + masks/<id>.png (binary 0/255,
    same size as the image). The v3 manifest carries a `method` per
    entry; ONLY the tight-mask methods are kept:
    template_phase_aligned (240), template_hand_placed (9),
    hand_placed_estimated (1) — 250 images total. The 58
    no_template_loose entries (Shutterstock 39 + 123RF 19) are
    EXCLUDED: loose masks are the proven broad-firing source
    (v17/v18). The dense test image (dreamstime_103752677) and the
    30 v1 eval images are NOT in v3 at all (excluded at build time
    — no test leakage). Returns the 250-image train pool, resized
    to SIZE (image LANCZOS, mask NEAREST to keep it binary). Fail
    fast if the pool is not exactly 250."""
    TIGHT_METHODS = {"template_phase_aligned", "template_hand_placed",
                     "hand_placed_estimated"}
    real_dir = Path(real_dir)
    manifest = json.loads((real_dir / "manifest.json").read_text())
    assert manifest, "FAIL FAST: v3 real-watermark manifest.json is empty"
    pool = []
    n_loose = 0
    for m in manifest:
        if m.get("method") not in TIGHT_METHODS:
            n_loose += 1
            continue
        img_p = real_dir / "images" / f"{m['id']}.jpg"
        mask_p = real_dir / "masks" / f"{m['id']}.png"
        assert img_p.is_file(), f"FAIL FAST: v3 real image missing: {img_p}"
        assert mask_p.is_file(), f"FAIL FAST: v3 real mask missing: {mask_p}"
        img = np.asarray(Image.open(img_p).convert("RGB").resize(
            (size, size), Image.LANCZOS), dtype=np.uint8)
        mk = np.asarray(Image.open(mask_p).convert("L").resize(
            (size, size), Image.NEAREST), dtype=np.float32) / 255.0
        pool.append((img, (mk > 0.5).astype(np.float32)))
    assert len(pool) == 250, ("FAIL FAST: v3 tight-mask pool has "
                              f"{len(pool)} images (expected exactly 250)")
    print(f"v3 real-watermark dataset: {len(pool)} tight-mask train "
          f"images ({n_loose} loose excluded)")
    return pool
'''


def main():
    src = SRC.read_text()

    # --- 1. Docstring by boundary -------------------------------------
    start = src.index('"""Kaggle GPU kernel')
    end = src.index('"""', start + 3) + 3
    old_doc = src[start:end]
    assert "v19.1" in old_doc, "docstring does not look like v19.1"
    assert "v21" not in old_doc, "docstring already mentions v21?"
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
        "STEPS = 6000            # v21: full-unfreeze fine-tune steps from v19 (same count as v15/v16/v17/v18/v19/v20)")
    rep("LR_BACKBONE = 5e-5        # v19: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18 — 5e-5 lets the backbone adapt; head keeps 5e-5)",
        "LR_BACKBONE = 5e-5        # v21: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18/v19/v20 — 5e-5 lets the backbone adapt; head keeps 5e-5)")
    rep("LR_HEAD = 5e-5            # v19: detection-head LR (same as v15/v16/v17/v18 / v9-v12 head LR)",
        "LR_HEAD = 5e-5            # v21: detection-head LR (same as v15/v16/v17/v18/v19/v20 / v9-v12 head LR)")
    rep("SIZE = 256              # same as v4",
        "SIZE = 256              # v21 TRAIN + EVAL size (kept from v19 — training and eval stay at 256 so the numbers compare with v19; see TRAIN_SIZES)\n"
        "TRAIN_SIZES = (256,)    # v21: 256px ONLY — multi-scale backfired TWICE (v18 over-fired at both sizes with loose-mask data; v20 collapsed the 512 dense coverage to 0.0658, worse than v19's 0.1579). One entry: every batch is 256px.")
    rep("CKPT_EVERY = 1500        # v19 (kept from v15/v16/v17/v18): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v19 dir is the kernel output)",
        "CKPT_EVERY = 1500        # v21 (kept from v15/v16/v17/v18/v19/v20): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v21 dir is the kernel output)")
    rep("REAL_BATCH_FRAC = 0.0    # v19: real-watermark clips DROPPED (was 0.30 in v17/v18) — the loose-mask real clips are the proven source of broad firing (v17/v18 evidence: the model learned \"watermark = broad band\" and over-fired, real mask_mean 0.58 in v18). The template-synthetic data IS the real-watermark training (exact appearance + tight masks). make_batch's real-clip path is kept but never fires (rng.random() < 0.0 is always False); the real dataset is still loaded for the diagnostic eval (c).",
        "REAL_BATCH_FRAC = 0.30   # v21: real-watermark clips are BACK — from the v3 TIGHT-mask pool (250 images, mask-loss-only, same path as v17: 30% of batches carry ONE real clip). The v1 loose-mask clips were the proven broad-firing source (v17/v18: the model learned \"watermark = broad band\" and over-fired, real mask_mean 0.58 in v18) — v3's masks are template phase-aligned to each image's actual watermark, so the head learns the letters, not a band. The 58 no_template_loose images are EXCLUDED by the v3 loader. The v1 dataset is still loaded for the diagnostic eval (c).")

    # --- paths + base checkpoint vars ---
    rep("# Kaggle paths: NO Drive — everything lives in /kaggle/working/v19 (the\n"
        "# kernel's output directory, downloadable when the run finishes). No\n"
        "# permission taps, no mounts — the kernel runs unattended overnight.\n"
        "WORK = Path(\"/kaggle/working/v19\")",
        "# Kaggle paths: NO Drive — everything lives in /kaggle/working/v21 (the\n"
        "# kernel's output directory, downloadable when the run finishes). No\n"
        "# permission taps, no mounts — the kernel runs unattended overnight.\n"
        "WORK = Path(\"/kaggle/working/v21\")")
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
        "V21_CKPT = WORK / \"checkpoint_v21.pt\"  # v21 OUTPUT")
    rep("# v19 FULL UNFREEZE: no frozen parameters (kept from v13-v18).",
        "# v21 FULL UNFREEZE: no frozen parameters (kept from v13-v20).")
    rep("# LRs (backbone 5e-5, head 5e-5) so the v17 features adapt properly",
        "# LRs (backbone 5e-5, head 5e-5) so the v19 features adapt properly")

    # --- v19 + v20 baselines ---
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
        "# generalize to 512 — a SCALE gap.\n"
        "V19_BASELINE = {\"psnr\": 38.78, \"mask_iou\": 0.447}\n"
        "V19_DENSE_FRAC = 0.029\n"
        "V19_DENSE_COV512 = 0.1579\n"
        "V19_DENSE_COV256 = 0.4748\n"
        "V19_REAL_MEAN = 0.2653\n"
        "# v20 baseline (Kaggle GPU, FULL UNFREEZE + MULTI-SCALE, base v19 —\n"
        "# FAILED the full bar, WORSE than v19 on the real test): PSNR\n"
        "# 40.40, IoU 0.498, dense letter coverage @512 0.0658 (bar 0.50),\n"
        "# @256 0.4694, real mask_mean 0.191 (PASS). Multi-scale backfired\n"
        "# a SECOND time (v18 + v20): 512px training collapses the dense\n"
        "# coverage instead of fixing it. v21 returns to 256px ONLY and\n"
        "# trains on the real images with v3 TIGHT masks instead.\n"
        "V20_BASELINE = {\"psnr\": 40.40, \"mask_iou\": 0.498}\n"
        "V20_DENSE_FRAC = 0.012\n"
        "V20_DENSE_COV512 = 0.0658\n"
        "V20_DENSE_COV256 = 0.4694\n"
        "V20_REAL_MEAN = 0.191")

    # --- dense-test bar comments (current bar, kept from v19) ---
    rep("v19 bar: LETTER", "v21 bar (kept from v19): LETTER")
    # NOTE: the two "v19 bar" mentions INSIDE real_image_eval (its
    # docstring + the LETTER COVERAGE comment) are deliberately NOT
    # renamed — the eval suite must be byte-identical to v19's (the
    # validator compares the eval function bodies), and it IS the
    # v19 bar, kept in v21.
    rep("    # still readable). The v19 bar is dense LETTER COVERAGE >= 0.50 at",
        "    # still readable). The v21 bar (kept from v19) is dense LETTER COVERAGE >= 0.50 at")

    # --- save_to_drive helpers ---
    rep("# Kaggle: no Drive — /kaggle/working/v19 IS the output. The save/restore",
        "# Kaggle: no Drive — /kaggle/working/v21 IS the output. The save/restore")
    rep('    """No-op on Kaggle: files already live in /kaggle/working/v19."""',
        '    """No-op on Kaggle: files already live in /kaggle/working/v21."""')

    # --- overlay_watermark_synth docstring ---
    rep('    """Synthetic watermark overlay for v19: 50% of samples use a REAL',
        '    """Synthetic watermark overlay for v21: 50% of samples use a REAL')
    rep('    module\'s "footer" style exists but is NOT used — v19 keeps v17\'s',
        '    module\'s "footer" style exists but is NOT used — v21 keeps v19\'s')

    # --- generate_clip comments ---
    rep("    # v19 mix (kept from v16/v17/v18): 25% tiled + 25% LARGE DIAGONAL",
        "    # v21 mix (kept from v16/v17/v18/v19/v20): 25% tiled + 25% LARGE DIAGONAL")
    rep("    # Real-watermark clips are DROPPED in v19 (REAL_BATCH_FRAC 0.0)\n"
        "    # — the template-synthetic data IS the real-watermark training.",
        "    # Real-watermark clips are drawn by make_batch in v21 (REAL_BATCH_FRAC\n"
        "    # 0.30, v3 TIGHT-mask pool) — generate_clip only makes SYNTHETIC clips.")

    # --- make_batch docstring ---
    rep('    """Build a batch. v19: REAL_BATCH_FRAC is 0.0 — NO real-watermark\n'
        '    clips are drawn (the loose-mask real clips are the proven source\n'
        '    of broad firing, v17/v18). The real-clip path below is kept but\n'
        '    never fires (rng.random() < 0.0 is always False); the batch dict\n'
        '    still carries a "real" key (all zeros) and v19_losses still gates\n'
        '    the recon terms off for real clips, so the loss code is unchanged.\n'
        '    The model sees REAL watermarks through the template-synthetic\n'
        '    data instead (exact appearance + tight masks). Eval/demo call\n'
        '    this with real_train=None, so eval stays purely synthetic, same\n'
        '    as v13-v18."""',
        '    """Build a batch. v21: REAL_BATCH_FRAC is 0.30 — 30% of batches\n'
        '    carry ONE real-watermark clip from the v3 TIGHT-mask pool (250\n'
        '    images; the 58 loose-mask entries are excluded by the loader —\n'
        '    loose masks are the proven broad-firing source, v17/v18). The\n'
        '    batch dict carries a "real" key (1.0 for the real clip) and\n'
        '    v21_losses gates the recon terms off for real clips (no clean\n'
        '    target exists for a real comp — mask loss only). The model ALSO\n'
        '    sees REAL watermarks through the template-synthetic data (exact\n'
        '    appearance + tight masks). Eval/demo call this with\n'
        '    real_train=None, so eval stays purely synthetic, same as\n'
        '    v13-v20."""')

    # --- real_clip docstring ---
    rep("    itself (placeholder); v19_losses gates the recon terms off for",
        "    itself (placeholder); v21_losses gates the recon terms off for")

    # --- NEW: v3 tight-mask loader (inserted after the v1 loader) ---
    rep('    print(f"real-watermark dataset: {len(train)} train + {len(ev)} "\n'
        '          f"held-out eval samples")\n'
        "    return train, ev",
        '    print(f"real-watermark dataset: {len(train)} train + {len(ev)} "\n'
        '          f"held-out eval samples")\n'
        "    return train, ev" + V3_LOADER)

    # --- losses rename + docstring (real clips ACTIVE in v21) ---
    rep("def v19_losses(out, batch):", "def v21_losses(out, batch):")
    rep('    """v19 losses: v17\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +\n'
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
        '    """v21 losses: v19\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +\n'
        '    Dice x2 + amp x1 + FP x1; recon:\n'
        '    L1 + 2x hole + 0.5x temporal) PLUS real-sample handling (ACTIVE\n'
        '    in v21 — REAL_BATCH_FRAC is 0.30, so 30% of batches carry one\n'
        '    real clip from the v3 tight pool): real clips (batch["real"] ==\n'
        '    1) contribute ONLY the mask loss — no clean target exists for a\n'
        '    real watermarked photo, so the recon terms are computed over\n'
        '    SYNTHETIC clips only (real == 0). The mask loss runs on ALL\n'
        '    clips. In v21 the detection head learns real watermarks from the\n'
        '    v3 tight-mask real clips AND the template-synthetic data (exact\n'
        '    appearance + tight masks). dice_pos / iou_pos (kept from\n'
        '    v14-v20) are Dice/IoU over POSITIVE clips only. None when a\n'
        '    batch has no positive clip; the log prints "n/a" then and the\n'
        '    history stores null.\n'
        '    """')
    rep("    # v19 (kept from v14-v18) MONITOR FIX: positive-only Dice/IoU.",
        "    # v21 (kept from v14-v20) MONITOR FIX: positive-only Dice/IoU.")
    rep("            loss, parts = v19_losses(out, batch)",
        "            loss, parts = v21_losses(out, batch)")

    # --- setup_data: docstring return + v1 comment + v3 discovery ---
    rep("    Returns (crops_ok, crops_dir, davis_dir, real_dir).\"\"\"",
        "    Returns (crops_ok, crops_dir, davis_dir, real_dir, real_v3_dir).\"\"\"")
    rep("    # v19: hand-labeled real-watermark dataset (manifest.json\n"
        "    # + images/ + masks/). Fail fast — the diagnostic real-mask eval\n"
        "    # (c) needs the 30 held-out images; without this dataset there\n"
        "    # is no v19 diagnostic. (The train split is loaded but NOT\n"
        "    # trained on in v19 — REAL_BATCH_FRAC is 0.0.)",
        "    # v21: hand-labeled real-watermark dataset v1 (manifest.json\n"
        "    # + images/ + masks/). Fail fast — the diagnostic real-mask eval\n"
        "    # (c) needs the 30 held-out images and the dense-GT centroid\n"
        "    # needs the v1 dense mask; without this dataset there is no v21\n"
        "    # diagnostic. (The v1 train split is loaded but NOT trained on\n"
        "    # in v21 — the v3 dataset is the training pool.)")
    rep('    print(f"real-watermark dataset resolved: {real_in}")\n'
        "    return crops_ok, crops_dir, davis_dir, real_in",
        '    print(f"real-watermark dataset resolved: {real_in}")\n'
        "\n"
        "    # v21: the v3 TIGHT-mask real-watermark dataset (manifest.json\n"
        "    # + images/ + masks/) — the TRAINING pool. 308 train images;\n"
        "    # the loader keeps only the 250 tight-mask entries (method\n"
        "    # template_phase_aligned / template_hand_placed /\n"
        "    # hand_placed_estimated) and asserts the pool size. Fail fast —\n"
        "    # without this dataset there is no v21 real-clip training.\n"
        '    real_v3_in = find_input_dir("real-watermark-dataset-v3")\n'
        '    assert real_v3_in is not None and (real_v3_in / "manifest.json").is_file(), (\n'
        '        "FAIL FAST: real-watermark-dataset-v3 did not mount — no "\n'
        '        "manifest.json under /kaggle/input (see the tree above). "\n'
        '        "Check the kernel\'s dataset_sources "\n'
        '        "(zainislamicstudio/real-watermark-dataset-v3).")\n'
        '    print(f"real-watermark v3 dataset resolved: {real_v3_in}")\n'
        "    return crops_ok, crops_dir, davis_dir, real_in, real_v3_in")

    # --- setup_templates docstring ---
    rep("    v19's whole point is the real watermark appearance; the JSONs",
        "    v21's template data (kept from v19) is the real watermark appearance; the JSONs")

    # NOTE: the "# v19: LETTER COVERAGE" comment inside
    # real_image_eval is deliberately NOT renamed — the eval suite
    # must be byte-identical to v19's (see the note above).

    # --- main(): setup_data unpack + section labels ---
    rep("    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR = setup_data()",
        "    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR, REAL_V3_DIR = setup_data()")
    rep("    # --- 1b. v19: real watermark templates (REQUIRED — fail fast) ---",
        "    # --- 1b. v21: real watermark templates (REQUIRED — fail fast) ---")
    rep("    # --- 1c. v19: dense-test letter-coverage GT mask (fail fast) ---",
        "    # --- 1c. v21: dense-test letter-coverage GT mask (fail fast) ---")

    # --- main(): real dataset loading (v3 pool + v1 diagnostic) ---
    rep("    # v19: hand-labeled real watermarks — the train split is loaded\n"
        "    # but NOT trained on (REAL_BATCH_FRAC is 0.0); the 30-image\n"
        "    # held-out eval split feeds the diagnostic real-mask eval (c).\n"
        "    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)",
        "    # v21: REAL clips are BACK — from the v3 TIGHT-mask pool (250\n"
        "    # images; the 58 loose-mask entries are excluded by the loader).\n"
        "    # The v1 train split is NOT used for training (its loose bands\n"
        "    # taught broad firing in v17/v18); the v1 30-image held-out eval\n"
        "    # split still feeds the diagnostic real-mask eval (c).\n"
        "    real_train = load_real_watermark_dataset_v3(REAL_V3_DIR, SIZE)\n"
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
        "    # --- Base checkpoint: v19 first, v17 fallback, v7 fallback + FULL UNFREEZE (v21) ------\n"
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
        "    # v21: NO frozen parameters — every param trains (encoder +\n"
        "    # ConvGRU + decoder + detection head). Differential LRs:\n"
        "    # backbone 5e-5 (v15/v16/v17/v18/v19/v20 recipe kept — 5e-5 lets the backbone\n"
        "    # adapt; head keeps 5e-5).")

    # --- resume / skip logic ---
    rep("    if V19_CKPT.exists():", "    if V21_CKPT.exists():")
    rep("        ck9 = torch.load(V19_CKPT, map_location=\"cpu\")",
        "        ck9 = torch.load(V21_CKPT, map_location=\"cpu\")")
    rep("            print(f\"v19 fine-tune checkpoint already complete ({V19_CKPT}) — skipping to eval\")",
        "            print(f\"v21 fine-tune checkpoint already complete ({V21_CKPT}) — skipping to eval\")")
    rep("            curves = OUT / \"training_curves_v19.json\"",
        "            curves = OUT / \"training_curves_v21.json\"")
    rep("        ckpts = sorted(OUT.glob(\"checkpoint_v19_step*.pt\"))",
        "        ckpts = sorted(OUT.glob(\"checkpoint_v21_step*.pt\"))")

    # --- training loop: 256px ONLY via TRAIN_SIZES ---
    rep("            batch = {k: v.to(DEVICE) for k, v in\n"
        "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,\n"
        "                                static=static, real_train=real_train).items()}",
        "            # v21: 256px ONLY — TRAIN_SIZES has one entry (multi-scale\n"
        "            # backfired twice: v18 over-fired at both sizes with\n"
        "            # loose-mask data, v20 collapsed the 512 coverage to\n"
        "            # 0.0658). batch_size_px is always 256.\n"
        "            batch_size_px = TRAIN_SIZES[rng.randrange(len(TRAIN_SIZES))]\n"
        "            batch = {k: v.to(DEVICE) for k, v in\n"
        "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, batch_size_px,\n"
        "                                static=static, real_train=real_train).items()}")
    rep("            history.append({\"step\": step, \"clip_len\": clip_len, \"static\": static,",
        "            history.append({\"step\": step, \"clip_len\": clip_len, \"static\": static,\n"
        "                            \"size\": batch_size_px,")
    rep("                # v19: headline Dice/IoU are POSITIVE-only (dice_pos /",
        "                # v21: headline Dice/IoU are POSITIVE-only (dice_pos /")
    rep("                print(f\"step {step}/{STEPS} total {parts['total']:.4f} \"",
        "                print(f\"step {step}/{STEPS} size {batch_size_px} total {parts['total']:.4f} \"")
    rep("                (OUT / \"training_curves_v19.json\").write_text(json.dumps(history))",
        "                (OUT / \"training_curves_v21.json\").write_text(json.dumps(history))")
    rep("                save_contact_sheet(wm, co, mk, OUT / \"samples\" / f\"v19_step{step}.png\")",
        "                save_contact_sheet(wm, co, mk, OUT / \"samples\" / f\"v21_step{step}.png\")")
    rep("                            \"history\": history}, OUT / f\"checkpoint_v19_step{step}.pt\")",
        "                            \"history\": history}, OUT / f\"checkpoint_v21_step{step}.pt\")")
    rep("                save_to_drive(OUT / f\"checkpoint_v19_step{step}.pt\")",
        "                save_to_drive(OUT / f\"checkpoint_v21_step{step}.pt\")")
    rep("        print(f\"v19 fine-tune done in {train_time / 60:.1f} min\")",
        "        print(f\"v21 fine-tune done in {train_time / 60:.1f} min\")")

    # --- final checkpoint config + save ---
    rep("\"loss\": \"v19 template-synth fine-tune (6000 steps, \"",
        "\"loss\": \"v21 template-synth + v3 real-clip fine-tune (6000 steps, \"")
    rep("\"dreamstime_b; real clips DROPPED \"",
        "\"dreamstime_b; real clips from the v3 tight-mask pool \"")
    rep("\"(REAL_BATCH_FRAC 0.0))\",",
        "\"(REAL_BATCH_FRAC 0.30))\",")
    rep("                               \"real_watermark_train\": len(real_train),\n"
        "                               \"real_batch_frac\": REAL_BATCH_FRAC,",
        "                               \"real_watermark_train\": len(real_train),\n"
        "                               \"real_batch_frac\": REAL_BATCH_FRAC,\n"
        "                               \"real_dataset\": \"real-watermark-dataset-v3 (250 tight-mask images)\",\n"
        "                               \"train_sizes\": list(TRAIN_SIZES),")
    rep("                   V19_CKPT)", "                   V21_CKPT)")
    rep("        (OUT / \"training_curves_v19.json\").write_text(json.dumps(history))",
        "        (OUT / \"training_curves_v21.json\").write_text(json.dumps(history))")
    rep("        save_to_drive(V19_CKPT)", "        save_to_drive(V21_CKPT)")
    rep("        save_to_drive(OUT / \"training_curves_v19.json\")",
        "        save_to_drive(OUT / \"training_curves_v21.json\")")
    rep("        print(f\"checkpoint saved: {V19_CKPT}\")",
        "        print(f\"checkpoint saved: {V21_CKPT}\")")

    # --- eval (a) + (c) + demo ---
    rep("            # v19 (kept from v14-v18) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips",
        "            # v21 (kept from v14-v20) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips")
    rep("    (OUT / \"eval_results_v19.json\").write_text(",
        "    (OUT / \"eval_results_v21.json\").write_text(")
    rep("    save_to_drive(OUT / \"eval_results_v19.json\")",
        "    save_to_drive(OUT / \"eval_results_v21.json\")")
    rep("    # --- FULL EVAL (c): REAL-MASK diagnostic (v19, held-out hand-labeled) ---",
        "    # --- FULL EVAL (c): REAL-MASK diagnostic (v21, held-out hand-labeled) ---")
    rep("    imageio.mimsave(str(WORK / \"demo_v19.mp4\"), demo_frames, fps=8,",
        "    imageio.mimsave(str(WORK / \"demo_v21.mp4\"), demo_frames, fps=8,")
    rep("    save_to_drive(WORK / \"demo_v19.mp4\")",
        "    save_to_drive(WORK / \"demo_v21.mp4\")")
    rep("    print(f\"demo saved: {WORK / 'demo_v19.mp4'} \"",
        "    print(f\"demo saved: {WORK / 'demo_v21.mp4'} \"")

    # --- results header + summary ---
    rep("    print(\"VIDEO LOGO REMOVAL — v19 TEMPLATE-SYNTH FINE-TUNE RESULTS\")",
        "    print(\"VIDEO LOGO REMOVAL — v21 TEMPLATE-SYNTH + V3 REAL-CLIP FINE-TUNE RESULTS\")")
    rep("    print(f\"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}, v17: {V17_BASELINE['psnr']}, v18: {V18_BASELINE['psnr']}]\")",
        "    print(f\"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}, v17: {V17_BASELINE['psnr']}, v18: {V18_BASELINE['psnr']}, v19: {V19_BASELINE['psnr']}, v20: {V20_BASELINE['psnr']}]\")")
    rep("    print(f\"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}, v17: {V17_BASELINE['mask_iou']}, v18: {V18_BASELINE['mask_iou']}] (positive-only)\")",
        "    print(f\"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}, v17: {V17_BASELINE['mask_iou']}, v18: {V18_BASELINE['mask_iou']}, v19: {V19_BASELINE['mask_iou']}, v20: {V20_BASELINE['mask_iou']}] (positive-only)\")")
    rep("    print(f\"  v19 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})\")",
        "    print(f\"  v21 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})\")")
    rep("          f\"{len(real_train)} real-watermark train images (loaded, NOT trained on — REAL_BATCH_FRAC 0.0), {len(real_eval)} held-out real eval images\")",
        "          f\"{len(real_train)} v3 tight-mask real-watermark train images (REAL_BATCH_FRAC 0.30), {len(real_eval)} held-out real eval images\")")
    rep("    print(\"  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021):\")",
        "    print(\"  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021, v19 dense 0.029, v20 dense 0.012):\")")
    rep("    (OUT / \"results_summary_v19.json\").write_text(json.dumps(",
        "    (OUT / \"results_summary_v21.json\").write_text(json.dumps(")
    rep("         \"v17_baseline\": V17_BASELINE, \"v18_baseline\": V18_BASELINE,",
        "         \"v17_baseline\": V17_BASELINE, \"v18_baseline\": V18_BASELINE,\n"
        "         \"v19_baseline\": V19_BASELINE, \"v20_baseline\": V20_BASELINE,")
    rep("         \"v18_dense_frac\": V18_DENSE_FRAC, \"v18_real_mean\": V18_REAL_MEAN,",
        "         \"v18_dense_frac\": V18_DENSE_FRAC, \"v18_real_mean\": V18_REAL_MEAN,\n"
        "         \"v19_dense_frac\": V19_DENSE_FRAC,\n"
        "         \"v19_dense_cov512\": V19_DENSE_COV512,\n"
        "         \"v19_dense_cov256\": V19_DENSE_COV256, \"v19_real_mean\": V19_REAL_MEAN,\n"
        "         \"v20_dense_frac\": V20_DENSE_FRAC,\n"
        "         \"v20_dense_cov512\": V20_DENSE_COV512,\n"
        "         \"v20_dense_cov256\": V20_DENSE_COV256, \"v20_real_mean\": V20_REAL_MEAN,")
    rep("                  \"real_batch_frac\": REAL_BATCH_FRAC,\n"
        "                  \"templates\": sorted(TEMPLATES),",
        "                  \"real_batch_frac\": REAL_BATCH_FRAC,\n"
        "                  \"real_dataset\": \"real-watermark-dataset-v3 (tight masks)\",\n"
        "                  \"real_clip_pool\": len(real_train),\n"
        "                  \"train_sizes\": list(TRAIN_SIZES),\n"
        "                  \"templates\": sorted(TEMPLATES),")
    rep("    # every deliverable is already in /kaggle/working/v19 individually;",
        "    # every deliverable is already in /kaggle/working/v21 individually;")
    rep("    save_to_drive(OUT / \"results_summary_v19.json\")",
        "    save_to_drive(OUT / \"results_summary_v21.json\")")
    rep("    print(\"KAGGLE v19 RUN COMPLETE — outputs in /kaggle/working/v19 \"",
        "    print(\"KAGGLE v21 RUN COMPLETE — outputs in /kaggle/working/v21 \"")
    rep("    print(f\"  checkpoint: {V19_CKPT}\")",
        "    print(f\"  checkpoint: {V21_CKPT}\")")

    # --- 3. Stale checks (functional v19/v20 identifiers must be gone) ---
    # NOTE: plain "v19"/"v20" legitimately remains — V19_BASELINE,
    # V20_BASELINE, V19_SRC_CKPT, and historical comments ("kept from
    # v19", "v19 failed at 10s", "v20 collapsed the 512 coverage").
    for s in ["V19_CKPT", "v19_losses", "training_curves_v19",
              "checkpoint_v19_step", "results_summary_v19",
              "eval_results_v19", "demo_v19", "/kaggle/working/v19",
              "kernel-metadata-v19", "kaggle_train_v19_gpu.py",
              "v19_step", "import template_synth",
              "from template_synth", "V20_CKPT", "v20_losses",
              "training_curves_v20", "checkpoint_v20_step",
              "results_summary_v20", "eval_results_v20", "demo_v20",
              "/kaggle/working/v20", "kernel-metadata-v20",
              "kaggle_train_v20_gpu.py", "v20_step",
              "TRAIN_SIZES = (256, 512)", "MAX_TRAIN_SIZE",
              "batch_size_px = 512 if rng.random() < 0.5 else 256",
              "REAL_BATCH_FRAC = 0.0", "REAL_BATCH_FRAC is 0.0",
              "real clips DROPPED", "real-watermark clips DROPPED",
              "rng.random() < 0.0"]:
        assert s not in src, f"stale {s!r} left in the built script"

    # --- 4. Marker checks ------------------------------------------------
    for mk in ["TRAIN_SIZES = (256,)",
               "REAL_BATCH_FRAC = 0.30",
               "batch_size_px = TRAIN_SIZES[rng.randrange(len(TRAIN_SIZES))]",
               "def load_real_watermark_dataset_v3(",
               "TIGHT_METHODS = {\"template_phase_aligned\", \"template_hand_placed\",\n                     \"hand_placed_estimated\"}",
               "assert len(pool) == 250",
               "real_train = load_real_watermark_dataset_v3(REAL_V3_DIR, SIZE)",
               "_, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)",
               "find_input_dir(\"real-watermark-dataset-v3\")",
               "zainislamicstudio/real-watermark-dataset-v3",
               "return crops_ok, crops_dir, davis_dir, real_in, real_v3_in",
               "CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR, REAL_V3_DIR = setup_data()",
               "V21_CKPT = WORK / \"checkpoint_v21.pt\"",
               "V19_SRC_CKPT = Path(\"/kaggle/input/checkpoint-v19/checkpoint_v19.pt\")",
               "V19_BASELINE = {\"psnr\": 38.78, \"mask_iou\": 0.447}",
               "V20_BASELINE = {\"psnr\": 40.40, \"mask_iou\": 0.498}",
               "V20_DENSE_COV512 = 0.0658",
               "def v21_losses(out, batch):",
               "\"real_dataset\": \"real-watermark-dataset-v3 (250 tight-mask images)\"",
               "\"train_sizes\": list(TRAIN_SIZES)",
               "\"real_clip_pool\": len(real_train)",
               "INLINED template_synth", "ts_generate_clip",
               "find_input_file(\"checkpoint_v19.pt\")",
               "find_input_file(\"checkpoint_v17.pt\")",
               "base checkpoint: v19 final", "base checkpoint: v17 fallback",
               "falling back to v7",
               "v19_found.stat().st_size >= 100_000_000"]:
        assert mk in src, f"marker missing: {mk!r}"

    # --- 5. Compile + write ---------------------------------------------
    compile(src, str(DST), "exec")
    DST.write_text(src)
    py_compile.compile(str(DST), doraise=True)
    print(f"built {DST} ({len(src)} bytes, {src.count(chr(10)) + 1} lines)")


if __name__ == "__main__":
    main()
