#!/usr/bin/env python3
"""Build bg_removal_v14_colab.ipynb from the v13 notebook.

v14 = DATA/TARGET fix fine-tune from the v7 final checkpoint
(checkpoint_v7.pt, Drive MyDrive/bg-removal-v7/). The v13 diagnosis
(verified: no code bug) proved the failure is the training TARGET:
tiled watermarks were mostly invisible (opacity 0.05-0.20, pixel change
~3-14 levels, at/below JPEG noise) and the GT mask is a 1-2px skeleton
while the head's finest feature map is 128x128 (sub-pixel, caps IoU
~0.15). v14 makes the watermarks VISIBLE (opacity 0.15-0.45, font
18-40px, strokes 2-4px) and DILATES the tiled GT mask by 1px (3x3
max-filter). It also fixes the monitor: Dice/IoU are now logged on
POSITIVE clips only — "Dice stuck ~1.0" was a monitoring artifact
(30% clean batches always score Dice ~1.0 for any nonzero prediction).
Everything else = v13 recipe exactly: full unfreeze (backbone 21.86M
@ lr 1e-5, head 0.47M @ lr 5e-5), v12 loss weights, 2500 steps, batch 2,
256px, same mix, same eval + real acceptance + same bar. Base is v7
(NOT v13 — v13 is worse: PSNR 35.70, IoU 0.119, dense frac 0.0226).
DRIVE-FIRST: MyDrive/bg-removal-v14/.

The model/generator/loss cells are sliced VERBATIM from v14_train.py,
so the notebook and the standalone script cannot drift apart.
"""
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v13_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v14_colab.ipynb")
SCRIPT = Path("/home/hatch/workspace/bg-removal-colab/v14_train.py")


def src_of(cell):
    return "".join(cell.get("source", []))


def set_src(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def replace(cell, old, new, expect=1):
    s = src_of(cell)
    n = s.count(old)
    assert n == expect, (
        f"replace failed: found {n}x (expected {expect}x) for {old[:80]!r}")
    set_src(cell, s.replace(old, new))


nb = json.loads(SRC.read_text())
cells = nb["cells"]
assert len(cells) == 28, f"v13 notebook has {len(cells)} cells, expected 28"

# --- Slices from v14_train.py (notebook cells 10/11/12, verbatim) --------
script = SCRIPT.read_text()
a = script.index("# ------------------------------------------------------------------- ffc")
b = script.index("# ------------------------------------------------------------------ logos")
c = script.index("# ------------------------------------------------------------------ losses")
d = script.index("def setup_data():")
MODEL_SRC = script[a:b].rstrip() + "\n"
GEN_SRC = script[b:c].rstrip() + "\n"
LOSS_SRC = script[c:d].rstrip() + "\n"
assert "composited = frame" in MODEL_SRC, "compositing missing from model slice"
assert "def make_tiled_watermark" in GEN_SRC, "tiled watermark missing from gen slice"
assert "static=False" in GEN_SRC, "static-clip support missing from gen slice"
assert "mode < 0.5" in GEN_SRC and "mode < 0.7" in GEN_SRC, "v12 mix (50/20/30) missing from gen slice"
assert "def v14_losses" in LOSS_SRC, "v14_losses missing from loss slice"
assert "def v13_losses" not in LOSS_SRC, "v13_losses still in loss slice"
assert "FP_WEIGHT" in LOSS_SRC, "FP penalty missing from loss slice"
assert "_dilate_1px" in GEN_SRC, "1px dilation missing from gen slice"
assert "0.15 + 0.30 * rng.random()" in GEN_SRC, "visible opacity missing from gen slice"
assert "rng.randint(18, 40)" in GEN_SRC, "18-40px font missing from gen slice"
assert "dice_pos" in LOSS_SRC and "iou_pos" in LOSS_SRC, "positive-only monitor missing from loss slice"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v14 Data/Target Fix Fine-Tune from v7 (Colab)

Fine-tune of the v7 final checkpoint (`checkpoint_v7.pt`, from Drive
`MyDrive/bg-removal-v7/`), **DRIVE-FIRST**: every checkpoint saves
straight to Google Drive (`MyDrive/bg-removal-v14/`) as it is created.
This notebook FAILS FAST if Drive is not mounted (cell 3 needs the phone
tap on the OAuth prompt before training starts).

Why v14: v13 (full unfreeze, Colab T4) FAILED the bar — PSNR 35.70,
IoU 0.119, dense frac 0.0226. The diagnosis (verified, NO code bug —
Dice is correct, GT masks align exactly with the logos, loss is
sensitive, gradients flow in all modules) proved the failure is the
training TARGET itself: (1) tiled watermarks were mostly INVISIBLE at
opacity 0.05–0.20 (mean ~0.10), 1–3px strokes, pixel change ~3–14
levels — at/below JPEG noise, so the head had nothing to learn from;
(2) the GT mask is a 1–2px skeleton while the head's finest feature map
is 128x128 — sub-pixel, caps IoU ~0.15 even for a perfect prediction.
v14 fixes the target only: watermarks are now VISIBLE (opacity
0.15–0.45, font 18–40px, strokes 2–4px, like real comps) and the tiled
GT mask is DILATED by 1px (3x3 max-filter). It also fixes the monitor:
Dice/IoU are now logged on POSITIVE clips only — "Dice stuck ~1.0" was
a monitoring artifact (30% clean batches always score Dice ~1.0 for any
nonzero prediction). Everything else is the v13 recipe exactly: full
unfreeze (backbone 21.86M @ lr 1e-5, head 0.47M @ lr 5e-5), v12 loss
weights, 2500 steps, batch 2, 256px, mix 50% tiled / 20% pasted / 30%
clean. Eval: synthetic 20 held-out clips (bar IoU > 0.3 AND PSNR > 25,
mask IoU/F1 now positive-only) PLUS the real-image acceptance test —
the 3 Shutterstock comps at 256 and 512 AND the dense Dreamstime image
at 512 (bar: frac>0.5 >= 0.10 AND real mask_mean <= 0.30 AND wordmark
illegible). Baselines: v7 PSNR 35.25, IoU 0.232; v12 PSNR 33.26, IoU
0.090, dense frac 0.0321; v13 PSNR 35.70, IoU 0.119, dense frac 0.0226.
Estimated total ~40–60 min on a T4 (full backward through all 22M params).
""")

# --- 3. Drive mount cell: v14 folder + v7 source --------------------------
c = cells[3]
c["id"] = "drive-mount-v14"
replace(c, 'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v13"',
        'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v14"')

# --- 5. Data markdown: crops zip via Drive folder OR Files panel ---------
set_src(cells[5], """## 2. Download the data + check the crops zip

- **DAVIS 2017 trainval 480p** (~794 MB, ETH Zurich) — clean videos.
- **LogoDet-3K crops** — real logos. Two ways to provide the zip
  (`logodet3k_crops.zip`, 29.6 MB): (a) put it in Drive
  `MyDrive/bg-removal-v14/` BEFORE the run — cell 7 copies it from
  there automatically; or (b) upload it to `/content/` via the Files
  panel before running this section. If the zip is absent in both
  places, the notebook falls back to procedural logos (scaled to
  1500+), so training is never blocked.
""")

# --- 6. Download cell: NOTE mentions the Drive option --------------------
replace(cells[6],
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v13/ or upload via the Files panel for real logos (else procedural fallback)."',
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v14/ or upload via the Files panel for real logos (else procedural fallback)."')

# --- 7. Verify/extract: Drive fallback for the crops zip -----------------
replace(cells[7],
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v13 NEW: if the zip was not uploaded to /content, look in the v13 Drive
# folder (place logodet3k_crops.zip in MyDrive/bg-removal-v13/ before the
# run and no Files-panel upload is needed). Drive is already mounted
# (cell 3 ran first).""",
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v14 (kept from v13): if the zip was not uploaded to /content, look in
# the v14 Drive folder (place logodet3k_crops.zip in
# MyDrive/bg-removal-v14/ before the run and no Files-panel upload is
# needed). Drive is already mounted (cell 3 ran first).""")
replace(cells[7],
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v13/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''',
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v14/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''')

# --- 8. Config section heading -------------------------------------------
set_src(cells[8], """## 3. Config + model + data code

Model/generator/loss code is identical to `v14_train.py` (the builder
slices it verbatim from the script, so the two cannot drift apart).
""")

# --- 9. Config: full v14 config ------------------------------------------
set_src(cells[9], """import json
import math
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 2500            # v14: data/target-fix fine-tune steps from v7
LR_BACKBONE = 1e-5      # v14: encoder + ConvGRU + decoder LR
LR_HEAD = 5e-5          # v14: detection-head LR (same as the v9-v12 head LR)
PERC_WEIGHT = 0.1       # unused in v14 (no VGG perceptual term)
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 50
SAMPLE_EVERY = 250
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

V7_CKPT = Path("/content/checkpoint_v7.pt")  # v14 SOURCE: v7 final
V14_CKPT = Path("/content/checkpoint_v14.pt")  # v14 OUTPUT
# v14 FULL UNFREEZE: no frozen parameters — every param trains (encoder +
# ConvGRU + decoder + detection head). HEAD_PREFIXES modules get LR_HEAD;
# the rest get LR_BACKBONE.
HEAD_PREFIXES = ("detect",)

# v7 baseline (for the summary comparison):
V7_BASELINE = {"psnr": 35.25, "ssim": 0.979, "mask_iou": 0.232,
               "mask_f1": 0.320, "flicker": 0.0}
# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense
# Dreamstime image was only 0.0335 at 512px (bar: >= 0.10).
V7_REAL_FRAC = 0.0533
V7_DENSE_FRAC = 0.0335
# v12 baseline (Kaggle CPU, head-only): PSNR 33.26, IoU 0.090, dense
# frac>0.5 0.0321.
V12_BASELINE = {"psnr": 33.26, "ssim": 0.980, "mask_iou": 0.090,
                "mask_f1": 0.117, "flicker": 0.0}
V12_DENSE_FRAC = 0.0321
# v13 baseline (Colab T4, full unfreeze — FAILED the bar): PSNR 35.70,
# IoU 0.119, dense frac>0.5 0.0226. Only PSNR / IoU / dense are recorded
# (SSIM and F1 were not reported).
V13_BASELINE = {"psnr": 35.70, "mask_iou": 0.119}
V13_DENSE_FRAC = 0.0226

# Real-image acceptance test: 3 genuine watermarked Shutterstock comps
# (260nw preview size; the slug in the URL is ignored by the server, only
# the photo ID matters — all three verified downloadable, 19 Nov 2026)
# PLUS the dense Dreamstime image (Lago Antorno 103752677), the key test.
REAL_IMAGES = [
    ("fusine",
     "https://www.shutterstock.com/image-photo/lake-fusine-lago-superiore-di-260nw-2743357853.jpg"),
    ("chicago",
     "https://www.shutterstock.com/image-photo/chicago-skyline-skyscrapers-viewed-lincoln-park-260nw-92169874.jpg"),
    ("perth-night",
     "https://www.shutterstock.com/image-photo/perth-city-skyline-night-water-reflection-260nw-1156868212.jpg"),
    ("dense",
     "https://thumbs.dreamstime.com/b/aerial-view-lago-antorno-dolomites-lake-mountain-landscape-alps-peak-misurina-cortina-di-ampezzo-italy-reflected-103752677.jpg"),
]
REAL_SIZES = (256, 512)
REAL_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
# Drive must already be mounted (cell 3) — never train unmounted.
assert "DRIVE_OUT" in globals() and DRIVE_OUT.exists(), (
    "Drive is not mounted! Run the Drive-mount cell first (it needs the "
    "phone tap), then re-run from the top.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu: {torch.cuda.get_device_name(0)}")
""")

# --- 10/11/12. Model / generator / losses: verbatim from v14_train.py ----
set_src(cells[10], MODEL_SRC)
set_src(cells[11], GEN_SRC)
set_src(cells[12], LOSS_SRC)

# --- 15/16. v7 fine-tune -> v14 data/target-fix fine-tune -----------------
set_src(cells[15], """## 5. v14 data/target-fix fine-tune from v7 (2500 steps, ~30–45 min on a T4)

Fine-tune from the v7 final checkpoint: NOTHING frozen — all 22.33M
parameters train (encoder + ConvGRU + decoder + detection head) with
differential LRs (backbone 1e-5, head 5e-5). Loss keeps v12's mask
weights EXACTLY (BCE pos_weight 25 + Dice x2 + amplitude penalty x1 +
false-positive penalty x1) and adds back the recon terms (L1 + 2x hole +
0.5x temporal) so the unfrozen decoder gets a real gradient. Data mix
is v12's: 50% tiled VISIBLE watermarks (opacity 0.15–0.45, 1px-dilated
GT mask), 20% pasted logos, 30% CLEAN frames as hard negatives.
Single-frame emphasis kept: 70% 1-frame batches, 30% 8-frame clips
(half STATIC). The v7 source checkpoint is restored from Drive
`MyDrive/bg-removal-v7/` if it is not in `/content`. Checkpoints every
500 steps, each copied to Drive (`MyDrive/bg-removal-v14/`)
immediately. The run STOPS on a non-finite loss instead of training on
NaN. The training log now shows dice_pos / iou_pos — Dice/IoU over
POSITIVE clips only (the batch "dice" is inflated by clean batches).
""")
cells[15]["id"] = "v14-finetune-md"

# cell 16: targeted v13 -> v14 renames + monitor fix (from the v13 cell)
c16 = cells[16]
c16["id"] = "v14-finetune-code"
replace(c16, '# --- v13 full-unfreeze fine-tune from v7 -------------------------------',
        '# --- v14 data/target-fix fine-tune from v7 -------------------------------')
replace(c16, 'f"FAIL FAST: {V7_CKPT} is missing — v13 fine-tunes from the v7 "',
        'f"FAIL FAST: {V7_CKPT} is missing — v14 fine-tunes from the v7 "')
replace(c16, '# v13: NO frozen parameters — every param trains (encoder + ConvGRU +',
        '# v14: NO frozen parameters — every param trains (encoder + ConvGRU +')
replace(c16, 'restore_from_drive("checkpoint_v13.pt", "/content")',
        'restore_from_drive("checkpoint_v14.pt", "/content")')
replace(c16, 'restore_latest_from_drive("checkpoint_v13_step*.pt", OUT)',
        'restore_latest_from_drive("checkpoint_v14_step*.pt", OUT)')
replace(c16, 'if V13_CKPT.exists():\n    ck13 = torch.load(V13_CKPT, map_location=DEVICE)',
        'if V14_CKPT.exists():\n    ck14 = torch.load(V14_CKPT, map_location=DEVICE)')
replace(c16, 'if ck13.get("step", 0) >= STEPS:',
        'if ck14.get("step", 0) >= STEPS:')
replace(c16, 'model.load_state_dict(ck13["model"])',
        'model.load_state_dict(ck14["model"])')
replace(c16, 'print(f"v13 fine-tune checkpoint already complete ({V13_CKPT}) — skipping to eval")',
        'print(f"v14 fine-tune checkpoint already complete ({V14_CKPT}) — skipping to eval")')
replace(c16, 'curves = OUT / "training_curves_v13.json"',
        'curves = OUT / "training_curves_v14.json"')
replace(c16, 'ckpts = sorted(OUT.glob("checkpoint_v13_step*.pt"))',
        'ckpts = sorted(OUT.glob("checkpoint_v14_step*.pt"))')
replace(c16, '# v13 single-frame training (kept from v7): 70% of batches are',
        '# v14 single-frame training (kept from v7): 70% of batches are')
replace(c16, 'loss, parts = v13_losses(out, batch)',
        'loss, parts = v14_losses(out, batch)')
replace(c16,
        '        history.append({"step": step, "clip_len": clip_len, "static": static,\n'
        '                        **{k: round(v, 4) for k, v in parts.items()}})',
        '        history.append({"step": step, "clip_len": clip_len, "static": static,\n'
        '                        **{k: (round(v, 4) if isinstance(v, float) else v)\n'
        '                           for k, v in parts.items()}})')
replace(c16,
        '        if step % LOG_EVERY == 0:\n'
        '            el = time.time() - t0\n'
        '            done = step - start_step + 1\n'
        '            print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
        '                  f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
        '                  f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
        '                  f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
        '                  f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
        '                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)',
        '        if step % LOG_EVERY == 0:\n'
        '            el = time.time() - t0\n'
        '            done = step - start_step + 1\n'
        '            # v14: headline Dice/IoU are POSITIVE-only (dice_pos /\n'
        '            # iou_pos); the batch "dice" is kept for continuity but\n'
        '            # is inflated by clean batches (see v14_losses).\n'
        '            _dp = f"{parts[\'dice_pos\']:.4f}" if parts[\'dice_pos\'] is not None else "n/a"\n'
        '            _ip = f"{parts[\'iou_pos\']:.4f}" if parts[\'iou_pos\'] is not None else "n/a"\n'
        '            print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
        '                  f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
        '                  f"dice_pos {_dp} iou_pos {_ip} "\n'
        '                  f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
        '                  f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
        '                  f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
        '                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)')
replace(c16, '(OUT / "training_curves_v13.json").write_text(json.dumps(history))',
        '(OUT / "training_curves_v14.json").write_text(json.dumps(history))', expect=2)
replace(c16, 'save_to_drive(OUT / "training_curves_v13.json")',
        'save_to_drive(OUT / "training_curves_v14.json")')
replace(c16, 'save_contact_sheet(wm, co, mk, OUT / "samples" / f"v13_step{step}.png")',
        'save_contact_sheet(wm, co, mk, OUT / "samples" / f"v14_step{step}.png")')
replace(c16, 'OUT / f"checkpoint_v13_step{step}.pt"',
        'OUT / f"checkpoint_v14_step{step}.pt"', expect=2)
replace(c16, 'print(f"v13 fine-tune done in {train_time / 60:.1f} min")',
        'print(f"v14 fine-tune done in {train_time / 60:.1f} min")')
replace(c16, '"loss": "v13 full-unfreeze fine-tune from v7 (2500 steps, "',
        '"loss": "v14 data/target-fix fine-tune from v7 (2500 steps, "')
replace(c16, '"0.5x temporal, mix 50% tiled (0.05-0.20) / 20% "',
        '"0.5x temporal, mix 50% tiled (0.15-0.45, 1px-dilated GT) / 20% "')
replace(c16, '               V13_CKPT)',
        '               V14_CKPT)')
replace(c16, 'save_to_drive(V13_CKPT)',
        'save_to_drive(V14_CKPT)')
replace(c16, 'print(f"checkpoint saved: {V13_CKPT}")',
        'print(f"checkpoint saved: {V14_CKPT}")')

# --- 17. Eval markdown: positive-only note --------------------------------
set_src(cells[17], """## 6. FULL EVAL (a) — synthetic held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements — now on the v14 mix (50% tiled VISIBLE
watermarks, 20% pasted logos, 30% clean hard negatives), so the numbers
reflect the new capability too. Metrics: PSNR, SSIM, mask IoU, mask F1
(also at threshold 0.3), flicker. Five contact sheets are saved to
`output/samples/eval_*.png`. Note (v14): mask IoU/F1 are now averaged
over POSITIVE clips only (clips that actually have a logo) — a clean
clip scores IoU 1.0 by the empty/empty convention and used to inflate
the mean. The all-clip means are kept as mask_iou_all / mask_f1_all.
""")

# --- 18. Eval code: positive-only mask IoU/F1 ------------------------------
c18 = cells[18]
replace(c18,
        'psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []',
        'psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []\n'
        'ious_pos, f1s_pos, ious03_pos, f1s03_pos = [], [], [], []')
replace(c18,
        '        psnrs.append(p)\n'
        '        ssims.append(s)\n'
        '        ious.append(iou)\n'
        '        f1s.append(f1)\n'
        '        ious03.append(iou3)\n'
        '        f1s03.append(f13)\n'
        '        flicks.append(fl)\n'
        '        per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),\n'
        '                         "mask_iou": round(iou, 3), "mask_f1": round(f1, 3),\n'
        '                         "flicker": round(fl, 4)})',
        '        psnrs.append(p)\n'
        '        ssims.append(s)\n'
        '        ious.append(iou)\n'
        '        f1s.append(f1)\n'
        '        ious03.append(iou3)\n'
        '        f1s03.append(f13)\n'
        '        flicks.append(fl)\n'
        '        # v14 MONITOR FIX: headline mask IoU/F1 are POSITIVE clips\n'
        '        # only — a clean clip scores IoU 1.0 by the empty/empty\n'
        '        # convention (mask_iou_f1 returns 1.0, 1.0 when the union\n'
        '        # is empty) and inflates the mean. The all-clip means are\n'
        '        # kept as mask_iou_all / mask_f1_all for comparability.\n'
        '        has_logo = bool(batch["mask"].sum() > 0)\n'
        '        if has_logo:\n'
        '            ious_pos.append(iou)\n'
        '            f1s_pos.append(f1)\n'
        '            ious03_pos.append(iou3)\n'
        '            f1s03_pos.append(f13)\n'
        '        per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),\n'
        '                         "mask_iou": round(iou, 3), "mask_f1": round(f1, 3),\n'
        '                         "has_logo": has_logo, "flicker": round(fl, 4)})')
replace(c18,
        'eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),\n'
        '                "ssim": round(float(np.mean(ssims)), 3),\n'
        '                "mask_iou": round(float(np.mean(ious)), 3),\n'
        '                "mask_f1": round(float(np.mean(f1s)), 3),\n'
        '                "mask_iou_03": round(float(np.mean(ious03)), 3),\n'
        '                "mask_f1_03": round(float(np.mean(f1s03)), 3),\n'
        '                "flicker": round(float(np.mean(flicks)), 4)}\n'
        'print(f"\\nEVAL MEAN ({EVAL_CLIPS} held-out clips): {eval_metrics}")',
        '_npos = len(ious_pos)  # v14: clips that actually had a logo\n'
        'eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),\n'
        '                "ssim": round(float(np.mean(ssims)), 3),\n'
        '                "mask_iou": round(float(np.mean(ious_pos)), 3) if _npos else 0.0,\n'
        '                "mask_f1": round(float(np.mean(f1s_pos)), 3) if _npos else 0.0,\n'
        '                "mask_iou_03": round(float(np.mean(ious03_pos)), 3) if _npos else 0.0,\n'
        '                "mask_f1_03": round(float(np.mean(f1s03_pos)), 3) if _npos else 0.0,\n'
        '                "mask_iou_all": round(float(np.mean(ious)), 3),\n'
        '                "mask_f1_all": round(float(np.mean(f1s)), 3),\n'
        '                "eval_pos_clips": _npos,\n'
        '                "flicker": round(float(np.mean(flicks)), 4)}\n'
        'print(f"\\nEVAL MEAN ({EVAL_CLIPS} held-out clips, {_npos} with a logo — "\n'
        '      f"mask IoU/F1 are positive-only): {eval_metrics}")')
replace(c18, '(OUT / "eval_results_v13.json")', '(OUT / "eval_results_v14.json")',
        expect=2)  # write_text + save_to_drive

# --- 19/20. Real-image eval: 4 images, dense is the key test --------------
set_src(cells[19], """## 7. FULL EVAL (b) — REAL-IMAGE acceptance test

The acceptance test: run the model on REAL watermarked comps at 256 AND
512 — the 3 Shutterstock comps (Lake Fusine, Chicago skyline, Perth
night skyline) PLUS the dense Dreamstime image (Lago Antorno), the key
test: v7 removed only 0–20% of its diagonal wordmark (frac>0.5 0.0335
at 512px), v12 managed 0.0321 and v13 0.0226. Bar: dense frac>0.5 >= 0.10
at 512px AND real mask_mean <= 0.30 (the anti-over-fire guard — v8 was
~0.47) AND the wordmark visually illegible in the compare image. No
ground truth exists for real comps, so the compare images are the final
judgement — saved to `output/real-test/` AND Drive
`MyDrive/bg-removal-v14/real-test/`.
""")
cells[19]["id"] = "real-eval-md-v14"
replace(cells[20], "# --- Real-image acceptance test (v13) ---",
        "# --- Real-image acceptance test (v14) ---")
replace(cells[20], "# Same logic as real_image_eval() in v13_train.py, inline so the compare",
        "# Same logic as real_image_eval() in v14_train.py, inline so the compare")
replace(cells[20], 'print("real-image eval done — compare images above and in Drive bg-removal-v13/real-test/")',
        'print("real-image eval done — compare images above and in Drive bg-removal-v14/real-test/")')
cells[20]["id"] = "real-eval-code-v14"

# --- 21/22. Demo: v14 names ------------------------------------------------
set_src(cells[21], """## 8. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v14.mp4`.
""")
replace(cells[22], 'imageio.mimsave("/content/demo_v13.mp4"',
        'imageio.mimsave("/content/demo_v14.mp4"')
replace(cells[22], 'save_to_drive("/content/demo_v13.mp4")',
        'save_to_drive("/content/demo_v14.mp4")')
replace(cells[22], 'print(f"demo saved: /content/demo_v13.mp4 "',
        'print(f"demo saved: /content/demo_v14.mp4 "')

# --- 23/24. Summary: full v14 summary -------------------------------------
c24 = cells[24]
replace(c24,
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321. The bar is',
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321, v13 0.0226. The bar is')
replace(c24, 'print("VIDEO LOGO REMOVAL — v13 FULL-UNFREEZE FINE-TUNE RESULTS")',
        'print("VIDEO LOGO REMOVAL — v14 DATA/TARGET-FIX FINE-TUNE RESULTS")')
replace(c24,
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}]")',
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}]")')
replace(c24,
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}]")',
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}] (positive-only)")')
replace(c24, 'print(f"  v13 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        'print(f"  v14 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")')
replace(c24,
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321):")',
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226):")')
replace(c24, '(OUT / "results_summary_v13.json")', '(OUT / "results_summary_v14.json")',
        expect=2)  # write_text + save_to_drive
replace(c24, '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,',
        '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '     "v13_baseline": V13_BASELINE,')
replace(c24, '     "v12_dense_frac": V12_DENSE_FRAC,',
        '     "v12_dense_frac": V12_DENSE_FRAC,\n'
        '     "v13_dense_frac": V13_DENSE_FRAC,')

# --- 25/26. Zip: v14 names -------------------------------------------------
set_src(cells[26], """%%bash
cd /content
rm -f bg_removal_v14_outputs.zip
zip -r -q bg_removal_v14_outputs.zip checkpoint_v14.pt demo_v14.mp4 output/
ls -la bg_removal_v14_outputs.zip
cp bg_removal_v14_outputs.zip /content/drive/MyDrive/bg-removal-v14/
ls -la /content/drive/MyDrive/bg-removal-v14/bg_removal_v14_outputs.zip
unzip -l bg_removal_v14_outputs.zip | head -40
""")

# --- 27. Done --------------------------------------------------------------
set_src(cells[27], """**Done.** `bg_removal_v14_outputs.zip` is in `/content` AND in Drive
(`MyDrive/bg-removal-v14/`) — the checkpoint, eval JSONs, contact sheets,
real-image test files (`real-test/`) and the demo video are in that Drive
folder too, so a runtime recycle can no longer lose the run.
""")

# --- sanity ----------------------------------------------------------------
assert len(cells) == 28, f"v14 notebook has {len(cells)} cells, expected 28"
full = "\n".join(src_of(c) for c in cells)
for stale in ("checkpoint_v13", "bg-removal-v13", "demo_v13", "bg_removal_v13",
              "training_curves_v13", "eval_results_v13", "results_summary_v13",
              "V13_CKPT", "v13_step", "def v13_losses", "v13_losses(",
              "v13_train.py"):
    assert stale not in full, f"stale v13 identifier left: {stale}"
for want in ("def v14_losses", "_dilate_1px", "dice_pos", "iou_pos",
             "0.15 + 0.30 * rng.random()", "rng.randint(18, 40)",
             "V13_BASELINE", "V13_DENSE_FRAC", "mask_iou_all", "eval_pos_clips"):
    assert want in full, f"v14 marker missing: {want}"
# slices must match the script exactly
assert src_of(cells[10]) == MODEL_SRC, "cell 10 != model slice"
assert src_of(cells[11]) == GEN_SRC, "cell 11 != generator slice"
assert src_of(cells[12]) == LOSS_SRC, "cell 12 != loss slice"
# every Python code cell compiles (skip cells containing shell/magic
# lines: !nvidia-smi, !pip install, %%bash — Colab magics, not Python)
for i, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        lines = [ln.lstrip() for ln in src_of(cell).splitlines() if ln.strip()]
        if any(ln.startswith("!") or ln.startswith("%") for ln in lines):
            continue
        try:
            compile(src_of(cell), f"cell {i}", "exec")
        except SyntaxError as e:
            raise AssertionError(f"cell {i} does not compile: {e}")
DST.write_text(json.dumps(nb, indent=1))
print(f"wrote {DST} ({len(cells)} cells)")
