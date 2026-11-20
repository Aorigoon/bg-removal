#!/usr/bin/env python3
"""Build bg_removal_v16_colab.ipynb from the v15 notebook.

v16 = large-diagonal wordmark fine-tune from the v15 final checkpoint
(checkpoint_v15.pt, Drive MyDrive/bg-removal-v15/). v15 FAILED the full
bar but SOLVED the synthetic side — PSNR 40.14, IoU 0.533 (bar >0.3
PASS, ~2x v14's 0.286), real mask_mean 0.0362. The failure is ONLY
real-image transfer: dense frac 0.0042 (bar >= 0.10 FAIL), wordmark
still clearly legible. (The notebook's own summary headline says
"RESULT: PASS" but that covers only the two synthetic bars — the full
bar, including dense + wordmark legibility, FAILED.) Diagnosis: the
model detects synthetic watermarks well, but training NEVER showed it
a large single diagonal wordmark like the real Dreamstime/Shutterstock
ones (one big text spanning the whole frame diagonally + a swirl logo).
v16 changes only: (1) NEW large single diagonal wordmark augmentation
(font 48-90px, about -30 deg, opacity 0.10-0.35, swirl graphic,
1px-dilated GT mask); (2) mix 25% tiled / 25% large-diagonal / 20%
pasted / 30% clean; (3) base is v15 (fallback v14, fallback v7);
(4) output folder MyDrive/bg-removal-v16/. Everything else = v15
exactly: full unfreeze, v12 loss weights, 6000 steps, batch 2, 256px,
same eval + real acceptance + same bar. DRIVE-FIRST:
MyDrive/bg-removal-v16/, checkpoints every 1500 steps + final, NO
outputs zip (kept from the v15 Drive-space patch).

The model/generator/loss cells are sliced VERBATIM from v16_train.py,
so the notebook and the standalone script cannot drift apart.
"""
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v15_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v16_colab.ipynb")
SCRIPT = Path("/home/hatch/workspace/bg-removal-colab/v16_train.py")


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
assert len(cells) == 28, f"v15 notebook has {len(cells)} cells, expected 28"

# --- Slices from v16_train.py (notebook cells 10/11/12, verbatim) --------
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
assert "def make_large_diagonal_watermark" in GEN_SRC, "large diagonal watermark missing from gen slice"
assert "def overlay_large_diagonal_watermark" in GEN_SRC, "large diagonal overlay missing from gen slice"
assert "static=False" in GEN_SRC, "static-clip support missing from gen slice"
assert "mode < 0.25" in GEN_SRC and "mode < 0.5" in GEN_SRC and "mode < 0.7" in GEN_SRC, "v16 mix (25/25/20/30) missing from gen slice"
assert "def v16_losses" in LOSS_SRC, "v16_losses missing from loss slice"
assert "def v15_losses" not in LOSS_SRC, "v15_losses still in loss slice"
assert "FP_WEIGHT" in LOSS_SRC, "FP penalty missing from loss slice"
assert "_dilate_1px" in GEN_SRC, "1px dilation missing from gen slice"
assert "0.08 + 0.37 * rng.random()" in GEN_SRC, "0.08-0.45 tiled opacity missing from gen slice"
assert "0.10 + 0.25 * rng.random()" in GEN_SRC, "0.10-0.35 diagonal opacity missing from gen slice"
assert "rng.randint(18, 40)" in GEN_SRC, "18-40px tiled font missing from gen slice"
assert "rng.randint(48, 90)" in GEN_SRC, "48-90px diagonal font missing from gen slice"
assert "dice_pos" in LOSS_SRC and "iou_pos" in LOSS_SRC, "positive-only monitor missing from loss slice"
assert "restore_v15" in script, "restore_v15 missing from script"
assert "BASE_CKPT" in script, "BASE_CKPT missing from script"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v16 Large-Diagonal Wordmark Fine-Tune from v15 (Colab)

Fine-tune of the v15 final checkpoint (`checkpoint_v15.pt`, from Drive
`MyDrive/bg-removal-v15/`), **DRIVE-FIRST**: every checkpoint saves
straight to Google Drive (`MyDrive/bg-removal-v16/`) as it is created.
This notebook FAILS FAST if Drive is not mounted (cell 3 needs the phone
tap on the OAuth prompt before training starts).

Why v16: v15 (full unfreeze, Colab T4, 6000 steps) FAILED the full bar
but SOLVED the synthetic side — PSNR 40.14, IoU 0.533 (bar >0.3 PASS,
~2x v14's 0.286), real mask_mean 0.0362. The failure is ONLY real-image
transfer: dense frac 0.0042 (bar >= 0.10 FAIL), wordmark still clearly
legible. Diagnosis: the model detects synthetic watermarks well, but
training NEVER showed it a large single diagonal wordmark like the real
Dreamstime/Shutterstock ones (one big text spanning the whole frame
diagonally + a swirl logo) — only small tiled repeats and small pasted
logos. v16 changes only four things: (1) NEW large single diagonal
wordmark augmentation (font 48–90px, about −30 deg, opacity 0.10–0.35,
swirl graphic, 1px-dilated GT mask); (2) mix 25% tiled / 25%
large-diagonal / 20% pasted / 30% clean; (3) base checkpoint = v15
final (fallback v14, fallback v7); (4) output folder
`MyDrive/bg-removal-v16/`. Everything else is the v15 recipe exactly:
full unfreeze (backbone 21.86M @ lr 5e-5, head 0.47M @ lr 5e-5), v12
loss weights, 6000 steps, batch 2, 256px. Eval: synthetic 20 held-out
clips (bar IoU > 0.3 AND PSNR > 25, mask IoU/F1 positive-only) PLUS the
real-image acceptance test — the 3 Shutterstock comps at 256 and 512
AND the dense Dreamstime image at 512 (bar: frac>0.5 >= 0.10 AND real
mask_mean <= 0.30 AND wordmark illegible). Baselines: v7 PSNR 35.25,
IoU 0.232; v12 PSNR 33.26, IoU 0.090, dense frac 0.0321; v13 PSNR 35.70,
IoU 0.119, dense frac 0.0226; v14 PSNR 34.74, IoU 0.286, dense frac
0.0001; v15 PSNR 40.14, IoU 0.533, dense frac 0.0042.
Estimated total ~60–80 min on a T4 (6000 steps at ~0.34s/step ≈ 34 min
training + eval and demo). NOTE: boyzain340's Drive will have only
~1.6 GB free after v15, so the v16 launch may need a different account
or freed space — the v15 checkpoint must be reachable from the launch
account's Drive.
""")

# --- 3. Drive mount cell: v16 folder + v15 source (+ v14/v7 fallback) -----
c = cells[3]
c["id"] = "drive-mount-v16"
replace(c, 'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v15"',
        'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v16"')
replace(c, 'DRIVE_V14 = DRIVE_ROOT / "bg-removal-v14"  # v15 SOURCE: v14 final checkpoint lives here',
        'DRIVE_V14 = DRIVE_ROOT / "bg-removal-v14"  # v16 FALLBACK: v14 final checkpoint lives here\n'
        'DRIVE_V15 = DRIVE_ROOT / "bg-removal-v15"  # v16 SOURCE: v15 final checkpoint lives here')
replace(c,
        'def restore_v14(name, dest_dir):\n'
        '    """Copy the v14 source checkpoint from the v14 Drive folder."""\n'
        '    src = DRIVE_V14 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v14)")\n'
        '        return dest\n'
        '    return None',
        'def restore_v14(name, dest_dir):\n'
        '    """Copy the v14 source checkpoint from the v14 Drive folder."""\n'
        '    src = DRIVE_V14 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v14)")\n'
        '        return dest\n'
        '    return None\n'
        '\n'
        '\n'
        'def restore_v15(name, dest_dir):\n'
        '    """Copy the v15 source checkpoint from the v15 Drive folder."""\n'
        '    src = DRIVE_V15 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v15)")\n'
        '        return dest\n'
        '    return None')

# --- 5. Data markdown: crops zip via Drive folder OR Files panel ---------
set_src(cells[5], """## 2. Download the data + check the crops zip

- **DAVIS 2017 trainval 480p** (~794 MB, ETH Zurich) — clean videos.
- **LogoDet-3K crops** — real logos. Two ways to provide the zip
  (`logodet3k_crops.zip`, 29.6 MB): (a) put it in Drive
  `MyDrive/bg-removal-v16/` BEFORE the run — cell 7 copies it from
  there automatically; or (b) upload it to `/content/` via the Files
  panel before running this section. If the zip is absent in both
  places, the notebook falls back to procedural logos (scaled to
  1500+), so training is never blocked.
""")

# --- 6. Download cell: NOTE mentions the Drive option --------------------
replace(cells[6],
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v15/ or upload via the Files panel for real logos (else procedural fallback)."',
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v16/ or upload via the Files panel for real logos (else procedural fallback)."')

# --- 7. Verify/extract: Drive fallback for the crops zip -----------------
replace(cells[7],
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v15 (kept from v14): if the zip was not uploaded to /content, look in
# the v15 Drive folder (place logodet3k_crops.zip in
# MyDrive/bg-removal-v15/ before the run and no Files-panel upload is
# needed). Drive is already mounted (cell 3 ran first).""",
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v16 (kept from v15): if the zip was not uploaded to /content, look in
# the v16 Drive folder (place logodet3k_crops.zip in
# MyDrive/bg-removal-v16/ before the run and no Files-panel upload is
# needed). Drive is already mounted (cell 3 ran first).""")
replace(cells[7],
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v15/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''',
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v16/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''')

# --- 8. Config section heading -------------------------------------------
set_src(cells[8], """## 3. Config + model + data code

Model/generator/loss code is identical to `v16_train.py` (the builder
slices it verbatim from the script, so the two cannot drift apart).
""")

# --- 9. Config: full v16 config ------------------------------------------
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
STEPS = 6000            # v16: large-diagonal fine-tune steps from v15 (same count as v15)
LR_BACKBONE = 5e-5      # v16: encoder + ConvGRU + decoder LR (same as v15 — 5e-5 lets the backbone adapt)
LR_HEAD = 5e-5          # v16: detection-head LR (same as v15 / v14 / v9-v12 head LR)
PERC_WEIGHT = 0.1       # unused in v16 (no VGG perceptual term)
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 50
SAMPLE_EVERY = 250
CKPT_EVERY = 1500        # v16 (kept from v15): Drive-space patch — 500 -> 1500 (boyzain340 Drive 3.14 GB free; 12 checkpoints + zip would not fit)
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

V7_CKPT = Path("/content/checkpoint_v7.pt")  # v16 FALLBACK: v7 final (only if no v15/v14 checkpoint)
V16_CKPT = Path("/content/checkpoint_v16.pt")  # v16 OUTPUT
V15_SRC_CKPT = Path("/content/checkpoint_v15.pt")  # v16 SOURCE: v15 final
V14_SRC_CKPT = Path("/content/checkpoint_v14.pt")  # v16 FALLBACK: v14 final (only if no v15 checkpoint)
# v16 FULL UNFREEZE: no frozen parameters — every param trains (encoder +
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
# v14 baseline (Colab T4, full unfreeze — FAILED the bar but best IoU
# yet at the time): PSNR 34.74, IoU 0.286, dense frac>0.5 0.0001.
# Only PSNR / IoU / dense are recorded (SSIM and F1 were not reported).
V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}
V14_DENSE_FRAC = 0.0001
# v15 baseline (Colab T4, full unfreeze — FAILED the full bar but
# SYNTHETIC SOLVED): PSNR 40.14, IoU 0.533 (bar >0.3 PASS, ~2x v14's
# 0.286), dense frac>0.5 0.0042 (bar >= 0.10 FAIL — the real wordmark
# is still clearly legible). v15's recipe fixed synthetic detection
# but training NEVER showed a large single diagonal wordmark, so the
# model still cannot transfer to real comps. Only PSNR / IoU / dense
# are recorded (SSIM and F1 were not reported).
V15_BASELINE = {"psnr": 40.14, "mask_iou": 0.533}
V15_DENSE_FRAC = 0.0042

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

# --- 10/11/12. Model / generator / losses: verbatim from v16_train.py ----
set_src(cells[10], MODEL_SRC)
set_src(cells[11], GEN_SRC)
set_src(cells[12], LOSS_SRC)

# --- 15/16. v15 fine-tune -> v16 fine-tune from v15 -----------------------
set_src(cells[15], """## 5. v16 large-diagonal fine-tune from v15 (6000 steps, ~35 min training on a T4)

Fine-tune from the v15 final checkpoint: NOTHING frozen — all 22.33M
parameters train (encoder + ConvGRU + decoder + detection head) with
backbone LR 5e-5 and head LR 5e-5. Loss keeps v15's weights EXACTLY
(BCE pos_weight 25 + Dice x2 + amplitude penalty x1 + false-positive
penalty x1) and the recon terms (L1 + 2x hole + 0.5x temporal) so the
unfrozen decoder gets a real gradient. Data mix is v16's: 25% tiled
watermarks (opacity 0.08–0.45, 1px-dilated GT mask) + 25% LARGE
DIAGONAL wordmarks (one big text, font 48–90px, about −30 deg, opacity
0.10–0.35, swirl graphic, 1px-dilated GT mask) + 20% pasted logos +
30% CLEAN frames as hard negatives. Single-frame emphasis kept: 70%
1-frame batches, 30% 8-frame clips (half STATIC). The v15 source
checkpoint is restored from Drive `MyDrive/bg-removal-v15/` if it is
not in `/content` (fallback: v14 from `MyDrive/bg-removal-v14/`, v7
from `MyDrive/bg-removal-v7/`). Checkpoints every 1500 steps
(1500/3000/4500/6000 + final), each copied to Drive
(`MyDrive/bg-removal-v16/`) immediately. The run STOPS on a non-finite
loss instead of training on NaN. The training log shows dice_pos /
iou_pos — Dice/IoU over POSITIVE clips only (the batch "dice" is
inflated by clean batches).
""")
cells[15]["id"] = "v16-finetune-md"

# cell 16: blanket v15 -> v16 rename first (output identifiers only —
# the base-checkpoint load block is replaced AFTER, so its fresh v15
# strings survive), then V15_CKPT/ck15, then the load block.
c16 = cells[16]
c16["id"] = "v16-finetune-code"
_s16 = src_of(c16)
assert _s16.count("v15") == 20, f"cell 16 v15 count unexpected: {_s16.count('v15')}"
_s16 = _s16.replace("v15", "v16")
assert _s16.count("V15_CKPT") == 6, f"cell 16 V15_CKPT count: {_s16.count('V15_CKPT')}"
_s16 = _s16.replace("V15_CKPT", "V16_CKPT")
assert _s16.count("ck15") == 3, f"cell 16 ck15 count: {_s16.count('ck15')}"
_s16 = _s16.replace("ck15", "ck16")
set_src(c16, _s16)
# load block: v15 first, v14 fallback, v7 fallback (post-blanket old text)
replace(c16,
        '# --- v16 fine-tune from v14 (fallback v7) -------------------------------\n'
        'restore_v14("checkpoint_v14.pt", "/content")\n'
        'if not V14_SRC_CKPT.exists():\n'
        '    restore_v7("checkpoint_v7.pt", "/content")\n'
        'if V14_SRC_CKPT.exists():\n'
        '    BASE_CKPT = V14_SRC_CKPT\n'
        '    print(f"base checkpoint: v14 final ({BASE_CKPT})")\n'
        'elif V7_CKPT.exists():\n'
        '    BASE_CKPT = V7_CKPT\n'
        '    print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")\n'
        'else:\n'
        '    raise AssertionError(\n'
        '        "FAIL FAST: neither checkpoint_v14.pt (Drive "\n'
        '        "MyDrive/bg-removal-v14/) nor checkpoint_v7.pt (Drive "\n'
        '        "MyDrive/bg-removal-v7/) was found — v16 fine-tunes from the "\n'
        '        "v14 final checkpoint. Refusing to train from scratch.")',
        '# --- v16 fine-tune from v15 (fallback v14, fallback v7) -------------------------------\n'
        'restore_v15("checkpoint_v15.pt", "/content")\n'
        'if not V15_SRC_CKPT.exists():\n'
        '    restore_v14("checkpoint_v14.pt", "/content")\n'
        'if not V15_SRC_CKPT.exists() and not V14_SRC_CKPT.exists():\n'
        '    restore_v7("checkpoint_v7.pt", "/content")\n'
        'if V15_SRC_CKPT.exists():\n'
        '    BASE_CKPT = V15_SRC_CKPT\n'
        '    print(f"base checkpoint: v15 final ({BASE_CKPT})")\n'
        'elif V14_SRC_CKPT.exists():\n'
        '    BASE_CKPT = V14_SRC_CKPT\n'
        '    print(f"base checkpoint: v14 final fallback ({BASE_CKPT})")\n'
        'elif V7_CKPT.exists():\n'
        '    BASE_CKPT = V7_CKPT\n'
        '    print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")\n'
        'else:\n'
        '    raise AssertionError(\n'
        '        "FAIL FAST: neither checkpoint_v15.pt (Drive "\n'
        '        "MyDrive/bg-removal-v15/) nor checkpoint_v14.pt (Drive "\n'
        '        "MyDrive/bg-removal-v14/) nor checkpoint_v7.pt (Drive "\n'
        '        "MyDrive/bg-removal-v7/) was found — v16 fine-tunes from the "\n'
        '        "v15 final checkpoint. Refusing to train from scratch.")')
replace(c16,
        '_base = V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE',
        '_base = (V15_BASELINE if BASE_CKPT == V15_SRC_CKPT else\n'
        '         V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE)')
replace(c16,
        "# v16: NO frozen parameters — every param trains (encoder + ConvGRU +\n"
        "# decoder + detection head). Differential LRs: backbone 5e-5 (v14\n"
        "# features adapt at this LR — 1e-5 could barely move the 21.86M backbone\n"
        "# in 2500 steps), head 5e-5 (the proven head LR).",
        "# v16: NO frozen parameters — every param trains (encoder + ConvGRU +\n"
        "# decoder + detection head). Differential LRs: backbone 5e-5 (v15\n"
        "# recipe kept — 5e-5 lets the backbone adapt), head 5e-5 (the proven head LR).")
replace(c16,
        '"loss": "v16 backbone-LR + long fine-tune from v14 (6000 steps, "',
        '"loss": "v16 large-diagonal fine-tune from v15 (6000 steps, "')
replace(c16,
        '"0.5x temporal, mix 50% tiled (0.08-0.45, 1px-dilated GT) / 20% "',
        '"0.5x temporal, mix 25% tiled + 25% large-diagonal "')

# --- 17. Eval markdown: v16 mix -------------------------------------------
set_src(cells[17], """## 6. FULL EVAL (a) — synthetic held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements — now on the v16 mix (25% tiled watermarks
opacity 0.08–0.45 + 25% large diagonal wordmarks opacity 0.10–0.35, 20%
pasted logos, 30% clean hard negatives), so the numbers reflect the new
capability too. Metrics: PSNR, SSIM, mask IoU, mask F1 (also at
threshold 0.3), flicker. Five contact sheets are saved to
`output/samples/eval_*.png`. Note (v16): mask IoU/F1 are averaged over
POSITIVE clips only (clips that actually have a logo) — a clean clip
scores IoU 1.0 by the empty/empty convention and used to inflate the
mean. The all-clip means are kept as mask_iou_all / mask_f1_all.
""")

# --- 18. Eval code: renames (v15 -> v16) ----------------------------------
c18 = cells[18]
replace(c18, '# v15 MONITOR FIX (kept from v14): headline mask IoU/F1 are POSITIVE clips',
        '# v16 MONITOR FIX (kept from v15): headline mask IoU/F1 are POSITIVE clips')
replace(c18, '_npos = len(ious_pos)  # v15: clips that actually had a logo',
        '_npos = len(ious_pos)  # v16: clips that actually had a logo')
replace(c18, '(OUT / "eval_results_v15.json")', '(OUT / "eval_results_v16.json")',
        expect=2)  # write_text + save_to_drive

# --- 19/20. Real-image eval: 4 images, dense is the key test --------------
set_src(cells[19], """## 7. FULL EVAL (b) — REAL-IMAGE acceptance test

The acceptance test: run the model on REAL watermarked comps at 256 AND
512 — the 3 Shutterstock comps (Lake Fusine, Chicago skyline, Perth
night skyline) PLUS the dense Dreamstime image (Lago Antorno), the key
test: v7 removed only 0–20% of its diagonal wordmark (frac>0.5 0.0335
at 512px), v12 managed 0.0321, v13 0.0226, v14 0.0001 and v15 0.0042.
Bar: dense frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30 (the
anti-over-fire guard — v8 was ~0.47) AND the wordmark visually
illegible in the compare image. No ground truth exists for real comps,
so the compare images are the final judgement — saved to
`output/real-test/` AND Drive `MyDrive/bg-removal-v16/real-test/`.
""")
cells[19]["id"] = "real-eval-md-v16"
replace(cells[20], "# --- Real-image acceptance test (v15) ---",
        "# --- Real-image acceptance test (v16) ---")
replace(cells[20], "# Same logic as real_image_eval() in v15_train.py, inline so the compare",
        "# Same logic as real_image_eval() in v16_train.py, inline so the compare")
replace(cells[20], 'print("real-image eval done — compare images above and in Drive bg-removal-v15/real-test/")',
        'print("real-image eval done — compare images above and in Drive bg-removal-v16/real-test/")')
cells[20]["id"] = "real-eval-code-v16"

# --- 21/22. Demo: v16 names ------------------------------------------------
set_src(cells[21], """## 8. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v16.mp4`.
""")
replace(cells[22], 'imageio.mimsave("/content/demo_v15.mp4"',
        'imageio.mimsave("/content/demo_v16.mp4"')
replace(cells[22], 'save_to_drive("/content/demo_v15.mp4")',
        'save_to_drive("/content/demo_v16.mp4")')
replace(cells[22], 'print(f"demo saved: /content/demo_v15.mp4 "',
        'print(f"demo saved: /content/demo_v16.mp4 "')

# --- 23/24. Summary: full v16 summary -------------------------------------
c24 = cells[24]
replace(c24,
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321, v13 0.0226, v14 0.0001. The bar is',
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321, v13 0.0226, v14 0.0001, v15 0.0042. The bar is')
replace(c24, 'print("VIDEO LOGO REMOVAL — v15 BACKBONE-LR + LONG FINE-TUNE RESULTS")',
        'print("VIDEO LOGO REMOVAL — v16 LARGE-DIAGONAL FINE-TUNE RESULTS")')
replace(c24,
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}]")',
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}, v15: {V15_BASELINE[\'psnr\']}]")')
replace(c24,
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}] (positive-only)")',
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}, v15: {V15_BASELINE[\'mask_iou\']}] (positive-only)")')
replace(c24, 'print(f"  v15 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_CKPT.name}")',
        'print(f"  v16 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_CKPT.name}")')
replace(c24,
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226, v14 dense 0.0001):")',
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226, v14 dense 0.0001, v15 dense 0.0042):")')
replace(c24, '(OUT / "results_summary_v15.json")', '(OUT / "results_summary_v16.json")',
        expect=2)  # write_text + save_to_drive
replace(c24, '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '     "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,',
        '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '     "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,\n'
        '     "v15_baseline": V15_BASELINE,')
replace(c24, '     "v12_dense_frac": V12_DENSE_FRAC,\n'
        '     "v13_dense_frac": V13_DENSE_FRAC,\n'
        '     "v14_dense_frac": V14_DENSE_FRAC,',
        '     "v12_dense_frac": V12_DENSE_FRAC,\n'
        '     "v13_dense_frac": V13_DENSE_FRAC,\n'
        '     "v14_dense_frac": V14_DENSE_FRAC,\n'
        '     "v15_dense_frac": V15_DENSE_FRAC,')

# --- 25/26. No zip (Drive-space patch): verify Drive contents instead --
# The outputs zip is SKIPPED: boyzain340's Drive has only 3.14 GB free
# and the ~1.4 GB zip would not fit next to the checkpoints. Every
# deliverable is already in Drive individually — this cell just verifies
# the folder contents landed.
set_src(cells[26], """# No outputs zip (Drive-space patch): the ~1.4 GB zip would not fit on
# boyzain340's Drive (3.14 GB free). Every deliverable is already in
# Drive individually — verify the folder contents instead.
import subprocess
subprocess.run(["ls", "-la", "/content/drive/MyDrive/bg-removal-v16/"])
subprocess.run(["ls", "-la", "/content/drive/MyDrive/bg-removal-v16/real-test/"])
print("All v16 outputs are in Drive individually — no outputs zip.")
""")

# --- 27. Done --------------------------------------------------------------
set_src(cells[27], """**Done.** All v16 outputs are in `/content` AND in Drive
(`MyDrive/bg-removal-v16/`) — the checkpoint, eval JSONs, contact sheets,
real-image test files (`real-test/`) and the demo video. No outputs zip
this run (Drive-space patch: boyzain340's Drive has only 3.14 GB free),
so a runtime recycle can no longer lose the run.
""")

# --- sanity ----------------------------------------------------------------
assert len(cells) == 28, f"v16 notebook has {len(cells)} cells, expected 28"
full = "\n".join(src_of(c) for c in cells)
# stale v15 OUTPUT identifiers only — base-checkpoint v15 references
# (V15_SRC_CKPT, checkpoint_v15.pt, bg-removal-v15, V15_BASELINE,
# V15_DENSE_FRAC, restore_v15) are INTENTIONAL and must survive.
for stale in ("demo_v15", "bg_removal_v15_outputs",
              "training_curves_v15", "eval_results_v15", "results_summary_v15",
              "checkpoint_v15_step", "v15_step", "def v15_losses", "v15_losses(",
              "v15_train.py", "V15_CKPT",
              "bg_removal_v16_outputs", "zip_outputs", "step % 500"):
    assert stale not in full, f"stale v15 identifier left: {stale}"
for want in ("def v16_losses", "_dilate_1px", "dice_pos", "iou_pos",
             "0.08 + 0.37 * rng.random()", "0.10 + 0.25 * rng.random()",
             "rng.randint(18, 40)", "rng.randint(48, 90)",
             "make_large_diagonal_watermark", "overlay_large_diagonal_watermark",
             "V15_BASELINE", "V15_DENSE_FRAC", "mask_iou_all", "eval_pos_clips",
             "restore_v15", "V15_SRC_CKPT", "BASE_CKPT", "checkpoint_v16.pt",
             "bg-removal-v16", "STEPS = 6000", "LR_BACKBONE = 5e-5",
             "CKPT_EVERY = 1500", "step % CKPT_EVERY", "mode < 0.25"):
    assert want in full, f"v16 marker missing: {want}"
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
