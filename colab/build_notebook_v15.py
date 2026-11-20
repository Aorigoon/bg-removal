#!/usr/bin/env python3
"""Build bg_removal_v15_colab.ipynb from the v14 notebook.

v15 = backbone-LR + long fine-tune from the v14 final checkpoint
(checkpoint_v14.pt, Drive MyDrive/bg-removal-v14/). v14 FAILED the bar
but got the best IoU yet — PSNR 34.74, IoU 0.286 (bar 0.3, missed by
0.014), dense frac 0.0001 (bar >= 0.10 — collapsed vs v13's 0.0226),
real mask_mean 0.0198. The v14 fix worked on synthetic data but taught
the model a too-high visibility threshold, so the real (fainter)
wordmark fell below it. v15 changes only: backbone LR 1e-5 -> 5e-5,
steps 2500 -> 6000, tiled-watermark opacity floor 0.15 -> 0.08
(range 0.08-0.45). Base is v14 (fallback v7). Everything else = v14
exactly: full unfreeze, v12 loss weights, mix 50/20/30, same eval +
real acceptance + same bar. DRIVE-FIRST: MyDrive/bg-removal-v15/.

The model/generator/loss cells are sliced VERBATIM from v15_train.py,
so the notebook and the standalone script cannot drift apart.

DRIVE-SPACE PATCH (20 Nov, boyzain340 launch): boyzain340's Drive has
only 3.14 GB free and v15 as built needs ~4.5-5 GB. This builder ALSO
applies: (a) checkpoint interval 500 -> 1500 steps (CKPT_EVERY = 1500,
checkpoints at 1500/3000/4500/6000 + final); (b) the outputs-zip cell
is replaced by a Drive-contents verification cell — no zip is created.
Recipe UNCHANGED.
"""
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v14_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v15_colab.ipynb")
SCRIPT = Path("/home/hatch/workspace/bg-removal-colab/v15_train.py")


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
assert len(cells) == 28, f"v14 notebook has {len(cells)} cells, expected 28"

# --- Slices from v15_train.py (notebook cells 10/11/12, verbatim) --------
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
assert "def v15_losses" in LOSS_SRC, "v15_losses missing from loss slice"
assert "def v14_losses" not in LOSS_SRC, "v14_losses still in loss slice"
assert "FP_WEIGHT" in LOSS_SRC, "FP penalty missing from loss slice"
assert "_dilate_1px" in GEN_SRC, "1px dilation missing from gen slice"
assert "0.08 + 0.37 * rng.random()" in GEN_SRC, "0.08-0.45 opacity missing from gen slice"
assert "rng.randint(18, 40)" in GEN_SRC, "18-40px font missing from gen slice"
assert "dice_pos" in LOSS_SRC and "iou_pos" in LOSS_SRC, "positive-only monitor missing from loss slice"
assert "restore_v14" in script, "restore_v14 missing from script"
assert "BASE_CKPT" in script, "BASE_CKPT missing from script"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v15 Backbone-LR + Long Fine-Tune from v14 (Colab)

Fine-tune of the v14 final checkpoint (`checkpoint_v14.pt`, from Drive
`MyDrive/bg-removal-v14/`), **DRIVE-FIRST**: every checkpoint saves
straight to Google Drive (`MyDrive/bg-removal-v15/`) as it is created.
This notebook FAILS FAST if Drive is not mounted (cell 3 needs the phone
tap on the OAuth prompt before training starts).

Why v15: v14 (full unfreeze, Colab T4) FAILED the bar but got the best
IoU yet — PSNR 34.74, IoU 0.286 (bar 0.3, missed by 0.014), dense frac
0.0001 (bar >= 0.10 — collapsed vs v13's 0.0226), real mask_mean 0.0198.
The v14 fix (opacity 0.15–0.45, font 18–40px, 1px-dilated GT mask)
worked on synthetic data (IoU 0.119 → 0.286) but taught the model a
too-high visibility threshold, so the real (fainter) Dreamstime wordmark
fell below it and the model barely fires on real images. v15 changes
only three things: backbone LR 1e-5 → 5e-5 (v14's 1e-5 could barely move
the 21.86M backbone in 2500 steps), steps 2500 → 6000, and the
tiled-watermark opacity floor 0.15 → 0.08 (range 0.08–0.45) so faint
watermarks return to training. Everything else is the v14 recipe
exactly: full unfreeze (backbone 21.86M @ lr 5e-5, head 0.47M @ lr 5e-5),
v12 loss weights, 6000 steps, batch 2, 256px, mix 50% tiled / 20% pasted
/ 30% clean. Eval: synthetic 20 held-out clips (bar IoU > 0.3 AND PSNR >
25, mask IoU/F1 positive-only) PLUS the real-image acceptance test —
the 3 Shutterstock comps at 256 and 512 AND the dense Dreamstime image
at 512 (bar: frac>0.5 >= 0.10 AND real mask_mean <= 0.30 AND wordmark
illegible). Baselines: v7 PSNR 35.25, IoU 0.232; v12 PSNR 33.26, IoU
0.090, dense frac 0.0321; v13 PSNR 35.70, IoU 0.119, dense frac 0.0226;
v14 PSNR 34.74, IoU 0.286, dense frac 0.0001.
Estimated total ~60–80 min on a T4 (6000 steps at ~0.34s/step ≈ 34 min
training + eval and demo).
""")

# --- 3. Drive mount cell: v15 folder + v14 source (+ v7 fallback) --------
c = cells[3]
c["id"] = "drive-mount-v15"
replace(c, 'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v14"',
        'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v15"')
replace(c, 'DRIVE_V7 = DRIVE_ROOT / "bg-removal-v7"  # v7 source checkpoint lives here',
        'DRIVE_V7 = DRIVE_ROOT / "bg-removal-v7"  # v7 fallback checkpoint lives here\n'
        'DRIVE_V14 = DRIVE_ROOT / "bg-removal-v14"  # v15 SOURCE: v14 final checkpoint lives here')
replace(c,
        'def restore_v7(name, dest_dir):\n'
        '    """Copy the v7 source checkpoint from the v7 Drive folder."""\n'
        '    src = DRIVE_V7 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v7)")\n'
        '        return dest\n'
        '    return None',
        'def restore_v7(name, dest_dir):\n'
        '    """Copy the v7 source checkpoint from the v7 Drive folder."""\n'
        '    src = DRIVE_V7 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v7)")\n'
        '        return dest\n'
        '    return None\n'
        '\n'
        '\n'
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
        '    return None')

# --- 5. Data markdown: crops zip via Drive folder OR Files panel ---------
set_src(cells[5], """## 2. Download the data + check the crops zip

- **DAVIS 2017 trainval 480p** (~794 MB, ETH Zurich) — clean videos.
- **LogoDet-3K crops** — real logos. Two ways to provide the zip
  (`logodet3k_crops.zip`, 29.6 MB): (a) put it in Drive
  `MyDrive/bg-removal-v15/` BEFORE the run — cell 7 copies it from
  there automatically; or (b) upload it to `/content/` via the Files
  panel before running this section. If the zip is absent in both
  places, the notebook falls back to procedural logos (scaled to
  1500+), so training is never blocked.
""")

# --- 6. Download cell: NOTE mentions the Drive option --------------------
replace(cells[6],
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v14/ or upload via the Files panel for real logos (else procedural fallback)."',
        'ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — put it in Drive MyDrive/bg-removal-v15/ or upload via the Files panel for real logos (else procedural fallback)."')

# --- 7. Verify/extract: Drive fallback for the crops zip -----------------
replace(cells[7],
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v14 (kept from v13): if the zip was not uploaded to /content, look in
# the v14 Drive folder (place logodet3k_crops.zip in
# MyDrive/bg-removal-v14/ before the run and no Files-panel upload is
# needed). Drive is already mounted (cell 3 ran first).""",
        """# --- LogoDet-3K crops zip (Drive folder first, else Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
# v15 (kept from v14): if the zip was not uploaded to /content, look in
# the v15 Drive folder (place logodet3k_crops.zip in
# MyDrive/bg-removal-v15/ before the run and no Files-panel upload is
# needed). Drive is already mounted (cell 3 ran first).""")
replace(cells[7],
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v14/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''',
        '''    print("No /content/logodet3k_crops.zip and none in Drive "
          "MyDrive/bg-removal-v15/ — using procedural-logo fallback "
          "(put the zip in the Drive folder or upload via the Files panel "
          "and re-run from here for real logos)")''')

# --- 8. Config section heading -------------------------------------------
set_src(cells[8], """## 3. Config + model + data code

Model/generator/loss code is identical to `v15_train.py` (the builder
slices it verbatim from the script, so the two cannot drift apart).
""")

# --- 9. Config: full v15 config ------------------------------------------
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
STEPS = 6000            # v15: backbone-LR + long fine-tune steps from v14
LR_BACKBONE = 5e-5      # v15: encoder + ConvGRU + decoder LR (v14's 1e-5 could barely move the backbone)
LR_HEAD = 5e-5          # v15: detection-head LR (same as v14 / v9-v12 head LR)
PERC_WEIGHT = 0.1       # unused in v15 (no VGG perceptual term)
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 50
SAMPLE_EVERY = 250
CKPT_EVERY = 1500        # v15 Drive-space patch: 500 -> 1500 (boyzain340 Drive 3.14 GB free; 12 checkpoints + zip would not fit)
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

V7_CKPT = Path("/content/checkpoint_v7.pt")  # v15 FALLBACK: v7 final (only if no v14 checkpoint)
V15_CKPT = Path("/content/checkpoint_v15.pt")  # v15 OUTPUT
V14_SRC_CKPT = Path("/content/checkpoint_v14.pt")  # v15 SOURCE: v14 final
# v15 FULL UNFREEZE: no frozen parameters — every param trains (encoder +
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
# yet): PSNR 34.74, IoU 0.286, dense frac>0.5 0.0001. v14's
# visible-watermark fix worked on synthetic data (IoU 0.119 -> 0.286)
# but taught the model a too-high visibility threshold, so the real
# (fainter) wordmark fell below it. Only PSNR / IoU / dense are
# recorded (SSIM and F1 were not reported).
V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}
V14_DENSE_FRAC = 0.0001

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

# --- 10/11/12. Model / generator / losses: verbatim from v15_train.py ----
set_src(cells[10], MODEL_SRC)
set_src(cells[11], GEN_SRC)
set_src(cells[12], LOSS_SRC)

# --- 15/16. v7 fine-tune -> v15 fine-tune from v14 -----------------------
set_src(cells[15], """## 5. v15 backbone-LR + long fine-tune from v14 (6000 steps, ~35 min training on a T4)

Fine-tune from the v14 final checkpoint: NOTHING frozen — all 22.33M
parameters train (encoder + ConvGRU + decoder + detection head) with
backbone LR 5e-5 and head LR 5e-5. Loss keeps v14's weights EXACTLY
(BCE pos_weight 25 + Dice x2 + amplitude penalty x1 + false-positive
penalty x1) and the recon terms (L1 + 2x hole + 0.5x temporal) so the
unfrozen decoder gets a real gradient. Data mix is v14's: 50% tiled
watermarks (opacity 0.08–0.45, 1px-dilated GT mask), 20% pasted logos,
30% CLEAN frames as hard negatives. Single-frame emphasis kept: 70%
1-frame batches, 30% 8-frame clips (half STATIC). The v14 source
checkpoint is restored from Drive `MyDrive/bg-removal-v14/` if it is
not in `/content` (fallback: v7 from `MyDrive/bg-removal-v7/`).
Checkpoints every 1500 steps (1500/3000/4500/6000 + final), each copied to Drive
(`MyDrive/bg-removal-v15/`) immediately. The run STOPS on a non-finite
loss instead of training on NaN. The training log shows dice_pos /
iou_pos — Dice/IoU over POSITIVE clips only (the batch "dice" is
inflated by clean batches).
""")
cells[15]["id"] = "v15-finetune-md"

# cell 16: blanket v14 -> v15 rename first (output identifiers only —
# the base-checkpoint load block is replaced AFTER, so its fresh v14
# strings survive), then V14_CKPT/ck14, then the load block.
c16 = cells[16]
c16["id"] = "v15-finetune-code"
_s16 = src_of(c16)
assert _s16.count("v14") == 20, f"cell 16 v14 count unexpected: {_s16.count('v14')}"
_s16 = _s16.replace("v14", "v15")
assert _s16.count("V14_CKPT") == 6, f"cell 16 V14_CKPT count: {_s16.count('V14_CKPT')}"
_s16 = _s16.replace("V14_CKPT", "V15_CKPT")
assert _s16.count("ck14") == 3, f"cell 16 ck14 count: {_s16.count('ck14')}"
_s16 = _s16.replace("ck14", "ck15")
set_src(c16, _s16)
# load block: v14 first, v7 fallback (post-blanket old text)
replace(c16,
        '# --- v15 data/target-fix fine-tune from v7 -------------------------------\n'
        'restore_v7("checkpoint_v7.pt", "/content")\n'
        'assert V7_CKPT.exists(), (\n'
        '    f"FAIL FAST: {V7_CKPT} is missing — v15 fine-tunes from the v7 "\n'
        '    f"final checkpoint. It must be in /content or in Drive "\n'
        '    f"MyDrive/bg-removal-v7/. Refusing to train from scratch.")',
        '# --- v15 fine-tune from v14 (fallback v7) -------------------------------\n'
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
        '        "MyDrive/bg-removal-v7/) was found — v15 fine-tunes from the "\n'
        '        "v14 final checkpoint. Refusing to train from scratch.")')
replace(c16,
        'model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)\n'
        'ck = torch.load(V7_CKPT, map_location=DEVICE)\n'
        'model.load_state_dict(ck["model"])\n'
        'print(f"loaded v7 final checkpoint: {V7_CKPT} (step {ck.get(\'step\')}, "\n'
        '      f"v7 PSNR {V7_BASELINE[\'psnr\']}, IoU {V7_BASELINE[\'mask_iou\']})")',
        'model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)\n'
        'ck = torch.load(BASE_CKPT, map_location=DEVICE)\n'
        'model.load_state_dict(ck["model"])\n'
        '_base = V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE\n'
        'print(f"loaded base checkpoint: {BASE_CKPT} (step {ck.get(\'step\')}, "\n'
        '      f"base PSNR {_base[\'psnr\']}, IoU {_base[\'mask_iou\']})")')
replace(c16,
        "# v15: NO frozen parameters — every param trains (encoder + ConvGRU +\n"
        "# decoder + detection head). Differential LRs: backbone 1e-5 (v7\n"
        "# features are good, they only adapt), head 5e-5 (the proven head LR).",
        "# v15: NO frozen parameters — every param trains (encoder + ConvGRU +\n"
        "# decoder + detection head). Differential LRs: backbone 5e-5 (v14\n"
        "# features adapt at this LR — 1e-5 could barely move the 21.86M backbone\n"
        "# in 2500 steps), head 5e-5 (the proven head LR).")
replace(c16,
        '"loss": "v15 data/target-fix fine-tune from v7 (2500 steps, "',
        '"loss": "v15 backbone-LR + long fine-tune from v14 (6000 steps, "')
replace(c16,
        '"backbone lr 1e-5, head lr 5e-5, mask loss: BCE "',
        '"backbone lr 5e-5, head lr 5e-5, mask loss: BCE "')
replace(c16,
        '"0.5x temporal, mix 50% tiled (0.15-0.45, 1px-dilated GT) / 20% "',
        '"0.5x temporal, mix 50% tiled (0.08-0.45, 1px-dilated GT) / 20% "')
# Drive-space patch: checkpoint interval 500 -> 1500 (CKPT_EVERY is
# defined in the cell 9 config). Resume-from-latest-Drive-checkpoint
# is unchanged (it globs checkpoint_v15_step*.pt). NOTE: the notebook
# training loop is indented 8 spaces here (the script's is 12).
replace(c16,
        "        if step % 500 == 0:",
        "        if step % CKPT_EVERY == 0:")

# --- 17. Eval markdown: v15 mix -------------------------------------------
set_src(cells[17], """## 6. FULL EVAL (a) — synthetic held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements — now on the v15 mix (50% tiled watermarks
opacity 0.08–0.45, 20% pasted logos, 30% clean hard negatives), so the
numbers reflect the new capability too. Metrics: PSNR, SSIM, mask IoU,
mask F1 (also at threshold 0.3), flicker. Five contact sheets are saved
to `output/samples/eval_*.png`. Note (v15): mask IoU/F1 are averaged
over POSITIVE clips only (clips that actually have a logo) — a clean
clip scores IoU 1.0 by the empty/empty convention and used to inflate
the mean. The all-clip means are kept as mask_iou_all / mask_f1_all.
""")

# --- 18. Eval code: renames (v14 -> v15) ----------------------------------
c18 = cells[18]
replace(c18, '# v14 MONITOR FIX: headline mask IoU/F1 are POSITIVE clips',
        '# v15 MONITOR FIX (kept from v14): headline mask IoU/F1 are POSITIVE clips')
replace(c18, '_npos = len(ious_pos)  # v14: clips that actually had a logo',
        '_npos = len(ious_pos)  # v15: clips that actually had a logo')
replace(c18, '(OUT / "eval_results_v14.json")', '(OUT / "eval_results_v15.json")',
        expect=2)  # write_text + save_to_drive

# --- 19/20. Real-image eval: 4 images, dense is the key test --------------
set_src(cells[19], """## 7. FULL EVAL (b) — REAL-IMAGE acceptance test

The acceptance test: run the model on REAL watermarked comps at 256 AND
512 — the 3 Shutterstock comps (Lake Fusine, Chicago skyline, Perth
night skyline) PLUS the dense Dreamstime image (Lago Antorno), the key
test: v7 removed only 0–20% of its diagonal wordmark (frac>0.5 0.0335
at 512px), v12 managed 0.0321, v13 0.0226 and v14 0.0001. Bar: dense
frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30 (the anti-over-fire
guard — v8 was ~0.47) AND the wordmark visually illegible in the compare
image. No ground truth exists for real comps, so the compare images are
the final judgement — saved to `output/real-test/` AND Drive
`MyDrive/bg-removal-v15/real-test/`.
""")
cells[19]["id"] = "real-eval-md-v15"
replace(cells[20], "# --- Real-image acceptance test (v14) ---",
        "# --- Real-image acceptance test (v15) ---")
replace(cells[20], "# Same logic as real_image_eval() in v14_train.py, inline so the compare",
        "# Same logic as real_image_eval() in v15_train.py, inline so the compare")
replace(cells[20], 'print("real-image eval done — compare images above and in Drive bg-removal-v14/real-test/")',
        'print("real-image eval done — compare images above and in Drive bg-removal-v15/real-test/")')
cells[20]["id"] = "real-eval-code-v15"

# --- 21/22. Demo: v15 names ------------------------------------------------
set_src(cells[21], """## 8. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v15.mp4`.
""")
replace(cells[22], 'imageio.mimsave("/content/demo_v14.mp4"',
        'imageio.mimsave("/content/demo_v15.mp4"')
replace(cells[22], 'save_to_drive("/content/demo_v14.mp4")',
        'save_to_drive("/content/demo_v15.mp4")')
replace(cells[22], 'print(f"demo saved: /content/demo_v14.mp4 "',
        'print(f"demo saved: /content/demo_v15.mp4 "')

# --- 23/24. Summary: full v15 summary -------------------------------------
c24 = cells[24]
replace(c24,
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321, v13 0.0226. The bar is',
        '# wordmark (frac>0.5 0.0335 at 512px); v12 managed 0.0321, v13 0.0226, v14 0.0001. The bar is')
replace(c24, 'print("VIDEO LOGO REMOVAL — v14 DATA/TARGET-FIX FINE-TUNE RESULTS")',
        'print("VIDEO LOGO REMOVAL — v15 BACKBONE-LR + LONG FINE-TUNE RESULTS")')
replace(c24,
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}]")',
        'print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v12: {V12_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}]")')
replace(c24,
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}] (positive-only)")',
        'print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v12: {V12_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}] (positive-only)")')
replace(c24, 'print(f"  v14 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        'print(f"  v15 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_CKPT.name}")')
replace(c24,
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226):")',
        'print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226, v14 dense 0.0001):")')
replace(c24, '(OUT / "results_summary_v14.json")', '(OUT / "results_summary_v15.json")',
        expect=2)  # write_text + save_to_drive
replace(c24, '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '     "v13_baseline": V13_BASELINE,',
        '     "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '     "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,')
replace(c24, '     "v12_dense_frac": V12_DENSE_FRAC,\n'
        '     "v13_dense_frac": V13_DENSE_FRAC,',
        '     "v12_dense_frac": V12_DENSE_FRAC,\n'
        '     "v13_dense_frac": V13_DENSE_FRAC,\n'
        '     "v14_dense_frac": V14_DENSE_FRAC,')

# --- 25/26. No zip (Drive-space patch): verify Drive contents instead --
# The outputs zip is SKIPPED: boyzain340's Drive has only 3.14 GB free
# and the ~1.4 GB zip would not fit next to the checkpoints. Every
# deliverable is already in Drive individually — this cell just verifies
# the folder contents landed.
set_src(cells[26], """# No outputs zip (Drive-space patch): the ~1.4 GB zip would not fit on
# boyzain340's Drive (3.14 GB free). Every deliverable is already in
# Drive individually — verify the folder contents instead.
import subprocess
subprocess.run(["ls", "-la", "/content/drive/MyDrive/bg-removal-v15/"])
subprocess.run(["ls", "-la", "/content/drive/MyDrive/bg-removal-v15/real-test/"])
print("All v15 outputs are in Drive individually — no outputs zip.")
""")

# --- 27. Done --------------------------------------------------------------
set_src(cells[27], """**Done.** All v15 outputs are in `/content` AND in Drive
(`MyDrive/bg-removal-v15/`) — the checkpoint, eval JSONs, contact sheets,
real-image test files (`real-test/`) and the demo video. No outputs zip
this run (Drive-space patch: boyzain340's Drive has only 3.14 GB free),
so a runtime recycle can no longer lose the run.
""")

# --- sanity ----------------------------------------------------------------
assert len(cells) == 28, f"v15 notebook has {len(cells)} cells, expected 28"
full = "\n".join(src_of(c) for c in cells)
# stale v14 OUTPUT identifiers only — base-checkpoint v14 references
# (V14_SRC_CKPT, checkpoint_v14.pt, bg-removal-v14, V14_BASELINE,
# V14_DENSE_FRAC, restore_v14) are INTENTIONAL and must survive.
for stale in ("demo_v14", "bg_removal_v14_outputs",
              "training_curves_v14", "eval_results_v14", "results_summary_v14",
              "checkpoint_v14_step", "v14_step", "def v14_losses", "v14_losses(",
              "v14_train.py", "V14_CKPT",
              "bg_removal_v15_outputs", "zip_outputs", "step % 500"):
    assert stale not in full, f"stale v14 identifier left: {stale}"
for want in ("def v15_losses", "_dilate_1px", "dice_pos", "iou_pos",
             "0.08 + 0.37 * rng.random()", "rng.randint(18, 40)",
             "V14_BASELINE", "V14_DENSE_FRAC", "mask_iou_all", "eval_pos_clips",
             "restore_v14", "V14_SRC_CKPT", "BASE_CKPT", "checkpoint_v15.pt",
             "bg-removal-v15", "STEPS = 6000", "LR_BACKBONE = 5e-5",
             "CKPT_EVERY = 1500", "step % CKPT_EVERY"):
    assert want in full, f"v15 marker missing: {want}"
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
