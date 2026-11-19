#!/usr/bin/env python3
"""Build bg_removal_v9_colab.ipynb from the v8 notebook.

v9 = REBALANCED detection-head-only fine-tune from the v7 final
checkpoint (checkpoint_v7.pt). NOT from v8 — v8's head is corrupted by
over-firing. The story so far:

- v7 under-fired on faint real watermarks (mask 0.1-0.5 over the text
  strokes, frac>0.5 just 3.35% on the dense Dreamstime test), so the
  composite blended the watermarked input back in and only 0-20% of the
  diagonal wordmark was removed.
- v8 (BCE pos_weight 50 + amplitude penalty, from v7) overshot the
  other way: the mask OVER-FIRES everywhere (mask_mean ~0.47, frac>0.1
  = 1.0 on every real image), synthetic IoU collapsed to 0.060 (v7:
  0.232), PSNR fell to 28.48 (v7: 35.25), and the dense wordmark is
  still readable because the composite is ~half noisy generated content
  everywhere instead of clean input.

The decoder is PROVEN good (its raw generated frame has the wordmark
GONE), so v9 keeps it frozen and rebalances ONLY the detection head to
land in the middle — strong on watermark strokes, silent elsewhere:

1. MASK-ONLY loss, rebalanced: BCE pos_weight 10 (down from v8's 50)
   + Dice x2 + amplitude penalty x1 (kept) + NEW false-positive
   penalty x2 = mean(mask^2) over GT-negative pixels (punishes firing
   where there is no logo — the key new term). No reconstruction loss —
   VGG16 is NOT loaded (saves the 528 MB download).
2. Mix: 50% tiled faint watermarks (opacity 0.05-0.20, weighted to the
   faintest), 20% pasted logos, 30% CLEAN frames as hard negatives
   (mask target all zeros — up from v8's 20%).
3. Single-frame emphasis kept from v7/v8: 70% 1-frame batches, 30%
   8-frame clips (half STATIC). 2500 steps, lr 5e-5.
4. DRIVE-FIRST (standing rule): folder MyDrive/bg-removal-v9/, every
   checkpoint + eval + demo copied to Drive immediately.
5. EVAL: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND
   PSNR > 25); (b) REAL-IMAGE acceptance: the 3 Shutterstock comps at
   256 AND 512 PLUS the dense Dreamstime image at 512. Acceptance
   bar: dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30 (v8 was
   ~0.47 — the guard against over-firing) AND the wordmark visually
   illegible.

The model/generator/loss cells are sliced VERBATIM from v9_train.py, so
the notebook and the standalone script cannot drift apart.
"""
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v8_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v9_colab.ipynb")
SCRIPT = Path("/home/hatch/workspace/bg-removal-colab/v9_train.py")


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
assert len(cells) == 28, f"v8 notebook has {len(cells)} cells, expected 28"

# --- Slices from v9_train.py (notebook cells 10/11/12, verbatim) ---------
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
assert "def v9_losses" in LOSS_SRC, "v9_losses missing from loss slice"
assert "def v8_losses" not in LOSS_SRC, "v8_losses still in loss slice"
assert "FP_WEIGHT" in LOSS_SRC, "false-positive penalty missing from loss slice"
assert "VGG16 is NOT loaded" in LOSS_SRC, "VGG skip missing from loss slice"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v9 Rebalanced Detection-Head-Only Fine-Tune from v7 (Colab)

Fine-tune of the v7 final checkpoint (`checkpoint_v7.pt`, from Drive
`MyDrive/bg-removal-v7/`), **DRIVE-FIRST**: every checkpoint saves
straight to Google Drive (`MyDrive/bg-removal-v9/`) as it is created.
This notebook FAILS FAST if Drive is not mounted (cell 1 needs the phone
tap on the OAuth prompt before training starts). NOT from v8 — v8's head
is corrupted by over-firing.

Why v9: v7 under-fired on faint real watermarks (mask 0.1–0.5 over the
wordmark strokes, frac>0.5 just 3.35% on the dense Dreamstime test), so
only 0–20% of the wordmark was removed. v8 overshot the other way
(pos_weight 50 + amplitude penalty): the mask fires ~0.47 mean
EVERYWHERE, synthetic IoU collapsed to 0.060, PSNR fell to 28.48, and
the wordmark is still readable. The decoder is PROVEN good — its raw
generated frame has the wordmark GONE — so v9 rebalances ONLY the
detection head: mask-only loss (BCE pos_weight 10 + Dice x2 + amplitude
penalty x1 + NEW false-positive penalty x2 = mean(mask²) over
GT-negative pixels), mix 50% tiled faint watermarks (opacity 0.05–0.20),
20% pasted logos, 30% clean hard negatives, 2500 steps, lr 5e-5. Eval:
synthetic 20 held-out clips (bar IoU > 0.3 AND PSNR > 25) PLUS the
real-image acceptance test — the 3 Shutterstock comps at 256 and 512
AND the dense Dreamstime image at 512 (bar: frac>0.5 >= 0.10 AND real
mask_mean <= 0.30). v8 baseline: PSNR 28.48, SSIM 0.951, IoU 0.060,
F1 0.089. Estimated total ~30–40 min on a T4.

All stdout/stderr is tee'd to `training_log.txt` in the Drive v9 folder
(the config cell below installs the tee), so a failed run can be
diagnosed from the log alone.
""")

# --- 3. Drive mount cell: v9 folder (v7 source unchanged) ----------------
c = cells[3]
c["id"] = "drive-mount-v9"
replace(c, 'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v8"',
        'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v9"')

# --- 8. Config section heading -------------------------------------------
set_src(cells[8], """## 3. Config + model + data code

Model/generator/loss code is identical to `v9_train.py` (the builder
slices it verbatim from the script, so the two cannot drift apart).
""")

# --- 9. Config: full v9 config -------------------------------------------
set_src(cells[9], """import json
import math
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 2500            # v9: rebalanced detection-head-only fine-tune steps from v7
LR = 5e-5               # v9: detection-head fine-tune LR
PERC_WEIGHT = 0.1       # unused in v9 (no reconstruction loss)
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

V7_CKPT = Path("/content/checkpoint_v7.pt")  # v9 SOURCE: v7 final (NOT v8)
V9_CKPT = Path("/content/checkpoint_v9.pt")  # v9 OUTPUT
# v9 trainable prefixes: detection head ONLY. Everything else (encoder,
# ConvGRU, decoder) is frozen — the decoder already inpaints cleanly.
TRAINABLE_PREFIXES = ("detect",)

# v7 baseline (for reference — v9 fine-tunes from v7):
V7_BASELINE = {"psnr": 35.25, "ssim": 0.979, "mask_iou": 0.232,
               "mask_f1": 0.320, "flicker": 0.0}
# v8 baseline (for the summary comparison — v8 is the version v9 must beat):
V8_BASELINE = {"psnr": 28.48, "ssim": 0.951, "mask_iou": 0.060,
               "mask_f1": 0.089, "flicker": 0.0}
# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense
# Dreamstime image was only 0.0335 at 512px.
V7_REAL_FRAC = 0.0533
V7_DENSE_FRAC = 0.0335
# v8 real-image results: dense frac>0.5 was 0.4040 at 512px (bar passed)
# BUT mask_mean was ~0.47 on every real image — the mask over-fired
# everywhere and the wordmark stayed readable. The v9 bar is dense
# frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30.
V8_DENSE_FRAC = 0.4040
V8_DENSE_MEAN = 0.47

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
# Drive must already be mounted (cell 1) — never train unmounted.
assert "DRIVE_OUT" in globals() and DRIVE_OUT.exists(), (
    "Drive is not mounted! Run the Drive-mount cell first (it needs the "
    "phone tap), then re-run from the top.")

# Tee stdout/stderr to the Drive log from here on (device, data paths,
# checkpoint restore, per-500-step progress, eval + verdict) — a failed
# run can be diagnosed from the log alone.
class Tee:  # writes to console + log file, flushing each write
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def setup_logging(log_path):
    # Tee stdout AND stderr to log_path (console keeps working).
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, f)
    sys.stderr = Tee(sys.stderr, f)
    return f


setup_logging(DRIVE_OUT / "training_log.txt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu: {torch.cuda.get_device_name(0)}")
""")

# --- 10/11/12. Model / generator / losses: verbatim from v9_train.py -----
set_src(cells[10], MODEL_SRC)
set_src(cells[11], GEN_SRC)
set_src(cells[12], LOSS_SRC)

# --- 15/16. v8 fine-tune -> v9 rebalanced fine-tune -----------------------
set_src(cells[15], """## 5. v9 rebalanced detection-head-only fine-tune from v7 (2500 steps, ~15–20 min on a T4)

Fine-tune from the v7 final checkpoint — NOT from v8 (v8's head is
corrupted by over-firing): encoder + ConvGRU + decoder ALL frozen, ONLY
the detection head trains with a REBALANCED mask-only loss (BCE
pos_weight 10, down from v8's 50, + Dice x2 + amplitude penalty x1 +
NEW false-positive penalty x2 = mean(mask²) over GT-negative pixels,
which punishes firing where there is no logo). No reconstruction loss —
the decoder already inpaints cleanly (the sharpening test proved the raw
generated frame has the wordmark GONE). Data mix: 50% tiled faint
watermarks (opacity 0.05–0.20), 20% pasted logos, 30% CLEAN frames as
hard negatives (up from v8's 20%). Single-frame emphasis kept: 70%
1-frame batches, 30% 8-frame clips (half STATIC). The v7 source
checkpoint is restored from Drive `MyDrive/bg-removal-v7/` if it is not
in `/content`. Checkpoints every 500 steps, each copied to Drive
(`MyDrive/bg-removal-v9/`) immediately.
""")
cells[15]["id"] = "v9-finetune-md"
set_src(cells[16], '''# --- v9 rebalanced detection-head-only fine-tune from v7 --------------
restore_v7("checkpoint_v7.pt", "/content")
assert V7_CKPT.exists(), (
    f"FAIL FAST: {V7_CKPT} is missing — v9 fine-tunes from the v7 "
    f"final checkpoint. It must be in /content or in Drive "
    f"MyDrive/bg-removal-v7/. Refusing to train from scratch.")

model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
ck = torch.load(V7_CKPT, map_location=DEVICE)
model.load_state_dict(ck["model"])
print(f"loaded v7 final checkpoint: {V7_CKPT} (step {ck.get('step')}, "
      f"v7 PSNR {V7_BASELINE['psnr']}, IoU {V7_BASELINE['mask_iou']})")

n_frozen = n_trainable = 0
for name, p in model.named_parameters():
    if name.split(".")[0] in TRAINABLE_PREFIXES:
        p.requires_grad = True
        n_trainable += p.numel()
    else:
        p.requires_grad = False
        n_frozen += p.numel()
print(f"frozen (encoder + ConvGRU + decoder): {n_frozen / 1e6:.2f}M params")
print(f"trainable (detection head only): {n_trainable / 1e6:.2f}M params")
assert n_trainable > 0, "No trainable params — check TRAINABLE_PREFIXES"

trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                            pct_start=0.1)

# Skip / resume logic (same pattern as v8, with Drive restore).
history = []
start_step = 1
train_done = False
train_time = 0.0
restore_from_drive("checkpoint_v9.pt", "/content")
restore_latest_from_drive("checkpoint_v9_step*.pt", OUT)
if V9_CKPT.exists():
    ck9 = torch.load(V9_CKPT, map_location=DEVICE)
    if ck9.get("step", 0) >= STEPS:
        model.load_state_dict(ck9["model"])
        train_done = True
        print(f"v9 fine-tune checkpoint already complete ({V9_CKPT}) — skipping to eval")
        curves = OUT / "training_curves_v9.json"
        if curves.exists():
            history = json.loads(curves.read_text())
if not train_done:
    ckpts = sorted(OUT.glob("checkpoint_v9_step*.pt"))
    if ckpts:
        latest = ckpts[-1]
        print(f"resuming from {latest}")
        ck = torch.load(latest, map_location=DEVICE)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_step = ck["step"] + 1
        history = ck.get("history", [])
        print(f"resumed at step {start_step}")

if not train_done:
    model.train()
    t0 = time.time()
    for step in range(start_step, STEPS + 1):
        # v9 single-frame training (kept from v7/v8): 70% of batches are
        # 1-frame clips (still images, hidden=None); 30% are 8-frame clips,
        # half of which are STATIC (one frame repeated 8x, logo still).
        clip_len = 1 if rng.random() < 0.7 else CLIP_LEN
        static = clip_len == CLIP_LEN and rng.random() < 0.5
        batch = {k: v.to(DEVICE) for k, v in
                 make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,
                            static=static).items()}
        out = model.forward_clip(batch["watermarked"])
        loss, parts = v9_losses(out, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        history.append({"step": step, "clip_len": clip_len, "static": static,
                        **{k: round(v, 4) for k, v in parts.items()}})
        if step % LOG_EVERY == 0:
            el = time.time() - t0
            done = step - start_step + 1
            print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                  f"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} "
                  f"amp {parts['amp']:.4f} fp {parts['fp']:.4f} "
                  f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
        if step % 100 == 0:
            (OUT / "training_curves_v9.json").write_text(json.dumps(history))
        if step % SAMPLE_EVERY == 0:
            with torch.no_grad():
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = out[1][0, :, 0].detach().cpu().numpy()
            save_contact_sheet(wm, co, mk, OUT / "samples" / f"v9_step{step}.png")
        if step % 500 == 0:
            torch.save({"step": step, "model": model.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "history": history}, OUT / f"checkpoint_v9_step{step}.pt")
            save_to_drive(OUT / f"checkpoint_v9_step{step}.pt")
            print(f"  saved intermediate checkpoint (step {step})", flush=True)
    train_time = time.time() - t0
    print(f"v9 fine-tune done in {train_time / 60:.1f} min")
    torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                "config": {"steps": STEPS, "clip_len": "1 (70%) or 8 (30%, half static)",
                           "size": SIZE, "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                           "temp_channels": TEMP_CHANNELS, "seed": SEED,
                           "loss": "v9 rebalanced detection-head-only fine-tune from v7 "
                                   "(2500 steps, lr 5e-5, frozen encoder/ConvGRU/decoder, "
                                   "mask-only loss: BCE pos_weight 10 + Dice x2 + amplitude "
                                   "penalty x1 + false-positive penalty x2, mix 50% tiled "
                                   "(0.05-0.20) / 20% pasted / 30% clean hard negatives)"}},
               V9_CKPT)
    (OUT / "training_curves_v9.json").write_text(json.dumps(history))
    save_to_drive(V9_CKPT)
    save_to_drive(OUT / "training_curves_v9.json")
    print(f"checkpoint saved: {V9_CKPT}")
''')
cells[16]["id"] = "v9-finetune-code"

# --- 17. Eval markdown: v9 mix -------------------------------------------
set_src(cells[17], """## 6. FULL EVAL (a) — synthetic held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements — now on the v9 mix (50% tiled faint
watermarks, 20% pasted logos, 30% clean hard negatives), so the numbers
reflect the new capability too. Metrics: PSNR, SSIM, mask IoU, mask F1
(also at threshold 0.3), flicker. Five contact sheets are saved to
`output/samples/eval_*.png`. Note: a clean clip with no false positives
scores IoU 1.0 (empty/empty = perfect agreement).
""")

# --- 18. Eval code: v9 result filename ------------------------------------
replace(cells[18], '(OUT / "eval_results_v8.json")', '(OUT / "eval_results_v9.json")',
        expect=2)  # write_text + save_to_drive

# --- 19/20. Real-image eval: 4 images, dense + mean guard -----------------
set_src(cells[19], """## 7. FULL EVAL (b) — REAL-IMAGE acceptance test

The acceptance test: run the model on REAL watermarked comps at 256 AND
512 — the 3 Shutterstock comps (Lake Fusine, Chicago skyline, Perth
night skyline) PLUS the dense Dreamstime image (Lago Antorno), the key
test: v7 removed only 0–20% of its diagonal wordmark (frac>0.5 0.0335
at 512px) and v8 fired everywhere instead (frac>0.5 0.4040 but
mask_mean ~0.47, wordmark still readable). Bar: dense frac>0.5 >= 0.10
at 512px AND real mask_mean <= 0.30 AND the wordmark visually illegible
in the compare image. No ground truth exists for real comps, so the
compare images are the final judgement — saved to `output/real-test/`
AND Drive `MyDrive/bg-removal-v9/real-test/`.
""")
cells[19]["id"] = "real-eval-md-v9"
replace(cells[20], "# --- Real-image acceptance test (v8) ---",
        "# --- Real-image acceptance test (v9) ---")
replace(cells[20], "# Same logic as real_image_eval() in v8_train.py, inline so the compare",
        "# Same logic as real_image_eval() in v9_train.py, inline so the compare")
replace(cells[20], 'print("real-image eval done — compare images above and in Drive bg-removal-v8/real-test/")',
        'print("real-image eval done — compare images above and in Drive bg-removal-v9/real-test/")')
cells[20]["id"] = "real-eval-code-v9"

# --- 21/22. Demo: v9 names -------------------------------------------------
set_src(cells[21], """## 8. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v9.mp4`.
""")
replace(cells[22], 'imageio.mimsave("/content/demo_v8.mp4"',
        'imageio.mimsave("/content/demo_v9.mp4"')
replace(cells[22], 'save_to_drive("/content/demo_v8.mp4")',
        'save_to_drive("/content/demo_v9.mp4")')
replace(cells[22], 'print(f"demo saved: /content/demo_v8.mp4 "',
        'print(f"demo saved: /content/demo_v9.mp4 "')

# --- 23/24. Summary: full v9 summary --------------------------------------
set_src(cells[24], '''bar_iou, bar_psnr = 0.3, 25.0
passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
# Real-image acceptance (soft bar): the detector must fire on all 3
# Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.
# The DENSE test is the key one: v7 removed only 0-20% of the Dreamstime
# wordmark (frac>0.5 0.0335 at 512px) and v8 fired everywhere instead
# (frac>0.5 0.4040 but mask_mean ~0.47, wordmark still readable). The v9
# bar is dense frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30 (the
# anti-over-fire guard) AND the wordmark visually illegible in the
# compare image (human judgement).
shutter_names = [n for n in real_results if n != "dense"]
real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
              for n in shutter_names)
dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]
real_mean = float(np.mean([
    real_results[n]["sizes"][s]["mask_mean"]
    for n in real_results for s in ("256", "512")]))
dense_ok = dense_frac512 >= 0.10 and real_mean <= 0.30
train_min = globals().get("train_time", 0) / 60
print("=" * 56)
print("VIDEO LOGO REMOVAL — v9 REBALANCED DETECTION-HEAD FINE-TUNE RESULTS")
print("=" * 56)
print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v8: {V8_BASELINE['psnr']}]")
print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v8: {V8_BASELINE['ssim']}]")
print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v8: {V8_BASELINE['mask_iou']}]")
print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v8: {V8_BASELINE['mask_f1']}]")
print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v8: {V8_BASELINE['flicker']}]")
print(f"  v9 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")
print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
      f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
print("-" * 56)
print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v8 dense 512px 0.4040 at mask_mean ~0.47):")
for n in real_results:
    f256 = real_results[n]["sizes"]["256"]["frac_gt_0.5"]
    f512 = real_results[n]["sizes"]["512"]["frac_gt_0.5"]
    print(f"    {n:12s} 256px: {f256:.4f}   512px: {f512:.4f}")
print(f"  SHUTTERSTOCK: {'ACCEPTED (>= 2% on all 3 images)' if real_ok else 'NOT ACCEPTED — check the compare images in Drive'}")
print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "
      f"{'ACCEPTED' if dense_ok else 'NOT ACCEPTED'}; wordmark illegibility is a human check")
print(f"  REAL MASK MEAN: {real_mean:.4f} (bar <= 0.30 — v8 was ~0.47, over-fired everywhere)")
print("-" * 56)
print("  RESULT: " + ("PASS — both bars cleared"
                      if passed else "FAIL — bar not met (see numbers above)"))
print("=" * 56)
(OUT / "results_summary_v9.json").write_text(json.dumps(
    {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
     "v7_baseline": V7_BASELINE, "v8_baseline": V8_BASELINE,
     "real_image_eval": real_results, "real_accepted": real_ok,
     "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,
     "dense_bar": 0.10, "real_mean": round(real_mean, 4),
     "real_mean_bar": 0.30,
     "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,
     "v8_dense_frac": V8_DENSE_FRAC, "v8_dense_mean": V8_DENSE_MEAN,
     "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
     "drive_folder": str(DRIVE_OUT),
     "drive_copy_failed": DRIVE_COPY_FAILED,
     "data": {"real_logos": len(crops), "procedural_logos": len(synth),
              "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
    indent=1))
save_to_drive(OUT / "results_summary_v9.json")
''')

# --- 25/26. Zip: v9 names --------------------------------------------------
set_src(cells[26], """%%bash
cd /content
rm -f bg_removal_v9_outputs.zip
zip -r -q bg_removal_v9_outputs.zip checkpoint_v9.pt demo_v9.mp4 output/
ls -la bg_removal_v9_outputs.zip
cp bg_removal_v9_outputs.zip /content/drive/MyDrive/bg-removal-v9/
ls -la /content/drive/MyDrive/bg-removal-v9/bg_removal_v9_outputs.zip
unzip -l bg_removal_v9_outputs.zip | head -40
""")

# --- 27. Done --------------------------------------------------------------
set_src(cells[27], """**Done.** `bg_removal_v9_outputs.zip` is in `/content` AND in Drive
(`MyDrive/bg-removal-v9/`) — the checkpoint, eval JSONs, contact sheets,
real-image test files (`real-test/`) and the demo video are in that Drive
folder too, so a runtime recycle can no longer lose the run.
""")

assert len(cells) == 28, f"v9 notebook has {len(cells)} cells, expected 28"
DST.write_text(json.dumps(nb, indent=1))
print(f"wrote {DST} ({len(cells)} cells)")
