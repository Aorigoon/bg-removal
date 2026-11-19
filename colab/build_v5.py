#!/usr/bin/env python3
"""Assemble v5_train.py from the v4 notebook cells (verbatim reuse).

v5 = decoder-only fine-tune of the v4 checkpoint. Detection is frozen
(v4 IoU 0.302 passed the bar); only the inpainting decoder trains, to
fix the PSNR bottleneck (v4 PSNR 19.27, bar >25).
"""
import json
import textwrap
from pathlib import Path

NB = Path.home() / "workspace/bg-removal-colab/bg_removal_v4_colab.ipynb"
OUT = Path.home() / "workspace/bg-removal-colab/v5_train.py"

nb = json.load(open(NB))
cells = ["".join(c["source"]) for c in nb["cells"]]

# v4 cells to reuse verbatim:
#   9  = model (FFC / ConvGRU / detection head / VideoLogoRemoval)
#   10 = data (procedural logos, DAVIS loading, make_batch, Trajectory)
#   11 = losses + eval metrics (compute_losses, SSIM, PSNR, IoU/F1, flicker)
#   13 = logo bank + 80/10 train/eval split
#   19 = full eval on 20 held-out clips
#   21 = demo video (v4 -> v5 filenames)
MODEL = cells[9]
DATA_CODE = cells[10]
LOSSES = cells[11]
BANK = cells[13]
EVAL = cells[19].replace("eval_results.json", "eval_results_v5.json")
DEMO = cells[21].replace("demo_v4.mp4", "demo_v5.mp4")

HEADER = '''#!/usr/bin/env python3
"""Video Logo Removal — v5 decoder-only fine-tune (Colab, same runtime as v4).

Why v5: v4 fixed detection (mask IoU 0.302, bar >0.3 PASSED) but PSNR
19.27 missed the >25 bar — reconstruction (inpainting) is the bottleneck.
v1, which detected nothing and just copied the input, got PSNR 22.07, so
the decoder is what drags PSNR down when masks fire. v5 trains ONLY the
inpainting decoder (4000 steps, lr 1e-4) with encoder + ConvGRU +
detection head frozen, starting from /content/checkpoint_v4.pt.

Run in the SAME Colab runtime where v4 finished (its /content must still
hold checkpoint_v4.pt + /content/data). In a new cell of the v4 notebook:
    %run v5_train.py
or from a shell:  python v5_train.py

Outputs in /content: checkpoint_v5.pt, demo_v5.mp4, output/ (eval JSONs,
contact sheets, curves) and bg_removal_v5_outputs.zip. The RESULTS
SUMMARY (PASS/FAIL vs IoU > 0.3 AND PSNR > 25) prints at the end.

Fail-fast: if /content/checkpoint_v4.pt is missing, the script exits with
a clear error instead of training from scratch.
"""

import json
import math
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 4000            # v5: decoder-only fine-tune steps
LR = 1e-4               # v5: lower LR — the decoder is already trained
CLIP_LEN = 8            # same as v4
SIZE = 256              # same as v4
BATCH_SIZE = 2          # same as v4
BASE = 64               # same as v4 (must match the v4 checkpoint)
TEMP_CHANNELS = 256     # same as v4 (must match the v4 checkpoint)
LOG_EVERY = 50
SAMPLE_EVERY = 250
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

V4_CKPT = Path("/content/checkpoint_v4.pt")
V5_CKPT = Path("/content/checkpoint_v5.pt")
DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Decoder module prefixes (same set Phase A froze as "the decoder"):
# mask_in + up1/up2/up3 + out_conv. Everything else is frozen in v5.
DECODER_PREFIXES = ("mask_in", "up1", "up2", "up3", "out_conv")

DAVIS_URL = ("https://data.vision.ee.ethz.ch/csergi/share/davis/"
             "DAVIS-2017-trainval-480p.zip")
DAVIS_BYTES = 832766765  # 794 MB

# v4 baseline (for the summary comparison):
V4_BASELINE = {"psnr": 19.27, "ssim": 0.712, "mask_iou": 0.302,
               "mask_f1": 0.392, "flicker": 0.0}

'''

DECODER_LOSS = '''

def decoder_losses(out, batch):
    """v5 loss: reconstruction only (L1 + hole + temporal), mask weight 0.

    Same terms/weights as compute_losses minus the mask term. The
    detection head is frozen and the decoder's mask input is already
    thresholded + detached inside the model, so no mask gradient can
    flow anywhere. Mask mean/max are logged for monitoring only.
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only).
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    total = (l1 + 2.0 * hole) + 0.5 * temp
    return total, {"l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


def setup_data():
    """Reuse /content/data if present (v4 already downloaded it); otherwise
    download DAVIS (794 MB) and extract. Crops zip likewise reused.
    Returns (crops_ok, crops_dir)."""
    DATA.mkdir(parents=True, exist_ok=True)
    davis_dir = DATA / "davis2017"
    has_frames = davis_dir.exists() and bool(list(davis_dir.rglob("*.jpg")))
    if has_frames:
        print(f"DAVIS already present: {davis_dir}")
    else:
        davis_zip = DATA / "davis2017.zip"
        if not (davis_zip.exists() and davis_zip.stat().st_size == DAVIS_BYTES):
            print("downloading DAVIS 2017 trainval 480p (794 MB) ...", flush=True)
            subprocess.run(["wget", "-q", "--show-progress", "--tries=3",
                            "--timeout=60", "-c", DAVIS_URL, "-O", str(davis_zip)],
                           check=True)
        assert davis_zip.stat().st_size == DAVIS_BYTES, (
            f"DAVIS zip incomplete: {davis_zip.stat().st_size} bytes "
            f"(expected {DAVIS_BYTES}). Re-run the script.")
        print("extracting DAVIS ...", flush=True)
        subprocess.run(["unzip", "-q", "-o", str(davis_zip), "-d", str(davis_dir)],
                       check=True)
        print("DAVIS ready:", davis_dir)

    crops_zip = Path("/content/logodet3k_crops.zip")
    crops_dir = DATA / "crops"
    crops_ok = False
    if crops_zip.exists():
        crops_dir.mkdir(parents=True, exist_ok=True)
        if len(list(crops_dir.rglob("*.png"))) < 100:
            print(f"extracting crops zip ({crops_zip.stat().st_size / 1e6:.0f} MB) ...")
            subprocess.run(["unzip", "-q", "-o", str(crops_zip), "-d", str(crops_dir)],
                           check=True)
        n_png = len(list(crops_dir.rglob("*.png")))
        if n_png >= 100:
            crops_ok = True
            print(f"LogoDet-3K crops ready: {n_png} PNGs in {crops_dir}")
        else:
            print(f"crops zip had only {n_png} PNGs — using procedural fallback")
    else:
        print("No /content/logodet3k_crops.zip — using procedural-logo fallback")
    print(f"CROPS_OK = {crops_ok}")
    return crops_ok, crops_dir


def zip_outputs():
    """Zip the v5 deliverables for download (skips files that are missing)."""
    zip_path = Path("/content/bg_removal_v5_outputs.zip")
    if zip_path.exists():
        zip_path.unlink()
    files = [V5_CKPT, V4_CKPT, Path("/content/demo_v5.mp4")]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if f.exists():
                zf.write(f, arcname=f.name)
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to("/content")))
    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")

'''

TRAIN = '''
# --- Load v4 + freeze everything except the decoder -------------------
assert V4_CKPT.exists(), (
    f"FAIL FAST: {V4_CKPT} is missing — v5 must start from the v4 "
    f"checkpoint in the SAME Colab runtime where v4 finished. "
    f"Refusing to train from scratch.")
print(f"device: {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: no GPU — 4000 steps on CPU will take many hours. "
          "Run this in the v4 Colab runtime (T4) instead.")

model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
ck = torch.load(V4_CKPT, map_location=DEVICE)
model.load_state_dict(ck["model"])
print(f"loaded v4 checkpoint: {V4_CKPT} (step {ck.get('step')}, "
      f"v4 eval PSNR {V4_BASELINE['psnr']}, IoU {V4_BASELINE['mask_iou']})")

n_frozen = n_trainable = 0
for name, p in model.named_parameters():
    if name.split(".")[0] in DECODER_PREFIXES:
        p.requires_grad = True
        n_trainable += p.numel()
    else:
        p.requires_grad = False
        n_frozen += p.numel()
print(f"frozen (encoder + ConvGRU + detection): {n_frozen / 1e6:.2f}M params")
print(f"trainable (decoder only): {n_trainable / 1e6:.2f}M params")
assert n_trainable > 0, "No trainable decoder params — check DECODER_PREFIXES"

trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                            pct_start=0.1)

# Skip / resume logic: a complete v5 checkpoint skips straight to eval;
# an intermediate checkpoint resumes the loop.
history = []
start_step = 1
train_done = False
train_time = 0.0
if V5_CKPT.exists():
    ck5 = torch.load(V5_CKPT, map_location=DEVICE)
    if ck5.get("step", 0) >= STEPS:
        model.load_state_dict(ck5["model"])
        train_done = True
        print(f"v5 checkpoint already complete ({V5_CKPT}) — skipping to eval")
        curves = OUT / "training_curves_v5.json"
        if curves.exists():
            history = json.loads(curves.read_text())
if not train_done:
    ckpts = sorted(OUT.glob("checkpoint_v5_step*.pt"))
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
        batch = {k: v.to(DEVICE) for k, v in
                 make_batch(train_folders, bank, rng, BATCH_SIZE, CLIP_LEN, SIZE).items()}
        out = model.forward_clip(batch["watermarked"])
        loss, parts = decoder_losses(out, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        history.append({"step": step, **{k: round(v, 4) for k, v in parts.items()}})
        if step % LOG_EVERY == 0:
            el = time.time() - t0
            done = step - start_step + 1
            print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                  f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "
                  f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
        if step % 100 == 0:
            (OUT / "training_curves_v5.json").write_text(json.dumps(history))
        if step % SAMPLE_EVERY == 0:
            with torch.no_grad():
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = out[1][0, :, 0].detach().cpu().numpy()
            save_contact_sheet(wm, co, mk, OUT / "samples" / f"v5_step{step}.png")
        if step % 1000 == 0:
            torch.save({"step": step, "model": model.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "history": history}, OUT / f"checkpoint_v5_step{step}.pt")
            print(f"  saved intermediate checkpoint (step {step})", flush=True)

    train_time = time.time() - t0
    print(f"v5 training done in {train_time / 60:.1f} min")
    torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                "config": {"steps": STEPS, "clip_len": CLIP_LEN, "size": SIZE,
                           "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                           "temp_channels": TEMP_CHANNELS, "seed": SEED,
                           "loss": "v5 decoder-only fine-tune from v4 (4000 steps, lr 1e-4, "
                                   "frozen encoder/ConvGRU/detection, L1 + 2*hole + 0.5*temp, "
                                   "mask loss weight 0)"}},
               V5_CKPT)
    (OUT / "training_curves_v5.json").write_text(json.dumps(history))
    print(f"checkpoint saved: {V5_CKPT}")
'''

SUMMARY = '''
bar_iou, bar_psnr = 0.3, 25.0
passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
train_min = train_time / 60
print("=" * 56)
print("VIDEO LOGO REMOVAL — v5 DECODER FINE-TUNE RESULTS")
print("=" * 56)
print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v4: {V4_BASELINE['psnr']}]")
print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v4: {V4_BASELINE['ssim']}]")
print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v4: {V4_BASELINE['mask_iou']}]")
print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v4: {V4_BASELINE['mask_f1']}]")
print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v4: {V4_BASELINE['flicker']}]")
print(f"  v5 train time: {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
      f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
print("-" * 56)
print("  RESULT: " + ("PASS — both bars cleared"
                      if passed else "FAIL — bar not met (see numbers above)"))
print("=" * 56)
(OUT / "results_summary_v5.json").write_text(json.dumps(
    {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
     "v4_baseline": V4_BASELINE,
     "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
     "data": {"real_logos": len(crops), "procedural_logos": len(synth),
              "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
    indent=1))
'''

# Demo block needs a lazy imageio import (v4 installed it in its own cell).
DEMO_BLOCK = '''
try:
    import imageio
except ImportError:
    print("imageio missing — installing ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "imageio", "imageio-ffmpeg"], check=True)
    import imageio

''' + DEMO

MAIN_BODY = "\n".join([
    'print("device:", DEVICE)',
    "",
    "# --- 1. Data (reuse /content/data from v4 if present) ---",
    "CROPS_OK, CROPS_DIR = setup_data()",
    "",
    "# --- 2. Logo bank + 80/10 train/eval split (same as v4) ---",
    BANK.rstrip(),
    "",
    TRAIN.rstrip(),
    "",
    "# --- 3. FULL EVAL on 20 held-out clips (same as v4) ---",
    EVAL.rstrip(),
    "",
    "# --- 4. Before/after demo video ---",
    DEMO_BLOCK.rstrip(),
    "",
    "# --- 5. Results summary — PASS / FAIL against the bar ---",
    SUMMARY.rstrip(),
    "",
    "# --- 6. Zip everything for download ---",
    "zip_outputs()",
    'print("Done. Download bg_removal_v5_outputs.zip from the Files panel.")',
])

script = (
    HEADER
    + MODEL.rstrip() + "\n"
    + DATA_CODE.rstrip() + "\n"
    + LOSSES.rstrip() + "\n"
    + DECODER_LOSS.rstrip() + "\n"
    + "\n\ndef main():\n"
    + textwrap.indent(MAIN_BODY, "    ")
    + "\n\n\nif __name__ == \"__main__\":\n    main()\n"
)

OUT.write_text(script)
print(f"wrote {OUT} ({len(script)} chars, {script.count(chr(10))} lines)")
