#!/usr/bin/env python3
"""Video Logo Removal — v16 large-diagonal wordmark fine-tune from v15 (Colab).

Standalone version of the v16 notebook: fine-tunes the v15 final checkpoint
(checkpoint_v15.pt) for 6000 steps, training ALL 22.33M parameters
(encoder + ConvGRU + decoder + detection head) with backbone LR 5e-5 and
head LR 5e-5 — the v15 recipe otherwise unchanged. v16 changes only
four things vs v15: (1) NEW large single diagonal wordmark augmentation
— ONE big text (font 48-90px at 256px) rotated about -30 deg across the
whole frame plus a swirl graphic, opacity 0.10-0.35, 1px-dilated GT mask
(v15's synthetic IoU hit 0.533 but training NEVER showed a large
diagonal wordmark — only small tiled repeats and small pasted logos —
so the model cannot transfer to real Dreamstime/Shutterstock comps,
dense frac 0.0042, wordmark still clearly legible); (2) mix: of the 50%
watermark share, HALF the batches now use the large diagonal and half
the tiled watermark — effective mix 25% tiled / 25% large-diagonal /
20% pasted / 30% clean; (3) base checkpoint = v15 final (fallback v14,
fallback v7); (4) output folder MyDrive/bg-removal-v16/.

Loss keeps v15's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 +
amplitude penalty x1 + false-positive penalty x1) plus the recon terms
(L1 + 2x hole + 0.5x temporal). Tiled opacity 0.08-0.45, font 18-40px,
1px-dilated GT masks, 70% 1-frame batches / 30% 8-frame clips (half
STATIC) — all kept from v15.

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v16) immediately after creation. Never only
/content — v4+v5 were lost that way. The v15 source checkpoint is
restored from Drive MyDrive/bg-removal-v15 if it is not local (fallback:
v14 from MyDrive/bg-removal-v14, v7 from MyDrive/bg-removal-v7).

Run in a Colab runtime with a T4 GPU (v15 ran on boyzain340@gmail.com;
note boyzain340's Drive will have only ~1.6 GB free after v15, so the
v16 launch may need a different account or freed space — the v15
checkpoint must be reachable from the launch account's Drive):
    %run v16_train.py
or from a shell:  python v16_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25)
— mask IoU/F1 are averaged over POSITIVE clips only (clips that
actually have a logo); the all-clip means are kept as mask_iou_all /
mask_f1_all for comparability; (b) REAL-IMAGE acceptance test: the 3
Shutterstock comps at 256 and 512 PLUS the dense Dreamstime image
(Lago Antorno 103752677) at 512, saved to Drive bg-removal-v16/real-test/.
Acceptance bar: dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30
(anti-over-fire guard) AND the wordmark visually illegible in the
compare image.

Outputs in /content AND Drive: checkpoint_v16.pt, demo_v16.mp4, output/
(eval JSONs, contact sheets, curves, real-test/). NO outputs zip —
skipped by the Drive-space patch (boyzain340's Drive has only 3.14 GB
free; the ~1.4 GB zip would not fit next to the checkpoints).
Checkpoints every 1500 steps (1500/3000/4500/6000) plus the final.
"""

import json
import math
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 6000            # v16: large-diagonal fine-tune steps from v15 (same count as v15)
LR_BACKBONE = 5e-5        # v16: encoder + ConvGRU + decoder LR (same as v15 — 5e-5 lets the backbone adapt; head keeps 5e-5)
LR_HEAD = 5e-5            # v16: detection-head LR (same as v15 / v14 / v9-v12 head LR)
PERC_WEIGHT = 0.1         # v6 VGG perceptual term (0 if unavailable)
CLIP_LEN = 8            # same as v4
SIZE = 256              # same as v4
BATCH_SIZE = 2          # same as v4
BASE = 64               # same as v4 (must match the v4 checkpoint)
TEMP_CHANNELS = 256     # same as v4 (must match the v4 checkpoint)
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
DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# v13 FULL UNFREEZE: no frozen parameters. v8/v11/v12 trained ONLY the
# detection head (0.47M params) and Dice stuck ~0.93-1.0 with IoU
# 0.06-0.09 — the frozen encoder features cannot separate watermark
# from texture, so no head-only training can fix the overlap. All
# 22.33M params train, with differential LRs (backbone 5e-5, head
# 5e-5) so the v14 features adapt properly while the head keeps
# its proven 5e-5.
HEAD_PREFIXES = ("detect",)  # these modules get LR_HEAD; the rest get LR_BACKBONE

DAVIS_URL = ("https://data.vision.ee.ethz.ch/csergi/share/davis/"
             "DAVIS-2017-trainval-480p.zip")
DAVIS_BYTES = 832766765  # 794 MB

# v7 baseline (for the summary comparison):
V7_BASELINE = {"psnr": 35.25, "ssim": 0.979, "mask_iou": 0.232,
               "mask_f1": 0.320, "flicker": 0.0}
# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense
# Dreamstime image (Lago Antorno) was only 0.0335 at 512px.
V7_REAL_FRAC = 0.0533
V7_DENSE_FRAC = 0.0335
# v12 baseline (Kaggle CPU, head-only): PSNR 33.26, IoU 0.090, dense
# frac>0.5 0.0321.
V12_BASELINE = {"psnr": 33.26, "ssim": 0.980, "mask_iou": 0.090,
                "mask_f1": 0.117, "flicker": 0.0}
V12_DENSE_FRAC = 0.0321
# v13 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED the
# bar): PSNR 35.70, IoU 0.119, dense frac>0.5 0.0226. v16 must beat
# it on mask IoU AND the dense test. v13's failure was data/target,
# not code (diagnosis verified: no bug — Dice correct, GT masks
# aligned, gradients finite; tiled watermarks were mostly invisible
# at opacity 0.05-0.20 with 1-2px masks). Only PSNR / IoU / dense
# are recorded for v13 (SSIM and F1 were not reported).
V13_BASELINE = {"psnr": 35.70, "mask_iou": 0.119}
V13_DENSE_FRAC = 0.0226
# v14 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED
# the bar but best IoU yet): PSNR 34.74, IoU 0.286, dense frac>0.5
# 0.0001. v14's visible-watermark fix (opacity 0.15-0.45) worked on
# synthetic data (IoU 0.119 -> 0.286) but taught the model a
# too-high visibility threshold, so the real (fainter) wordmark
# fell below it and the model barely fired on real images (real
# mask_mean 0.0198). v16 must beat it on mask IoU AND the dense
# test. Only PSNR / IoU / dense are recorded for v14 (SSIM and F1
# were not reported).
V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}
V14_DENSE_FRAC = 0.0001
# v15 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED
# the full bar but SYNTHETIC SOLVED): PSNR 40.14, IoU 0.533 (bar
# >0.3 PASS, ~2x v14's 0.286), dense frac>0.5 0.0042 (bar >= 0.10
# FAIL — the real wordmark is still clearly legible). v15's
# recipe (backbone LR 5e-5, 6000 steps, opacity 0.08-0.45)
# fixed synthetic detection (IoU 0.286 -> 0.533) but training
# NEVER showed a large single diagonal wordmark — only small
# tiled repeats and small pasted logos — so the model still
# cannot transfer to real Dreamstime/Shutterstock comps. v16
# must beat it on the dense test. Only PSNR / IoU / dense are
# recorded for v15 (SSIM and F1 were not reported).
V15_BASELINE = {"psnr": 40.14, "mask_iou": 0.533}
V15_DENSE_FRAC = 0.0042

# Real-image acceptance test: 3 genuine watermarked Shutterstock comps
# (260nw preview size; the slug in the URL is ignored by the server, only
# the photo ID matters — all three verified downloadable, 19 Nov 2026).
REAL_IMAGES = [
    ("fusine",
     "https://www.shutterstock.com/image-photo/lake-fusine-lago-superiore-di-260nw-2743357853.jpg"),
    ("chicago",
     "https://www.shutterstock.com/image-photo/chicago-skyline-skyscrapers-viewed-lincoln-park-260nw-92169874.jpg"),
    ("perth-night",
     "https://www.shutterstock.com/image-photo/perth-city-skyline-night-water-reflection-260nw-1156868212.jpg"),
    # v8: the dense real test — one large diagonal "dreamstime" wordmark
    # across the frame (Dreamstime comp, photo ID 103752677). v7 removed
    # only 0-20% of it; the bar is frac>0.5 >= 0.10 at 512px.
    ("dense",
     "https://thumbs.dreamstime.com/b/aerial-view-lago-antorno-dolomites-lake-mountain-landscape-alps-peak-misurina-cortina-di-ampezzo-italy-reflected-103752677.jpg"),
]
REAL_SIZES = (256, 512)
REAL_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

# Drive backup (set by mount_drive() at the start of main()).
DRIVE_OUT = None       # v16 folder: MyDrive/bg-removal-v16
DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (fallback checkpoint)
DRIVE_V14 = None       # v14 folder: MyDrive/bg-removal-v14 (v16 fallback checkpoint)
DRIVE_V15 = None       # v15 folder: MyDrive/bg-removal-v15 (v16 source checkpoint)
DRIVE_COPY_FAILED = []


def mount_drive():
    """Mount Google Drive FIRST and fail fast if it is not there.

    Standing rule: never train unmounted. Needs the phone tap (Yes +
    number) on the OAuth prompt.
    """
    global DRIVE_OUT, DRIVE_V7, DRIVE_V14, DRIVE_V15
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive")
    assert root.exists(), (
        "DRIVE MOUNT FAILED: /content/drive/MyDrive does not exist. "
        "Approve the Google Drive OAuth prompt on the phone and re-run. "
        "Training NEVER starts without Drive.")
    DRIVE_OUT = root / "bg-removal-v16"
    DRIVE_V7 = root / "bg-removal-v7"  # v7 fallback checkpoint lives here
    DRIVE_V14 = root / "bg-removal-v14"  # v16 FALLBACK: v14 final checkpoint lives here
    DRIVE_V15 = root / "bg-removal-v15"  # v16 SOURCE: v15 final checkpoint lives here
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    probe = DRIVE_OUT / ".mount_probe"
    probe.write_text("ok")
    assert probe.read_text() == "ok", "Drive folder is not writable!"
    probe.unlink()
    print(f"DRIVE_OK: checkpoints will save to {DRIVE_OUT}")


def save_to_drive(local_path):
    """Copy a file to the Drive folder (keeps the local copy for resume)."""
    src = Path(local_path)
    if not src.exists():
        print(f"  WARNING: save_to_drive skipped, missing file: {src}")
        return False
    dest = DRIVE_OUT / src.name
    for attempt in range(2):
        try:
            shutil.copy(src, dest)
            return True
        except Exception as e:
            if attempt == 0:
                time.sleep(5)
            else:
                print(f"  WARNING: Drive copy FAILED for {src.name}: {e!r} "
                      f"-- local copy still in /content")
                DRIVE_COPY_FAILED.append(src.name)
                return False


def restore_from_drive(name, dest_dir):
    """Copy one checkpoint back from Drive into dest_dir (after a recycle)."""
    src = DRIVE_OUT / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive")
        return dest
    return None


def restore_latest_from_drive(pattern, dest_dir):
    """Copy the latest matching checkpoint back from Drive (resume)."""
    cands = sorted(DRIVE_OUT.glob(pattern))
    if not cands:
        return None
    return restore_from_drive(cands[-1].name, dest_dir)


def restore_v7(name, dest_dir):
    """Copy the v7 source checkpoint from the v7 Drive folder."""
    src = DRIVE_V7 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v7)")
        return dest
    return None


def restore_v14(name, dest_dir):
    """Copy the v14 source checkpoint from the v14 Drive folder."""
    src = DRIVE_V14 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v14)")
        return dest
    return None


def restore_v15(name, dest_dir):
    """Copy the v15 source checkpoint from the v15 Drive folder."""
    src = DRIVE_V15 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v15)")
        return dest
    return None


def save_to_drive_sub(local_path, subdir):
    """Copy a file into a SUBFOLDER of the Drive folder (e.g. real-test/)."""
    src = Path(local_path)
    if not src.exists():
        print(f"  WARNING: save_to_drive_sub skipped, missing file: {src}")
        return False
    dest_dir = DRIVE_OUT / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    for attempt in range(2):
        try:
            shutil.copy(src, dest)
            return True
        except Exception as e:
            if attempt == 0:
                time.sleep(5)
            else:
                print(f"  WARNING: Drive copy FAILED for {src.name}: {e!r} "
                      f"-- local copy still in /content")
                DRIVE_COPY_FAILED.append(f"{subdir}/{src.name}")
                return False

# ------------------------------------------------------------------- ffc

class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1)

    def forward(self, x):
        _, _, h, w = x.shape
        fft = torch.fft.rfft2(x, norm="ortho")
        stacked = torch.cat([fft.real, fft.imag], dim=1)
        out = self.conv(stacked)
        real, imag = torch.chunk(out, 2, dim=1)
        return torch.fft.irfft2(torch.complex(real, imag), s=(h, w), norm="ortho")


class FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 ratio_gin=0.5, ratio_gout=0.5):
        super().__init__()
        in_g = int(in_channels * ratio_gin)
        in_l = in_channels - in_g
        out_g = int(out_channels * ratio_gout)
        out_l = out_channels - out_g
        self.in_l = in_l
        padding = kernel_size // 2
        self.conv_l2l = nn.Conv2d(in_l, out_l, kernel_size, padding=padding) if in_l and out_l else None
        self.conv_l2g = nn.Conv2d(in_l, out_g, kernel_size, padding=padding) if in_l and out_g else None
        self.conv_g2l = nn.Conv2d(in_g, out_l, kernel_size, padding=padding) if in_g and out_l else None
        self.fu = FourierUnit(in_g, out_g) if in_g and out_g else None

    def forward(self, x):
        x_l, x_g = x[:, : self.in_l], x[:, self.in_l:]
        out_l = out_g = 0
        if self.conv_l2l is not None:
            out_l = out_l + self.conv_l2l(x_l)
        if self.conv_g2l is not None:
            out_l = out_l + self.conv_g2l(x_g)
        if self.conv_l2g is not None:
            out_g = out_g + self.conv_l2g(x_l)
        if self.fu is not None:
            out_g = out_g + self.fu(x_g)
        return torch.cat([out_l, out_g], dim=1)


def _norm(channels):
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class FFCResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ffc1 = FFC(channels, channels)
        self.norm1 = _norm(channels)
        self.ffc2 = FFC(channels, channels)
        self.norm2 = _norm(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act(self.norm1(self.ffc1(x)))
        out = self.norm2(self.ffc2(out))
        return self.act(x + out)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = _norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _norm(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(x + out)

# -------------------------------------------------------------- temporal

class ConvGRUCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        in_ch = input_channels + hidden_channels
        self.conv_z = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)
        self.conv_r = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)
        self.conv_h = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(x.size(0), self.hidden_channels, x.size(2), x.size(3),
                            device=x.device, dtype=x.dtype)
        combined = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.conv_z(combined))
        r = torch.sigmoid(self.conv_r(combined))
        h_tilde = torch.tanh(self.conv_h(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * h_tilde

# -------------------------------------------------------------- detection

class LogoDetectionHead(nn.Module):
    def __init__(self, in_channels, inner=96):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, inner, 1) for c in in_channels])
        self.smooth = nn.ModuleList([nn.Conv2d(inner, inner, 3, padding=1) for _ in in_channels])
        self.out = nn.Sequential(
            nn.Conv2d(inner, inner // 2, 3, padding=1),
            nn.GroupNorm(8, inner // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(inner // 2, 1, 1),
        )

    def forward(self, feats):
        x = self.smooth[0](self.lateral[0](feats[0]))
        for lat, sm, f in zip(self.lateral[1:], self.smooth[1:], feats[1:]):
            x = F.interpolate(x, size=f.shape[2:], mode="bilinear", align_corners=False)
            x = sm(x + lat(f))
        return torch.sigmoid(self.out(x))

# ------------------------------------------------------------------ model

class _Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.norm = _norm(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class _UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_ffc=False):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            _norm(out_ch), nn.ReLU(inplace=True))
        self.block = FFCResBlock(out_ch) if use_ffc else ResBlock(out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.block(self.reduce(torch.cat([x, skip], dim=1)))


class VideoLogoRemoval(nn.Module):
    def __init__(self, base=64, temp_channels=256, blocks=2):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.stem = nn.Sequential(nn.Conv2d(3, c1, 7, stride=2, padding=3),
                                  _norm(c1), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(*[ResBlock(c1) for _ in range(blocks)])
        self.down2 = _Downsample(c1, c2)
        self.stage2 = nn.Sequential(*[ResBlock(c2) for _ in range(blocks)])
        self.down3 = _Downsample(c2, c3)
        self.stage3 = nn.Sequential(*[ResBlock(c3) for _ in range(blocks)])
        self.down4 = _Downsample(c3, c4)
        self.stage4 = nn.Sequential(*[ResBlock(c4) for _ in range(blocks)])
        self.proj_in = nn.Conv2d(c4, temp_channels, 1)
        self.gru = ConvGRUCell(temp_channels, temp_channels)
        self.proj_out = nn.Conv2d(temp_channels, c4, 1)
        self.detect = LogoDetectionHead([c4, c3, c2, c1], inner=96)
        self.mask_in = nn.Conv2d(c4 + 1, c4, 1)
        self.up1 = _UpBlock(c4, c3, c3, use_ffc=True)
        self.up2 = _UpBlock(c3, c2, c2, use_ffc=True)
        self.up3 = _UpBlock(c2, c1, c1, use_ffc=False)
        self.out_conv = nn.Sequential(nn.Conv2d(c1, 32, 3, padding=1), _norm(32),
                                      nn.ReLU(inplace=True), nn.Conv2d(32, 3, 3, padding=1))

    def forward(self, frame, hidden=None):
        h, w = frame.shape[2:]
        f1 = self.stage1(self.stem(frame))
        f2 = self.stage2(self.down2(f1))
        f3 = self.stage3(self.down3(f2))
        f4 = self.stage4(self.down4(f3))
        temp = self.gru(self.proj_in(f4), hidden)
        f4t = self.proj_out(temp)
        mask = F.interpolate(self.detect([f4t, f3, f2, f1]), size=(h, w),
                             mode="bilinear", align_corners=False)
        # THRESHOLDED + DETACHED mask for the decoder (see docstring: the
        # raw noisy mask corrupted v2's reconstruction).
        mb = F.interpolate(mask, size=f4t.shape[2:], mode="bilinear", align_corners=False)
        mb = (mb > 0.5).float().detach()
        x = self.mask_in(torch.cat([f4t, mb], dim=1))
        x = self.up1(x, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        generated = torch.sigmoid(self.out_conv(x))
        # v7 COMPOSITING: keep the input pixel-perfect where the mask is ~0
        # (v6 regenerated the whole frame and blurred untouched areas).
        # mask here is the RAW sigmoid mask (soft, not thresholded) so the
        # blend is smooth and gradients flow into the detection head.
        composited = frame * (1 - mask) + generated * mask
        return composited, mask, temp

    def forward_clip(self, clip, hidden=None):
        outs, masks = [], []
        for t in range(clip.size(1)):
            clean, mask, hidden = self.forward(clip[:, t], hidden)
            outs.append(clean)
            masks.append(mask)
        return torch.stack(outs, dim=1), torch.stack(masks, dim=1), hidden
# ------------------------------------------------------------------ logos

TEXTS = ["SAMPLE", "PREVIEW", "DEMO", "WATERMARK", "DRAFT", "TEST",
         "© 2026", "4K", "HD", "PROOF", "NOT FOR SALE",
         "NOVATEK", "LUMEN", "ORBIT", "PIXEL", "AURA", "VANTA",
         "STOCK", "LICENCED", "GETTY", "SHUTTER", "DREAMSTIME"]
BUG_TEXTS = ["TV", "HD", "4K", "24", "NEWS", "LIVE", "PRO", "MAX"]
# v7: words for the tiled faint watermark (Shutterstock-style comps use the
# agency name tiled diagonally; generic words keep the model general).
TILED_TEXTS = ["SHUTTERSTOCK", "SHUTTER", "STOCK", "PREVIEW", "SAMPLE",
               "WATERMARK", "DREAMSTIME", "GETTY", "ISTOCK", "ALAMY",
               "123RF", "DEPOSITPHOTOS", "PROOF", "NOT FOR SALE",
               "LICENCED", "DEMO", "DRAFT", "© 2026"]
_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(size):
    for p in _FONT_PATHS:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rgba(c, a):
    return (c[0], c[1], c[2], a)


def make_text_logo(rng):
    text = rng.choice(TEXTS)
    font = _font(rng.randint(28, 72))
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 18)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if rng.random() < 0.45:
        bg = rng.choice([(0, 0, 0), (255, 255, 255), (20, 20, 120), (120, 0, 0)])
        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1],
                            radius=rng.randint(4, 16), fill=_rgba(bg, rng.randint(60, 160)))
    color = rng.choice([(255, 255, 255), (0, 0, 0), (255, 220, 0), (0, 200, 255), (255, 80, 80)])
    if rng.random() < 0.5:
        d.text((pad - bbox[0] + 2, pad - bbox[1] + 2), text, font=font, fill=_rgba((0, 0, 0), 120))
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=_rgba(color, rng.randint(140, 255)))
    if rng.random() < 0.25:
        img = img.rotate(rng.uniform(-18, 18), expand=True, resample=Image.BICUBIC)
    return img


def make_shape_logo(rng):
    w, h = rng.randint(60, 200), rng.randint(40, 160)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = tuple(rng.randint(0, 255) for _ in range(3))
    alpha = rng.randint(120, 255)
    kind = rng.choice(["circle", "ring", "rect", "star", "bar", "triangle"])
    if kind == "circle":
        d.ellipse([4, 4, w - 4, h - 4], fill=_rgba(color, alpha))
    elif kind == "ring":
        d.ellipse([4, 4, w - 4, h - 4], outline=_rgba(color, alpha), width=rng.randint(6, 16))
        d.ellipse([w // 3, h // 3, 2 * w // 3, 2 * h // 3], fill=_rgba(color, alpha))
    elif kind == "rect":
        d.rounded_rectangle([4, 4, w - 4, h - 4], radius=rng.randint(6, 24), fill=_rgba(color, alpha))
    elif kind == "star":
        cx, cy, r = w / 2, h / 2, min(w, h) / 2 - 4
        pts = []
        for i in range(10):
            ang = math.pi * i / 5 - math.pi / 2
            rr = r if i % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        d.polygon(pts, fill=_rgba(color, alpha))
    elif kind == "bar":
        c2 = tuple(rng.randint(0, 255) for _ in range(3))
        for x in range(w):
            t = x / max(w - 1, 1)
            col = tuple(int(color[i] * (1 - t) + c2[i] * t) for i in range(3))
            d.line([(x, 0), (x, h)], fill=_rgba(col, alpha))
    else:
        d.polygon([(w / 2, 4), (w - 4, h - 4), (4, h - 4)], fill=_rgba(color, alpha))
    return img


def make_channel_bug(rng):
    text = rng.choice(BUG_TEXTS)
    font = _font(rng.randint(22, 40))
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 12)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bg = rng.choice([(200, 0, 0), (0, 90, 200), (0, 0, 0), (255, 140, 0)])
    d.rounded_rectangle([0, 0, img.width - 1, img.height - 1],
                        radius=rng.randint(4, 10), fill=_rgba(bg, rng.randint(150, 235)))
    d.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(255, 255, 255, 255))
    return img


def random_logo(rng):
    r = rng.random()
    if r < 0.45:
        return make_text_logo(rng)
    if r < 0.75:
        return make_shape_logo(rng)
    return make_channel_bug(rng)


def load_logodet_crops(root, max_crops, seed=0):
    """Crop up to max_crops logos from LogoDet-3K (in-memory bank)."""
    rng = random.Random(seed)
    xmls = sorted(Path(root).rglob("*.xml"))
    rng.shuffle(xmls)
    crops = []
    for xml_path in xmls:
        if len(crops) >= max_crops:
            break
        img_path = next((xml_path.with_suffix(e) for e in (".jpg", ".jpeg", ".png")
                         if xml_path.with_suffix(e).exists()), None)
        if img_path is None:
            continue
        try:
            tree = ET.parse(xml_path)
        except ET.ParseError:
            continue
        boxes = []
        for obj in tree.getroot().iter("object"):
            box_el = obj.find("bndbox")
            if box_el is None:
                continue
            try:
                boxes.append(tuple(int(float(box_el.find(t).text)) for t in
                                   ("xmin", "ymin", "xmax", "ymax")))
            except (AttributeError, TypeError, ValueError):
                continue
        if not boxes:
            continue
        try:
            img = Image.open(img_path).convert("RGB")
        except OSError:
            continue
        w, h = img.size
        for (x0, y0, x1, y1) in boxes:
            if len(crops) >= max_crops:
                break
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            if x1 - x0 > 0.6 * w or y1 - y0 > 0.6 * h:
                continue
            crops.append(img.crop((x0, y0, x1, y1)).convert("RGBA"))
    return crops

# ------------------------------------------------------------- clean video

def find_frame_folders(root):
    folders = sorted({p.parent for p in Path(root).rglob("*.jpg")})
    return [f for f in folders if len(list(f.glob("*.jpg"))) >= 8]


def load_frames(folder, start, length, size):
    files = sorted(Path(folder).glob("*.jpg"))
    start = max(0, min(start, len(files) - 1))
    frames = []
    for i in range(length):
        idx = min(start + i, len(files) - 1)
        with Image.open(files[idx]) as im:
            frames.append(np.array(im.convert("RGB").resize((size, size), Image.BILINEAR)))
    return np.stack(frames)

# -------------------------------------------------------------- generator

def _pick_position(rng, fw, fh, lw, lh, margin=8):
    max_x, max_y = max(margin, fw - lw - margin), max(margin, fh - lh - margin)
    if rng.random() < 0.6:
        corner = rng.choice(["tl", "tr", "bl", "br"])
        return {"tl": (margin, margin), "tr": (max_x, margin),
                "bl": (margin, max_y), "br": (max_x, max_y)}[corner]
    if rng.random() < 0.5:
        edge = rng.choice(["top", "bottom", "left", "right"])
        if edge == "top":
            return rng.randint(margin, max_x), margin
        if edge == "bottom":
            return rng.randint(margin, max_x), max_y
        if edge == "left":
            return margin, rng.randint(margin, max_y)
        return max_x, rng.randint(margin, max_y)
    return rng.randint(margin, max_x), rng.randint(margin, max_y)


class Trajectory:
    def __init__(self, kind, start, frames, fw, fh, lw, lh, rng):
        self.kind, self.start, self.frames = kind, start, frames
        self.max_x, self.max_y = max(0, fw - lw), max(0, fh - lh)
        self._walk = [(0.0, 0.0)]
        vx, vy = rng.uniform(-2, 2), rng.uniform(-2, 2)
        for _ in range(frames):
            vx = max(-3, min(3, vx + rng.uniform(-1.5, 1.5)))
            vy = max(-3, min(3, vy + rng.uniform(-1.5, 1.5)))
            px, py = self._walk[-1]
            self._walk.append((px + vx, py + vy))
        self._drift = (rng.uniform(-60, 60), rng.uniform(-40, 40))
        self._bounce = (rng.uniform(1.5, 4.0), rng.uniform(1.5, 4.0))

    def position(self, t):
        x0, y0 = self.start
        if self.kind == "static":
            x, y = x0, y0
        elif self.kind == "linear":
            f = t / max(self.frames - 1, 1)
            x, y = x0 + self._drift[0] * f, y0 + self._drift[1] * f
        elif self.kind == "bounce":
            x = x0 + 30 * math.sin(t * 0.12 * self._bounce[0])
            y = y0 + 20 * math.sin(t * 0.09 * self._bounce[1] + 1.0)
        else:
            dx, dy = self._walk[t]
            x, y = x0 + dx, y0 + dy
        return int(max(0, min(self.max_x, x))), int(max(0, min(self.max_y, y)))


def overlay_logo(frames, logo, rng, static=False):
    n, fh, fw, _ = frames.shape
    opacity = rng.uniform(0.3, 1.0)
    size_frac = rng.uniform(0.03, 0.15)
    # v7: static=True forces the logo to stay still (static-clip training).
    motion = "static" if static or rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])
    tw = max(8, int(fw * size_frac))
    th = max(8, int(logo.height * tw / logo.width))
    logo_rs = logo.resize((tw, th), Image.LANCZOS)
    x0, y0 = _pick_position(rng, fw, fh, tw, th)
    traj = Trajectory(motion, (x0, y0), n, fw, fh, tw, th, rng)
    angle = rng.uniform(-10, 10) if motion != "static" and rng.random() < 0.4 else 0.0
    wm = frames.copy()
    mask = np.zeros((n, fh, fw), dtype=np.float32)
    for t in range(n):
        x, y = traj.position(t)
        lg = logo_rs.rotate(angle, expand=False, resample=Image.BICUBIC) if angle else logo_rs
        alpha = np.array(lg.split()[3], dtype=np.float32) / 255.0 * opacity
        rgb = np.array(lg.convert("RGB"), dtype=np.float32)
        lh, lw = alpha.shape
        x1, y1 = min(x + lw, fw), min(y + lh, fh)
        w_, h_ = x1 - x, y1 - y
        if w_ <= 0 or h_ <= 0:
            continue
        a = alpha[:h_, :w_, None]
        patch = wm[t, y:y1, x:x1].astype(np.float32)
        wm[t, y:y1, x:x1] = (patch * (1 - a) + rgb[:h_, :w_] * a).astype(np.uint8)
        mask[t, y:y1, x:x1] = np.maximum(mask[t, y:y1, x:x1], alpha[:h_, :w_])
    return wm, mask


def make_tiled_watermark(rng, w, h):
    """Diagonal repeated-text watermark layer (Shutterstock-style comp).

    Returns (layer_rgba, alpha_mask): layer is an RGBA image with the
    repeated text tiled across the full frame, alpha_mask is float32 in
    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.08..0.45
    (v16: kept from v15 — faint-to-VISIBLE, like real comps; v14's
    0.15..0.45 floor taught the model a too-high visibility
    threshold, so the real (fainter) wordmark fell below it; the
    0.08 floor brings faint watermarks back while the 0.45 top
    keeps clearly-visible ones),
    font 18..40px at 256px frames (strokes 2-4px wide).
    """
    text = rng.choice(TILED_TEXTS)
    if rng.random() < 0.3:
        text += rng.choice([" ©", " ™", " .COM", ""])
    angle = rng.uniform(-45, -30)
    opacity = 0.08 + 0.37 * rng.random()  # v16: 0.08-0.45, uniform — kept from v15 (faint end restored; v14's 0.15 floor taught a too-high threshold)
    font_size = max(8, int(rng.randint(18, 40) * w / 256))  # v16: 18-40px, strokes 2-4px
    color = rng.choice([(255, 255, 255), (255, 255, 255), (0, 0, 0),
                        (220, 220, 220), (255, 255, 255)])
    font = _font(font_size)
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    sprite = Image.new("RGBA", (tw + 8, th + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    d.text((4 - bbox[0], 4 - bbox[1]), text, font=font,
           fill=_rgba(color, int(255 * opacity)))
    sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    # Rotation resampling softens thin strokes and can halve the peak
    # alpha — renormalize so the EFFECTIVE opacity matches the sampled
    # value (otherwise the faintest samples would be invisible and their
    # masks nearly empty).
    _sp = np.array(sprite)
    _a = _sp[..., 3].astype(np.float32)
    _mx = _a.max()
    if _mx > 0:
        _sp[..., 3] = (_a * (255 * opacity / _mx)).clip(0, 255).astype(np.uint8)
        sprite = Image.fromarray(_sp, "RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gap_x = rng.randint(20, 80)
    gap_y = rng.randint(30, 90)
    step_x = sprite.width + gap_x
    step_y = sprite.height + gap_y
    off_x = rng.randint(-step_x, 0)
    off_y = rng.randint(-step_y, 0)
    for y in range(off_y, h, step_y):
        for x in range(off_x, w, step_x):
            # alpha_composite (NOT paste with the sprite as mask — paste
            # applies the mask alpha a second time and squares it, so a
            # 0.13-opacity watermark would land at ~0.016).
            layer.alpha_composite(sprite, (x, y))
    alpha = np.array(layer.split()[3], dtype=np.float32) / 255.0
    return layer, alpha


def _dilate_1px(mask2d):
    """Dilate a binary mask by 1px with a 3x3 max-filter (pure numpy,
    no scipy — keeps the generator dependency-free). v16: the bare
    (alpha > 0.02) tiled mask is a 1-2px skeleton while the head's
    finest feature map is 128x128, so the skeleton is sub-pixel and
    caps IoU ~0.15 even for a perfect prediction. Dilation gives
    strokes + a 1px border (~4-6px at 256px, 2-3px at 128x128)."""
    p = np.pad(mask2d, 1, mode="constant")
    out = np.zeros_like(mask2d)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[dy:dy + mask2d.shape[0],
                                    dx:dx + mask2d.shape[1]])
    return out


def overlay_tiled_watermark(frames, rng):
    """Apply ONE static tiled watermark to every frame of a clip (real
    watermarks do not move). Returns (watermarked_frames, mask) — mask is
    1.0 where the watermark alpha > 0.02, DILATED by 1px (3x3 max-filter),
    else 0.0. v16: the bare skeleton was 1-2px wide (sub-pixel at the
    head's 128x128 finest map) — dilation gives strokes + a 1px border.
    The pasted-logo path (overlay_logo) is UNCHANGED."""
    n, fh, fw, _ = frames.shape
    layer, alpha = make_tiled_watermark(rng, fw, fh)
    rgb = np.array(layer.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    mask = np.repeat(_dilate_1px((alpha > 0.02).astype(np.float32))[None], n, axis=0)
    return wm, mask


LARGE_DIAG_TEXTS = ["DREAMSTIME", "SHUTTERSTOCK", "DEPOSITPHOTOS",
                    "LICENCED", "NOT FOR SALE", "PREVIEW", "WATERMARK",
                    "SHUTTER"]


def _paste_centered(layer, sprite):
    """Paste an RGBA sprite centered on an RGBA layer, clipping to the
    layer bounds (the sprite may be larger than the layer — a large
    diagonal wordmark routinely overflows the frame)."""
    w, h = layer.size
    sw, sh = sprite.size
    left = max(0, (sw - w) // 2)
    upper = max(0, (sh - h) // 2)
    right = min(sw, left + w)
    lower = min(sh, upper + h)
    cropped = sprite.crop((left, upper, right, lower))
    dx = (w - cropped.width) // 2
    dy = (h - cropped.height) // 2
    layer.alpha_composite(cropped, (dx, dy))


def make_large_diagonal_watermark(rng, w, h):
    """ONE large diagonal wordmark across the whole frame (real
    Dreamstime/Shutterstock-style comp).

    Returns (layer_rgba, alpha_mask): a single large text (font
    48-90px at 256px) rotated about -30 deg and centered so it spans
    the frame diagonally, plus a simple circular/swirl graphic at the
    text's left end to mimic the Dreamstime swirl logo. Opacity
    0.10-0.35. The text + swirl are rendered on one sprite, rotated,
    alpha renormalized to the sampled opacity (same trick as the tiled
    path — rotation resampling softens strokes), then pasted centered
    (clipped) onto a full-frame transparent layer. Strokes are 6-13px
    wide (vs 2-4px for tiled) — the model finally sees a LARGE mask
    to learn from.
    """
    text = rng.choice(LARGE_DIAG_TEXTS)
    if rng.random() < 0.3:
        text += rng.choice([" ©", " ™", " .COM", ""])
    angle = rng.uniform(-35, -25)  # about -30 deg, like real comps
    opacity = 0.10 + 0.25 * rng.random()  # v16: 0.10-0.35, uniform
    font_size = max(8, int(rng.randint(48, 90) * w / 256))  # v16: 48-90px
    color = rng.choice([(255, 255, 255), (255, 255, 255), (0, 0, 0),
                        (220, 220, 220), (255, 255, 255)])
    font = _font(font_size)
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Swirl graphic at the text's left end (Dreamstime swirl): a ring
    # + filled centre dot, sized to the text height, vertically
    # centered on the text.
    sd = max(8, int(th * 1.2))
    gap = max(4, th // 4)
    cw, ch = sd + gap + tw + 8, max(th, sd) + 8
    sprite = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    sy = (ch - sd) // 2
    ring_w = max(2, sd // 6)
    d.ellipse([4, sy, 4 + sd, sy + sd],
              outline=_rgba(color, int(255 * opacity)), width=ring_w)
    inner = sd // 2
    d.ellipse([4 + (sd - inner) // 2, sy + (sd - inner) // 2,
               4 + (sd + inner) // 2, sy + (sd + inner) // 2],
              fill=_rgba(color, int(255 * opacity)))
    d.text((4 + sd + gap - bbox[0], (ch - th) // 2 - bbox[1]), text,
           font=font, fill=_rgba(color, int(255 * opacity)))
    sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    # Rotation resampling softens thin strokes and can halve the peak
    # alpha — renormalize so the EFFECTIVE opacity matches the sampled
    # value (same trick as the tiled path).
    _sp = np.array(sprite)
    _a = _sp[..., 3].astype(np.float32)
    _mx = _a.max()
    if _mx > 0:
        _sp[..., 3] = (_a * (255 * opacity / _mx)).clip(0, 255).astype(np.uint8)
        sprite = Image.fromarray(_sp, "RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _paste_centered(layer, sprite)
    alpha = np.array(layer.split()[3], dtype=np.float32) / 255.0
    return layer, alpha


def overlay_large_diagonal_watermark(frames, rng):
    """Apply ONE large diagonal wordmark to every frame of a clip.
    Returns (watermarked_frames, mask) — mask is 1.0 where the
    watermark alpha > 0.02, DILATED by 1px (same 3x3 max-filter as
    the tiled path), else 0.0. v16: training NEVER showed the model
    a large single diagonal wordmark (only small tiled repeats and
    small pasted logos), while real Dreamstime/Shutterstock comps
    carry exactly this — one big text spanning the whole frame.
    The pasted-logo path (overlay_logo) is UNCHANGED."""
    n, fh, fw, _ = frames.shape
    layer, alpha = make_large_diagonal_watermark(rng, fw, fh)
    rgb = np.array(layer.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    mask = np.repeat(_dilate_1px((alpha > 0.02).astype(np.float32))[None], n, axis=0)
    return wm, mask

def generate_clip(clean, bank, rng, static=False):
    # v16 mix: 25% tiled + 25% LARGE DIAGONAL wordmark (the two
    # halves of the 50% watermark share — half the batches get the
    # small tiled repeats, half get ONE big diagonal wordmark like
    # the real Dreamstime/Shutterstock comps) / 20% pasted logos
    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's
    # mask fired >0.5 falsely in sky/texture, so the head must learn
    # "no watermark here"). No "both" case: the watermark (tiled
    # or large-diagonal, faint to visible) is the target the
    # detection head must learn.
    # static=True forces pasted logos to stay still (tiled
    # watermarks are always static) — used with static clips so
    # detection must work from appearance alone.
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    mode = rng.random()
    if mode < 0.25:
        wm, m = overlay_tiled_watermark(wm, rng)
        mask = np.maximum(mask, m)
    elif mode < 0.5:
        wm, m = overlay_large_diagonal_watermark(wm, rng)
        mask = np.maximum(mask, m)
    elif mode < 0.7:
        for _ in range(1 if rng.random() < 0.7 else 2):
            wm, m = overlay_logo(wm, rng.choice(bank), rng, static=static)
            mask = np.maximum(mask, m)
    # else: clean hard negative — wm stays clean, mask stays all zeros.
    return wm, clean, (mask > 0.1).astype(np.float32)


def to_tensor(arr):
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)


def make_batch(folders, bank, rng, batch_size, clip_len, size, static=False):
    wms, cleans, masks = [], [], []
    for _ in range(batch_size):
        folder = rng.choice(folders)
        files = sorted(folder.glob("*.jpg"))
        start = rng.randint(0, max(0, len(files) - clip_len))
        clean = load_frames(folder, start, clip_len, size)
        if static and clip_len > 1:
            # v7 STATIC clip: one frame repeated — no motion cues at all.
            clean = np.repeat(clean[:1], clip_len, axis=0)
        wm, cl, mk = generate_clip(clean, bank, rng, static=static)
        wms.append(to_tensor(wm))
        cleans.append(to_tensor(cl))
        masks.append(torch.from_numpy(mk).unsqueeze(1))
    return {"watermarked": torch.stack(wms), "clean": torch.stack(cleans),
            "mask": torch.stack(masks)}
# ------------------------------------------------------------------ losses

def dice_loss(pred, target, eps=1e-6):
    pred = pred.reshape(pred.size(0), -1)
    target = target.reshape(target.size(0), -1)
    inter = (pred * target).sum(1)
    return 1 - (2 * inter + eps) / (pred.sum(1) + target.sum(1) + eps)


POS_WEIGHT = 25.0  # v16 (kept from v13/v12): between v8's 50 (over-fired, mask_mean
# ~0.47, IoU 0.060) and v11's 10 (under-fired, IoU 0.084). Keeps missing
# a logo pixel expensive (logos cover ~1% of pixels) without rewarding
# fire-everywhere.
DICE_WEIGHT = 2.0  # v16 (kept from v8/v12): Dice weight in the mask loss
AMP_WEIGHT = 1.0   # v16 (kept from v8/v12): amplitude-penalty weight
FP_WEIGHT = 1.0    # v16 (kept from v13/v12): false-positive penalty, mean(mask^2) over
# GT-negative pixels — punishes firing where there is no logo.
MASK_WEIGHT = 1.0  # kept for compute_losses; v16_losses does not use it
# logos cover ~1% of pixels; plain BCE lets the head
# converge to the lazy optimum "predict 0 everywhere" (v1: mask loss stuck
# at 1.08, IoU 0.0). A positive weight of 20 makes missing a logo pixel
# expensive, so the head must find the logos.


def compute_losses(out, batch):
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    mask_loss = bce + dice
    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only);
    # averaging over the whole frame dilutes it ~100x.
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    total = MASK_WEIGHT * mask_loss + (l1 + 2.0 * hole) + 0.5 * temp
    return total, {"mask": mask_loss.item(), "l1": l1.item(),
                   "hole": hole.item(), "temp": temp.item(), "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}

# SSIM (from repo video/eval.py — pure torch, no extra deps)

def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3,
                     device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean SSIM over the batch (expects (B, C, H, W) in [0, 1])."""
    channels = pred.size(1)
    window = _gaussian_window(channels=channels, device=pred.device)
    mu1 = F.conv2d(pred, window, padding=5, groups=channels)
    mu2 = F.conv2d(target, window, padding=5, groups=channels)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, window, padding=5, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=5, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=5, groups=channels) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean().item()

# -------------------------------------------------------------------- eval

def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    return float("inf") if mse == 0 else float(20 * math.log10(1.0 / math.sqrt(mse)))


def mask_iou_f1(pred, target, thresh=0.5):
    p = (pred > thresh).float()
    t = (target > 0.5).float()
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum()
    if union == 0:
        # v8: both empty — a clean hard-negative clip with no false
        # positives is perfect agreement, not IoU 0.
        return 1.0, 1.0
    iou = (inter / union).item()
    f1 = (2 * inter / (p.sum() + t.sum()).clamp(min=1)).item()
    return iou, f1


def flicker(out, clean):
    if out.size(1) < 2:
        return 0.0
    d_out = (out[:, 1:] - out[:, :-1]).abs().mean().item()
    d_clean = (clean[:, 1:] - clean[:, :-1]).abs().mean().item()
    return max(0.0, d_out - d_clean)


def save_contact_sheet(wm, out, mask, path):
    n = wm.shape[0]
    idxs = sorted({0, n // 2, n - 1})
    h, w = wm.shape[1], wm.shape[2]
    sheet = np.zeros((3 * h, len(idxs) * w, 3), dtype=np.uint8)
    for j, t in enumerate(idxs):
        sheet[0 * h:1 * h, j * w:(j + 1) * w] = wm[t]
        sheet[1 * h:2 * h, j * w:(j + 1) * w] = out[t]
        overlay = out[t].astype(np.float32)
        m = mask[t][..., None]
        sheet[2 * h:3 * h, j * w:(j + 1) * w] = (
            overlay * (1 - m * 0.6) + np.array([255.0, 40.0, 40.0]) * (m * 0.6)
        ).astype(np.uint8)
    Image.fromarray(sheet).save(path)


# --- Perceptual loss: NOT used in v13 -------------------------------------
# v13 DOES train the decoder (full unfreeze) with recon terms (L1 + 2x
# hole + 0.5x temporal, inlined in v16_losses) — but the VGG perceptual
# term is still skipped and VGG16 is NOT loaded (saves the ~528 MB
# download). perc_loss() below still exists (returns 0) for the older
# loss functions, which v13 does not call.
PERC_NET = None


def perc_loss(pred, target):
    """Mean L1 over VGG16 feature maps (frames downsampled to 128px first
    to keep the cost low). Returns 0 if the perceptual net is unavailable."""
    if PERC_NET is None:
        return pred.sum() * 0.0
    b, t, ch, h, w = pred.shape
    pf = PERC_NET(F.interpolate(pred.reshape(b * t, ch, h, w), size=(128, 128),
                                mode="bilinear", align_corners=False))
    tf = PERC_NET(F.interpolate(target.reshape(b * t, ch, h, w), size=(128, 128),
                                mode="bilinear", align_corners=False))
    return F.l1_loss(pf, tf)


def decoder_losses(out, batch):
    """v6 loss: L1 + 2*hole + 0.5*temp + 0.1*perc (if available), mask 0.

    Same terms/weights as v5 plus the VGG perceptual term. The detection
    head is frozen and the decoder's mask input is already thresholded +
    detached inside the model, so no mask gradient can flow anywhere.
    Mask mean/max are logged for monitoring only.
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only).
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    perc = perc_loss(clean_out, clean)
    total = (l1 + 2.0 * hole) + 0.5 * temp + PERC_WEIGHT * perc
    return total, {"l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "perc": perc.item(), "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


def v16_losses(out, batch):
    """v16 losses: v15's loss terms UNCHANGED (mask: BCE pos_weight 25 +
    Dice x2 + amplitude penalty x1 + false-positive penalty x1; recon:
    L1 + 2x hole + 0.5x temporal) — only the MONITORING changed. The
    batch-level Dice is still computed (it drives the loss), but the
    parts dict ALSO reports dice_pos / iou_pos: Dice and IoU over
    POSITIVE clips only (clips whose GT mask has pixels). The batch
    Dice is meaningless as a headline metric: 30% of batches are CLEAN
    (empty GT), and Dice on an empty target is ~1.0 for ANY nonzero
    prediction, so the log always showed Dice ~0.93-1.0 even while the
    head learned nothing — that is the "Dice stuck ~1.0" artifact.
    dice_pos / iou_pos are None when a batch has no positive clip
    (P ~9% with batch 2); the log prints "n/a" then and the history
    stores null.
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    amp = (((1 - mask_pred) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    fp = ((mask_pred ** 2) * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1)
    mask_total = bce + DICE_WEIGHT * dice + AMP_WEIGHT * amp + FP_WEIGHT * fp
    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only);
    # averaging over the whole frame dilutes it ~100x.
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    total = mask_total + (l1 + 2.0 * hole) + 0.5 * temp
    # v16 MONITOR FIX: positive-only Dice/IoU (see docstring).
    pos = mask.flatten(1).sum(1) > 0  # [B] — True where the clip has a logo
    if bool(pos.any()):
        dice_pos = dice_loss(mask_pred[pos], mask[pos]).mean().item()
        iou_pos, _ = mask_iou_f1(mask_pred[pos], mask[pos])
    else:
        dice_pos = None
        iou_pos = None
    return total, {"mask": mask_total.item(), "bce": bce.item(),
                   "dice": dice.item(), "dice_pos": dice_pos, "iou_pos": iou_pos,
                   "amp": amp.item(), "fp": fp.item(),
                   "l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


def setup_data():
    """Reuse /content/data if present (an earlier run already downloaded it); otherwise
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
    # v16 (kept from v13): if the zip was not uploaded to /content, look in the
    # v16 Drive folder (place logodet3k_crops.zip in
    # MyDrive/bg-removal-v16/ before the run and no Files-panel
    # upload is needed). Drive is already mounted (mount_drive ran
    # first in main).
    if not crops_zip.exists() and DRIVE_OUT is not None:
        drive_zip = DRIVE_OUT / "logodet3k_crops.zip"
        if drive_zip.exists():
            print(f"copying crops zip from Drive ({drive_zip}) ...")
            shutil.copy(drive_zip, crops_zip)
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
        print("No /content/logodet3k_crops.zip and none in Drive "
              "MyDrive/bg-removal-v16/ — using procedural-logo fallback")
    print(f"CROPS_OK = {crops_ok}")
    return crops_ok, crops_dir


# NOTE (Drive-space patch): the outputs zip is SKIPPED —
# boyzain340's Drive has only 3.14 GB free and the ~1.4 GB zip
# would not fit next to the checkpoints. Every deliverable is
# already saved to Drive individually (checkpoints, eval JSONs,
# real-test/, demo), so nothing is lost; the zip was only a
# convenience bundle.


def real_image_eval(model):
    """Acceptance test: run the model on REAL watermarked comps (no
    ground truth — judged by mask coverage + the compare images): the 3
    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno
    103752677), the key test — v7 removed only 0-20% of its diagonal
    wordmark (frac>0.5 0.0335 at 512px). Bar: dense frac>0.5 >= 0.10 at
    512px AND the wordmark visually illegible. Saves input/output/mask/
    compare per image per size to output/real-test/ AND Drive
    bg-removal-v16/real-test/."""
    model.eval()
    local_dir = OUT / "real-test"
    local_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, url in REAL_IMAGES:
        img_path = local_dir / f"{name}_original.jpg"
        if not img_path.exists():
            print(f"downloading real image {name} ...", flush=True)
            req = urllib.request.Request(url, headers=REAL_UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                img_path.write_bytes(resp.read())
        orig = Image.open(img_path).convert("RGB")
        print(f"real image {name}: {orig.size} from {url}")
        save_to_drive_sub(img_path, "real-test")
        results[name] = {"url": url, "original_size": list(orig.size), "sizes": {}}
        for size in REAL_SIZES:
            small = orig.resize((size, size), Image.LANCZOS)
            x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0
                                 ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                clean, mask, _ = model.forward(x)
            clean_np = (clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            mask_np = (mask[0, 0].cpu().numpy() * 255).astype(np.uint8)
            stats = {"mask_mean": round(float(mask.mean()), 4),
                     "mask_max": round(float(mask.max()), 3),
                     "frac_gt_0.5": round(float((mask > 0.5).float().mean()), 4),
                     "frac_gt_0.1": round(float((mask > 0.1).float().mean()), 4)}
            print(f"  {name} @{size}: mask mean {stats['mask_mean']:.4f} "
                  f"max {stats['mask_max']:.3f} frac>0.5 {stats['frac_gt_0.5']:.4f} "
                  f"frac>0.1 {stats['frac_gt_0.1']:.4f}", flush=True)
            results[name]["sizes"][str(size)] = stats
            Image.fromarray(np.asarray(small)).save(local_dir / f"{name}_input_{size}.png")
            Image.fromarray(clean_np).save(local_dir / f"{name}_output_{size}.png")
            Image.fromarray(mask_np).save(local_dir / f"{name}_mask_{size}.png")
            side = np.concatenate([np.asarray(small), clean_np], axis=1)
            Image.fromarray(side).save(local_dir / f"{name}_compare_{size}.png")
            for f in (f"{name}_input_{size}.png", f"{name}_output_{size}.png",
                      f"{name}_mask_{size}.png", f"{name}_compare_{size}.png"):
                save_to_drive_sub(local_dir / f, "real-test")
    (local_dir / "real_eval_results.json").write_text(json.dumps(results, indent=1))
    save_to_drive_sub(local_dir / "real_eval_results.json", "real-test")
    return results


def main():
    print("device:", DEVICE)
    mount_drive()  # DRIVE-FIRST: fail fast if Drive is not mounted.

    # --- 1. Data (reuse /content/data from an earlier run if present) ---
    CROPS_OK, CROPS_DIR = setup_data()

    # --- 2. Logo bank + 80/10 train/eval split (same as v4) ---
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = random.Random(SEED)
    t0 = time.time()

    # Real LogoDet-3K crops: from the uploaded zip (prepared from the Kaggle
    # data-kernel output). v3's direct download was too slow (~100MB of 3GB
    # in 25 min), so v4 takes the crops as a zip instead.
    crops = []
    if CROPS_OK:
        pngs = sorted(Path(CROPS_DIR).rglob("*.png"))
        random.Random(SEED).shuffle(pngs)
        for p in pngs[:N_LOGODET_CROPS]:
            try:
                crops.append(Image.open(p).convert("RGBA"))
            except OSError:
                continue
        print(f"LogoDet-3K crops (from zip): {len(crops)}")
    else:
        print("No crops zip — procedural-only logo bank")

    n_synth = max(N_SYNTH_LOGOS, 1500 - len(crops))
    synth = [random_logo(random.Random(1000 + i)) for i in range(n_synth)]
    bank = crops + synth
    print(f"logo bank: {len(crops)} real + {len(synth)} procedural = {len(bank)}")

    folders = find_frame_folders(DATA / "davis2017")
    print(f"DAVIS videos: {len(folders)}")
    assert len(folders) >= 30, f"Only {len(folders)} DAVIS videos — need >= 30"
    assert len(bank) >= 1000, f"Logo bank too small: {len(bank)}"

    train_folders, eval_folders = folders[:-10], folders[-10:]
    print(f"train videos: {len(train_folders)} | held-out eval videos: {len(eval_folders)}")
    print(f"data prep took {time.time() - t0:.0f}s")


    # --- Load v15 final checkpoint (fallback v14, fallback v7) + FULL UNFREEZE (v16) ------
    restore_v15("checkpoint_v15.pt", "/content")
    if not V15_SRC_CKPT.exists():
        restore_v14("checkpoint_v14.pt", "/content")
    if not V15_SRC_CKPT.exists() and not V14_SRC_CKPT.exists():
        restore_v7("checkpoint_v7.pt", "/content")
    if V15_SRC_CKPT.exists():
        BASE_CKPT = V15_SRC_CKPT
        print(f"base checkpoint: v15 final ({BASE_CKPT})")
    elif V14_SRC_CKPT.exists():
        BASE_CKPT = V14_SRC_CKPT
        print(f"base checkpoint: v14 final fallback ({BASE_CKPT})")
    elif V7_CKPT.exists():
        BASE_CKPT = V7_CKPT
        print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")
    else:
        raise AssertionError(
            "FAIL FAST: neither checkpoint_v15.pt (Drive "
            "MyDrive/bg-removal-v15/) nor checkpoint_v14.pt (Drive "
            "MyDrive/bg-removal-v14/) nor checkpoint_v7.pt (Drive "
            "MyDrive/bg-removal-v7/) was found — v16 fine-tunes from the "
            "v15 final checkpoint. Refusing to train from scratch.")
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU — 6000 steps on CPU will take many hours. "
              "Run this in a Colab runtime with a T4 instead.")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(BASE_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    _base = (V15_BASELINE if BASE_CKPT == V15_SRC_CKPT else
             V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE)
    print(f"loaded base checkpoint: {BASE_CKPT} (step {ck.get('step')}, "
          f"base PSNR {_base['psnr']}, IoU {_base['mask_iou']})")

    # v16: NO frozen parameters — every param trains (encoder +
    # ConvGRU + decoder + detection head). Differential LRs:
    # backbone 5e-5 (v15 recipe kept — 5e-5 lets the backbone
    # adapt; head keeps 5e-5),    # head 5e-5 (the proven head LR from v9-v12).
    backbone, head = [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        (head if name.split(".")[0] in HEAD_PREFIXES else backbone).append(p)
    n_backbone = sum(p.numel() for p in backbone)
    n_head = sum(p.numel() for p in head)
    print(f"trainable (backbone, lr {LR_BACKBONE}): {n_backbone / 1e6:.2f}M params")
    print(f"trainable (detection head, lr {LR_HEAD}): {n_head / 1e6:.2f}M params")
    assert n_head > 0 and n_backbone > 0, "param-group split failed — check HEAD_PREFIXES"

    opt = torch.optim.AdamW([{"params": backbone, "lr": LR_BACKBONE},
                             {"params": head, "lr": LR_HEAD}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD],
                                                total_steps=STEPS, pct_start=0.1)

    # Skip / resume logic (same pattern as v7, with Drive restore).
    history = []
    start_step = 1
    train_done = False
    train_time = 0.0
    restore_from_drive("checkpoint_v16.pt", "/content")
    restore_latest_from_drive("checkpoint_v16_step*.pt", OUT)
    if V16_CKPT.exists():
        ck16 = torch.load(V16_CKPT, map_location=DEVICE)
        if ck16.get("step", 0) >= STEPS:
            model.load_state_dict(ck16["model"])
            train_done = True
            print(f"v16 fine-tune checkpoint already complete ({V16_CKPT}) — skipping to eval")
            curves = OUT / "training_curves_v16.json"
            if curves.exists():
                history = json.loads(curves.read_text())
    if not train_done:
        ckpts = sorted(OUT.glob("checkpoint_v16_step*.pt"))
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
            # v16 single-frame training (kept from v7): 70% of batches are
            # 1-frame clips (still images, hidden=None); 30% are 8-frame
            # clips, half of which are STATIC (one frame repeated 8x,
            # logo still) so detection cannot lean on motion.
            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN
            static = clip_len == CLIP_LEN and rng.random() < 0.5
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,
                                static=static).items()}
            out = model.forward_clip(batch["watermarked"])
            loss, parts = v16_losses(out, batch)
            # Loss guard (external_training_runs skill): stop the
            # run on a non-finite loss instead of training on NaN.
            if not math.isfinite(parts["total"]):
                raise RuntimeError(
                    f"NON-FINITE LOSS at step {step} — stopping run")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            history.append({"step": step, "clip_len": clip_len, "static": static,
                            **{k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in parts.items()}})
            if step % LOG_EVERY == 0:
                el = time.time() - t0
                done = step - start_step + 1
                # v16: headline Dice/IoU are POSITIVE-only (dice_pos /
                # iou_pos); the batch "dice" is kept for continuity but
                # is inflated by clean batches (see v16_losses).
                _dp = f"{parts['dice_pos']:.4f}" if parts['dice_pos'] is not None else "n/a"
                _ip = f"{parts['iou_pos']:.4f}" if parts['iou_pos'] is not None else "n/a"
                print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                      f"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} "
                      f"dice_pos {_dp} iou_pos {_ip} "
                      f"amp {parts['amp']:.4f} fp {parts['fp']:.4f} "
                      f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} "
                      f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
            if step % 100 == 0:
                (OUT / "training_curves_v16.json").write_text(json.dumps(history))
            if step % SAMPLE_EVERY == 0:
                with torch.no_grad():
                    wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    mk = out[1][0, :, 0].detach().cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"v16_step{step}.png")
            if step % CKPT_EVERY == 0:
                torch.save({"step": step, "model": model.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history}, OUT / f"checkpoint_v16_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_v16_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)

        train_time = time.time() - t0
        print(f"v16 fine-tune done in {train_time / 60:.1f} min")
        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                    "config": {"steps": STEPS, "clip_len": "1 (70%) or 8 (30%, half static)",
                               "size": SIZE, "batch": BATCH_SIZE,
                               "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "base": BASE,
                               "temp_channels": TEMP_CHANNELS, "seed": SEED,
                               "loss": "v16 large-diagonal fine-tune from v15 (6000 steps, "
                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "
                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "
                                       "false-positive penalty x1 + recon L1 + 2x hole + "
                                       "0.5x temporal, mix 25% tiled + 25% large-diagonal "
                                       "GT) / 20% pasted / 30% clean hard negatives)"}},
                   V16_CKPT)
        (OUT / "training_curves_v16.json").write_text(json.dumps(history))
        save_to_drive(V16_CKPT)
        save_to_drive(OUT / "training_curves_v16.json")
        print(f"checkpoint saved: {V16_CKPT}")

    # --- FULL EVAL (a): synthetic held-out clips (same as v7) ---
    model.eval()
    eval_rng = random.Random(999)
    psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []
    ious_pos, f1s_pos, ious03_pos, f1s03_pos = [], [], [], []
    per_clip = []
    with torch.no_grad():
        for i in range(EVAL_CLIPS):
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(eval_folders, bank, eval_rng, 1, CLIP_LEN, SIZE).items()}
            clean_out, mask_pred, _ = model.forward_clip(batch["watermarked"])
            b, t, c, h, w = clean_out.shape
            out_f = clean_out.reshape(b * t, c, h, w)
            clean_f = batch["clean"].reshape(b * t, c, h, w)
            p = psnr(out_f, clean_f)
            s = ssim(out_f, clean_f)
            iou, f1 = mask_iou_f1(mask_pred, batch["mask"])
            iou3, f13 = mask_iou_f1(mask_pred, batch["mask"], thresh=0.3)
            fl = flicker(clean_out, batch["clean"])
            psnrs.append(p)
            ssims.append(s)
            ious.append(iou)
            f1s.append(f1)
            ious03.append(iou3)
            f1s03.append(f13)
            flicks.append(fl)
            # v16 MONITOR FIX: headline mask IoU/F1 are POSITIVE clips
            # only — a clean clip scores IoU 1.0 by the empty/empty
            # convention (mask_iou_f1 returns 1.0, 1.0 when the union
            # is empty) and inflates the mean. The all-clip means are
            # kept as mask_iou_all / mask_f1_all for comparability.
            has_logo = bool(batch["mask"].sum() > 0)
            if has_logo:
                ious_pos.append(iou)
                f1s_pos.append(f1)
                ious03_pos.append(iou3)
                f1s03_pos.append(f13)
            per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),
                             "mask_iou": round(iou, 3), "mask_f1": round(f1, 3),
                             "has_logo": has_logo, "flicker": round(fl, 4)})
            print(f"clip {i:2d}: PSNR {p:6.2f}  SSIM {s:.3f}  IoU {iou:.3f}  "
                  f"F1 {f1:.3f}  flicker {fl:.4f}", flush=True)
            if i < 5:
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = mask_pred[0, :, 0].cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"eval_{i}.png")

    _npos = len(ious_pos)  # v16: clips that actually had a logo
    eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),
                    "ssim": round(float(np.mean(ssims)), 3),
                    "mask_iou": round(float(np.mean(ious_pos)), 3) if _npos else 0.0,
                    "mask_f1": round(float(np.mean(f1s_pos)), 3) if _npos else 0.0,
                    "mask_iou_03": round(float(np.mean(ious03_pos)), 3) if _npos else 0.0,
                    "mask_f1_03": round(float(np.mean(f1s03_pos)), 3) if _npos else 0.0,
                    "mask_iou_all": round(float(np.mean(ious)), 3),
                    "mask_f1_all": round(float(np.mean(f1s)), 3),
                    "eval_pos_clips": _npos,
                    "flicker": round(float(np.mean(flicks)), 4)}
    print(f"\nEVAL MEAN ({EVAL_CLIPS} held-out clips, {_npos} with a logo — "
          f"mask IoU/F1 are positive-only): {eval_metrics}")
    (OUT / "eval_results_v16.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v16.json")
    for _p in sorted((OUT / "samples").glob("eval_*.png")):
        save_to_drive(_p)

    # --- FULL EVAL (b): REAL-IMAGE acceptance test ---
    real_results = real_image_eval(model)

    # --- Before/after demo video ---

    try:
        import imageio
    except ImportError:
        print("imageio missing — installing ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "imageio", "imageio-ffmpeg"], check=True)
        import imageio

    demo_rng = random.Random(4242)
    demo_frames = []
    with torch.no_grad():
        for i in range(3):
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(eval_folders, bank, demo_rng, 1, 16, SIZE).items()}
            clean_out, mask_pred, _ = model.forward_clip(batch["watermarked"])
            wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            for t in range(16):
                left = Image.fromarray(wm[t])
                right = Image.fromarray(co[t])
                d1 = ImageDraw.Draw(left)
                d1.rectangle([0, 0, 118, 20], fill=(0, 0, 0))
                d1.text((6, 4), "WATERMARKED", fill=(255, 255, 0))
                d2 = ImageDraw.Draw(right)
                d2.rectangle([0, 0, 86, 20], fill=(0, 0, 0))
                d2.text((6, 4), "CLEANED", fill=(0, 255, 0))
                demo_frames.append(np.concatenate([np.array(left), np.array(right)], axis=1))

    imageio.mimsave("/content/demo_v16.mp4", demo_frames, fps=8,
                    codec="libx264", quality=8)
    save_to_drive("/content/demo_v16.mp4")
    print(f"demo saved: /content/demo_v16.mp4 "
          f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")

    # --- Results summary — PASS / FAIL against the bar ---

    bar_iou, bar_psnr = 0.3, 25.0
    passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
    # Real-image acceptance (soft bar): the detector must fire on all 3
    # Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.
    # The DENSE test is the key one: v7 removed only 0-20% of the
    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed
    # 0.0321, v13 0.0226, v14 0.0001, v15 0.0042. The bar is dense frac>0.5 >= 0.10 at 512px
    # AND real mask_mean <= 0.30 (the anti-over-fire guard — v8 was
    # ~0.47) AND the wordmark visually illegible in the compare image
    # (human judgement — the script can only check the numbers).
    shutter_names = [n for n in real_results if n != "dense"]
    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
                  for n in shutter_names)
    dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]
    real_mean = float(np.mean([
        real_results[n]["sizes"][s]["mask_mean"]
        for n in real_results for s in ("256", "512")]))
    dense_ok = dense_frac512 >= 0.10 and real_mean <= 0.30
    train_min = train_time / 60
    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v16 LARGE-DIAGONAL FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v13: {V13_BASELINE['psnr']}, v14: {V14_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v7: {V7_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v13: {V13_BASELINE['mask_iou']}, v14: {V14_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}] (positive-only)")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v7: {V7_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v7: {V7_BASELINE['flicker']}]")
    print(f"  v16 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_CKPT.name}")
    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
    print("-" * 56)
    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226, v14 dense 0.0001, v15 dense 0.0042):")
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
    (OUT / "results_summary_v16.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,
         "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,
         "v15_baseline": V15_BASELINE,
         "real_image_eval": real_results, "real_accepted": real_ok,
         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,
         "dense_bar": 0.10, "real_mean": round(real_mean, 4),
         "real_mean_bar": 0.30,
         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,
         "v12_dense_frac": V12_DENSE_FRAC,
         "v13_dense_frac": V13_DENSE_FRAC,
         "v14_dense_frac": V14_DENSE_FRAC,
         "v15_dense_frac": V15_DENSE_FRAC,
         "train_minutes": round(train_min, 1), "steps": STEPS,
         "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
        indent=1))

    # --- No outputs zip (Drive-space patch): every deliverable is
    # already in /content AND Drive individually; the ~1.4 GB zip
    # would not fit on boyzain340's Drive (3.14 GB free). ---
    save_to_drive(OUT / "results_summary_v16.json")
    print("Done. All v16 outputs are in /content AND in Drive "
          "(MyDrive/bg-removal-v16/) — no outputs zip (Drive space).")


if __name__ == "__main__":
    main()
