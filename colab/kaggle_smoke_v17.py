#!/usr/bin/env python3
"""Kaggle CPU SMOKE TEST: bg-removal v17 plumbing check (NO full training).

Purpose: prove the Kaggle plumbing works TONIGHT, before the v17 data-fix
run. Last night (19-20 Nov) v9/v10 FAILED at startup because datasets
never mounted (v9: "No DAVIS frames or zip"; v10: /kaggle/input held
only ['datasets']) — the model never loaded and the night was wasted.
v11/v12 later COMPLETED on CPU using recursive input discovery; this
smoke reuses that KNOWN-GOOD discovery path (copied from
kaggle_train_v12.py) and verifies, end to end, on a small CPU run:

  1. All 3 dataset_sources mount and resolve (DAVIS frames,
     logodet3k-crops PNGs, checkpoint_v7.pt) — FAIL FAST with a clear
     message if ANY is missing. No download fallback, no procedural
     fallback: a missing dataset is a FAILED smoke, not a workaround.
  2. The v7 checkpoint loads into the model (step/PSNR/IoU printed).
  3. 20 training steps run (detection-head-only, same recipe as v12).
  4. A tiny eval runs (2 held-out clips).
  5. Outputs + a SMOKE_OK marker are written to /kaggle/working/v17-smoke.

Kaggle CPU needs no GPU quota (GPU is 0h until 05:00 PKT 21 Nov).
Runtime ~5 min. No Drive, no downloads at all.

Kernel metadata: kernel-metadata.json in the push dir
~/workspace/bg-removal-colab-smoke/ (separate from the main dir — the
main dir's kernel-metadata.json points at the TPU smoke kernel and
must NOT be disturbed). Push with:
  cd ~/workspace/bg-removal-colab-smoke && kaggle kernels push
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
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 20              # SMOKE: 20 steps only — plumbing check, not training
LR = 5e-5               # v9: detection-head fine-tune LR
PERC_WEIGHT = 0.1         # v6 VGG perceptual term (0 if unavailable)
CLIP_LEN = 8            # same as v4
SIZE = 256              # same as v4
BATCH_SIZE = 2          # same as v4
BASE = 64               # same as v4 (must match the v4 checkpoint)
TEMP_CHANNELS = 256     # same as v4 (must match the v4 checkpoint)
LOG_EVERY = 5
SAMPLE_EVERY = 10
EVAL_CLIPS = 2
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

# Kaggle paths: NO Drive — everything lives in /kaggle/working/v17-smoke (the
# kernel's output directory, downloadable when the run finishes). No
# permission taps, no mounts — the kernel runs unattended overnight.
WORK = Path("/kaggle/working/v17-smoke")
WORK.mkdir(parents=True, exist_ok=True)
# v7 source checkpoint: Kaggle input dataset zainislamicstudio/checkpoint-v7
# (124.8 MB). No Drive link, no download — fail-fast if missing/small.
V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")
SMOKE_CKPT = WORK / "checkpoint_smoke.pt"  # smoke OUTPUT (model state only)
DATA = Path("/kaggle/input")  # DAVIS lives in DATA / "davis2017"
OUT = WORK / "output"
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cpu"  # Kaggle CPU kernel — no GPU, no GPU assert anywhere

# v9 trainable prefixes: detection head ONLY. Everything else (encoder
# stem/stages, downsamples, proj_in, ConvGRU, proj_out, decoder mask_in +
# up1/up2/up3 + out_conv) is frozen — the decoder already inpaints cleanly
# (sharpening test: the raw generated frame has the wordmark GONE).
TRAINABLE_PREFIXES = ("detect",)

# DAVIS comes from the Kaggle input dataset lennelenne/davis2017
# (/kaggle/input/davis2017 — extracted frames, DAVIS/JPEGImages/480p/)
# — no download. Crops come from zainislamicstudio/logodet3k-crops
# (see setup_data: loose PNGs, or a zip).
# v12 fallback: official DAVIS download (same as v7/v8 Colab runs).
DAVIS_URL = ("https://data.vision.ee.ethz.ch/csergi/share/davis/"
             "DAVIS-2017-trainval-480p.zip")
DAVIS_BYTES = 832766765  # 794 MB
CROPS_ZIP = Path("/kaggle/input/logodet3k-crops/logodet3k_crops.zip")
CROPS_IN = Path("/kaggle/input/logodet3k-crops")


# --- v12: Kaggle input discovery -------------------------------------------
# v10 proved the datasets do NOT mount at their documented slugs:
# /kaggle/input held only ['datasets']. Mounts may instead nest under
# /kaggle/input/datasets/<slug>/ or /kaggle/input/datasets/<owner>/<slug>/,
# so every input is resolved by searching /kaggle/input recursively.
def print_input_tree(max_depth=3, max_entries=60):
    """Print /kaggle/input as a shallow tree (dirs only past depth 1)."""
    if not DATA.exists():
        print("/kaggle/input MISSING entirely", flush=True)
        return
    shown = 0

    def walk(p, depth):
        nonlocal shown
        if shown >= max_entries or depth > max_depth:
            return
        try:
            kids = sorted(p.iterdir(), key=lambda q: q.name)
        except OSError:
            return
        for k in kids:
            if shown >= max_entries:
                return
            shown += 1
            print(f"  {'  ' * depth}{k.name}{'/' if k.is_dir() else ''}",
                  flush=True)
            if k.is_dir():
                walk(k, depth + 1)

    print("/kaggle/input tree:", flush=True)
    walk(DATA, 0)


def find_input_dir(slug):
    """Return the mounted dir for dataset `slug`, wherever Kaggle put it."""
    cands = [DATA / slug, DATA / "datasets" / slug]
    for owner in ("lennelenne", "zainislamicstudio"):
        cands.append(DATA / "datasets" / owner / slug)
    for c in cands:
        if c.is_dir():
            return c
    if DATA.exists():
        for p in DATA.rglob(slug):
            if p.is_dir():
                return p
    return None


def find_input_file(filename):
    """Return the mounted file `filename` wherever it sits under /kaggle/input."""
    cands = [DATA / filename, DATA / "datasets" / filename]
    for c in cands:
        if c.is_file():
            return c
    if DATA.exists():
        for p in DATA.rglob(filename):
            if p.is_file():
                return p
    return None


def resolve_v7_checkpoint():
    """Locate checkpoint_v7.pt (mounted dataset, any nesting)."""
    global V7_CKPT
    found = find_input_file("checkpoint_v7.pt")
    if found is not None:
        V7_CKPT = found
        print(f"v7 checkpoint resolved: {V7_CKPT}", flush=True)
    return V7_CKPT

# v7 baseline (for the summary comparison):
V7_BASELINE = {"psnr": 35.25, "ssim": 0.979, "mask_iou": 0.232,
               "mask_f1": 0.320, "flicker": 0.0}
# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense
# Dreamstime image (Lago Antorno) was only 0.0335 at 512px.
V7_REAL_FRAC = 0.0533
V7_DENSE_FRAC = 0.0335
# v8 baseline (for the summary comparison — v8 is the version v9 must beat):
V8_BASELINE = {"psnr": 28.48, "ssim": 0.951, "mask_iou": 0.060,
               "mask_f1": 0.089, "flicker": 0.0}
# v8 real-image results: dense frac>0.5 was 0.4040 at 512px (bar passed)
# BUT mask_mean was ~0.47 on every real image — the mask over-fired
# everywhere and the wordmark stayed readable. The v9 acceptance bar is
# dense frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30.
V8_DENSE_FRAC = 0.4040
V8_DENSE_MEAN = 0.47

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
    # v9: the dense real test — one large diagonal "dreamstime" wordmark
    # across the frame (Dreamstime comp, photo ID 103752677). v7 removed
    # only 0-20% of it; v8 fired everywhere instead. The bar is frac>0.5
    # >= 0.10 at 512px AND real mask_mean <= 0.30 (v8 was ~0.47).
    ("dense",
     "https://thumbs.dreamstime.com/b/aerial-view-lago-antorno-dolomites-lake-mountain-landscape-alps-peak-misurina-cortina-di-ampezzo-italy-reflected-103752677.jpg"),
]
REAL_SIZES = (256, 512)
REAL_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

# Kaggle: no Drive — /kaggle/working/v17-smoke IS the output. The save/restore
# helpers below are no-ops / local-only so the shared training, eval and
# demo code runs unchanged.
DRIVE_OUT = WORK  # alias kept so shared code still works
DRIVE_COPY_FAILED = []


def save_to_drive(local_path):
    """No-op on Kaggle: files already live in /kaggle/working/v17-smoke."""
    return Path(local_path).exists()


def restore_from_drive(name, dest_dir):
    """Local-only restore: look for the file in WORK (same session)."""
    src = WORK / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from {WORK}")
        return dest
    return None


def restore_latest_from_drive(pattern, dest_dir):
    """Local-only: latest matching checkpoint already in dest_dir."""
    cands = sorted(Path(dest_dir).glob(pattern))
    if not cands:
        return None
    return cands[-1]


def save_to_drive_sub(local_path, subdir):
    """No-op on Kaggle: real-test files already live in OUT/real-test."""
    return Path(local_path).exists()


class Tee:
    """Write to two streams at once (console + log file), flushing each
    write so a crash never loses buffered output."""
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
    """Tee stdout AND stderr to log_path (console keeps working).

    Install FIRST in main() — the log then holds the startup lines
    (device, data paths, checkpoint download), per-500-step progress
    and the final eval + acceptance verdict, so a failed run can be
    diagnosed from the CLI via `kaggle kernels output` without opening
    the website. Returns the file handle (open until process exit)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, f)
    sys.stderr = Tee(sys.stderr, f)
    return f


def check_v7_checkpoint():
    """Fail-fast check for the v7 source checkpoint (Kaggle input
    dataset zainislamicstudio/checkpoint-v7 — no Drive link, no
    download). v12: resolve the real mount location first — v10 showed
    the dataset does not sit at /kaggle/input/checkpoint-v7."""
    resolve_v7_checkpoint()
    assert V7_CKPT.exists(), (
        f"FAIL FAST: {V7_CKPT} is missing — check the kernel's "
        f"dataset_sources (zainislamicstudio/checkpoint-v7). "
        f"See the /kaggle/input tree printed in setup_data.")
    size = V7_CKPT.stat().st_size
    assert size >= 100_000_000, (
        f"FAIL FAST: {V7_CKPT} is only {size} bytes (< 100 MB) — "
        f"expected the ~125 MB v7 checkpoint.")
    print(f"v7 checkpoint ready: {V7_CKPT} ({size / 1e6:.0f} MB)")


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
    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.05..0.20
    (faint end only, squared to weight the faintest — kept from v8), font 12..28px
    at 256px frames.
    """
    text = rng.choice(TILED_TEXTS)
    if rng.random() < 0.3:
        text += rng.choice([" ©", " ™", " .COM", ""])
    angle = rng.uniform(-45, -30)
    opacity = 0.05 + 0.15 * rng.random() ** 2  # v9 (kept from v8): 0.05-0.20, faint-weighted
    font_size = max(8, int(rng.randint(12, 28) * w / 256))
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


def overlay_tiled_watermark(frames, rng):
    """Apply ONE static tiled watermark to every frame of a clip (real
    watermarks do not move). Returns (watermarked_frames, mask) — mask is
    1.0 where the watermark alpha > 0.02, else 0.0."""
    n, fh, fw, _ = frames.shape
    layer, alpha = make_tiled_watermark(rng, fw, fh)
    rgb = np.array(layer.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    mask = np.repeat((alpha > 0.02).astype(np.float32)[None], n, axis=0)
    return wm, mask


def generate_clip(clean, bank, rng, static=False):
    # v9 mix: 50% tiled FAINT watermark only, 20% pasted logos only, 30%
    # CLEAN frames as hard negatives (mask all zeros — up from v8's 20%:
    # v8's mask fired ~0.47 mean EVERYWHERE, so the head needs more
    # "no watermark here" examples, especially sky/texture). No "both"
    # case: the faint tiled watermark is the target the detection head
    # must learn. static=True forces pasted logos to stay still (tiled
    # watermarks are always static) — used with static clips so detection
    # must work from appearance alone.
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    mode = rng.random()
    if mode < 0.5:
        wm, m = overlay_tiled_watermark(wm, rng)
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


POS_WEIGHT = 25.0  # v12: MIDPOINT between v8's 50 (over-fired, mask_mean
# ~0.47, IoU 0.060) and v11's 10 (under-fired, Dice stuck ~0.97, IoU
# 0.084, dense frac 0.0067). 25 keeps missing a logo pixel expensive
# (logos cover ~1% of pixels) without rewarding fire-everywhere.
DICE_WEIGHT = 2.0  # v9: Dice weight in the mask-only loss (kept from v8)
AMP_WEIGHT = 1.0   # v9: amplitude-penalty weight (kept from v8 — it does
# make the head confident on real watermark pixels; the FP penalty below
# is what keeps it quiet elsewhere)
FP_WEIGHT = 1.0    # v12: HALVED from v11's 2.0 — false-positive penalty
# weight, mean(mask^2) over GT-negative pixels. v11's 2.0 + pos_weight 10
# pushed the head to near-silence (real mask_mean 0.129); 1.0 still
# punishes v8's failure mode (firing on sky/texture/clean frames) while
# letting the stronger positive signal (POS_WEIGHT 25) build overlap.
MASK_WEIGHT = 1.0  # kept for compute_losses; v9_losses does not use it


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


# --- Perceptual loss: NOT used in v9 --------------------------------------
# v9 trains the detection head only (mask loss); the decoder is frozen, so
# no reconstruction loss runs and VGG16 is NOT loaded (saves the ~528 MB
# download). perc_loss() below still exists (returns 0) for the older
# loss functions, which v9 does not call.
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


def v9_losses(out, batch):
    """v9 rebalanced detection-head-only losses: mask loss ONLY (the
    decoder is frozen, so no reconstruction loss). BCE pos_weight 10 +
    Dice x2 + amplitude penalty x1 + FALSE-POSITIVE penalty x2:
    mean(mask^2) over GT-negative pixels, which punishes firing where
    there is no logo. v7 under-fired (mask 0.1-0.5 on faint real
    watermarks); v8 overshot the other way (pos_weight 50 + amplitude
    penalty made the mask fire ~0.47 mean EVERYWHERE, IoU collapsed to
    0.060 and the composite smeared the whole frame). v9 rebalances:
    the amplitude penalty keeps the head confident on real watermark
    pixels while the FP penalty keeps it quiet elsewhere. On clean
    hard-negative frames the amplitude penalty is 0 (mask.sum() == 0)
    and the FP penalty is the main signal (BCE also pushes the mask to
    0; Dice is ~constant on empty targets, so it carries no signal
    there).
    """
    _, mask_pred, _ = out
    mask = batch["mask"]
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    amp = (((1 - mask_pred) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    fp = ((mask_pred ** 2) * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1)
    total = bce + DICE_WEIGHT * dice + AMP_WEIGHT * amp + FP_WEIGHT * fp
    return total, {"mask": total.item(), "bce": bce.item(),
                   "dice": dice.item(), "amp": amp.item(), "fp": fp.item(),
                   "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


def setup_data():
    """SMOKE: resolve the 3 Kaggle inputs via recursive discovery and
    FAIL FAST if ANY is missing. No DAVIS download fallback, no
    procedural-crops fallback — a missing dataset is a failed smoke.
    Returns (crops_ok, crops_dir, davis_dir)."""
    # Diagnose the mount first — v10 showed /kaggle/input holds only
    # ['datasets'], so resolve the real mount location by search.
    print_input_tree()
    davis_in = find_input_dir("davis2017")
    print(f"DAVIS mount resolved: {davis_in}", flush=True)
    has_frames = davis_in is not None and bool(list(davis_in.rglob("*.jpg")))
    if has_frames:
        n = len(list(davis_in.rglob("*.jpg")))
        print(f"DAVIS ready: {n} frames in {davis_in}")
        davis_dir = davis_in
    else:
        zips = sorted(davis_in.glob("*.zip")) if davis_in is not None else []
        if zips:
            davis_dir = WORK / "davis2017"
            print(f"extracting DAVIS zip {zips[0].name} ...", flush=True)
            subprocess.run(["unzip", "-q", "-o", str(zips[0]), "-d",
                            str(davis_dir)], check=True)
            n = len(list(davis_dir.rglob("*.jpg")))
            assert n > 0, (
                "SMOKE FAIL: DAVIS zip extracted but no frames found — "
                "see the /kaggle/input tree above.")
            print(f"DAVIS ready: {n} frames extracted to {davis_dir}")
        else:
            raise AssertionError(
                "SMOKE FAIL: DAVIS dataset did not mount — no frames and "
                "no zip under /kaggle/input (see the tree above). Check "
                "the kernel's dataset_sources (lennelenne/davis2017). "
                "No download fallback in the smoke test by design.")

    # Crops: resolve the mount the same way (loose PNGs, or a zip).
    crops_in = find_input_dir("logodet3k-crops")
    crops_zip = None
    if crops_in is not None:
        cand = crops_in / "logodet3k_crops.zip"
        if cand.is_file():
            crops_zip = cand
    if crops_zip is None:
        crops_zip = find_input_file("logodet3k_crops.zip")
    print(f"crops mount resolved: dir={crops_in} zip={crops_zip}", flush=True)
    crops_dir = WORK / "crops"
    crops_ok = False
    if crops_zip is not None and crops_zip.exists():
        crops_dir.mkdir(parents=True, exist_ok=True)
        if len(list(crops_dir.rglob("*.png"))) < 100:
            print(f"extracting crops zip ({crops_zip.stat().st_size / 1e6:.0f} MB) ...")
            subprocess.run(["unzip", "-q", "-o", str(crops_zip), "-d",
                            str(crops_dir)], check=True)
        n_png = len(list(crops_dir.rglob("*.png")))
        if n_png >= 100:
            crops_ok = True
            print(f"LogoDet-3K crops ready: {n_png} PNGs in {crops_dir}")
    elif crops_in is not None and len(list(crops_in.rglob("*.png"))) >= 100:
        crops_dir = crops_in
        n_png = len(list(crops_dir.rglob("*.png")))
        crops_ok = True
        print(f"LogoDet-3K crops ready: {n_png} loose PNGs in {crops_dir}")
    assert crops_ok, (
        "SMOKE FAIL: logodet3k-crops did not mount — no zip and fewer "
        "than 100 loose PNGs under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/logodet3k-crops). No procedural fallback "
        "in the smoke test by design.")
    print(f"CROPS_OK = {crops_ok}")
    return crops_ok, crops_dir, davis_dir

def zip_outputs():
    """Zip the v12 deliverables into /kaggle/working/v17-smoke (kernel output)."""
    zip_path = WORK / "bg_removal_v12_outputs.zip"
    if zip_path.exists():
        zip_path.unlink()
    files = [SMOKE_CKPT, WORK / "demo_v12.mp4"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if f.exists():
                zf.write(f, arcname=f.name)
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(WORK)))
    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")


def real_image_eval(model):
    """Acceptance test: run the model on REAL watermarked comps (no
    ground truth — judged by mask coverage + the compare images): the 3
    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno
    103752677), the key test — v7 removed only 0-20% of its diagonal
    wordmark (frac>0.5 0.0335 at 512px) and v8 fired everywhere instead
    (frac>0.5 0.4040 but mask_mean ~0.47, wordmark still readable). Bar:
    dense frac>0.5 >= 0.10 at 512px AND real mask_mean <= 0.30 AND the
    wordmark visually illegible. Saves input/output/mask/compare per
    image per size to output/real-test/ (kernel output)."""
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
    # Tee all output to the log from here on — a failed run can be
    # diagnosed from the CLI via `kaggle kernels output` without
    # opening the website.
    setup_logging(WORK / "training_log.txt")
    print("device:", DEVICE)
    print(f"Kaggle CPU SMOKE TEST — all outputs go to {WORK}")

    # --- 1. Data (fail-fast if any dataset is missing) ---
    CROPS_OK, CROPS_DIR, DAVIS_DIR = setup_data()

    # --- 2. Logo bank + train/eval split (same as v12) ---
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = random.Random(SEED)
    t0 = time.time()

    crops = []
    if CROPS_OK:
        pngs = sorted(Path(CROPS_DIR).rglob("*.png"))
        random.Random(SEED).shuffle(pngs)
        for p in pngs[:N_LOGODET_CROPS]:
            try:
                crops.append(Image.open(p).convert("RGBA"))
            except OSError:
                continue
        print(f"LogoDet-3K crops (from dataset): {len(crops)}")
    else:
        print("No crops — procedural-only logo bank")

    n_synth = max(N_SYNTH_LOGOS, 1500 - len(crops))
    synth = [random_logo(random.Random(1000 + i)) for i in range(n_synth)]
    bank = crops + synth
    print(f"logo bank: {len(crops)} real + {len(synth)} procedural = {len(bank)}")

    folders = find_frame_folders(DAVIS_DIR)
    print(f"DAVIS videos: {len(folders)}")
    assert len(folders) >= 30, f"Only {len(folders)} DAVIS videos — need >= 30"
    assert len(bank) >= 1000, f"Logo bank too small: {len(bank)}"

    train_folders, eval_folders = folders[:-10], folders[-10:]
    print(f"train videos: {len(train_folders)} | held-out eval videos: {len(eval_folders)}")
    print(f"data prep took {time.time() - t0:.0f}s")

    # --- Load v7 final checkpoint + freeze everything but the head ------
    check_v7_checkpoint()  # Kaggle dataset input, fail-fast
    assert V7_CKPT.exists(), (
        f"SMOKE FAIL: {V7_CKPT} is missing — the smoke run loads the v7 "
        f"final checkpoint (Kaggle dataset zainislamicstudio/checkpoint-v7).")
    print(f"device: {DEVICE} (Kaggle CPU smoke — {STEPS} steps)")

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

    # --- 20 training steps (same loop as v12, no resume) ---
    model.train()
    history = []
    t0 = time.time()
    for step in range(1, STEPS + 1):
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
            print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                  f"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} "
                  f"amp {parts['amp']:.4f} fp {parts['fp']:.4f} "
                  f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                  f"({el:.0f}s, {el / step:.2f}s/step)", flush=True)
        if step % 10 == 0:
            (OUT / "training_curves_smoke.json").write_text(json.dumps(history))
        if step % SAMPLE_EVERY == 0:
            with torch.no_grad():
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = out[1][0, :, 0].detach().cpu().numpy()
            save_contact_sheet(wm, co, mk, OUT / "samples" / f"smoke_step{step}.png")

    train_time = time.time() - t0
    print(f"smoke training done in {train_time / 60:.1f} min ({STEPS} steps)")
    torch.save({"step": STEPS, "model": model.state_dict(),
                "config": {"steps": STEPS, "size": SIZE, "batch": BATCH_SIZE,
                           "lr": LR, "base": BASE, "temp_channels": TEMP_CHANNELS,
                           "seed": SEED,
                           "loss": "v12 detection-head-only from v7 "
                                   "(BCE pos_weight 25 + Dice x2 + amp x1 + FP x1)"}},
               SMOKE_CKPT)
    (OUT / "training_curves_smoke.json").write_text(json.dumps(history))
    print(f"checkpoint saved: {SMOKE_CKPT}")

    # --- Tiny eval: 2 held-out clips (same metrics as v12) ---
    model.eval()
    eval_rng = random.Random(999)
    psnrs, ssims, ious, f1s = [], [], [], []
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
            psnrs.append(p)
            ssims.append(s)
            ious.append(iou)
            f1s.append(f1)
            per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),
                             "mask_iou": round(iou, 3), "mask_f1": round(f1, 3)})
            print(f"clip {i:2d}: PSNR {p:6.2f}  SSIM {s:.3f}  IoU {iou:.3f}  "
                  f"F1 {f1:.3f}", flush=True)
            wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            mk = mask_pred[0, :, 0].cpu().numpy()
            save_contact_sheet(wm, co, mk, OUT / "samples" / f"eval_{i}.png")

    eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),
                    "ssim": round(float(np.mean(ssims)), 3),
                    "mask_iou": round(float(np.mean(ious)), 3),
                    "mask_f1": round(float(np.mean(f1s)), 3)}
    print(f"\nEVAL MEAN ({EVAL_CLIPS} held-out clips): {eval_metrics}")
    (OUT / "eval_results_smoke.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))

    # --- SMOKE_OK marker + summary ---
    smoke_results = {
        "smoke": "OK",
        "davis_dir": str(DAVIS_DIR),
        "davis_videos": len(folders),
        "crops_ok": CROPS_OK,
        "crops_dir": str(CROPS_DIR),
        "logo_bank": len(bank),
        "v7_checkpoint": str(V7_CKPT),
        "v7_step": ck.get("step"),
        "train_steps": STEPS,
        "train_seconds": round(train_time, 1),
        "final_loss_total": history[-1]["total"],
        "eval": eval_metrics,
        "checkpoint": str(SMOKE_CKPT),
    }
    (OUT / "smoke_results.json").write_text(json.dumps(smoke_results, indent=1))
    (WORK / "SMOKE_OK").write_text(
        f"SMOKE_OK\n{json.dumps(smoke_results, indent=1)}\n")
    print("=" * 56)
    print("KAGGLE SMOKE TEST COMPLETE — plumbing verified:")
    print(f"  datasets mounted : DAVIS ({len(folders)} videos), crops "
          f"({len(crops)} real), checkpoint_v7 ({V7_CKPT.stat().st_size / 1e6:.0f} MB)")
    print(f"  checkpoint loaded: v7 step {ck.get('step')}, "
          f"PSNR {V7_BASELINE['psnr']}, IoU {V7_BASELINE['mask_iou']}")
    print(f"  training         : {STEPS}/{STEPS} steps in {train_time:.0f}s, "
          f"final loss {history[-1]['total']:.4f}")
    print(f"  eval             : PSNR {eval_metrics['psnr']:.2f}, "
          f"IoU {eval_metrics['mask_iou']:.3f} ({EVAL_CLIPS} clips)")
    print(f"  marker           : {WORK / 'SMOKE_OK'}")
    print("=" * 56)

if __name__ == "__main__":
    main()
