#!/usr/bin/env python3
"""Video Logo Removal — v6 decoder-only fine-tune (Colab).

Standalone version of the v6 notebook's Phase C: trains ONLY the inpainting
decoder (6000 steps, lr 1e-4, L1 + 2*hole + 0.5*temp + 0.1*VGG-perceptual)
with encoder + ConvGRU + detection head frozen, starting from the v6
Phase B checkpoint /content/checkpoint_v6.pt. The v6 notebook already
includes this phase — this script is for re-runs and the repo record.

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v6) immediately after creation. Never only
/content — v4+v5 were lost that way.

Run in the SAME Colab runtime where the v6 Phase B finished:
    %run v6_train.py
or from a shell:  python v6_train.py

Outputs in /content AND Drive: checkpoint_v6_ft.pt, demo_v6.mp4, output/
(eval JSONs, contact sheets, curves) and bg_removal_v6_outputs.zip.
"""

import json
import math
import random
import shutil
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
STEPS = 6000            # v6: decoder-only fine-tune steps (was 4000)
LR = 1e-4               # v6: lower LR — the decoder is already trained
PERC_WEIGHT = 0.1         # v6 VGG perceptual term (0 if unavailable)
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

V6_CKPT = Path("/content/checkpoint_v6.pt")
V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")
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

# v5 baseline (for the summary comparison):
V5_BASELINE = {"psnr": 21.77, "ssim": 0.741, "mask_iou": 0.246,
               "mask_f1": 0.339, "flicker": 0.0}

# Drive backup (set by mount_drive() at the start of main()).
DRIVE_OUT = None
DRIVE_COPY_FAILED = []


def mount_drive():
    """Mount Google Drive FIRST and fail fast if it is not there.

    Standing rule: never train unmounted. Needs the phone tap (Yes +
    number) on the OAuth prompt.
    """
    global DRIVE_OUT
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive")
    assert root.exists(), (
        "DRIVE MOUNT FAILED: /content/drive/MyDrive does not exist. "
        "Approve the Google Drive OAuth prompt on the phone and re-run. "
        "Training NEVER starts without Drive.")
    DRIVE_OUT = root / "bg-removal-v6"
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
        return torch.sigmoid(self.out_conv(x)), mask, temp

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


def overlay_logo(frames, logo, rng):
    n, fh, fw, _ = frames.shape
    opacity = rng.uniform(0.3, 1.0)
    size_frac = rng.uniform(0.03, 0.15)
    motion = "static" if rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])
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


def generate_clip(clean, bank, rng):
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    for _ in range(1 if rng.random() < 0.7 else 2):
        wm, m = overlay_logo(wm, rng.choice(bank), rng)
        mask = np.maximum(mask, m)
    return wm, clean, (mask > 0.1).astype(np.float32)


def to_tensor(arr):
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)


def make_batch(folders, bank, rng, batch_size, clip_len, size):
    wms, cleans, masks = [], [], []
    for _ in range(batch_size):
        folder = rng.choice(folders)
        files = sorted(folder.glob("*.jpg"))
        start = rng.randint(0, max(0, len(files) - clip_len))
        clean = load_frames(folder, start, clip_len, size)
        wm, cl, mk = generate_clip(clean, bank, rng)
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


POS_WEIGHT = 20.0  # v4: back to v2's value — v3's 10.0 starved detection (IoU 0.047)
MASK_WEIGHT = 1.0  # v4: back to v2's value — v3's 0.5 halved the detection gradient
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
    iou = (inter / ((p + t) > 0).float().sum().clamp(min=1)).item()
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


# --- Perceptual loss (v6): VGG16 feature loss, guarded -------------------
# torchvision ships with Colab; the VGG16 weights (~528MB) download once
# from download.pytorch.org. If anything fails, PERC_NET stays None and the
# fine-tune falls back to L1 + hole + temp (same as v5) with a clear warning.
PERC_NET = None
try:
    from torchvision import models as _tv_models
    try:
        _vgg = _tv_models.vgg16(
            weights=_tv_models.VGG16_Weights.IMAGENET1K_V1).features[:16]
    except Exception:
        _vgg = _tv_models.vgg16(pretrained=True).features[:16]
    PERC_NET = _vgg.to(DEVICE).eval()
    for _p in PERC_NET.parameters():
        _p.requires_grad = False
    print("perceptual loss: VGG16 features ready")
except Exception as e:
    print(f"WARNING: perceptual loss unavailable ({e!r}) "
          f"-- fine-tune uses L1-only (v5 recipe)")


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


def setup_data():
    """Reuse /content/data if present (v6 notebook already downloaded it); otherwise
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
    """Zip the v6 deliverables for download + Drive (skips missing files)."""
    zip_path = Path("/content/bg_removal_v6_outputs.zip")
    if zip_path.exists():
        zip_path.unlink()
    files = [V6_FT_CKPT, V6_CKPT, Path("/content/demo_v6.mp4")]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if f.exists():
                zf.write(f, arcname=f.name)
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to("/content")))
    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")
    save_to_drive(zip_path)


def main():
    print("device:", DEVICE)
    mount_drive()  # DRIVE-FIRST: fail fast if Drive is not mounted.

    # --- 1. Data (reuse /content/data from the v6 notebook if present) ---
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


    # --- Load v4 + freeze everything except the decoder -------------------
    restore_from_drive("checkpoint_v6.pt", "/content")
    assert V6_CKPT.exists(), (
        f"FAIL FAST: {V6_CKPT} is missing — v6 fine-tune must start from "
        f"the v6 Phase B checkpoint in the SAME Colab runtime where Phase B "
        f"finished (or its Drive copy). Refusing to train from scratch.")
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU — 4000 steps on CPU will take many hours. "
              "Run this in the v4 Colab runtime (T4) instead.")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(V6_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print(f"loaded v6 Phase B checkpoint: {V6_CKPT} (step {ck.get('step')}, "
          f"v5 baseline PSNR {V5_BASELINE['psnr']}, IoU {V5_BASELINE['mask_iou']})")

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
    restore_from_drive("checkpoint_v6_ft.pt", "/content")
    restore_latest_from_drive("checkpoint_ft_step*.pt", OUT)
    if V6_FT_CKPT.exists():
        ck5 = torch.load(V6_FT_CKPT, map_location=DEVICE)
        if ck5.get("step", 0) >= STEPS:
            model.load_state_dict(ck5["model"])
            train_done = True
            print(f"v6 fine-tune checkpoint already complete ({V6_FT_CKPT}) — skipping to eval")
            curves = OUT / "training_curves_ft.json"
            if curves.exists():
                history = json.loads(curves.read_text())
    if not train_done:
        ckpts = sorted(OUT.glob("checkpoint_ft_step*.pt"))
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
                      f"perc {parts['perc']:.4f} "
                      f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
            if step % 100 == 0:
                (OUT / "training_curves_ft.json").write_text(json.dumps(history))
            if step % SAMPLE_EVERY == 0:
                with torch.no_grad():
                    wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    mk = out[1][0, :, 0].detach().cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"ft_step{step}.png")
            if step % 500 == 0:
                torch.save({"step": step, "model": model.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history}, OUT / f"checkpoint_ft_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_ft_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)

        train_time = time.time() - t0
        print(f"v6 fine-tune done in {train_time / 60:.1f} min")
        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                    "config": {"steps": STEPS, "clip_len": CLIP_LEN, "size": SIZE,
                               "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                               "temp_channels": TEMP_CHANNELS, "seed": SEED,
                               "loss": "v6 decoder-only fine-tune from Phase B (6000 steps, lr 1e-4, "
                                       "frozen encoder/ConvGRU/detection, L1 + 2*hole + 0.5*temp + 0.1*VGG-perc, "
                                       "mask loss weight 0)"}},
                   V6_FT_CKPT)
        (OUT / "training_curves_ft.json").write_text(json.dumps(history))
        save_to_drive(V6_FT_CKPT)
        save_to_drive(OUT / "training_curves_ft.json")
        print(f"checkpoint saved: {V6_FT_CKPT}")

    # --- 3. FULL EVAL on 20 held-out clips (same as v6 notebook) ---
    model.eval()
    eval_rng = random.Random(999)
    psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []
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
            per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),
                             "mask_iou": round(iou, 3), "mask_f1": round(f1, 3),
                             "flicker": round(fl, 4)})
            print(f"clip {i:2d}: PSNR {p:6.2f}  SSIM {s:.3f}  IoU {iou:.3f}  "
                  f"F1 {f1:.3f}  flicker {fl:.4f}", flush=True)
            if i < 5:
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = mask_pred[0, :, 0].cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"eval_{i}.png")

    eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),
                    "ssim": round(float(np.mean(ssims)), 3),
                    "mask_iou": round(float(np.mean(ious)), 3),
                    "mask_f1": round(float(np.mean(f1s)), 3),
                    "mask_iou_03": round(float(np.mean(ious03)), 3),
                    "mask_f1_03": round(float(np.mean(f1s03)), 3),
                    "flicker": round(float(np.mean(flicks)), 4)}
    print(f"\nEVAL MEAN ({EVAL_CLIPS} held-out clips): {eval_metrics}")
    (OUT / "eval_results_v6.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v6.json")
    for _p in sorted((OUT / "samples").glob("eval_*.png")):
        save_to_drive(_p)

    # --- 4. Before/after demo video ---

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

    imageio.mimsave("/content/demo_v6.mp4", demo_frames, fps=8,
                    codec="libx264", quality=8)
    save_to_drive("/content/demo_v6.mp4")
    print(f"demo saved: /content/demo_v6.mp4 "
          f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")

    # --- 5. Results summary — PASS / FAIL against the bar ---

    bar_iou, bar_psnr = 0.3, 25.0
    passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
    train_min = train_time / 60
    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v6 DECODER FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v5: {V5_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v5: {V5_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v5: {V5_BASELINE['mask_iou']}]")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v5: {V5_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v5: {V5_BASELINE['flicker']}]")
    print(f"  v6 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
    print("-" * 56)
    print("  RESULT: " + ("PASS — both bars cleared"
                          if passed else "FAIL — bar not met (see numbers above)"))
    print("=" * 56)
    (OUT / "results_summary_v6.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v5_baseline": V5_BASELINE,
         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
        indent=1))

    # --- 6. Zip everything (also copied to Drive) ---
    save_to_drive(OUT / "results_summary_v6.json")
    zip_outputs()
    print("Done. bg_removal_v6_outputs.zip is in /content AND in Drive "
          "(MyDrive/bg-removal-v6/).")


if __name__ == "__main__":
    main()
