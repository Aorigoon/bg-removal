"""Kaggle training kernel v3: FRESH run with the fixed architecture.

What v2 taught us (see PHASE1_V1_REPORT.md):
- pos_weight=20 woke the detection head up (mask IoU 0.0 -> 0.135).
- BUT the raw noisy predicted mask fed into the decoder corrupted the
  reconstruction: PSNR 22.07 -> 18.4, output turned desaturated grey blur.
- FIX (mirrored from video/models/video_logo_removal.py): the decoder
  gets a THRESHOLDED (>0.5) + DETACHED mask, so it only trusts confident
  detections and its gradients never reach the detection head.
- v3 trains from scratch (v2's decoder weights learned the corrupted
  behaviour; the architecture change makes them mismatched anyway).
- Losses: pos_weight 10 (less over-prediction than 20), mask weight 0.5
  (detection is learnable now; let reconstruction get its share).
- 3000 steps (~2h on T4). Needs GPU quota (refreshes Sat 21 Nov 05:00 PKT).

Original v1/v2 docstring follows.

Kaggle training kernel: video logo-removal model (Phase 1 v1).

Self-contained (Kaggle script kernels run a single file; this mirrors the
repo modules shared/*.py + video/models/*.py + video/data/*.py + the
training loop in video/train.py — same logic, no repo imports).

Inputs (attached datasets):
  - lyly99/logodet3k    (LogoDet-3K: real logo crops)
  - lennelenne/davis2017 (DAVIS 2017: clean videos)

Data is generated ON THE FLY: every step gets fresh random logo
placements / motions / opacities over random DAVIS clips.

Outputs (in /kaggle/working):
  - checkpoint.pt        model + optimizer state
  - TRAIN_REPORT.json    config, loss history, timing, eval metrics
  - samples/*.png        contact sheets during training

Config is at the top of the file: STEPS / CLIP_LEN / SIZE / BATCH_SIZE.
GPU run: STEPS=200, CLIP_LEN=8, SIZE=256, BATCH_SIZE=2.
CPU fallback: STEPS=20, CLIP_LEN=4, SIZE=128, BATCH_SIZE=1.
"""

import json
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
STEPS = 3000
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
LR = 2e-4
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 10
SAMPLE_EVERY = 50
EVAL_CLIPS = 10
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 200
SEED = 0

INPUT = Path("/kaggle/input")

def find_input_dir(*names):
    """Find an attached dataset dir under /kaggle/input (any layout).

    Notebook kernels mount datasets at /kaggle/input/<slug>/, but script
    kernels pushed via the API mount them at
    /kaggle/input/datasets/<owner>/<slug>/. Check both (fast: only
    directory listings, no recursive walk of dataset contents).
    """
    for name in names:
        p = INPUT / name
        if p.is_dir():
            return p
    ds = INPUT / "datasets"
    if ds.is_dir():
        for owner in ds.iterdir():
            if not owner.is_dir():
                continue
            for name in names:
                p = owner / name
                if p.is_dir():
                    return p
    return INPUT / names[0]

WORK = Path("/kaggle/working")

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


POS_WEIGHT = 10.0  # v2 used 20; 10 reduces the over-prediction seen in v2
MASK_WEIGHT = 0.5  # v2 used 1.0; detection is learnable now, let recon catch up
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

# -------------------------------------------------------------------- main

def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
    report = {"config": {"steps": STEPS, "clip_len": CLIP_LEN, "size": SIZE,
                         "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                         "temp_channels": TEMP_CHANNELS, "seed": SEED,
                         "loss_fix": "pos_weight10 + mask_weight0.5 + thresholded/detached decoder mask (v3 fresh)"},
              "device": device}

    # Data.
    rng = random.Random(SEED)
    t0 = time.time()
    logodet_root = find_input_dir("logodet3k")
    print(f"logodet root: {logodet_root} (exists={logodet_root.exists()})", flush=True)
    crops = load_logodet_crops(logodet_root, N_LOGODET_CROPS, seed=SEED)
    synth = [random_logo(random.Random(1000 + i)) for i in range(N_SYNTH_LOGOS)]
    bank = crops + synth
    davis_root = find_input_dir("davis2017")
    print(f"davis root: {davis_root} (exists={davis_root.exists()})", flush=True)
    folders = find_frame_folders(davis_root)
    print(f"logo bank: {len(crops)} LogoDet-3K crops + {len(synth)} synth = {len(bank)}; "
          f"DAVIS videos: {len(folders)} (prep {time.time() - t0:.0f}s)", flush=True)
    report["logodet_crops"] = len(crops)
    report["synth_logos"] = len(synth)
    report["davis_videos"] = len(folders)

    # Model.
    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M", flush=True)
    report["params_m"] = round(n_params / 1e6, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                                pct_start=0.1)

    samples_dir = WORK / "samples"
    samples_dir.mkdir(exist_ok=True)
    history = []
    model.train()
    t0 = time.time()
    for step in range(1, STEPS + 1):
        batch = {k: v.to(device) for k, v in
                 make_batch(folders, bank, rng, BATCH_SIZE, CLIP_LEN, SIZE).items()}
        out = model.forward_clip(batch["watermarked"])
        loss, parts = compute_losses(out, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append({"step": step, **{k: round(v, 4) for k, v in parts.items()}})
        if step % LOG_EVERY == 0:
            el = time.time() - t0
            print(f"step {step}/{STEPS} total {parts['total']:.4f} mask {parts['mask']:.4f} "
                  f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "
                  f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                  f"({el:.0f}s, {el / step:.2f}s/step)", flush=True)
        if step % SAMPLE_EVERY == 0:
            with torch.no_grad():
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = out[1][0, :, 0].detach().cpu().numpy()
            save_contact_sheet(wm, co, mk, samples_dir / f"step{step}.png")
    train_time = time.time() - t0
    print(f"training done in {train_time / 60:.1f} min", flush=True)
    report["train_seconds"] = round(train_time, 1)
    report["history"] = history

    # Eval on a fixed set of fresh clips.
    model.eval()
    eval_rng = random.Random(999)
    psnrs, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(EVAL_CLIPS):
            batch = {k: v.to(device) for k, v in
                     make_batch(folders, bank, eval_rng, 1, CLIP_LEN, SIZE).items()}
            clean_out, mask_pred, _ = model.forward_clip(batch["watermarked"])
            b, t, c, h, w = clean_out.shape
            psnrs.append(psnr(clean_out.reshape(b * t, c, h, w),
                              batch["clean"].reshape(b * t, c, h, w)))
            iou, f1 = mask_iou_f1(mask_pred, batch["mask"])
            iou3, f13 = mask_iou_f1(mask_pred, batch["mask"], thresh=0.3)
            ious.append(iou)
            f1s.append(f1)
            ious03.append(iou3)
            f1s03.append(f13)
            flicks.append(flicker(clean_out, batch["clean"]))
            if i == 0:
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = mask_pred[0, :, 0].cpu().numpy()
                save_contact_sheet(wm, co, mk, samples_dir / "eval_0.png")
    metrics = {"psnr": round(float(np.mean(psnrs)), 2),
               "mask_iou": round(float(np.mean(ious)), 3),
               "mask_f1": round(float(np.mean(f1s)), 3),
               "mask_iou_03": round(float(np.mean(ious03)), 3),
               "mask_f1_03": round(float(np.mean(f1s03)), 3),
               "flicker": round(float(np.mean(flicks)), 4)}
    print(f"eval ({EVAL_CLIPS} clips): {metrics}", flush=True)
    report["eval"] = metrics

    torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                "config": report["config"]}, WORK / "checkpoint.pt")
    (WORK / "TRAIN_REPORT.json").write_text(json.dumps(report, indent=1))
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
