#!/usr/bin/env python3
"""Kaggle GPU kernel: bg-removal v21 — FULL-UNFREEZE fine-tune from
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
"""

import io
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

# GPU (CUDA, torch.cuda). Batches are built on the fly by make_batch
# (no torch DataLoader). The loss is computed on the CUDA device;
# .item() calls force the sync, so printed metrics are real.
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# v19: realistic-blending synthetic watermarks (data-fix module,
# kept from v17 — the generic half of the tiled/diagonal branches
# still uses it when present).
# The kernel push dir SHOULD include realistic_blend.py (from
# data-fix/); if it is absent the v16 generators are used instead —
# training never crashes on a missing import. Interface assumed
# (see data-fix/realistic_blend.py):
#   apply_realistic_watermark(frames, rng, style=None, jpeg=True,
#                             jpeg_quality=None)
#     frames: uint8 [n, h, w, 3] clean frames; rng: stdlib
#     random.Random; style: "diagonal" / "tiled" / "footer" / None.
#     Returns (watermarked uint8 [n, h, w, 3], mask float32 [n, h, w]
#     1.0 where alpha > 0.02, 1px-dilated) — the same contract as
#     v16's overlay_tiled_watermark / overlay_large_diagonal_watermark.
try:
    from realistic_blend import apply_realistic_watermark
    REALISTIC_BLEND = True
except ImportError:
    apply_realistic_watermark = None
    REALISTIC_BLEND = False

# ---------------------------------------------------------------------------
# v19.1: INLINED template_synth (data-fix/template_synth.py, verbatim
# except the two renames noted below) — DO NOT re-add an import.
# WHY: Kaggle `kernels push` uploads ONLY the code file (+ metadata);
# helper .py files in the push dir NEVER reach the kernel. v19 FAILED
# at 10 seconds with ModuleNotFoundError: No module named
# 'template_synth' — the file was in the push dir but never arrived.
# PROOF: the v17 log says "synthetic renderer: v16 generators
# (realistic_blend.py not in push dir)" and the v18 log says the same
# — realistic_blend.py was in both push dirs but never reached the
# kernels; both runs silently used the v16 generators. The generator
# MUST live inside this script. The push dir keeps template_synth.py
# only as a REFERENCE copy — it does not upload.
# Renames (behaviour identical — the validator compares generate() /
# ts_generate_clip() output against the original module exactly):
#   * generate_clip -> ts_generate_clip: this script already defines
#     its own training generate_clip(clean, bank, rng) later, which
#     would rebind the name. Call sites updated below.
#   * _dilate_1px OMITTED: this script already defines _dilate_1px
#     with logic identical to the module's (pad + 3x3 max-filter);
#     the inlined code uses the script's version.
# Imports dropped (already imported above): io, math, random, Path,
# numpy, PIL.Image. ImageFilter was imported by the module but never
# used. HERE / TEMPLATES_DIR kept verbatim (load_template is only
# ever called with explicit paths by setup_templates()).
# ---------------------------------------------------------------------------


HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = HERE / "templates"

# Opacity range for the pasted watermark: MEAN alpha over the
# watermark's positive pixels (not the peak — the peak is one bright
# pixel and scaling by it underdoses thin text). The mean is what the
# eye sees; 0.12-0.22 gives mean|Δ| ~10-20/255 over the dilated mask
# on typical photos (the real range from the blend validation).
OPACITY_RANGE = (0.12, 0.22)
# JPEG quality range for the recompression step.
JPEG_RANGE = (75, 90)


class Template:
    """One extracted watermark template."""

    def __init__(self, name, alpha, meta):
        self.name = name
        self.alpha = alpha  # float32 [h, w] in [0, 1], real opacity
        self.meta = meta
        self.is_sprite = meta.get("style", "").startswith("/b/")
        self.footer = meta.get("footer")  # None or {color, height_frac}
        self.peak = float(alpha.max()) if alpha.size else 0.0

    @property
    def size(self):
        h, w = self.alpha.shape
        return (w, h)


def load_template(name):
    """Load a template by name (e.g. 'dreamstime_b') or by path."""
    import json
    p = Path(name)
    if p.suffix == ".png" and p.exists():
        png = p
        meta_p = p.with_suffix(".json")
    else:
        png = TEMPLATES_DIR / f"{name}_template.png"
        meta_p = TEMPLATES_DIR / f"{name}_template.json"
    if not png.exists():
        raise FileNotFoundError(f"template not found: {png}")
    rgba = np.array(Image.open(png).convert("RGBA"))
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return Template(png.stem.replace("_template", ""), alpha, meta)


# NOTE (v19.1): the module's _dilate_1px is OMITTED here — this
# script already defines _dilate_1px with identical logic
# (pad + 3x3 max-filter); the inlined code uses that one.


def _randint(rng, low, high):
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high))
    return int(rng.randint(low, high))


def _uniform(rng, low, high):
    if hasattr(rng, "uniform"):
        return float(rng.uniform(low, high))
    return float(rng.uniform(low, high))


def jpeg_recompress(frame, quality):
    """JPEG-recompress one uint8 [h, w, 3] frame (same as realistic_blend)."""
    buf = io.BytesIO()
    Image.fromarray(frame, "RGB").save(buf, format="JPEG",
                                       quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        return np.array(im.convert("RGB"))


def _place_sprite(alpha, rgb, frame_w, frame_h, rng):
    """Place a sprite template (dreamstime_b) on a frame-sized layer.

    The real /b/ wordmark is centred, spans ~40-60% of the frame
    width, and sits at ~-14 deg. Randomize: scale (0.8-1.3x of the
    natural size), rotation (±8 deg), centre jitter (±10% of frame).
    Returns (layer_alpha [h, w], layer_rgb [h, w, 3]).
    """
    sh, sw = alpha.shape
    # Natural scale: the sprite was built at 800px frame width.
    natural = frame_w / 800.0
    scale = natural * _uniform(rng, 0.8, 1.3)
    nw, nh = max(8, int(round(sw * scale))), max(8, int(round(sh * scale)))
    sprite = Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8))
    sprite = sprite.resize((nw, nh), Image.LANCZOS)
    angle = _uniform(rng, -8.0, 8.0)
    if abs(angle) > 0.5:
        sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC,
                               fillcolor=0)
    sa = np.asarray(sprite, dtype=np.float32) / 255.0
    # Renormalize the peak (rotation + resize soften it).
    if sa.max() > 0:
        sa = sa / sa.max() * alpha.max()
    sh2, sw2 = sa.shape
    # Centre + jitter.
    cx = frame_w // 2 + _randint(rng, -frame_w // 10, frame_w // 10)
    cy = frame_h // 2 + _randint(rng, -frame_h // 10, frame_h // 10)
    x0, y0 = cx - sw2 // 2, cy - sh2 // 2
    layer = np.zeros((frame_h, frame_w), dtype=np.float32)
    # Paste with clipping.
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(sw2, frame_w - x0), min(sh2, frame_h - y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    if sx1 > sx0 and sy1 > sy0:
        layer[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = np.maximum(
            layer[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)],
            sa[sy0:sy1, sx0:sx1])
    return layer


def _place_full_frame(alpha, frame_w, frame_h, rng, footer_frac):
    """Place a full-frame tiled template on a frame-sized layer.

    Resize to the frame; roll the tiled body by a random offset (tile
    phase varies per comp) while keeping the footer fixed at the
    bottom. Returns (layer_alpha [h, w], footer_mask [h, w]).
    """
    im = Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8))
    im = im.resize((frame_w, frame_h), Image.LANCZOS)
    layer = np.asarray(im, dtype=np.float32) / 255.0
    if layer.max() > 0:
        layer = layer / layer.max() * alpha.max()
    footer_h = int(round(frame_h * footer_frac)) if footer_frac else 0
    footer_mask = np.zeros((frame_h, frame_w), dtype=np.float32)
    if footer_h > 0:
        footer_mask[frame_h - footer_h:, :] = 1.0
        # Roll only the body (above the footer); the footer stays put.
        body = layer[:frame_h - footer_h, :]
        dx = _randint(rng, 0, frame_w)
        dy = _randint(rng, 0, max(1, frame_h - footer_h))
        body = np.roll(body, shift=(dy, dx), axis=(0, 1))
        layer[:frame_h - footer_h, :] = body
    else:
        dx = _randint(rng, 0, frame_w)
        dy = _randint(rng, 0, frame_h)
        layer = np.roll(layer, shift=(dy, dx), axis=(0, 1))
    return layer, footer_mask


def _composite(clean, layer_alpha, opacity_scale, footer_mask=None,
               footer_color=None):
    """Alpha-composite the (white) watermark layer on the clean image.

    clean: uint8 [h, w, 3]. layer_alpha: float32 [h, w] (template
    alpha, already at real opacity). opacity_scale: multiply the
    alpha to hit the sampled target peak. footer_mask/color: if set,
    paint the solid footer bar first (opaque, it replaces the photo).
    Returns uint8 [h, w, 3].
    """
    img = clean.astype(np.float32)
    if footer_mask is not None and footer_color is not None:
        fm = footer_mask[..., None]
        fc = np.asarray(footer_color, dtype=np.float32)
        img = img * (1 - fm) + fc * fm
    a = np.clip(layer_alpha * opacity_scale, 0.0, 0.6)[..., None]
    # Watermark colour is white (all templates are white text).
    out = img * (1 - a) + 255.0 * a
    return np.clip(out, 0, 255).astype(np.uint8)


def generate(clean_image, template, rng, opacity=None, jpeg=True,
             jpeg_quality=None):
    """Paste a real watermark template on one clean image.

    Args:
        clean_image: uint8 [h, w, 3] clean photo.
        template: Template (from load_template) or a template name.
        rng: random.Random (or numpy RandomState / Generator).
        opacity: target peak alpha; None samples U(0.10, 0.35).
        jpeg: JPEG-recompress after compositing (default True).
        jpeg_quality: fixed quality; None samples 75-90.

    Returns:
        (watermarked uint8 [h, w, 3], mask float32 [h, w]) where mask
        is 1.0 on the (1px-dilated) watermark pixels (alpha > 0.02,
        including the footer bar region), else 0.0.
    """
    if isinstance(template, str):
        template = load_template(template)
    clean = np.asarray(clean_image)
    fh, fw = clean.shape[:2]
    if opacity is None:
        opacity = _uniform(rng, *OPACITY_RANGE)
    footer_frac = 0.0
    footer_color = None
    if template.footer:
        footer_frac = float(template.footer.get("height_frac", 0.0))
        footer_color = template.footer.get("color")
    if template.is_sprite:
        layer = _place_sprite(template.alpha, None, fw, fh, rng)
        footer_mask = None
        body = layer
    else:
        layer, footer_mask = _place_full_frame(
            template.alpha, fw, fh, rng, footer_frac)
        footer_h = int(round(fh * footer_frac)) if footer_frac else 0
        body = layer[:fh - footer_h, :] if footer_h else layer
    # Scale the BODY (tiled text / wordmark) so its mean alpha over
    # positive pixels hits the sampled target. The FOOTER TEXT is left
    # at its template alpha (it is opaque white text on a solid bar in
    # the real comps — it must not be dimmed with the body).
    pos = body > 0.02
    body_mean = float(body[pos].mean()) if pos.any() else 0.0
    scale = opacity / max(body_mean, 1e-6)
    layer = layer.copy()
    if template.is_sprite:
        layer = np.clip(layer * scale, 0, 0.6)
    else:
        footer_h = int(round(fh * footer_frac)) if footer_frac else 0
        if footer_h:
            layer[:fh - footer_h, :] = np.clip(
                layer[:fh - footer_h, :] * scale, 0, 0.6)
        else:
            layer = np.clip(layer * scale, 0, 0.6)
    wm = _composite(clean, layer, 1.0, footer_mask, footer_color)
    if jpeg:
        q = jpeg_quality if jpeg_quality is not None else _randint(rng, *JPEG_RANGE)
        wm = jpeg_recompress(wm, q)
    mask = _dilate_1px((layer > 0.02).astype(np.float32))
    if footer_mask is not None:
        mask = np.maximum(mask, footer_mask)
    return wm, mask.astype(np.float32)


def ts_generate_clip(frames, template, rng, opacity=None, jpeg=True,
                  jpeg_quality=None):
    """Paste ONE static template watermark on every frame of a clip.

    Same watermark (same placement/opacity) for all frames — real
    watermarks do not move. Returns (watermarked uint8 [n, h, w, 3],
    mask float32 [n, h, w]).
    """
    if isinstance(template, str):
        template = load_template(template)
    frames = np.asarray(frames)
    n, fh, fw, _ = frames.shape
    if opacity is None:
        opacity = _uniform(rng, *OPACITY_RANGE)
    footer_frac = 0.0
    footer_color = None
    if template.footer:
        footer_frac = float(template.footer.get("height_frac", 0.0))
        footer_color = template.footer.get("color")
    if template.is_sprite:
        layer = _place_sprite(template.alpha, None, fw, fh, rng)
        footer_mask = None
        body = layer
    else:
        layer, footer_mask = _place_full_frame(
            template.alpha, fw, fh, rng, footer_frac)
        footer_h = int(round(fh * footer_frac)) if footer_frac else 0
        body = layer[:fh - footer_h, :] if footer_h else layer
    pos = body > 0.02
    body_mean = float(body[pos].mean()) if pos.any() else 0.0
    scale = opacity / max(body_mean, 1e-6)
    layer = layer.copy()
    if template.is_sprite:
        layer = np.clip(layer * scale, 0, 0.6)
    else:
        footer_h = int(round(fh * footer_frac)) if footer_frac else 0
        if footer_h:
            layer[:fh - footer_h, :] = np.clip(
                layer[:fh - footer_h, :] * scale, 0, 0.6)
        else:
            layer = np.clip(layer * scale, 0, 0.6)
    mask = _dilate_1px((layer > 0.02).astype(np.float32))
    if footer_mask is not None:
        mask = np.maximum(mask, footer_mask)
    q = jpeg_quality if jpeg_quality is not None else _randint(rng, *JPEG_RANGE)
    out = []
    for t in range(n):
        wm = _composite(frames[t], layer, 1.0, footer_mask, footer_color)
        if jpeg:
            wm = jpeg_recompress(wm, q)
        out.append(wm)
    masks = np.repeat(mask[None], n, axis=0)
    return np.stack(out), masks.astype(np.float32)

# --- end of inlined template_synth (v19.1) ---

# v19: REAL watermark templates — filled by setup_templates() at
# startup from the mounted Kaggle dataset
# zainislamicstudio/watermark-templates. Keys: "dreamstime_b" (big
# diagonal wordmark), "dreamstime_z" (tiled), "depositphotos"
# (tiled). Values are Template objects (inlined template_synth, v19.1).
TEMPLATES = {}
TEMPLATE_FILES = {"dreamstime_b": "dreamstime_b_template.png",
                  "dreamstime_z": "dreamstime_z_template.png",
                  "depositphotos": "depositphotos_template.png"}

# ---------------------------------------------------------------- config
STEPS = 6000            # v21: full-unfreeze fine-tune steps from v19 (same count as v15/v16/v17/v18/v19/v20)
LR_BACKBONE = 5e-5        # v21: encoder + ConvGRU + decoder LR (kept from v15/v16/v17/v18/v19/v20 — 5e-5 lets the backbone adapt; head keeps 5e-5)
LR_HEAD = 5e-5            # v21: detection-head LR (same as v15/v16/v17/v18/v19/v20 / v9-v12 head LR)
PERC_WEIGHT = 0.1         # v6 VGG perceptual term (0 if unavailable)
CLIP_LEN = 8            # same as v4
SIZE = 256              # v21 TRAIN + EVAL size (kept from v19 — training and eval stay at 256 so the numbers compare with v19; see TRAIN_SIZES)
TRAIN_SIZES = (256,)    # v21: 256px ONLY — multi-scale backfired TWICE (v18 over-fired at both sizes with loose-mask data; v20 collapsed the 512 dense coverage to 0.0658, worse than v19's 0.1579). One entry: every batch is 256px.
BATCH_SIZE = 2          # same as v4
BASE = 64               # same as v4 (must match the v4 checkpoint)
TEMP_CHANNELS = 256     # same as v4 (must match the v4 checkpoint)
LOG_EVERY = 50
SAMPLE_EVERY = 250
CKPT_EVERY = 1500        # v21 (kept from v15/v16/v17/v18/v19/v20): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v21 dir is the kernel output)
REAL_BATCH_FRAC = 0.30   # v21: real-watermark clips are BACK — from the v3 TIGHT-mask pool (250 images, mask-loss-only, same path as v17: 30% of batches carry ONE real clip). The v1 loose-mask clips were the proven broad-firing source (v17/v18: the model learned "watermark = broad band" and over-fired, real mask_mean 0.58 in v18) — v3's masks are template phase-aligned to each image's actual watermark, so the head learns the letters, not a band. The 58 no_template_loose images are EXCLUDED by the v3 loader. The v1 dataset is still loaded for the diagnostic eval (c).
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

# Kaggle paths: NO Drive — everything lives in /kaggle/working/v21 (the
# kernel's output directory, downloadable when the run finishes). No
# permission taps, no mounts — the kernel runs unattended overnight.
WORK = Path("/kaggle/working/v21")
WORK.mkdir(parents=True, exist_ok=True)
# v7 checkpoint (LAST-RESORT base): Kaggle input dataset
# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if BOTH the
# v19 and v17 checkpoints are missing. No Drive link, no download.
V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")
# v19 source checkpoint (preferred base): Kaggle input dataset
# zainislamicstudio/checkpoint-v19. Resolved at runtime via
# find_input_file (nested mount); v17 is the fallback, then v7.
# Fail fast if NONE exists.
V19_SRC_CKPT = Path("/kaggle/input/checkpoint-v19/checkpoint_v19.pt")
# v17 source checkpoint (fallback base): Kaggle input dataset
# zainislamicstudio/checkpoint-v17.
V17_SRC_CKPT = Path("/kaggle/input/checkpoint-v17/checkpoint_v17.pt")
V21_CKPT = WORK / "checkpoint_v21.pt"  # v21 OUTPUT
DATA = Path("/kaggle/input")  # DAVIS lives in DATA / "davis2017"
OUT = WORK / "output"
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = torch.device("cuda")  # Kaggle GPU kernel — CUDA (torch.cuda)
assert torch.cuda.is_available(), "CUDA not available — this is a GPU kernel"

# v21 FULL UNFREEZE: no frozen parameters (kept from v13-v20).
# v8/v11/v12 trained ONLY the detection head (0.47M params) and Dice
# stuck ~0.93-1.0 with IoU 0.06-0.09 — the frozen encoder features
# cannot separate watermark from texture, so no head-only training
# can fix the overlap. All 22.33M params train, with differential
# LRs (backbone 5e-5, head 5e-5) so the v19 features adapt properly
# while the head keeps its proven 5e-5.
HEAD_PREFIXES = ("detect",)  # these modules get LR_HEAD; the rest get LR_BACKBONE

# DAVIS comes from the Kaggle input dataset lennelenne/davis2017
# (/kaggle/input/davis2017 — extracted frames, DAVIS/JPEGImages/480p/)
# — no download. Crops come from zainislamicstudio/logodet3k-crops
# (see setup_data: loose PNGs, or a zip).
# NO download fallback in v17: setup_data fails fast if DAVIS did not mount (the v17 smoke test proved the mount works). DAVIS_URL/DAVIS_BYTES below are unused, kept for reference.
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
# v15 baseline (Colab T4, FULL UNFREEZE — FAILED the full bar but
# SYNTHETIC SOLVED): PSNR 40.14, IoU 0.533, dense frac>0.5 0.0042.
V15_BASELINE = {"psnr": 40.14, "mask_iou": 0.533}
V15_DENSE_FRAC = 0.0042
# v16 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED the
# full bar): PSNR 43.54, IoU 0.663 (best synthetic yet), dense
# frac>0.5 0.0013 (WORSE than v15's 0.0042), real mask_mean 0.0144.
# v16's large-diagonal augmentation improved synthetic IoU again but
# did NOT transfer to the real wordmark — synthetic variety is not
# closing the real gap. v17 fixes the DATA instead. Only PSNR / IoU /
# dense are recorded for v16 (SSIM and F1 were not reported).
V16_BASELINE = {"psnr": 43.54, "mask_iou": 0.663}
V16_DENSE_FRAC = 0.0013
V16_REAL_MEAN = 0.0144
# v17 baseline (Kaggle GPU, FULL UNFREEZE + DATA FIX — FAILED the
# full bar): PSNR 39.95, IoU 0.433, dense frac>0.5 0.0152, real
# mask_mean 0.3224. The diagnostic real-mask eval scored IoU 0.626
# on 30 held-out real images — the model CAN find real watermarks.
# v18 baseline (Kaggle GPU, FULL UNFREEZE + MULTI-SCALE, base v17 —
# FAILED the full bar, WORSE than v17 on the real tests): PSNR
# 41.53, IoU 0.589, dense frac>0.5 0.0021, real mask_mean 0.5834.
# Multi-scale BACKFIRED: Shutterstock images now over-fire at BOTH
# sizes (mask_mean 0.78-0.84 at 512) while the big diagonal
# Dreamstime wordmark is still ~zero. Both errors at once — the
# loose-band masks taught "watermark = broad area", not the letters.
# v19 drops the real clips and trains on REAL template appearance
# with tight masks instead.
V17_BASELINE = {"psnr": 39.95, "mask_iou": 0.433}
V17_DENSE_FRAC = 0.0152
V17_REAL_MEAN = 0.3224
V18_BASELINE = {"psnr": 41.53, "mask_iou": 0.589}
V18_DENSE_FRAC = 0.0021
V18_REAL_MEAN = 0.5834
# v19 baseline (Kaggle GPU, FULL UNFREEZE + REAL template-synthetic
# data, base v17 — FAILED the full bar): PSNR 38.78, IoU 0.447,
# dense letter coverage @512 0.1579 (bar 0.50), @256 0.4748 (nearly
# at bar), real mask_mean 0.2653 (PASS — first pass since v15).
# The template data WORKS at the training size (256) but does not
# generalize to 512 — a SCALE gap.
V19_BASELINE = {"psnr": 38.78, "mask_iou": 0.447}
V19_DENSE_FRAC = 0.029
V19_DENSE_COV512 = 0.1579
V19_DENSE_COV256 = 0.4748
V19_REAL_MEAN = 0.2653
# v20 baseline (Kaggle GPU, FULL UNFREEZE + MULTI-SCALE, base v19 —
# FAILED the full bar, WORSE than v19 on the real test): PSNR
# 40.40, IoU 0.498, dense letter coverage @512 0.0658 (bar 0.50),
# @256 0.4694, real mask_mean 0.191 (PASS). Multi-scale backfired
# a SECOND time (v18 + v20): 512px training collapses the dense
# coverage instead of fixing it. v21 returns to 256px ONLY and
# trains on the real images with v3 TIGHT masks instead.
V20_BASELINE = {"psnr": 40.40, "mask_iou": 0.498}
V20_DENSE_FRAC = 0.012
V20_DENSE_COV512 = 0.0658
V20_DENSE_COV256 = 0.4694
V20_REAL_MEAN = 0.191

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
    # only 0-20% of it; v8 fired everywhere instead. v21 bar (kept from v19): LETTER
    # COVERAGE >= 0.50 at 512px (vs the v2 tight mask) AND real
    # mask_mean <= 0.30. The old frac>0.5 >= 0.10 bar is RETIRED — with
    # tight masks the model firing correctly on the letters gives frac
    # ~0.01-0.02, so frac is reported but not gated.
    ("dense",
     "https://thumbs.dreamstime.com/b/aerial-view-lago-antorno-dolomites-lake-mountain-landscape-alps-peak-misurina-cortina-di-ampezzo-italy-reflected-103752677.jpg"),
]
REAL_SIZES = (256, 512)
REAL_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

# Kaggle: no Drive — /kaggle/working/v21 IS the output. The save/restore
# helpers below are no-ops / local-only so the shared training, eval and
# demo code runs unchanged.
DRIVE_OUT = WORK  # alias kept so shared code still works
DRIVE_COPY_FAILED = []


def save_to_drive(local_path):
    """No-op on Kaggle: files already live in /kaggle/working/v21."""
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
    download). v11/v12 discovery: resolve the real mount location first — v10 showed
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

def overlay_watermark_synth(frames, rng, style):
    """Synthetic watermark overlay for v21: 50% of samples use a REAL
    watermark template (exact real appearance + tight mask — the
    template's own alpha), 50% use the existing generic renderer
    (realistic_blend when present, else the v16 generators). Tiled
    templates: dreamstime_z / depositphotos (random); diagonal
    template: dreamstime_b (the big wordmark — the dense-test style).
    The template branches are REQUIRED: TEMPLATES is filled by
    setup_templates() at startup (fail fast if any template file is
    missing), so a missing template is a failed launch, not a silent
    generic-only run. style: "tiled" or "diagonal". The realistic
    module's "footer" style exists but is NOT used — v21 keeps v19's
    mix exactly (25% tiled / 25% large-diagonal)."""
    if style == "tiled":
        if rng.random() < 0.5:
            tpl = TEMPLATES[rng.choice(("dreamstime_z", "depositphotos"))]
            return ts_generate_clip(frames, tpl, rng)
    else:  # diagonal
        if rng.random() < 0.5:
            return ts_generate_clip(frames, TEMPLATES["dreamstime_b"], rng)
    if REALISTIC_BLEND:
        return apply_realistic_watermark(frames, rng, style=style)
    if style == "tiled":
        return overlay_tiled_watermark(frames, rng)
    return overlay_large_diagonal_watermark(frames, rng)


def generate_clip(clean, bank, rng, static=False):
    # v21 mix (kept from v16/v17/v18/v19/v20): 25% tiled + 25% LARGE DIAGONAL
    # wordmark (the two halves of the 50% watermark share — half the
    # batches get the small tiled repeats, half get ONE big diagonal
    # wordmark like the real Dreamstime/Shutterstock comps) / 20%
    # pasted logos only, 30% CLEAN frames as hard negatives (mask
    # all zeros — v7's mask fired >0.5 falsely in sky/texture, so
    # the head must learn "no watermark here"). No "both" case: the
    # watermark (tiled or large-diagonal, faint to visible) is the
    # target the detection head must learn. The watermark rendering
    # goes through overlay_watermark_synth: 50% REAL template
    # (dreamstime_z / depositphotos tiled, dreamstime_b diagonal),
    # 50% generic renderer (realistic blending when the data-fix
    # module is present, else the v16 generators).
    # Real-watermark clips are drawn by make_batch in v21 (REAL_BATCH_FRAC
    # 0.30, v3 TIGHT-mask pool) — generate_clip only makes SYNTHETIC clips.
    # static=True forces pasted logos to stay still (tiled
    # watermarks are always static) — used with static clips so
    # detection must work from appearance alone.
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    mode = rng.random()
    if mode < 0.25:
        wm, m = overlay_watermark_synth(wm, rng, "tiled")
        mask = np.maximum(mask, m)
    elif mode < 0.5:
        wm, m = overlay_watermark_synth(wm, rng, "diagonal")
        mask = np.maximum(mask, m)
    elif mode < 0.7:
        for _ in range(1 if rng.random() < 0.7 else 2):
            wm, m = overlay_logo(wm, rng.choice(bank), rng, static=static)
            mask = np.maximum(mask, m)
    # else: clean hard negative — wm stays clean, mask stays all zeros.
    return wm, clean, (mask > 0.1).astype(np.float32)


def to_tensor(arr):
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)


def make_batch(folders, bank, rng, batch_size, clip_len, size, static=False,
               real_train=None):
    """Build a batch. v21: REAL_BATCH_FRAC is 0.30 — 30% of batches
    carry ONE real-watermark clip from the v3 TIGHT-mask pool (250
    images; the 58 loose-mask entries are excluded by the loader —
    loose masks are the proven broad-firing source, v17/v18). The
    batch dict carries a "real" key (1.0 for the real clip) and
    v21_losses gates the recon terms off for real clips (no clean
    target exists for a real comp — mask loss only). The model ALSO
    sees REAL watermarks through the template-synthetic data (exact
    appearance + tight masks). Eval/demo call this with
    real_train=None, so eval stays purely synthetic, same as
    v13-v20."""
    wms, cleans, masks, reals = [], [], [], []
    n_real = 1 if (real_train and rng.random() < REAL_BATCH_FRAC) else 0
    real_slots = {rng.randrange(batch_size)} if n_real else set()
    for i in range(batch_size):
        if i in real_slots:
            wm, cl, mk = real_clip(real_train, rng, clip_len, size)
            reals.append(1.0)
        else:
            folder = rng.choice(folders)
            files = sorted(folder.glob("*.jpg"))
            start = rng.randint(0, max(0, len(files) - clip_len))
            clean = load_frames(folder, start, clip_len, size)
            if static and clip_len > 1:
                # v7 STATIC clip: one frame repeated — no motion cues at all.
                clean = np.repeat(clean[:1], clip_len, axis=0)
            wm, cl, mk = generate_clip(clean, bank, rng, static=static)
            reals.append(0.0)
        wms.append(to_tensor(wm))
        cleans.append(to_tensor(cl))
        masks.append(torch.from_numpy(mk).unsqueeze(1))
    return {"watermarked": torch.stack(wms), "clean": torch.stack(cleans),
            "mask": torch.stack(masks),
            "real": torch.tensor(reals, dtype=torch.float32)}

def real_clip(real_train, rng, clip_len, size):
    """One clip from a HAND-LABELED real watermarked photo: the image
    IS the watermarked input and the hand-drawn mask IS the target.
    Real comps are still images, so the frame is repeated (static
    clip) when clip_len > 1. There is NO clean target for a real
    watermarked photo — the clean slot is the watermarked image
    itself (placeholder); v21_losses gates the recon terms off for
    real clips, so it is never used. Returns (wm, clean, mask) like
    generate_clip."""
    img, mk = rng.choice(real_train)  # (uint8 [S,S,3], float32 [S,S])
    wm = np.repeat(img[None], clip_len, axis=0)
    mask = np.repeat(mk[None], clip_len, axis=0)
    return wm, wm.copy(), (mask > 0.1).astype(np.float32)


def load_real_watermark_dataset(real_dir, size):
    """Load the hand-labeled real-watermark dataset (data-fix):
    manifest.json + images/<id>.jpg + masks/<id>.png (binary 0/255,
    same size as the image). Manifest entries carry id, source,
    width, height, mask_frac, split ("train"/"eval") and
    proposal_confidence. Returns (train, eval) — lists of
    (image_uint8 [size,size,3], mask_float32 [size,size]) resized to
    SIZE (image LANCZOS, mask NEAREST to keep it binary). Eval is
    the 30-image holdout, NEVER trained on. Fail fast on a
    missing/empty manifest or any missing file."""
    real_dir = Path(real_dir)
    manifest = json.loads((real_dir / "manifest.json").read_text())
    assert manifest, "FAIL FAST: real-watermark manifest.json is empty"
    train, ev = [], []
    for m in manifest:
        img_p = real_dir / "images" / f"{m['id']}.jpg"
        mask_p = real_dir / "masks" / f"{m['id']}.png"
        assert img_p.is_file(), f"FAIL FAST: real image missing: {img_p}"
        assert mask_p.is_file(), f"FAIL FAST: real mask missing: {mask_p}"
        img = np.asarray(Image.open(img_p).convert("RGB").resize(
            (size, size), Image.LANCZOS), dtype=np.uint8)
        mk = np.asarray(Image.open(mask_p).convert("L").resize(
            (size, size), Image.NEAREST), dtype=np.float32) / 255.0
        (ev if m.get("split") == "eval" else train).append(
            (img, (mk > 0.5).astype(np.float32)))
    assert train, ("FAIL FAST: real-watermark dataset has no "
                   "train-split samples")
    assert len(train) >= 20, ("FAIL FAST: real-watermark dataset has "
                              f"only {len(train)} train samples (need >= 20)")
    assert len(ev) == 30, ("FAIL FAST: real-watermark dataset has "
                           f"{len(ev)} eval samples (the spec is exactly 30 "
                           "held-out images)")
    print(f"real-watermark dataset: {len(train)} train + {len(ev)} "
          f"held-out eval samples")
    return train, ev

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
MASK_WEIGHT = 1.0  # kept for compute_losses; v13_losses does not use it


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


def v21_losses(out, batch):
    """v21 losses: v19's loss terms UNCHANGED (mask: BCE pos_weight 25 +
    Dice x2 + amp x1 + FP x1; recon:
    L1 + 2x hole + 0.5x temporal) PLUS real-sample handling (ACTIVE
    in v21 — REAL_BATCH_FRAC is 0.30, so 30% of batches carry one
    real clip from the v3 tight pool): real clips (batch["real"] ==
    1) contribute ONLY the mask loss — no clean target exists for a
    real watermarked photo, so the recon terms are computed over
    SYNTHETIC clips only (real == 0). The mask loss runs on ALL
    clips. In v21 the detection head learns real watermarks from the
    v3 tight-mask real clips AND the template-synthetic data (exact
    appearance + tight masks). dice_pos / iou_pos (kept from
    v14-v20) are Dice/IoU over POSITIVE clips only. None when a
    batch has no positive clip; the log prints "n/a" then and the
    history stores null.
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    real = batch.get("real")
    if real is None:
        # Defensive: make_batch always carries "real", but an external
        # caller may not — treat as all-synthetic.
        real = torch.zeros(clean.size(0), device=clean.device)
    synth = real < 0.5  # [B] — True where the clip is synthetic
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    amp = (((1 - mask_pred) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    fp = ((mask_pred ** 2) * (1 - mask)).sum() / (1 - mask).sum().clamp(min=1)
    mask_total = bce + DICE_WEIGHT * dice + AMP_WEIGHT * amp + FP_WEIGHT * fp
    # Recon terms over SYNTHETIC clips only — real clips have no
    # clean target (their "clean" slot is the watermarked image
    # itself, a placeholder). If a batch has no synthetic clip (can
    # only happen with batch size 1 + a real draw), recon is 0.
    if bool(synth.any()):
        co_s, cl_s, mk_s = clean_out[synth], clean[synth], mask[synth]
        l1 = F.l1_loss(co_s, cl_s)
        # Hole loss normalised by mask area (mean over masked pixels
        # only); averaging over the whole frame dilutes it ~100x.
        hole = (F.l1_loss(co_s, cl_s, reduction="none") * mk_s).sum() / mk_s.sum().clamp(min=1)
        temp = (F.l1_loss(co_s[:, 1:] - co_s[:, :-1],
                          cl_s[:, 1:] - cl_s[:, :-1]) if co_s.size(1) > 1
                else co_s.sum() * 0.0)
    else:
        l1 = hole = temp = clean_out.sum() * 0.0
    total = mask_total + (l1 + 2.0 * hole) + 0.5 * temp
    # v21 (kept from v14-v20) MONITOR FIX: positive-only Dice/IoU.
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
                   "real_frac": float(real.mean()),
                   "mask_max": mask_pred.max().item()}


def setup_data():
    """Kaggle inputs, ALL resolved via recursive discovery (v11/v12
    pattern — v9/v10 failed because datasets did not mount at their
    documented slugs; the v17 smoke test verified the nested layout
    /kaggle/input/datasets/<owner>/<slug>/). FAIL FAST if ANY dataset
    is missing — no DAVIS download fallback, no procedural-crops
    fallback: a missing dataset is a failed launch, not a workaround.
    Returns (crops_ok, crops_dir, davis_dir, real_dir, real_v3_dir)."""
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
                "FAIL FAST: DAVIS zip extracted but no frames found — "
                "see the /kaggle/input tree above.")
            print(f"DAVIS ready: {n} frames extracted to {davis_dir}")
        else:
            raise AssertionError(
                "FAIL FAST: DAVIS dataset did not mount — no frames and "
                "no zip under /kaggle/input (see the tree above). Check "
                "the kernel's dataset_sources (lennelenne/davis2017). "
                "No download fallback in v17 by design.")

    # Crops: resolve the mount the same way (loose PNGs, or a zip).
    # Fail fast if fewer than 100 PNGs — the logo bank needs real
    # crops (v17 does not fall back to procedural-only logos).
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
        "FAIL FAST: logodet3k-crops did not mount — no zip and fewer "
        "than 100 loose PNGs under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/logodet3k-crops). No procedural fallback "
        "in v17 by design.")
    print(f"CROPS_OK = {crops_ok}")

    # v21: hand-labeled real-watermark dataset v1 (manifest.json
    # + images/ + masks/). Fail fast — the diagnostic real-mask eval
    # (c) needs the 30 held-out images and the dense-GT centroid
    # needs the v1 dense mask; without this dataset there is no v21
    # diagnostic. (The v1 train split is loaded but NOT trained on
    # in v21 — the v3 dataset is the training pool.)
    real_in = find_input_dir("real-watermark-dataset")
    assert real_in is not None and (real_in / "manifest.json").is_file(), (
        "FAIL FAST: real-watermark-dataset did not mount — no "
        "manifest.json under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/real-watermark-dataset).")
    print(f"real-watermark dataset resolved: {real_in}")

    # v21: the v3 TIGHT-mask real-watermark dataset (manifest.json
    # + images/ + masks/) — the TRAINING pool. 308 train images;
    # the loader keeps only the 250 tight-mask entries (method
    # template_phase_aligned / template_hand_placed /
    # hand_placed_estimated) and asserts the pool size. Fail fast —
    # without this dataset there is no v21 real-clip training.
    real_v3_in = find_input_dir("real-watermark-dataset-v3")
    assert real_v3_in is not None and (real_v3_in / "manifest.json").is_file(), (
        "FAIL FAST: real-watermark-dataset-v3 did not mount — no "
        "manifest.json under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/real-watermark-dataset-v3).")
    print(f"real-watermark v3 dataset resolved: {real_v3_in}")
    return crops_ok, crops_dir, davis_dir, real_in, real_v3_in


def setup_templates():
    """Load the 3 real watermark templates from the mounted Kaggle
    dataset zainislamicstudio/watermark-templates (resolved via
    find_input_dir — the nested mount layout). FAIL FAST if the
    dataset did not mount or any template PNG/JSON is missing —
    v21's template data (kept from v19) is the real watermark appearance; the JSONs
    carry the footer info (the /z/ blue bar and the depositphotos
    dark bar), so a missing JSON is a failed launch, not a silent
    footer-less run. Fills the module-level TEMPLATES dict."""
    tpl_dir = find_input_dir("watermark-templates")
    assert tpl_dir is not None, (
        "FAIL FAST: watermark-templates did not mount — no dir "
        "under /kaggle/input (see the tree above). Check the "
        "kernel's dataset_sources "
        "(zainislamicstudio/watermark-templates).")
    for name, fname in TEMPLATE_FILES.items():
        png = tpl_dir / fname
        meta = tpl_dir / fname.replace(".png", ".json")
        assert png.is_file(), (
            f"FAIL FAST: template missing: {png} — the "
            "watermark-templates dataset is incomplete.")
        assert meta.is_file(), (
            f"FAIL FAST: template metadata missing: {meta} — the "
            "footer info lives in the JSON.")
        TEMPLATES[name] = load_template(str(png))
        print(f"template {name}: {TEMPLATES[name].size} "
              f"peak {TEMPLATES[name].peak:.3f} "
              f"footer {'yes' if TEMPLATES[name].footer else 'no'}",
              flush=True)
    print(f"templates ready: {sorted(TEMPLATES)}")
    return TEMPLATES


# v19.1: letter-coverage GT for the dense test — the v2 TIGHT mask for
# the dense image (dreamstime_103752677, method dog_tight_hand_box,
# frac 0.0722 vs v1 loose 0.2034). It covers ~50-60% of the letters
# (verified from the overlay) — the metric is coverage on the KNOWN
# letter pixels, which is still a valid signal (a model that fires
# on all the letters scores 1.0 on them). Routes, most robust first:
#   1. Template placement (PRIMARY): the dreamstime_b template alpha
#      pasted on an 800x533 canvas at the wordmark's position (the v1
#      loose stripe's centroid when available, else the frame centre).
#      Uses the MOUNTED watermark-templates dataset (TEMPLATES, filled
#      by setup_templates() before this call) — datasets DO mount, so
#      this route works on Kaggle with no file and no network.
#      Approximate, but NOT the loose band itself (that would reward
#      broad firing, the exact error v19 fixes).
#   2. dense_gt_mask.png in the push dir (next to this script) — a
#      LOCAL fallback only. Kaggle `kernels push` uploads ONLY the
#      code file, so this file NEVER reaches the kernel (the same
#      failure as template_synth.py in v19); on Kaggle this route
#      is dead.
#   3. GitHub raw download — only works if the repo is public.
#      Aorigoon/bg-removal is PRIVATE, so this is expected to fail;
#      kept as a last fallback.
DENSE_GT_FILE = Path(__file__).resolve().parent / "dense_gt_mask.png"
DENSE_GT_URL = ("https://raw.githubusercontent.com/Aorigoon/bg-removal/main/"
                "data/real-watermark-dataset-v2/masks/dreamstime_103752677.png")
DENSE_GT = None  # float32 [533, 800] 0/1 at the ORIGINAL size
DENSE_GT_SOURCE = None  # "template_placement" | "push_dir" | "github_raw"


def load_dense_gt(real_dir=None):
    """Load the dense-test letter-coverage GT mask at its native
    800x533 size (see the routes above). Called from main() BEFORE
    training — fail fast if all routes fail (cheap at startup,
    expensive after a 55-min run). Route order (v19.1): template
    placement FIRST (mounted dataset, works on Kaggle), then the
    push-dir file (local fallback only — it never uploads), then
    GitHub raw (expected to fail — private repo). Sets the module
    globals DENSE_GT / DENSE_GT_SOURCE. Returns the mask."""
    global DENSE_GT, DENSE_GT_SOURCE
    mask = None
    # Route 1 (PRIMARY): template placement — mounted dataset only.
    try:
        mask = _dense_gt_from_template(real_dir)
        DENSE_GT_SOURCE = "template_placement"
    except Exception as e:
        print(f"dense GT: template placement failed ({e}) — "
              "trying the push-dir file", flush=True)
        mask = None
    # Route 2 (local fallback): push-dir file.
    if mask is None and DENSE_GT_FILE.is_file():
        mask = np.asarray(Image.open(DENSE_GT_FILE).convert("L"),
                          dtype=np.float32) / 255.0
        DENSE_GT_SOURCE = "push_dir"
    # Route 3 (last): GitHub raw (expected to fail — private repo).
    if mask is None:
        try:
            req = urllib.request.Request(DENSE_GT_URL, headers=REAL_UA)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            mask = np.asarray(Image.open(io.BytesIO(data)).convert("L"),
                              dtype=np.float32) / 255.0
            DENSE_GT_SOURCE = "github_raw"
        except Exception as e:
            print(f"dense GT: GitHub download failed ({e}) — "
                  "no route left", flush=True)
            mask = None
    assert mask is not None and mask.size > 0 and float((mask > 0.5).sum()) > 0, (
        "FAIL FAST: could not obtain the dense-test GT letter mask "
        "by any route (template placement, push-dir file, GitHub).")
    DENSE_GT = (mask > 0.5).astype(np.float32)
    print(f"dense GT letter mask: {DENSE_GT.shape}, "
          f"frac {float(DENSE_GT.mean()):.4f}, source {DENSE_GT_SOURCE}",
          flush=True)
    return DENSE_GT

def _dense_gt_from_template(real_dir=None):
    """Fallback dense GT: the dreamstime_b template alpha pasted on
    an 800x533 canvas at the wordmark's position. The sprite was
    built at 800px frame width, so no rescaling is needed for the
    dense image (800x533). Position: the v1 loose stripe's centroid
    (footer rows excluded — the v1 Dreamstime mask is stripe +
    footer, and the footer would drag the centroid down) when the
    v1 dataset is available, else the frame centre. Returns float32
    [533, 800] 0/1 (alpha > 0.02). Approximate — in v19.1 this IS the
    primary route (the push-dir file never uploads to Kaggle)."""
    tpl = TEMPLATES["dreamstime_b"]
    alpha = tpl.alpha  # float32 [166, 324], real opacity
    canvas = np.zeros((533, 800), dtype=np.float32)
    cy, cx = 533 // 2, 800 // 2
    if real_dir is not None:
        loose_p = Path(real_dir) / "masks" / "dreamstime_103752677.png"
        if loose_p.is_file():
            loose = np.asarray(Image.open(loose_p).convert("L")) > 0
            # Exclude the bottom 10% (footer strip) from the centroid.
            band = loose[: int(0.9 * loose.shape[0]), :]
            ys, xs = np.where(band)
            if len(ys):
                cy, cx = int(ys.mean()), int(xs.mean())
    h, w = alpha.shape
    y0, x0 = cy - h // 2, cx - w // 2
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1, sx1 = min(h, 533 - y0), min(w, 800 - x0)
    dy0, dx0 = max(0, y0), max(0, x0)
    if sy1 > sy0 and sx1 > sx0:
        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = np.maximum(
            canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)],
            alpha[sy0:sy1, sx0:sx1])
    return (canvas > 0.02).astype(np.float32)


def letter_coverage(mask_pred, gt_mask):
    """Fraction of GT letter-mask pixels where the predicted mask >
    0.5. mask_pred: torch tensor or numpy array (any shape that
    squeezes to the GT's [H, W]); gt_mask: float32 [H, W] 0/1.
    Returns a float in [0, 1]. 0.0 if the GT mask is empty."""
    if isinstance(mask_pred, torch.Tensor):
        pred = mask_pred.detach().cpu().numpy()
    else:
        pred = np.asarray(mask_pred)
    pred = np.squeeze(pred)
    assert pred.shape == gt_mask.shape, (
        f"letter_coverage shape mismatch: pred {pred.shape} vs "
        f"GT {gt_mask.shape}")
    gt = gt_mask > 0.5
    if not gt.any():
        return 0.0
    return float((pred[gt] > 0.5).mean())


def real_image_eval(model):
    """Acceptance test: run the model on REAL watermarked comps (no
    ground truth — judged by mask coverage + the compare images): the 3
    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno
    103752677), the key test — v7 removed only 0-20% of its diagonal
    wordmark (frac>0.5 0.0335 at 512px) and v8 fired everywhere instead
    (frac>0.5 0.4040 but mask_mean ~0.47, wordmark still readable).
    v19 bar: dense LETTER COVERAGE >= 0.50 at 512px (fraction of the
    v2 tight-mask letter pixels where the predicted mask > 0.5) AND
    real mask_mean <= 0.30 AND the wordmark visually illegible. The
    old frac>0.5 >= 0.10 bar is RETIRED (reported, not gated): with
    tight masks the model firing correctly on the letters gives frac
    ~0.01-0.02. Saves input/output/mask/compare per image per size
    to output/real-test/ (kernel output)."""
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
            # v19: LETTER COVERAGE for the dense test (the new gate).
            # The GT is the v2 tight mask for this image (loaded by
            # load_dense_gt at startup); resize it to this eval size
            # with NEAREST so the letters align with the model's input
            # (the image is resized to the same square).
            if name == "dense" and DENSE_GT is not None:
                gt_s = np.asarray(
                    Image.fromarray((DENSE_GT * 255).astype(np.uint8)).resize(
                        (size, size), Image.NEAREST),
                    dtype=np.float32) / 255.0
                cov = letter_coverage(mask[0, 0], gt_s)
                stats["letter_coverage"] = round(cov, 4)
                results[name][f"letter_coverage_{size}"] = round(cov, 4)
                print(f"  {name} @{size}: LETTER COVERAGE {cov:.4f} "
                      f"(GT source: {DENSE_GT_SOURCE})", flush=True)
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
    results["dense"]["letter_gt_source"] = DENSE_GT_SOURCE
    results["dense"]["letter_gt_frac"] = round(float(DENSE_GT.mean()), 4) if DENSE_GT is not None else None
    (local_dir / "real_eval_results.json").write_text(json.dumps(results, indent=1))
    save_to_drive_sub(local_dir / "real_eval_results.json", "real-test")
    return results


def real_mask_eval(model, real_eval):
    """DIAGNOSTIC (NOT part of the pass/fail bar): mask IoU/F1 on the
    held-out REAL watermarked images vs their hand-labeled masks —
    the first DIRECT measure of real detection. (The dense test only
    measures mask coverage, not overlap with the true wordmark.)
    Saves compare images for the first 5 to output/real-test/.
    Returns the metrics dict."""
    model.eval()
    local_dir = OUT / "real-test"
    local_dir.mkdir(parents=True, exist_ok=True)
    ious, f1s = [], []
    per_image = []
    with torch.no_grad():
        for i, (img, mk) in enumerate(real_eval):
            x = torch.from_numpy(img.astype(np.float32) / 255.0
                                 ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            clean, mask, _ = model.forward(x)
            gt = torch.from_numpy(mk).unsqueeze(0).unsqueeze(0)
            iou, f1 = mask_iou_f1(mask.cpu(), gt)
            ious.append(iou)
            f1s.append(f1)
            per_image.append({"i": i, "mask_iou": round(iou, 3),
                              "mask_f1": round(f1, 3),
                              "mask_mean": round(float(mask.mean()), 4)})
            print(f"  real-mask eval {i:2d}: IoU {iou:.3f} F1 {f1:.3f} "
                  f"mask_mean {float(mask.mean()):.4f}", flush=True)
            if i < 5:
                clean_np = (clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                mask_np = (mask[0, 0].cpu().numpy() * 255).astype(np.uint8)
                side = np.concatenate([img, clean_np], axis=1)
                Image.fromarray(side).save(local_dir / f"realmask_compare_{i}.png")
                Image.fromarray(mask_np).save(local_dir / f"realmask_mask_{i}.png")
    metrics = {"real_mask_iou": round(float(np.mean(ious)), 3) if ious else 0.0,
               "real_mask_f1": round(float(np.mean(f1s)), 3) if f1s else 0.0,
               "n": len(real_eval)}
    print(f"REAL-MASK EVAL ({len(real_eval)} held-out real images): {metrics}")
    (OUT / "real_mask_eval.json").write_text(
        json.dumps({"mean": metrics, "per_image": per_image}, indent=1))
    save_to_drive_sub(OUT / "real_mask_eval.json", "real-test")
    return metrics


def main():
    # Tee all output to the log from here on (device, data paths,
    # checkpoint download, per-500-step progress, eval + verdict) — a
    # failed run can be diagnosed from the CLI via
    # `kaggle kernels output` without opening the website.
    setup_logging(WORK / "training_log.txt")
    print("device:", DEVICE)
    print(f"Kaggle GPU kernel — all outputs go to {WORK}")

    # --- 1. Data (Kaggle inputs — no downloads except the checkpoint) ---
    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR, REAL_V3_DIR = setup_data()

    # --- 1b. v21: real watermark templates (REQUIRED — fail fast) ---
    setup_templates()
    # --- 1c. v21: dense-test letter-coverage GT mask (fail fast) ---
    load_dense_gt(REAL_DIR)

    # --- 2. Logo bank + 80/10 train/eval split (same as v4) ---
    torch.manual_seed(SEED)
    random.seed(SEED)
    rng = random.Random(SEED)
    t0 = time.time()

    # Real LogoDet-3K crops: from the Kaggle input dataset
    # zainislamicstudio/logodet3k-crops (same 1500 crops as the Colab
    # runs, extracted by setup_data).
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

    # v21: REAL clips are BACK — from the v3 TIGHT-mask pool (250
    # images; the 58 loose-mask entries are excluded by the loader).
    # The v1 train split is NOT used for training (its loose bands
    # taught broad firing in v17/v18); the v1 30-image held-out eval
    # split still feeds the diagnostic real-mask eval (c).
    real_train = load_real_watermark_dataset_v3(REAL_V3_DIR, SIZE)
    _, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)
    print(f"synthetic renderer: template_synth (real templates, 50% of "
          f"tiled/diagonal) + "
          f"{'realistic_blend (data-fix module)' if REALISTIC_BLEND else 'v16 generators (realistic_blend.py not in push dir)'} "
          f"for the other 50%")

    folders = find_frame_folders(DAVIS_DIR)
    print(f"DAVIS videos: {len(folders)}")
    assert len(folders) >= 30, f"Only {len(folders)} DAVIS videos — need >= 30"
    assert len(bank) >= 1000, f"Logo bank too small: {len(bank)}"

    train_folders, eval_folders = folders[:-10], folders[-10:]
    print(f"train videos: {len(train_folders)} | held-out eval videos: {len(eval_folders)}")
    print(f"data prep took {time.time() - t0:.0f}s")


    # --- Base checkpoint: v19 first, v17 fallback, v7 fallback + FULL UNFREEZE (v21) ------
    v19_found = find_input_file("checkpoint_v19.pt")
    v17_found = find_input_file("checkpoint_v17.pt")
    if v19_found is not None and v19_found.stat().st_size >= 100_000_000:
        BASE_CKPT = v19_found
        BASE_NAME = "v19"
        _base = V19_BASELINE
        print(f"base checkpoint: v19 final ({BASE_CKPT}, "
              f"{v19_found.stat().st_size / 1e6:.0f} MB)")
    elif v17_found is not None and v17_found.stat().st_size >= 100_000_000:
        if v19_found is not None:
            print(f"checkpoint_v19.pt found but too small "
                  f"({v19_found.stat().st_size} bytes) — falling back to v17")
        else:
            print("checkpoint_v19.pt not found in /kaggle/input — "
                  "falling back to v17")
        BASE_CKPT = v17_found
        BASE_NAME = "v17"
        _base = V17_BASELINE
        print(f"base checkpoint: v17 fallback ({BASE_CKPT}, "
              f"{v17_found.stat().st_size / 1e6:.0f} MB)")
    else:
        if v19_found is not None:
            print(f"checkpoint_v19.pt found but too small "
                  f"({v19_found.stat().st_size} bytes) — falling back to v7")
        elif v17_found is not None:
            print(f"checkpoint_v17.pt found but too small "
                  f"({v17_found.stat().st_size} bytes) — falling back to v7")
        else:
            print("checkpoint_v19.pt and checkpoint_v17.pt not found in "
                  "/kaggle/input — falling back to v7")
        check_v7_checkpoint()  # fail-fast
        BASE_CKPT = V7_CKPT
        BASE_NAME = "v7"
        _base = V7_BASELINE
        print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")
    print(f"device: {DEVICE} (Kaggle GPU kernel — full-unfreeze 6000 steps, base {BASE_NAME})")
    print(f"gpu: {torch.cuda.get_device_name(0)}")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(BASE_CKPT, map_location="cpu")
    model.load_state_dict(ck["model"])
    print(f"loaded base checkpoint: {BASE_CKPT} (step {ck.get('step')}, "
          f"base PSNR {_base['psnr']}, IoU {_base['mask_iou']})")

    # v21: NO frozen parameters — every param trains (encoder +
    # ConvGRU + decoder + detection head). Differential LRs:
    # backbone 5e-5 (v15/v16/v17/v18/v19/v20 recipe kept — 5e-5 lets the backbone
    # adapt; head keeps 5e-5).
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

    # Skip / resume logic (same pattern as v8, with Drive restore).
    history = []
    start_step = 1
    train_done = False
    train_time = 0.0
    # No cross-run resume on Kaggle (/kaggle/working is fresh per run) —
    # the checks below only matter if the script re-runs in one session.
    if V21_CKPT.exists():
        ck9 = torch.load(V21_CKPT, map_location="cpu")
        if ck9.get("step", 0) >= STEPS:
            model.load_state_dict(ck9["model"])
            train_done = True
            print(f"v21 fine-tune checkpoint already complete ({V21_CKPT}) — skipping to eval")
            curves = OUT / "training_curves_v21.json"
            if curves.exists():
                history = json.loads(curves.read_text())
    if not train_done:
        ckpts = sorted(OUT.glob("checkpoint_v21_step*.pt"))
        if ckpts:
            latest = ckpts[-1]
            print(f"resuming from {latest}")
            ck = torch.load(latest, map_location="cpu")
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
            # 1-frame clips (still images, hidden=None); 30% are 8-frame
            # clips, half of which are STATIC (one frame repeated 8x,
            # logo still) so detection cannot lean on motion.
            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN
            static = clip_len == CLIP_LEN and rng.random() < 0.5
            # v21: 256px ONLY — TRAIN_SIZES has one entry (multi-scale
            # backfired twice: v18 over-fired at both sizes with
            # loose-mask data, v20 collapsed the 512 coverage to
            # 0.0658). batch_size_px is always 256.
            batch_size_px = TRAIN_SIZES[rng.randrange(len(TRAIN_SIZES))]
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, batch_size_px,
                                static=static, real_train=real_train).items()}
            out = model.forward_clip(batch["watermarked"])
            loss, parts = v21_losses(out, batch)
            # Loss guard (external_training_runs skill): stop the
            # run on a non-finite loss instead of training on NaN.
            if not math.isfinite(parts["total"]):
                raise RuntimeError(
                    f"NON-FINITE LOSS at step {step} — stopping run")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()  # GPU: standard optimizer step
            sched.step()
            history.append({"step": step, "clip_len": clip_len, "static": static,
                            "size": batch_size_px,
                            **{k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in parts.items()}})
            if step % LOG_EVERY == 0:
                el = time.time() - t0
                done = step - start_step + 1
                # v21: headline Dice/IoU are POSITIVE-only (dice_pos /
                # iou_pos, kept from v14-v16); the batch "dice" is kept
                # for continuity but is inflated by clean batches.
                _dp = f"{parts['dice_pos']:.4f}" if parts['dice_pos'] is not None else "n/a"
                _ip = f"{parts['iou_pos']:.4f}" if parts['iou_pos'] is not None else "n/a"
                print(f"step {step}/{STEPS} size {batch_size_px} total {parts['total']:.4f} "
                      f"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} "
                      f"dice_pos {_dp} iou_pos {_ip} "
                      f"amp {parts['amp']:.4f} fp {parts['fp']:.4f} "
                      f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} "
                      f"real_frac {parts['real_frac']:.2f} "
                      f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
            if step % 100 == 0:
                (OUT / "training_curves_v21.json").write_text(json.dumps(history))
            if step % SAMPLE_EVERY == 0:
                with torch.no_grad():
                    wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    mk = out[1][0, :, 0].detach().cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"v21_step{step}.png")
            if step % CKPT_EVERY == 0:
                torch.save({"step": step, "model": model.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history}, OUT / f"checkpoint_v21_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_v21_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)

        train_time = time.time() - t0
        print(f"v21 fine-tune done in {train_time / 60:.1f} min")
        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                    "config": {"steps": STEPS, "clip_len": "1 (70%) or 8 (30%, half static)",
                               "size": SIZE, "batch": BATCH_SIZE,
                               "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "base": BASE,
                               "temp_channels": TEMP_CHANNELS, "seed": SEED,
                               "loss": "v21 template-synth + v3 real-clip fine-tune (6000 steps, "
                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "
                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "
                                       "false-positive penalty x1 + recon L1 + 2x hole + "
                                       "0.5x temporal (synthetic clips only), mix 25% "
                                       "tiled (0.08-0.45) / 25% large-diagonal / 20% "
                                       "pasted / 30% clean hard negatives; 50% of tiled "
                                       "samples use a real template (dreamstime_z / "
                                       "depositphotos) and 50% of diagonal samples use "
                                       "dreamstime_b; real clips from the v3 tight-mask pool "
                                       "(REAL_BATCH_FRAC 0.30))",
                               "base_checkpoint_name": BASE_NAME,
                               "base_checkpoint": str(BASE_CKPT),
                               "real_watermark_train": len(real_train),
                               "real_batch_frac": REAL_BATCH_FRAC,
                               "real_dataset": "real-watermark-dataset-v3 (250 tight-mask images)",
                               "train_sizes": list(TRAIN_SIZES),
                               "synthetic_renderer": ("template_synth + realistic_blend"
                                                      if REALISTIC_BLEND else
                                                      "template_synth + v16")}},
                   V21_CKPT)
        (OUT / "training_curves_v21.json").write_text(json.dumps(history))
        save_to_drive(V21_CKPT)
        save_to_drive(OUT / "training_curves_v21.json")
        print(f"checkpoint saved: {V21_CKPT}")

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
            # v21 (kept from v14-v20) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips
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
    (OUT / "eval_results_v21.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v21.json")
    for _p in sorted((OUT / "samples").glob("eval_*.png")):
        save_to_drive(_p)

    # --- FULL EVAL (b): REAL-IMAGE acceptance test ---
    real_results = real_image_eval(model)

    # --- FULL EVAL (c): REAL-MASK diagnostic (v21, held-out hand-labeled) ---
    real_mask_metrics = real_mask_eval(model, real_eval)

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

    imageio.mimsave(str(WORK / "demo_v21.mp4"), demo_frames, fps=8,
                    codec="libx264", quality=8)
    save_to_drive(WORK / "demo_v21.mp4")
    print(f"demo saved: {WORK / 'demo_v21.mp4'} "
          f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")

    # --- Results summary — PASS / FAIL against the bar ---

    bar_iou, bar_psnr = 0.3, 25.0
    passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
    # Real-image acceptance (soft bar): the detector must fire on all 3
    # Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.
    # The DENSE test is the key one: v7 removed only 0-20% of the
    # Dreamstime wordmark (frac>0.5 0.0335 at 512px) and v8 fired
    # everywhere instead (frac>0.5 0.4040 but mask_mean ~0.47, wordmark
    # still readable). The v21 bar (kept from v19) is dense LETTER COVERAGE >= 0.50 at
    # 512px (vs the v2 tight mask) AND real mask_mean <= 0.30 (the
    # anti-over-fire guard) AND the wordmark visually illegible in the
    # compare image (human judgement — the script can only check the
    # numbers). The old frac>0.5 >= 0.10 bar is RETIRED: with tight
    # masks the model firing correctly on the letters gives frac
    # ~0.01-0.02, so frac is reported but not gated.
    shutter_names = [n for n in real_results if n != "dense"]
    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
                  for n in shutter_names)
    dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]
    dense_cov512 = real_results["dense"].get("letter_coverage_512", 0.0)
    dense_cov256 = real_results["dense"].get("letter_coverage_256", 0.0)
    real_mean = float(np.mean([
        real_results[n]["sizes"][s]["mask_mean"]
        for n in real_results for s in ("256", "512")]))
    dense_ok = dense_cov512 >= 0.50 and real_mean <= 0.30
    train_min = train_time / 60
    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v21 TEMPLATE-SYNTH + V3 REAL-CLIP FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}, v17: {V17_BASELINE['psnr']}, v18: {V18_BASELINE['psnr']}, v19: {V19_BASELINE['psnr']}, v20: {V20_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v7: {V7_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}, v17: {V17_BASELINE['mask_iou']}, v18: {V18_BASELINE['mask_iou']}, v19: {V19_BASELINE['mask_iou']}, v20: {V20_BASELINE['mask_iou']}] (positive-only)")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v7: {V7_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v7: {V7_BASELINE['flicker']}]")
    print(f"  v21 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos, "
          f"{len(real_train)} v3 tight-mask real-watermark train images (REAL_BATCH_FRAC 0.30), {len(real_eval)} held-out real eval images")
    print(f"  Renderer     : template_synth (real templates, 50%) + {'realistic_blend' if REALISTIC_BLEND else 'v16 generators (fallback)'} (50%)")
    print("-" * 56)
    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013, v17 dense 0.0152, v18 dense 0.0021, v19 dense 0.029, v20 dense 0.012):")
    for n in real_results:
        f256 = real_results[n]["sizes"]["256"]["frac_gt_0.5"]
        f512 = real_results[n]["sizes"]["512"]["frac_gt_0.5"]
        print(f"    {n:12s} 256px: {f256:.4f}   512px: {f512:.4f}")
    print(f"  SHUTTERSTOCK: {'ACCEPTED (>= 2% on all 3 images)' if real_ok else 'NOT ACCEPTED — check the compare images in the kernel output'}")
    print(f"  DENSE (Dreamstime Lago Antorno @512): LETTER COVERAGE = {dense_cov512:.4f} (bar >= 0.50, @256: {dense_cov256:.4f}) — "
          f"{'ACCEPTED' if dense_ok else 'NOT ACCEPTED'}; frac>0.5 = {dense_frac512:.4f} (reported only — old bar retired); wordmark illegibility is a human check")
    print(f"  REAL MASK MEAN: {real_mean:.4f} (bar <= 0.30 — v8 was ~0.47, over-fired everywhere)")
    print(f"  REAL-MASK EVAL (diagnostic, {real_mask_metrics['n']} held-out real images): "
          f"IoU {real_mask_metrics['real_mask_iou']:.3f}  F1 {real_mask_metrics['real_mask_f1']:.3f}")
    print("-" * 56)
    print("  RESULT: " + ("PASS — both bars cleared"
                          if passed else "FAIL — bar not met (see numbers above)"))
    print("=" * 56)
    (OUT / "results_summary_v21.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v7_baseline": V7_BASELINE, "v8_baseline": V8_BASELINE,
         "v15_baseline": V15_BASELINE, "v16_baseline": V16_BASELINE,
         "v17_baseline": V17_BASELINE, "v18_baseline": V18_BASELINE,
         "v19_baseline": V19_BASELINE, "v20_baseline": V20_BASELINE,
         "real_image_eval": real_results, "real_accepted": real_ok,
         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,
         "dense_frac_bar_retired": 0.10,
         "dense_letter_coverage_512": dense_cov512,
         "dense_letter_coverage_256": dense_cov256,
         "dense_letter_coverage_bar": 0.50,
         "dense_letter_gt_source": DENSE_GT_SOURCE,
         "real_mean": round(real_mean, 4),
         "real_mean_bar": 0.30,
         "real_mask_eval": real_mask_metrics,
         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,
         "v8_dense_frac": V8_DENSE_FRAC, "v8_dense_mean": V8_DENSE_MEAN,
         "v15_dense_frac": V15_DENSE_FRAC, "v16_dense_frac": V16_DENSE_FRAC,
         "v17_dense_frac": V17_DENSE_FRAC, "v17_real_mean": V17_REAL_MEAN,
         "v18_dense_frac": V18_DENSE_FRAC, "v18_real_mean": V18_REAL_MEAN,
         "v19_dense_frac": V19_DENSE_FRAC,
         "v19_dense_cov512": V19_DENSE_COV512,
         "v19_dense_cov256": V19_DENSE_COV256, "v19_real_mean": V19_REAL_MEAN,
         "v20_dense_frac": V20_DENSE_FRAC,
         "v20_dense_cov512": V20_DENSE_COV512,
         "v20_dense_cov256": V20_DENSE_COV256, "v20_real_mean": V20_REAL_MEAN,
         "base": BASE_NAME, "base_checkpoint": str(BASE_CKPT),
         "synthetic_renderer": ("template_synth + realistic_blend"
                                if REALISTIC_BLEND else "template_synth + v16"),
         "train_minutes": round(train_min, 1), "steps": STEPS,
         "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
         "output_dir": str(WORK),
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders),
                  "real_watermark_train": len(real_train),
                  "real_watermark_eval": len(real_eval),
                  "real_batch_frac": REAL_BATCH_FRAC,
                  "real_dataset": "real-watermark-dataset-v3 (tight masks)",
                  "real_clip_pool": len(real_train),
                  "train_sizes": list(TRAIN_SIZES),
                  "templates": sorted(TEMPLATES),
                  "template_frac": 0.5}},
        indent=1))

    # --- No outputs zip (kept from the v15/v16 Drive-space patch):
    # every deliverable is already in /kaggle/working/v21 individually;
    # the ~1.4 GB zip is not needed on Kaggle (the whole working dir is
    # the kernel output). ---
    save_to_drive(OUT / "results_summary_v21.json")
    print("=" * 56)
    print("KAGGLE v21 RUN COMPLETE — outputs in /kaggle/working/v21 "
          "(download from the kernel's Output tab):")
    print(f"  checkpoint: {V21_CKPT}")
    print(f"  synthetic: {'PASS' if passed else 'FAIL'} "
          f"(IoU {eval_metrics['mask_iou']:.3f} vs 0.3, "
          f"PSNR {eval_metrics['psnr']:.2f} vs 25)")
    print(f"  dense real test: {'ACCEPTED' if dense_ok else 'NOT ACCEPTED'} "
          f"(letter coverage {dense_cov512:.4f} vs 0.50, "
          f"frac>0.5 {dense_frac512:.4f} reported only, "
          f"real mask_mean {real_mean:.4f} vs 0.30)")
    print(f"  real-mask eval: IoU {real_mask_metrics['real_mask_iou']:.3f} "
          f"F1 {real_mask_metrics['real_mask_f1']:.3f} "
          f"({real_mask_metrics['n']} held-out real images, diagnostic)")
    print("=" * 56)


if __name__ == "__main__":
    main()
