#!/usr/bin/env python3
"""Paste REAL watermark templates on clean images (bg-removal data fix).

WHY: v17/v18 failed on real stock photos because the model trains on a
generic DejaVu font rendered by a script, but the real test is the
actual "dreamstime" wordmark / "depositphotos" tiled text. These
templates were extracted from the real comps themselves (align +
average over the train images — see extract_templates.py), so pasting
them gives training pairs with the EXACT real watermark appearance
AND tight masks (the mask is the template's own alpha).

Templates (data-fix/templates/):
  * dreamstime_b — assembled big diagonal wordmark sprite (swirl +
    "dreamstime" + ®, from the /z/ average's real font + swirl).
  * dreamstime_z — full-frame tiled swirls + "dreamstime" text +
    blue footer bar (137-image average).
  * depositphotos — full-frame tiled "depositphotos" text + dark
    footer bar (31-image average, thresholded).

Compositing follows realistic_blend.py: proper alpha blending (photo
texture shows through), JPEG recompression (q75-90), mask = 1px
dilated (alpha > 0.02). The template alpha already carries the real
opacity (peak ~0.15-0.33); the generator rescales it to a sampled
target peak in the real range (0.10-0.35).

API:
    load_template(name) -> Template (alpha, rgb, meta)
    generate(clean_image_np, template, rng, ...) -> (watermarked, mask)
    generate_clip(frames_np, template, rng, ...) -> (watermarked, mask)
        Same watermark for every frame of a clip (real watermarks do
        not move), matching realistic_blend.apply_realistic_watermark.

No training code runs on import; no files are read or written except
by load_template.
"""
import io
import math
import random  # noqa: F401  (re-exported for callers)
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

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


def _dilate_1px(mask2d):
    """Dilate a binary mask by 1px with a 3x3 max-filter (same helper
    idea as v16 / realistic_blend)."""
    p = np.pad(mask2d, 1, mode="constant")
    out = np.zeros_like(mask2d)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[dy:dy + mask2d.shape[0],
                                    dx:dx + mask2d.shape[1]])
    return out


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


def generate_clip(frames, template, rng, opacity=None, jpeg=True,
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
