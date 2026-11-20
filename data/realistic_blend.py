#!/usr/bin/env python3
"""Realistic-blending synthetic watermark generator (bg-removal data fix).

WHY THIS EXISTS: v16 FAILED on real stock photos (dense Dreamstime
frac>0.5 @512 = 0.0013, wordmark still legible) while passing synthetic
tests (PSNR 43.54, IoU 0.663). Diagnosis: the v13-v16 generators paste
watermark text ON TOP of the image — sharp pixel edges, flat uniform
colour, no compression — but real stock watermarks are BLENDED INTO
the photo: the photo texture shows through the letters, edges are
soft, and the whole comp is JPEG-compressed by the stock site. The
model learned "sharp pasted text" and never fires on the real thing.

This module renders watermarks the way real stock sites do:
  * proper alpha compositing (photo texture shows through letters)
  * SOFT / FEATHERED alpha edges (supersampled rendering + Gaussian
    blur on the alpha channel, sigma 1-2px at 256px) — no hard edge
  * opacity sampled in the real visible range (~0.10-0.35) with slight
    per-letter / per-instance variation
  * optional subtle soft shadow under the text (real wordmarks often
    have one)
  * JPEG recompression after compositing (quality 75-90, like real
    stock sites serve)

Styles: (1) single large diagonal wordmark (one big text ~-30 deg
spanning the frame, like Dreamstime/Shutterstock comps), (2) tiled
repeats, (3) footer strip.

API (matches the v16 overlay signature):
    apply_realistic_watermark(frames, rng, style=None)
        frames: uint8 [n, h, w, 3] -> (watermarked uint8 [n, h, w, 3],
        mask float32 [n, h, w]) where mask = 1px-dilated (alpha > 0.02),
        same as v16's overlay_*_watermark functions.

    render_watermark(rng, w, h, style=None)
        -> (layer RGBA, alpha float32 [h, w] in [0, 1], info dict)

Conventions follow ~/workspace/bg-removal-colab/v16_train.py: numpy RNG
is stdlib random.Random, fonts are DejaVu (Bold first), masks use the
same 3x3 dilation helper idea. This module is importable with no side
effects — no training code runs on import, no files are read or written.
"""

import io
import math
import random  # noqa: F401  (re-exported for callers that pass rng around)
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Stock-style words (real agency names + generic comp words). The model
# must learn the LOOK of a watermark, not one specific word, so the
# list stays broad.
WORDS = ["DREAMSTIME", "SHUTTERSTOCK", "DEPOSITPHOTOS", "123RF",
         "SAMPLE", "PREVIEW", "LICENCED", "GETTY", "ISTOCK", "ALAMY",
         "WATERMARK", "NOT FOR SALE", "SHUTTER", "STOCK", "PROOF",
         "DEMO", "DRAFT"]
STYLES = ("diagonal", "tiled", "footer")

_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]

# Supersample factor for text rendering: draw at 2x, downsample with
# LANCZOS. Real watermarks are antialiased; 1x PIL text has stair-step
# edges that a model can latch onto as "synthetic".
_SS = 2


def _font(size):
    """Same font lookup as v16: DejaVu Bold, then DejaVu, then default."""
    for p in _FONT_PATHS:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rgba(c, a):
    return (c[0], c[1], c[2], a)


def _dilate_1px(mask2d):
    """Dilate a binary mask by 1px with a 3x3 max-filter (pure numpy,
    no scipy — same helper idea as v16's _dilate_1px)."""
    p = np.pad(mask2d, 1, mode="constant")
    out = np.zeros_like(mask2d)
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[dy:dy + mask2d.shape[0],
                                    dx:dx + mask2d.shape[1]])
    return out


def _randint(rng, low, high):
    """randint() that accepts random.Random, np RandomState, and np Generator.

    Generator has integers() but no randint(); RandomState has randint() but
    no integers(); stdlib Random has randint() (high INCLUSIVE, a 1-unit
    difference that is irrelevant for font sizes and gaps).
    """
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high))
    return int(rng.randint(low, high))


def _choice(rng, seq):
    """rng.choice() that always returns an actual element of seq.

    Numpy choice() first converts the list to an ndarray: a list of PIL
    Images becomes a 4-D uint8 array (images are array-like) and choice()
    returns a row array instead of an Image; a list of colour tuples
    becomes a 2-D array and returns an ndarray row. Index-based selection
    avoids all of that. Stdlib Random.choice already returns elements.
    """
    import random as _random
    if isinstance(rng, _random.Random):
        return rng.choice(seq)
    if hasattr(rng, "integers"):  # numpy Generator
        return seq[int(rng.integers(0, len(seq)))]
    return seq[int(rng.randint(0, len(seq)))]  # numpy RandomState


def _feather_alpha(img, radius):
    """Gaussian-blur ONLY the alpha channel (RGB untouched). This is the
    core of the realistic look: soft edges, no hard pixel boundary."""
    if radius <= 0:
        return img
    r, g, b, a = img.split()
    a = a.filter(ImageFilter.GaussianBlur(radius))
    return Image.merge("RGBA", (r, g, b, a))


def _renormalize_alpha(img, target_peak):
    """Rescale the alpha channel so its max equals target_peak (0-255).

    Rotation + downsampling soften strokes and drop the peak alpha, so
    without this the EFFECTIVE opacity would be far below the sampled
    value (same trick as v16's tiled/diagonal paths)."""
    arr = np.array(img)
    a = arr[..., 3].astype(np.float32)
    mx = a.max()
    if mx > 0:
        arr[..., 3] = (a * (target_peak / mx)).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGBA")
    return img


def _draw_text_letters(draw, xy, text, font, color, opacity, rng,
                       jitter=0.15):
    """Draw text letter by letter, each letter's opacity jittered by
    +/-jitter around the base opacity. Real watermarks are never
    perfectly uniform — ink/overlay density varies slightly."""
    x, y = xy
    for ch in text:
        a = opacity * rng.uniform(1.0 - jitter, 1.0 + jitter)
        a = min(0.55, max(0.03, a))
        draw.text((x, y), ch, font=font, fill=_rgba(color, int(255 * a)))
        x += draw.textlength(ch, font=font)


def _render_text_sprite(rng, text, font_size, color, opacity, shadow):
    """Render one text sprite at 2x supersample, then downsample.

    Returns an RGBA sprite at 1x scale. If shadow is True, a soft dark
    shadow (offset, blurred, low alpha) is drawn UNDER the text first —
    real wordmarks often carry one. Per-letter opacity jitter is
    applied to the main text only.
    """
    font = _font(font_size * _SS)
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = max(4, font_size // 4) * _SS
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ox, oy = pad - bbox[0], pad - bbox[1]
    if shadow:
        # Soft shadow: same text, dark, offset by ~2px (at 1x), drawn
        # on its own layer so it can be blurred without blurring the
        # main text, then composited underneath.
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ds = ImageDraw.Draw(sh)
        off = max(2, int(round(font_size * 0.04))) * _SS
        sh_alpha = rng.uniform(0.05, 0.12)
        ds.text((ox + off, oy + off), text, font=font,
                fill=_rgba((0, 0, 0), int(255 * sh_alpha)))
        sh = _feather_alpha(sh, max(1.0, font_size * 0.06 * _SS))
        img.alpha_composite(sh)
    _draw_text_letters(d, (ox, oy), text, font, color, opacity, rng)
    if _SS > 1:
        img = img.resize((img.width // _SS, img.height // _SS),
                         Image.LANCZOS)
    return img


def _render_diagonal_sprite(rng, w, text, font_size, color, opacity):
    """One large diagonal wordmark sprite: optional swirl graphic at the
    text's left end (Dreamstime-style) + the word, rendered together at
    2x so the swirl and text share one shadow/rotation."""
    font = _font(font_size * _SS)
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    swirl = rng.random() < 0.5  # Dreamstime has one, Shutterstock doesn't
    sd = max(8, int(th * 1.2)) if swirl else 0
    gap = max(4, th // 4) if swirl else 0
    pad = max(4, font_size // 4) * _SS
    cw, ch = sd + gap + tw + 2 * pad, max(th, sd) + 2 * pad
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    tx = pad + sd + gap - bbox[0]
    ty = pad + (max(th, sd) - th) // 2 - bbox[1]
    shadow = rng.random() < 0.5 and color != (0, 0, 0)
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ds = ImageDraw.Draw(sh)
        off = max(2, int(round(font_size * 0.04))) * _SS
        sh_alpha = rng.uniform(0.05, 0.12)
        if swirl:
            sy = pad + (max(th, sd) - sd) // 2
            ring_w = max(2, sd // 6)
            ds.ellipse([pad + off, sy + off, pad + sd + off, sy + sd + off],
                       outline=_rgba((0, 0, 0), int(255 * sh_alpha)),
                       width=ring_w)
        ds.text((tx + off, ty + off), text, font=font,
                fill=_rgba((0, 0, 0), int(255 * sh_alpha)))
        sh = _feather_alpha(sh, max(1.0, font_size * 0.06 * _SS))
        img.alpha_composite(sh)
    if swirl:
        sy = pad + (max(th, sd) // 2 - sd // 2)
        ring_w = max(2, sd // 6)
        d.ellipse([pad, sy, pad + sd, sy + sd],
                  outline=_rgba(color, int(255 * opacity)), width=ring_w)
        inner = sd // 2
        d.ellipse([pad + (sd - inner) // 2, sy + (sd - inner) // 2,
                   pad + (sd + inner) // 2, sy + (sd + inner) // 2],
                  fill=_rgba(color, int(255 * opacity)))
    _draw_text_letters(d, (tx, ty), text, font, color, opacity, rng)
    if _SS > 1:
        img = img.resize((img.width // _SS, img.height // _SS),
                         Image.LANCZOS)
    return img


def _paste_centered(layer, sprite):
    """Paste an RGBA sprite centered on an RGBA layer, clipping to the
    layer bounds (a large diagonal wordmark routinely overflows the
    frame) — same helper as v16."""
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


def _pick_color(rng):
    # Real comps are mostly white; black and light grey appear too.
    return _choice(rng, [(255, 255, 255), (255, 255, 255), (0, 0, 0),
                       (220, 220, 220), (255, 255, 255)])


def _make_diagonal(rng, w, h):
    """ONE large diagonal wordmark across the whole frame (real
    Dreamstime/Shutterstock-style comp): font 48-90px at 256px, angle
    about -30 deg, opacity 0.10-0.35. Unlike v16's version, the text is
    supersampled, per-letter jittered, optionally shadowed, and the
    alpha is feathered after rotation — no hard edges."""
    text = _choice(rng, WORDS)
    if rng.random() < 0.3:
        text += _choice(rng, [" ©", " ™", " .COM", ""])
    angle = rng.uniform(-35, -25)
    opacity = 0.10 + 0.25 * rng.random()  # 0.10-0.35, uniform
    font_size = max(8, int(_randint(rng, 48, 90) * w / 256))
    color = _pick_color(rng)
    sprite = _render_diagonal_sprite(rng, w, text, font_size, color, opacity)
    sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    sprite = _renormalize_alpha(sprite, 255 * opacity)
    # Feather AFTER rotation/renormalize: sigma 1-2px at 256px scale.
    sprite = _feather_alpha(sprite, rng.uniform(1.0, 2.0) * w / 256)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _paste_centered(layer, sprite)
    info = {"style": "diagonal", "text": text, "opacity": opacity,
            "angle": angle, "font_size": font_size, "color": color}
    return layer, info


def _make_tiled(rng, w, h):
    """Diagonal repeated-text watermark layer (Shutterstock-style comp):
    font 18-40px at 256px, angle -30..-45 deg, opacity 0.10-0.35.
    Each tile instance gets its own slight opacity variation, and the
    alpha is feathered — v16's version had identical hard-edged tiles."""
    text = _choice(rng, WORDS)
    if rng.random() < 0.3:
        text += _choice(rng, [" ©", " ™", " .COM", ""])
    angle = rng.uniform(-45, -30)
    opacity = 0.10 + 0.25 * rng.random()  # 0.10-0.35, uniform
    font_size = max(8, int(_randint(rng, 18, 40) * w / 256))
    color = _pick_color(rng)
    shadow = rng.random() < 0.3 and color != (0, 0, 0)
    sprite = _render_text_sprite(rng, text, font_size, color, opacity,
                                 shadow)
    sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    sprite = _renormalize_alpha(sprite, 255 * opacity)
    sprite = _feather_alpha(sprite, rng.uniform(1.0, 2.0) * w / 256)
    # Pre-build a few per-instance opacity variants so tiles are not
    # all identical (real comps vary slightly tile to tile).
    base = np.array(sprite)
    variants = []
    for f in (0.85, 0.95, 1.05, 1.15):
        v = base.copy()
        v[..., 3] = (v[..., 3].astype(np.float32) * f).clip(0, 255).astype(np.uint8)
        variants.append(Image.fromarray(v, "RGBA"))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gap_x = _randint(rng, 20, 80)
    gap_y = _randint(rng, 30, 90)
    step_x = sprite.width + gap_x
    step_y = sprite.height + gap_y
    off_x = _randint(rng, -step_x, 0)
    off_y = _randint(rng, -step_y, 0)
    for y in range(off_y, h, step_y):
        for x in range(off_x, w, step_x):
            # alpha_composite (NOT paste with the sprite as mask —
            # paste would apply the mask alpha a second time and
            # square it, as v16's comment notes).
            layer.alpha_composite(_choice(rng, variants), (x, y))
    info = {"style": "tiled", "text": text, "opacity": opacity,
            "angle": angle, "font_size": font_size, "color": color}
    return layer, info


def _make_footer(rng, w, h):
    """Footer strip: a horizontal band of repeated text along the bottom
    edge (some comp sites stamp the bottom). Font 16-28px at 256px,
    opacity 0.10-0.35, optionally over a very faint translucent band."""
    text = _choice(rng, WORDS)
    opacity = 0.10 + 0.25 * rng.random()  # 0.10-0.35, uniform
    font_size = max(8, int(_randint(rng, 16, 28) * w / 256))
    color = _pick_color(rng)
    shadow = rng.random() < 0.3 and color != (0, 0, 0)
    sprite = _render_text_sprite(rng, text, font_size, color, opacity,
                                 shadow)
    sprite = _feather_alpha(sprite, rng.uniform(1.0, 2.0) * w / 256)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    margin = max(6, int(10 * h / 256))
    strip_h = sprite.height + 2 * margin
    y0 = h - strip_h
    band = rng.random() < 0.5
    if band:
        # Very faint translucent band behind the text (opposite tone
        # to the text so the text still reads). Feathered so its edges
        # are soft, not a hard rectangle.
        band_color = (0, 0, 0) if color[0] > 128 else (255, 255, 255)
        band_alpha = rng.uniform(0.04, 0.10)
        band_img = Image.new("RGBA", (w, strip_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(band_img)
        d.rectangle([0, 0, w - 1, strip_h - 1],
                    fill=_rgba(band_color, int(255 * band_alpha)))
        band_img = _feather_alpha(band_img, 2.0 * w / 256)
        layer.alpha_composite(band_img, (0, y0))
    # Repeat the word across the strip with gaps.
    gap = _randint(rng, 24, 64)
    step = sprite.width + gap
    x = _randint(rng, -step // 2, 0)
    while x < w:
        layer.alpha_composite(sprite, (x, y0 + margin))
        x += step
    info = {"style": "footer", "text": text, "opacity": opacity,
            "angle": 0.0, "font_size": font_size, "color": color,
            "band": band}
    return layer, info


def render_watermark(rng, w, h, style=None):
    """Render one realistic watermark layer for a w x h frame.

    Args:
        rng: stdlib random.Random (same convention as v16).
        w, h: frame size in pixels.
        style: "diagonal", "tiled", or "footer"; None picks at random
            (diagonal 40% / tiled 40% / footer 20%).

    Returns:
        (layer, alpha, info): layer is an RGBA image of the watermark
        (transparent background), alpha is float32 [h, w] in [0, 1]
        (the feathered alpha channel), info is a dict describing the
        render (style, text, opacity, angle, font_size, color).
    """
    if style is None:
        r = rng.random()
        style = "diagonal" if r < 0.4 else ("tiled" if r < 0.8 else "footer")
    if style == "diagonal":
        layer, info = _make_diagonal(rng, w, h)
    elif style == "tiled":
        layer, info = _make_tiled(rng, w, h)
    elif style == "footer":
        layer, info = _make_footer(rng, w, h)
    else:
        raise ValueError(f"unknown watermark style: {style!r} "
                         f"(expected one of {STYLES})")
    alpha = np.array(layer.split()[3], dtype=np.float32) / 255.0
    return layer, alpha, info


def jpeg_recompress(frame, quality):
    """JPEG-recompress one uint8 [h, w, 3] frame at the given quality
    (via a BytesIO buffer, like real stock sites serve) and reload it.
    This bakes JPEG block artifacts into the watermark — part of why
    real comps look different from script-pasted text."""
    buf = io.BytesIO()
    Image.fromarray(frame, "RGB").save(buf, format="JPEG",
                                       quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        return np.array(im.convert("RGB"))


def apply_realistic_watermark(frames, rng, style=None, jpeg=True,
                              jpeg_quality=None):
    """Apply ONE static realistic watermark to every frame of a clip
    (real watermarks do not move).

    Args:
        frames: uint8 [n, h, w, 3] clean frames.
        rng: stdlib random.Random.
        style: "diagonal" / "tiled" / "footer" / None (random mix).
        jpeg: if True (default), JPEG-recompress each frame after
            compositing at one quality sampled per clip (75-90).
            Pass jpeg=False if the caller JPEGs the clean target too
            and wants the pair to stay matched.
        jpeg_quality: fixed quality to use instead of sampling.

    Returns:
        (watermarked_frames, mask) — watermarked is uint8 [n, h, w, 3],
        mask is float32 [n, h, w]: 1.0 where the (feathered) watermark
        alpha > 0.02, DILATED by 1px (same 3x3 max-filter as v16), else
        0.0. Same signature/shape contract as v16's
        overlay_tiled_watermark / overlay_large_diagonal_watermark.
    """
    frames = np.asarray(frames)
    n, fh, fw, _ = frames.shape
    layer, alpha, _info = render_watermark(rng, fw, fh, style=style)
    rgb = np.array(layer.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    # Proper alpha compositing: the photo texture shows through the
    # letters (a is only 0.10-0.35), unlike opaque pasted text.
    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    if jpeg:
        q = jpeg_quality if jpeg_quality is not None else _randint(rng, 75, 90)
        wm = np.stack([jpeg_recompress(wm[t], q) for t in range(n)])
    mask = np.repeat(_dilate_1px((alpha > 0.02).astype(np.float32))[None],
                     n, axis=0)
    return wm, mask
