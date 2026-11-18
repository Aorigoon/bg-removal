"""Procedural logo generator (transparent RGBA logos, no downloads needed).

Real logo crops come from LogoDet-3K (see logodet3k.py), but those crops
are opaque photo patches, not transparent watermarks. Semi-transparent
watermarks — the most common thing this model must remove — are generated
here procedurally: text watermarks, geometric marks, and TV-style channel
bugs. This also guarantees the training pipeline works even if no
external dataset is available.

Every function returns a PIL RGBA image with a real alpha channel.
"""

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TEXTS = [
    "SAMPLE", "PREVIEW", "DEMO", "WATERMARK", "DRAFT", "TEST",
    "© 2026", "4K", "HD", "PROOF", "NOT FOR SALE",
    "NOVATEK", "LUMEN", "ORBIT", "PIXEL", "AURA", "VANTA",
    "STOCK", "LICENCED", "GETTY", "SHUTTER", "DREAMSTIME",
]
BUG_TEXTS = ["TV", "HD", "4K", "24", "NEWS", "LIVE", "PRO", "MAX"]

_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/local/share/fonts/DejaVuSans-Bold.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rgba(color: tuple[int, int, int], alpha: int) -> tuple[int, int, int, int]:
    return (color[0], color[1], color[2], alpha)


def make_text_logo(rng: random.Random) -> Image.Image:
    """A text watermark, optionally on a translucent rounded plaque."""
    text = rng.choice(TEXTS)
    size = rng.randint(28, 72)
    font = _font(size)
    # Measure.
    tmp = Image.new("RGBA", (8, 8))
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 18)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if rng.random() < 0.45:
        # Translucent plaque behind the text.
        bg = rng.choice([(0, 0, 0), (255, 255, 255), (20, 20, 120), (120, 0, 0)])
        draw.rounded_rectangle(
            [0, 0, img.width - 1, img.height - 1],
            radius=rng.randint(4, 16),
            fill=_rgba(bg, rng.randint(60, 160)),
        )
    color = rng.choice(
        [(255, 255, 255), (0, 0, 0), (255, 220, 0), (0, 200, 255), (255, 80, 80)]
    )
    alpha = rng.randint(140, 255)
    # Soft shadow for readability (and realism).
    if rng.random() < 0.5:
        draw.text((pad - bbox[0] + 2, pad - bbox[1] + 2), text, font=font,
                  fill=_rgba((0, 0, 0), 120))
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font,
              fill=_rgba(color, alpha))
    if rng.random() < 0.25:
        img = img.rotate(rng.uniform(-18, 18), expand=True, resample=Image.BICUBIC)
    return img


def make_shape_logo(rng: random.Random) -> Image.Image:
    """A geometric mark: circle, ring, star, rounded rect, gradient bar."""
    w = rng.randint(60, 200)
    h = rng.randint(40, 160)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = tuple(rng.randint(0, 255) for _ in range(3))
    alpha = rng.randint(120, 255)
    kind = rng.choice(["circle", "ring", "rect", "star", "bar", "triangle"])
    if kind == "circle":
        draw.ellipse([4, 4, w - 4, h - 4], fill=_rgba(color, alpha))
    elif kind == "ring":
        draw.ellipse([4, 4, w - 4, h - 4], outline=_rgba(color, alpha),
                     width=rng.randint(6, 16))
        draw.ellipse([w // 3, h // 3, 2 * w // 3, 2 * h // 3],
                     fill=_rgba(color, alpha))
    elif kind == "rect":
        draw.rounded_rectangle([4, 4, w - 4, h - 4], radius=rng.randint(6, 24),
                               fill=_rgba(color, alpha))
    elif kind == "star":
        cx, cy, r = w / 2, h / 2, min(w, h) / 2 - 4
        pts = []
        for i in range(10):
            ang = math.pi * i / 5 - math.pi / 2
            rr = r if i % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        draw.polygon(pts, fill=_rgba(color, alpha))
    elif kind == "bar":
        for x in range(w):
            t = x / max(w - 1, 1)
            c2 = tuple(rng.randint(0, 255) for _ in range(3))
            col = tuple(int(color[i] * (1 - t) + c2[i] * t) for i in range(3))
            draw.line([(x, 0), (x, h)], fill=_rgba(col, alpha))
    else:  # triangle
        draw.polygon([(w / 2, 4), (w - 4, h - 4), (4, h - 4)],
                     fill=_rgba(color, alpha))
    return img


def make_channel_bug(rng: random.Random) -> Image.Image:
    """A small TV-style corner bug: rounded square + short text."""
    text = rng.choice(BUG_TEXTS)
    size = rng.randint(22, 40)
    font = _font(size)
    tmp = Image.new("RGBA", (8, 8))
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = rng.randint(6, 12)
    img = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = rng.choice([(200, 0, 0), (0, 90, 200), (0, 0, 0), (255, 140, 0)])
    draw.rounded_rectangle([0, 0, img.width - 1, img.height - 1],
                           radius=rng.randint(4, 10),
                           fill=_rgba(bg, rng.randint(150, 235)))
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font,
              fill=(255, 255, 255, 255))
    return img


def random_logo(rng: random.Random) -> Image.Image:
    """One random procedural logo (weighted by real-world frequency)."""
    roll = rng.random()
    if roll < 0.45:
        return make_text_logo(rng)
    if roll < 0.75:
        return make_shape_logo(rng)
    return make_channel_bug(rng)


def generate_logo_bank(n: int, seed: int = 0, out_dir: str | Path | None = None):
    """Generate n procedural logos; optionally save them as PNGs.

    Returns a list of PIL RGBA images.
    """
    rng = random.Random(seed)
    logos = [random_logo(rng) for _ in range(n)]
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, logo in enumerate(logos):
            logo.save(out / f"synth_{i:04d}.png")
    return logos
