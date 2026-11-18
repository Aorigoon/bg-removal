"""Synthetic video pair generator: overlay logos on clean videos.

Produces (watermarked clip, clean clip, logo mask) triples for training
the video logo-removal model. Logos vary along every axis that matters
in the real world:

- type: transparent procedural watermark OR opaque LogoDet-3K sticker
- motion: static (50%) or moving — linear drift, bounce, smooth wander
- opacity: 0.3 - 1.0
- size: 3% - 15% of frame width
- position: corners (biased, like real watermarks), edges, or centre
- rotation: small angles for moving logos

The mask is the ground-truth logo region per frame (binary, 1 = logo).
"""

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

CORNER_BIAS = 0.6  # fraction of placements in a corner


def _pick_position(rng: random.Random, fw: int, fh: int, lw: int, lh: int,
                   margin: int = 8) -> tuple[int, int]:
    """Pick a logo top-left position (corners biased)."""
    max_x = max(margin, fw - lw - margin)
    max_y = max(margin, fh - lh - margin)
    if rng.random() < CORNER_BIAS:
        corner = rng.choice(["tl", "tr", "bl", "br"])
        xs = {"tl": margin, "tr": max_x, "bl": margin, "br": max_x}[corner]
        ys = {"tl": margin, "tr": margin, "bl": max_y, "br": max_y}[corner]
        return xs, ys
    if rng.random() < 0.5:  # edge (not corner)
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
    """Where the logo sits in each frame."""

    def __init__(self, kind: str, start: tuple[int, int], frames: int,
                 fw: int, fh: int, lw: int, lh: int, rng: random.Random):
        self.kind = kind
        self.start = start
        self.frames = frames
        self.max_x = max(0, fw - lw)
        self.max_y = max(0, fh - lh)
        # Precompute smooth random-walk offsets.
        self._walk = [(0.0, 0.0)]
        vx, vy = rng.uniform(-2, 2), rng.uniform(-2, 2)
        for _ in range(frames):
            vx += rng.uniform(-1.5, 1.5)
            vy += rng.uniform(-1.5, 1.5)
            vx = max(-3, min(3, vx))
            vy = max(-3, min(3, vy))
            px, py = self._walk[-1]
            self._walk.append((px + vx, py + vy))
        self._drift = (rng.uniform(-60, 60), rng.uniform(-40, 40))
        self._bounce = (rng.uniform(1.5, 4.0), rng.uniform(1.5, 4.0))

    def position(self, t: int) -> tuple[int, int]:
        x0, y0 = self.start
        if self.kind == "static":
            x, y = x0, y0
        elif self.kind == "linear":
            f = t / max(self.frames - 1, 1)
            x, y = x0 + self._drift[0] * f, y0 + self._drift[1] * f
        elif self.kind == "bounce":
            x = x0 + 30 * math.sin(t * 0.12 * self._bounce[0])
            y = y0 + 20 * math.sin(t * 0.09 * self._bounce[1] + 1.0)
        else:  # wander
            dx, dy = self._walk[t]
            x, y = x0 + dx, y0 + dy
        return int(max(0, min(self.max_x, x))), int(max(0, min(self.max_y, y)))


def overlay_logo_on_clip(
    frames: np.ndarray,
    logo: Image.Image,
    rng: random.Random,
    opacity: float | None = None,
    size_frac: float | None = None,
    motion: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Overlay one logo on a clip.

    Args:
        frames: (T, H, W, 3) uint8 clean clip.
        logo: RGBA PIL image.
        opacity: 0.3-1.0 (random if None). Multiplies the logo alpha.
        size_frac: logo width as a fraction of frame width (random if None).
        motion: 'static' | 'linear' | 'bounce' | 'wander' (random if None).

    Returns:
        (watermarked (T, H, W, 3) uint8, mask (T, H, W) float32 in [0, 1],
         meta dict)
    """
    n_frames, fh, fw, _ = frames.shape
    opacity = opacity if opacity is not None else rng.uniform(0.3, 1.0)
    size_frac = size_frac if size_frac is not None else rng.uniform(0.03, 0.15)
    motion = motion if motion is not None else (
        "static" if rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])
    )

    target_w = max(8, int(fw * size_frac))
    scale = target_w / logo.width
    target_h = max(8, int(logo.height * scale))
    logo_rs = logo.resize((target_w, target_h), Image.LANCZOS)

    x0, y0 = _pick_position(rng, fw, fh, target_w, target_h)
    traj = Trajectory(motion, (x0, y0), n_frames, fw, fh, target_w, target_h, rng)
    angle = rng.uniform(-10, 10) if motion != "static" and rng.random() < 0.4 else 0.0

    watermarked = frames.copy()
    mask = np.zeros((n_frames, fh, fw), dtype=np.float32)
    for t in range(n_frames):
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
        patch = watermarked[t, y:y1, x:x1].astype(np.float32)
        watermarked[t, y:y1, x:x1] = (patch * (1 - a) + rgb[:h_, :w_] * a).astype(np.uint8)
        mask[t, y:y1, x:x1] = np.maximum(mask[t, y:y1, x:x1], alpha[:h_, :w_])

    meta = {
        "opacity": round(opacity, 3),
        "size_frac": round(size_frac, 3),
        "motion": motion,
        "angle": round(angle, 1),
        "start": [x0, y0],
        "logo_size": [target_w, target_h],
    }
    return watermarked, mask, meta


def generate_clip(
    clean_frames: np.ndarray,
    logo_bank: list[Image.Image],
    rng: random.Random,
    max_logos: int = 2,
) -> dict:
    """One training sample: clean clip + 1-2 logos overlaid.

    Returns a dict with uint8 'watermarked'/'clean' (T, H, W, 3),
    float32 'mask' (T, H, W), and 'meta' (per-logo params).
    """
    watermarked = clean_frames.copy()
    mask = np.zeros(clean_frames.shape[:1] + clean_frames.shape[1:3], dtype=np.float32)
    n_logos = 1 if rng.random() < 0.7 else min(max_logos, 2)
    metas = []
    for _ in range(n_logos):
        logo = rng.choice(logo_bank)
        watermarked, m, meta = overlay_logo_on_clip(watermarked, logo, rng)
        mask = np.maximum(mask, m)
        metas.append(meta)
    return {
        "watermarked": watermarked,
        "clean": clean_frames,
        "mask": (mask > 0.1).astype(np.float32),
        "meta": metas,
    }


def save_contact_sheet(clip: dict, path: str | Path, cols: int = 3):
    """Save a visual check: rows clean / watermarked / mask-overlay.

    Columns are the first / middle / last frame. Used to verify the
    generator by eye before any training runs.
    """
    wm, clean, mask = clip["watermarked"], clip["clean"], clip["mask"]
    n = wm.shape[0]
    idxs = sorted({0, n // 2, n - 1})[:cols]
    h, w = wm.shape[1], wm.shape[2]
    sheet = np.zeros((3 * h, len(idxs) * w, 3), dtype=np.uint8)
    for j, t in enumerate(idxs):
        sheet[0 * h:1 * h, j * w:(j + 1) * w] = clean[t]
        sheet[1 * h:2 * h, j * w:(j + 1) * w] = wm[t]
        overlay = clean[t].astype(np.float32)
        m = mask[t][..., None]
        red = np.array([255.0, 40.0, 40.0])
        sheet[2 * h:3 * h, j * w:(j + 1) * w] = (
            overlay * (1 - m * 0.6) + red * (m * 0.6)
        ).astype(np.uint8)
    Image.fromarray(sheet).save(path)


def save_clip_npz(clip: dict, path: str | Path):
    """Save a clip triple as a compressed .npz (+ a .meta.json sidecar)."""
    path = Path(path)
    np.savez_compressed(
        path,
        watermarked=clip["watermarked"],
        clean=clip["clean"],
        mask=clip["mask"],
    )
    path.with_suffix(".meta.json").write_text(json.dumps(clip["meta"], indent=1))
