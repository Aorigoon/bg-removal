#!/usr/bin/env python3
"""Build v16_train.py (Colab standalone script) from v15_train.py.

v16 change (data/target, NOT a loss-weight tweak and NOT a new
architecture): v15 FAILED the full bar but SOLVED the synthetic side —
PSNR 40.14 (bar >25 PASS), synthetic mask IoU 0.533 positive-only
(bar >0.3 PASS, ~2x v14's 0.286), real mask_mean 0.0362 (bar <=0.30
PASS). The failure is ONLY real-image transfer: dense Dreamstime
frac>0.5 @512 = 0.0042 (bar >= 0.10 FAIL), wordmark still clearly
legible. (The notebook's own summary headline says "RESULT: PASS"
but that covers only the two synthetic bars — the full bar, including
dense + wordmark legibility, FAILED.) Diagnosis: the model detects
synthetic watermarks well, but training NEVER showed it a large single
diagonal wordmark like the real Dreamstime/Shutterstock ones (one big
text spanning the whole frame diagonally + a swirl logo). Training only
had small tiled repeats (font 18-40px) and small pasted logos.

v16 changes ONLY these (everything else = v15 exactly):
  1. NEW large single diagonal wordmark augmentation
     (make_large_diagonal_watermark + overlay_large_diagonal_watermark):
     ONE large text (font 48-90px at 256px) rotated about -30 deg
     across the whole frame, plus a simple circular/swirl graphic at
     the text's left end to mimic the Dreamstime swirl. Opacity
     0.10-0.35. GT mask = alpha thresholded the same way as the tiled
     path, then 1px-dilated (same 3x3 max-filter helper).
  2. MIX: of the 50% "tiled" share, HALF the batches use the new
     large-diagonal watermark and half the existing tiled watermark —
     effective mix 25% tiled / 25% large-diagonal / 20% pasted /
     30% clean. No other mix change.
  3. Base checkpoint = v15 final (NOT v14): restore from Drive
     MyDrive/bg-removal-v15/checkpoint_v15.pt first, then v14
     (MyDrive/bg-removal-v14/checkpoint_v14.pt), then v7
     (MyDrive/bg-removal-v7/checkpoint_v7.pt) — fail-fast with a
     clear message if none exists.
  4. Output folder MyDrive/bg-removal-v16/ everywhere.
Loss weights are UNCHANGED (v12's: BCE pos_weight 25 + Dice x2 +
amplitude x1 + FP penalty x1 + recon L1 + 2x hole + 0.5x temporal) —
the loss is proven sensitive; no loss sweep. STEPS 6000, backbone LR
5e-5, head LR 5e-5, tiled opacity 0.08-0.45, font 18-40px for tiled,
1px-dilated GT masks, 70% single-frame / 30% 8-frame clips, same eval
+ real acceptance + same bar. DRIVE-FIRST: MyDrive/bg-removal-v16/,
checkpoints every 1500 steps (CKPT_EVERY = 1500, kept from the v15
Drive-space patch) + final, NO outputs zip (kept from the patch).
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v15_train.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


V16_DOCSTRING = '''"""Video Logo Removal — v16 large-diagonal wordmark fine-tune from v15 (Colab).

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
"""'''


LARGE_DIAG_BLOCK = '''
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

'''


def build(text):
    t = text

    # --- blanket version rename: every lowercase "v15" in v15_train.py
    # is a reference to THIS version (output identifiers, comments,
    # prints) — all become v16. The v15-as-PREVIOUS-version strings
    # (base checkpoint path/folder, baselines, restore_v15) are
    # introduced AFTER this step, so they survive. Verified: 77
    # occurrences, all version references (V15_CKPT / ck15 are
    # uppercase / differently-cased and handled separately below).
    assert t.count("v15") == 77, f"expected 77 'v15' occurrences, found {t.count('v15')}"
    t = t.replace("v15", "v16")
    t = rep_all(t, "V15_CKPT", "V16_CKPT", "V15_CKPT -> V16_CKPT", minimum=7)
    t = rep_all(t, "ck15", "ck16", "ck15 -> ck16", minimum=3)

    # --- docstring (replaced AFTER the blanket rename, so its v15
    # mentions as the previous version survive) ---
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V16_DOCSTRING + t[end:]

    # --- config comments: steps/LRs unchanged, wording -> v15 base ---
    t = rep_once(t,
        "STEPS = 6000            # v16: backbone-LR + long fine-tune steps from v14",
        "STEPS = 6000            # v16: large-diagonal fine-tune steps from v15 (same count as v15)",
        "STEPS comment")
    t = rep_once(t,
        "LR_BACKBONE = 5e-5        # v16: encoder + ConvGRU + decoder LR (v14's 1e-5 could barely move the 21.86M backbone in 2500 steps — 5e-5 lets it adapt; head keeps 5e-5)",
        "LR_BACKBONE = 5e-5        # v16: encoder + ConvGRU + decoder LR (same as v15 — 5e-5 lets the backbone adapt; head keeps 5e-5)",
        "LR_BACKBONE comment")
    t = rep_once(t,
        "LR_HEAD = 5e-5            # v16: detection-head LR (same as v14 / v9-v12 head LR)",
        "LR_HEAD = 5e-5            # v16: detection-head LR (same as v15 / v14 / v9-v12 head LR)",
        "LR_HEAD comment")
    t = rep_once(t,
        "CKPT_EVERY = 1500        # v16 Drive-space patch: 500 -> 1500 (boyzain340 Drive 3.14 GB free; 12 checkpoints + zip would not fit)",
        "CKPT_EVERY = 1500        # v16 (kept from v15): Drive-space patch — 500 -> 1500 (boyzain340 Drive 3.14 GB free; 12 checkpoints + zip would not fit)",
        "CKPT_EVERY comment")

    # --- CHANGE 3: base checkpoint = v15 (fallback v14, fallback v7) ---
    t = rep_once(t,
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v16 FALLBACK: v7 final (only if no v14 checkpoint)',
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v16 FALLBACK: v7 final (only if no v15/v14 checkpoint)',
        "V7_CKPT comment")
    t = rep_once(t,
        'V16_CKPT = Path("/content/checkpoint_v16.pt")  # v16 OUTPUT',
        'V16_CKPT = Path("/content/checkpoint_v16.pt")  # v16 OUTPUT\n'
        'V15_SRC_CKPT = Path("/content/checkpoint_v15.pt")  # v16 SOURCE: v15 final',
        "V15_SRC_CKPT definition")
    t = rep_once(t,
        'V14_SRC_CKPT = Path("/content/checkpoint_v14.pt")  # v16 SOURCE: v14 final',
        'V14_SRC_CKPT = Path("/content/checkpoint_v14.pt")  # v16 FALLBACK: v14 final (only if no v15 checkpoint)',
        "V14_SRC_CKPT comment")

    # --- v15 baseline (the run v16 must beat on the dense test) ---
    t = rep_once(t,
        'V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}\n'
        "V14_DENSE_FRAC = 0.0001",
        'V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}\n'
        "V14_DENSE_FRAC = 0.0001\n"
        "# v15 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED\n"
        "# the full bar but SYNTHETIC SOLVED): PSNR 40.14, IoU 0.533 (bar\n"
        "# >0.3 PASS, ~2x v14's 0.286), dense frac>0.5 0.0042 (bar >= 0.10\n"
        "# FAIL — the real wordmark is still clearly legible). v15's\n"
        "# recipe (backbone LR 5e-5, 6000 steps, opacity 0.08-0.45)\n"
        "# fixed synthetic detection (IoU 0.286 -> 0.533) but training\n"
        "# NEVER showed a large single diagonal wordmark — only small\n"
        "# tiled repeats and small pasted logos — so the model still\n"
        "# cannot transfer to real Dreamstime/Shutterstock comps. v16\n"
        "# must beat it on the dense test. Only PSNR / IoU / dense are\n"
        "# recorded for v15 (SSIM and F1 were not reported).\n"
        'V15_BASELINE = {"psnr": 40.14, "mask_iou": 0.533}\n'
        "V15_DENSE_FRAC = 0.0042",
        "v15 baseline")

    # --- mount_drive: DRIVE_V15 + restore_v15 ---
    t = rep_once(t,
        "DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (fallback checkpoint)\n"
        "DRIVE_V14 = None       # v14 folder: MyDrive/bg-removal-v14 (v16 source checkpoint)",
        "DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (fallback checkpoint)\n"
        "DRIVE_V14 = None       # v14 folder: MyDrive/bg-removal-v14 (v16 fallback checkpoint)\n"
        "DRIVE_V15 = None       # v15 folder: MyDrive/bg-removal-v15 (v16 source checkpoint)",
        "DRIVE_V15 global")
    t = rep_once(t,
        "    global DRIVE_OUT, DRIVE_V7, DRIVE_V14",
        "    global DRIVE_OUT, DRIVE_V7, DRIVE_V14, DRIVE_V15",
        "mount_drive globals")
    t = rep_once(t,
        '    DRIVE_V7 = root / "bg-removal-v7"  # v7 fallback checkpoint lives here\n'
        '    DRIVE_V14 = root / "bg-removal-v14"  # v16 SOURCE: v14 final checkpoint lives here',
        '    DRIVE_V7 = root / "bg-removal-v7"  # v7 fallback checkpoint lives here\n'
        '    DRIVE_V14 = root / "bg-removal-v14"  # v16 FALLBACK: v14 final checkpoint lives here\n'
        '    DRIVE_V15 = root / "bg-removal-v15"  # v16 SOURCE: v15 final checkpoint lives here',
        "mount_drive DRIVE_V15")
    t = rep_once(t,
        'def restore_v14(name, dest_dir):\n'
        '    """Copy the v14 source checkpoint from the v14 Drive folder."""\n'
        '    src = DRIVE_V14 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v14)")\n'
        '        return dest\n'
        '    return None',
        'def restore_v14(name, dest_dir):\n'
        '    """Copy the v14 source checkpoint from the v14 Drive folder."""\n'
        '    src = DRIVE_V14 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v14)")\n'
        '        return dest\n'
        '    return None\n'
        '\n'
        '\n'
        'def restore_v15(name, dest_dir):\n'
        '    """Copy the v15 source checkpoint from the v15 Drive folder."""\n'
        '    src = DRIVE_V15 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v15)")\n'
        '        return dest\n'
        '    return None',
        "restore_v15 function")

    # --- CHANGE 1: large diagonal watermark (insert before generate_clip) ---
    t = rep_once(t,
        "def generate_clip(clean, bank, rng, static=False):",
        LARGE_DIAG_BLOCK.lstrip("\n") + "def generate_clip(clean, bank, rng, static=False):",
        "large-diagonal block insert")

    # --- tiled docstring/opacity comments: v16 keeps the v15 recipe ---
    t = rep_once(t,
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.08..0.45\n"
        "    (v16: faint-to-VISIBLE, like real comps — v14's 0.15..0.45 floor\n"
        "    taught the model a too-high visibility threshold, so the real\n"
        "    (fainter) wordmark fell below it; the 0.08 floor brings faint\n"
        "    watermarks back while the 0.45 top keeps clearly-visible ones),\n"
        "    font 18..40px at 256px frames (strokes 2-4px wide).\n"
        "    \"\"\"",
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.08..0.45\n"
        "    (v16: kept from v15 — faint-to-VISIBLE, like real comps; v14's\n"
        "    0.15..0.45 floor taught the model a too-high visibility\n"
        "    threshold, so the real (fainter) wordmark fell below it; the\n"
        "    0.08 floor brings faint watermarks back while the 0.45 top\n"
        "    keeps clearly-visible ones),\n"
        "    font 18..40px at 256px frames (strokes 2-4px wide).\n"
        "    \"\"\"",
        "tiled docstring")
    t = rep_once(t,
        "    opacity = 0.08 + 0.37 * rng.random()  # v16: 0.08-0.45, uniform — faint end restored (v14's 0.15 floor taught a too-high threshold), top kept",
        "    opacity = 0.08 + 0.37 * rng.random()  # v16: 0.08-0.45, uniform — kept from v15 (faint end restored; v14's 0.15 floor taught a too-high threshold)",
        "tiled opacity comment")

    # --- CHANGE 2: generate_clip mix 25% tiled / 25% large-diagonal ---
    t = rep_once(t,
        "    # v16 mix (same as v14/v13/v12): 50% tiled FAINT-TO-VISIBLE watermark\n"
        "    # (opacity 0.08-0.45, 1px-dilated GT mask) only, 20% pasted logos\n"
        "    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's\n"
        "    # mask fired >0.5 falsely in sky/texture, so the head must learn\n"
        "    # \"no watermark here\"). No \"both\" case: the tiled watermark\n"
        "    # (faint to visible) is the target the detection head must learn.",
        "    # v16 mix: 25% tiled + 25% LARGE DIAGONAL wordmark (the two\n"
        "    # halves of the 50% watermark share — half the batches get the\n"
        "    # small tiled repeats, half get ONE big diagonal wordmark like\n"
        "    # the real Dreamstime/Shutterstock comps) / 20% pasted logos\n"
        "    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's\n"
        "    # mask fired >0.5 falsely in sky/texture, so the head must learn\n"
        "    # \"no watermark here\"). No \"both\" case: the watermark (tiled\n"
        "    # or large-diagonal, faint to visible) is the target the\n"
        "    # detection head must learn.",
        "mix comment")
    t = rep_once(t,
        "    mode = rng.random()\n"
        "    if mode < 0.5:\n"
        "        wm, m = overlay_tiled_watermark(wm, rng)\n"
        "        mask = np.maximum(mask, m)\n"
        "    elif mode < 0.7:",
        "    mode = rng.random()\n"
        "    if mode < 0.25:\n"
        "        wm, m = overlay_tiled_watermark(wm, rng)\n"
        "        mask = np.maximum(mask, m)\n"
        "    elif mode < 0.5:\n"
        "        wm, m = overlay_large_diagonal_watermark(wm, rng)\n"
        "        mask = np.maximum(mask, m)\n"
        "    elif mode < 0.7:",
        "mix thresholds 25/25/20/30")

    # --- v16_losses docstring: loss terms are v15's (unchanged) ---
    t = rep_once(t,
        '    """v16 losses: v14\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +',
        '    """v16 losses: v15\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +',
        "losses docstring")

    # --- load block: v15 first, v14 fallback, v7 fallback, fail-fast ---
    t = rep_once(t,
        '    # --- Load v14 final checkpoint (fallback v7) + FULL UNFREEZE (v16) ------\n'
        '    restore_v14("checkpoint_v14.pt", "/content")\n'
        '    if not V14_SRC_CKPT.exists():\n'
        '        restore_v7("checkpoint_v7.pt", "/content")\n'
        '    if V14_SRC_CKPT.exists():\n'
        '        BASE_CKPT = V14_SRC_CKPT\n'
        '        print(f"base checkpoint: v14 final ({BASE_CKPT})")\n'
        '    elif V7_CKPT.exists():\n'
        '        BASE_CKPT = V7_CKPT\n'
        '        print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")\n'
        '    else:\n'
        '        raise AssertionError(\n'
        '            "FAIL FAST: neither checkpoint_v14.pt (Drive "\n'
        '            "MyDrive/bg-removal-v14/) nor checkpoint_v7.pt (Drive "\n'
        '            "MyDrive/bg-removal-v7/) was found — v16 fine-tunes from the "\n'
        '            "v14 final checkpoint. Refusing to train from scratch.")',
        '    # --- Load v15 final checkpoint (fallback v14, fallback v7) + FULL UNFREEZE (v16) ------\n'
        '    restore_v15("checkpoint_v15.pt", "/content")\n'
        '    if not V15_SRC_CKPT.exists():\n'
        '        restore_v14("checkpoint_v14.pt", "/content")\n'
        '    if not V15_SRC_CKPT.exists() and not V14_SRC_CKPT.exists():\n'
        '        restore_v7("checkpoint_v7.pt", "/content")\n'
        '    if V15_SRC_CKPT.exists():\n'
        '        BASE_CKPT = V15_SRC_CKPT\n'
        '        print(f"base checkpoint: v15 final ({BASE_CKPT})")\n'
        '    elif V14_SRC_CKPT.exists():\n'
        '        BASE_CKPT = V14_SRC_CKPT\n'
        '        print(f"base checkpoint: v14 final fallback ({BASE_CKPT})")\n'
        '    elif V7_CKPT.exists():\n'
        '        BASE_CKPT = V7_CKPT\n'
        '        print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")\n'
        '    else:\n'
        '        raise AssertionError(\n'
        '            "FAIL FAST: neither checkpoint_v15.pt (Drive "\n'
        '            "MyDrive/bg-removal-v15/) nor checkpoint_v14.pt (Drive "\n'
        '            "MyDrive/bg-removal-v14/) nor checkpoint_v7.pt (Drive "\n'
        '            "MyDrive/bg-removal-v7/) was found — v16 fine-tunes from the "\n'
        '            "v15 final checkpoint. Refusing to train from scratch.")',
        "load block v15-first fallback")
    t = rep_once(t,
        '    _base = V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE',
        '    _base = (V15_BASELINE if BASE_CKPT == V15_SRC_CKPT else\n'
        '             V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE)',
        "base baseline 3-way")

    # --- differential-LR comment (v15 recipe kept) ---
    t = rep_once(t,
        "    # backbone 5e-5 (v14 features adapt at this LR — 1e-5 could\n"
        "    # barely move the 21.86M backbone in 2500 steps),",
        "    # backbone 5e-5 (v15 recipe kept — 5e-5 lets the backbone\n"
        "    # adapt; head keeps 5e-5),",
        "differential-LR comment")

    # --- config loss string (final checkpoint metadata) ---
    t = rep_once(t,
        '                               "loss": "v16 backbone-LR + long fine-tune from v14 (6000 steps, "',
        '                               "loss": "v16 large-diagonal fine-tune from v15 (6000 steps, "',
        "config loss string")
    t = rep_once(t,
        '                                       "0.5x temporal, mix 50% tiled (0.08-0.45, 1px-dilated "',
        '                                       "0.5x temporal, mix 25% tiled + 25% large-diagonal "',
        "config loss string mix")

    # --- summary: dense comment + prints + JSON ---
    t = rep_once(t,
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321, v13 0.0226, v14 0.0001. The bar is dense frac>0.5 >= 0.10 at 512px",
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321, v13 0.0226, v14 0.0001, v15 0.0042. The bar is dense frac>0.5 >= 0.10 at 512px",
        "summary dense comment")
    t = rep_once(t,
        '    print("VIDEO LOGO REMOVAL — v16 BACKBONE-LR + LONG FINE-TUNE RESULTS")',
        '    print("VIDEO LOGO REMOVAL — v16 LARGE-DIAGONAL FINE-TUNE RESULTS")',
        "results header")
    t = rep_once(t,
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}]")',
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}, v15: {V15_BASELINE[\'psnr\']}]")',
        "PSNR print v15")
    t = rep_once(t,
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}] (positive-only)")',
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}, v15: {V15_BASELINE[\'mask_iou\']}] (positive-only)")',
        "IoU print v15")
    t = rep_once(t,
        '    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, dense 512px 0.0335):")',
        '    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v12 dense 0.0321, v13 dense 0.0226, v14 dense 0.0001, v15 dense 0.0042):")',
        "real-acceptance print")
    t = rep_once(t,
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,\n',
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,\n'
        '         "v15_baseline": V15_BASELINE,\n',
        "summary json baseline")
    t = rep_once(t,
        '         "v13_dense_frac": V13_DENSE_FRAC,\n'
        '         "v14_dense_frac": V14_DENSE_FRAC,',
        '         "v13_dense_frac": V13_DENSE_FRAC,\n'
        '         "v14_dense_frac": V14_DENSE_FRAC,\n'
        '         "v15_dense_frac": V15_DENSE_FRAC,',
        "summary json dense frac")

    # --- sanity ---
    for stale in ("demo_v15", "bg_removal_v15_outputs",
                  "training_curves_v15", "eval_results_v15", "results_summary_v15",
                  "checkpoint_v15_step", "v15_step", "def v15_losses", "v15_losses(",
                  "v15_train.py", "V15_CKPT", "ck15",
                  "0.15 + 0.30 * rng.random()", "STEPS = 2500",
                  "LR_BACKBONE = 1e-5", "v15_losses",
                  "zip_outputs", "bg_removal_v16_outputs", "step % 500"):
        assert stale not in t, f"stale v15 identifier left: {stale}"
    # base-checkpoint v15 references must survive exactly 4x
    assert t.count("checkpoint_v15.pt") == 4, \
        f"checkpoint_v15.pt count {t.count('checkpoint_v15.pt')} (docstring + V15_SRC_CKPT + restore_v15 call + fail-fast)"
    assert t.count("bg-removal-v15") == 5, \
        f"bg-removal-v15 count {t.count('bg-removal-v15')} (docstring + DRIVE_V15 global + mount + restore print + fail-fast)"
    for want in ("def v16_losses", "_dilate_1px", "dice_pos", "iou_pos",
                 "0.08 + 0.37 * rng.random()", "0.10 + 0.25 * rng.random()",
                 "rng.randint(18, 40)", "rng.randint(48, 90)",
                 "make_large_diagonal_watermark", "overlay_large_diagonal_watermark",
                 "LARGE_DIAG_TEXTS", "_paste_centered",
                 "V15_BASELINE", "V15_DENSE_FRAC", "mask_iou_all",
                 "eval_pos_clips", "restore_v15", "restore_v14", "DRIVE_V15",
                 "BASE_CKPT", "V15_SRC_CKPT", "V14_SRC_CKPT",
                 "STEPS = 6000", "LR_BACKBONE = 5e-5",
                 "checkpoint_v16.pt", "bg-removal-v16",
                 "CKPT_EVERY = 1500", "step % CKPT_EVERY",
                 "mode < 0.25", "mode < 0.5", "mode < 0.7"):
        assert want in t, f"v16 marker missing: {want}"
    assert "FP_WEIGHT" in t, "FP_WEIGHT missing"
    assert "POS_WEIGHT = 25.0" in t and "DICE_WEIGHT = 2.0" in t, "loss weights changed!"
    return t


def main():
    src = SRC.read_text()
    out = build(src)
    (HERE / "v16_train.py").write_text(out)
    print("wrote v16_train.py")


if __name__ == "__main__":
    main()
