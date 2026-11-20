#!/usr/bin/env python3
"""Build v14_train.py (Colab standalone script) from v13_train.py.

v14 change (DATA/TARGET fix, NOT a loss-weight tweak and NOT a new
architecture): the v13 diagnosis (verified: no code bug — Dice is
correct, GT masks align exactly with the logos, loss is sensitive,
gradients flow in all modules) proved the failure is the training
TARGET itself:
  (1) tiled watermarks were mostly INVISIBLE — opacity 0.05-0.20
      (mean ~0.10), 1-3px strokes, pixel change ~3-14 levels, at/below
      JPEG noise. The head had nothing to learn from.
  (2) the GT mask is a 1-2px skeleton while the head's finest feature
      map is 128x128 — sub-pixel, caps IoU ~0.15 even for a perfect
      prediction.
  (3) diffuse-prediction equilibrium (~0.2 everywhere).
  (4) "Dice stuck ~1.0" is a MONITORING artifact: 30% of batches are
      CLEAN (empty GT), and Dice on an empty target is ~1.0 for ANY
      nonzero prediction — so the log always showed Dice ~0.93-1.0
      even while the head learned nothing.

v14 changes ONLY these (one variable: data/target):
  1. make_tiled_watermark: opacity 0.15-0.45 (uniform) and font
     18-40px at 256px, so strokes are 2-4px wide and clearly visible
     like real Shutterstock/Dreamstime comps.
  2. overlay_tiled_watermark: the tiled GT mask is DILATED by 1px
     (3x3 max-filter) instead of the bare (alpha > 0.02) skeleton.
     Pasted-logo path unchanged.
  3. Monitor fix: Dice/IoU are logged on POSITIVE clips only (clips
     whose GT mask has pixels) in the training log and in the eval
     summary — clean batches no longer inflate the numbers.
Everything else = v13 recipe exactly: full unfreeze (backbone 21.86M
@ lr 1e-5, head 0.47M @ lr 5e-5, OneCycleLR), v12 loss weights,
2500 steps, batch 2, 256px, same mix (50/20/30), same eval + real
acceptance + same bar. Base checkpoint is v7 (NOT v13 — v13 is worse:
PSNR 35.70, IoU 0.119, dense frac 0.0226). Drive-FIRST to
MyDrive/bg-removal-v14/ (standing rule).
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v13_train.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


V14_DOCSTRING = '''"""Video Logo Removal — v14 data/target fix fine-tune from v7 (Colab).

Standalone version of the v14 notebook: fine-tunes the v7 final checkpoint
(checkpoint_v7.pt) for 2500 steps, training ALL 22.33M parameters
(encoder + ConvGRU + decoder + detection head) with differential LRs
(backbone 1e-5, head 5e-5) — the same recipe as v13. v14 is a DATA/TARGET
fix, not another structural change: the v13 diagnosis (verified, no code
bug — Dice is correct, GT masks align exactly with the logos, loss is
sensitive, gradients flow in all modules) proved the failure is the
training TARGET itself: (1) tiled watermarks were mostly INVISIBLE at
opacity 0.05-0.20 (mean ~0.10), 1-3px strokes, pixel change ~3-14 levels
— at/below JPEG noise, so the head had nothing to learn from; (2) the GT
mask is a 1-2px skeleton while the head's finest feature map is 128x128
— sub-pixel, caps IoU ~0.15 even for a perfect prediction; (3) a
diffuse-prediction equilibrium (~0.2 everywhere). So v14 makes the
watermarks VISIBLE (opacity 0.15-0.45, font 18-40px, strokes 2-4px) and
DILATES the tiled GT mask by 1px (3x3 max-filter) so the target is
learnable at the head's resolution. It also fixes the monitor: Dice/IoU
are now logged on POSITIVE clips only — "Dice stuck ~1.0" was a
monitoring artifact (30% clean batches always score Dice ~1.0 for any
nonzero prediction).

Loss keeps v12's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 +
amplitude penalty x1 + false-positive penalty x1) plus the recon terms
(L1 + 2x hole + 0.5x temporal). Mix is v12's: 50% tiled VISIBLE
watermarks (opacity 0.15-0.45) / 20% pasted logos / 30% CLEAN hard
negatives. Single-frame emphasis kept from v7: 70% 1-frame batches, 30%
8-frame clips (half STATIC).

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v14) immediately after creation. Never only
/content — v4+v5 were lost that way. The v7 source checkpoint is
restored from Drive MyDrive/bg-removal-v7 if it is not local.

Run in a Colab runtime with a T4 GPU (account aoricstudio@gmail.com —
boyzain340's GPU is usage-limited; the v7 checkpoint was copied into
aoricstudio's Drive MyDrive/bg-removal-v7/ for the v13 run):
    %run v14_train.py
or from a shell:  python v14_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25)
— mask IoU/F1 are now averaged over POSITIVE clips only (clips that
actually have a logo); the all-clip means are kept as mask_iou_all /
mask_f1_all for comparability; (b) REAL-IMAGE acceptance test: the 3
Shutterstock comps at 256 and 512 PLUS the dense Dreamstime image
(Lago Antorno 103752677) at 512, saved to Drive bg-removal-v14/real-test/.
Acceptance bar: dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30
(anti-over-fire guard) AND the wordmark visually illegible in the
compare image.

Outputs in /content AND Drive: checkpoint_v14.pt, demo_v14.mp4, output/
(eval JSONs, contact sheets, curves, real-test/) and
bg_removal_v14_outputs.zip.
"""'''


def build(text):
    t = text

    # --- docstring ---
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V14_DOCSTRING + t[end:]

    # --- global versioned renames (identifiers + paths only) ---
    for old, new in [
        ("checkpoint_v13_step", "checkpoint_v14_step"),
        ("checkpoint_v13.pt", "checkpoint_v14.pt"),
        ("demo_v13.mp4", "demo_v14.mp4"),
        ("training_curves_v13.json", "training_curves_v14.json"),
        ("eval_results_v13.json", "eval_results_v14.json"),
        ("results_summary_v13.json", "results_summary_v14.json"),
        ("bg_removal_v13_outputs.zip", "bg_removal_v14_outputs.zip"),
        ("bg-removal-v13", "bg-removal-v14"),
        ("v13_step{step}.png", "v14_step{step}.png"),
        ("V13_CKPT", "V14_CKPT"),
        ("ck13 = torch.load", "ck14 = torch.load"),
        ("ck13.get(", "ck14.get("),
        ("ck13[\"model\"]", "ck14[\"model\"]"),
        ("v13_losses", "v14_losses"),
    ]:
        t = rep_all(t, old, new, f"rename {old}")

    # --- config comments: v13 -> v14 (version, not recipe) ---
    t = rep_once(t,
        "STEPS = 2500            # v13: full-unfreeze fine-tune steps from v7",
        "STEPS = 2500            # v14: data/target-fix fine-tune steps from v7",
        "STEPS comment")
    t = rep_once(t,
        "LR_BACKBONE = 1e-5        # v13: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)",
        "LR_BACKBONE = 1e-5        # v14: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)",
        "LR_BACKBONE comment")
    t = rep_once(t,
        "LR_HEAD = 5e-5            # v13: detection-head LR (same as the v9-v12 head LR)",
        "LR_HEAD = 5e-5            # v14: detection-head LR (same as the v9-v12 head LR)",
        "LR_HEAD comment")
    t = rep_once(t,
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v13 SOURCE: v7 final',
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v14 SOURCE: v7 final',
        "V7_CKPT comment")
    t = rep_once(t,
        'V14_CKPT = Path("/content/checkpoint_v14.pt")  # v13 OUTPUT',
        'V14_CKPT = Path("/content/checkpoint_v14.pt")  # v14 OUTPUT',
        "V14_CKPT comment")
    t = rep_once(t,
        'DRIVE_OUT = None       # v13 folder: MyDrive/bg-removal-v14',
        'DRIVE_OUT = None       # v14 folder: MyDrive/bg-removal-v14',
        "DRIVE_OUT comment")

    # --- v13 baseline (the run v14 must beat) ---
    t = rep_once(t,
        "# v12 baseline (most recent run, Kaggle CPU, head-only — the run v13\n"
        "# must beat on mask IoU): PSNR 33.26, IoU 0.090, dense frac>0.5 0.0321.\n"
        "V12_BASELINE = {\"psnr\": 33.26, \"ssim\": 0.980, \"mask_iou\": 0.090,\n"
        "                \"mask_f1\": 0.117, \"flicker\": 0.0}\n"
        "V12_DENSE_FRAC = 0.0321",
        "# v12 baseline (Kaggle CPU, head-only): PSNR 33.26, IoU 0.090, dense\n"
        "# frac>0.5 0.0321.\n"
        "V12_BASELINE = {\"psnr\": 33.26, \"ssim\": 0.980, \"mask_iou\": 0.090,\n"
        "                \"mask_f1\": 0.117, \"flicker\": 0.0}\n"
        "V12_DENSE_FRAC = 0.0321\n"
        "# v13 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED the\n"
        "# bar): PSNR 35.70, IoU 0.119, dense frac>0.5 0.0226. v14 must beat\n"
        "# it on mask IoU AND the dense test. v13's failure was data/target,\n"
        "# not code (diagnosis verified: no bug — Dice correct, GT masks\n"
        "# aligned, gradients finite; tiled watermarks were mostly invisible\n"
        "# at opacity 0.05-0.20 with 1-2px masks). Only PSNR / IoU / dense\n"
        "# are recorded for v13 (SSIM and F1 were not reported).\n"
        "V13_BASELINE = {\"psnr\": 35.70, \"mask_iou\": 0.119}\n"
        "V13_DENSE_FRAC = 0.0226",
        "v13 baseline")

    # --- CHANGE 1: make_tiled_watermark — visible opacity + bigger font ---
    t = rep_once(t,
        "    Returns (layer_rgba, alpha_mask): layer is an RGBA image with the\n"
        "    repeated text tiled across the full frame, alpha_mask is float32 in\n"
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.05..0.20\n"
        "    (v8: faint end only, squared to weight the faintest), font 12..28px\n"
        "    at 256px frames.\n"
        "    \"\"\"",
        "    Returns (layer_rgba, alpha_mask): layer is an RGBA image with the\n"
        "    repeated text tiled across the full frame, alpha_mask is float32 in\n"
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.15..0.45\n"
        "    (v14: clearly VISIBLE, like real Shutterstock/Dreamstime comps —\n"
        "    v13's 0.05..0.20 was mostly invisible: pixel change ~3-14 levels,\n"
        "    at/below JPEG noise, so the head had nothing to learn from),\n"
        "    font 18..40px at 256px frames (strokes 2-4px wide).\n"
        "    \"\"\"",
        "tiled docstring")
    t = rep_once(t,
        "    opacity = 0.05 + 0.15 * rng.random() ** 2  # v8: 0.05-0.20, faint-weighted",
        "    opacity = 0.15 + 0.30 * rng.random()  # v14: 0.15-0.45, uniform — visible like real comps",
        "opacity 0.05-0.20 -> 0.15-0.45")
    t = rep_once(t,
        "    font_size = max(8, int(rng.randint(12, 28) * w / 256))",
        "    font_size = max(8, int(rng.randint(18, 40) * w / 256))  # v14: 18-40px, strokes 2-4px",
        "font 12-28 -> 18-40")

    # --- CHANGE 2: overlay_tiled_watermark — 1px-dilated GT mask ---
    t = rep_once(t,
        'def overlay_tiled_watermark(frames, rng):\n'
        '    """Apply ONE static tiled watermark to every frame of a clip (real\n'
        '    watermarks do not move). Returns (watermarked_frames, mask) — mask is\n'
        '    1.0 where the watermark alpha > 0.02, else 0.0."""\n'
        '    n, fh, fw, _ = frames.shape\n'
        '    layer, alpha = make_tiled_watermark(rng, fw, fh)\n'
        '    rgb = np.array(layer.convert("RGB"), dtype=np.float32)\n'
        '    a = alpha[..., None]\n'
        '    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)\n'
        '    mask = np.repeat((alpha > 0.02).astype(np.float32)[None], n, axis=0)\n'
        '    return wm, mask',
        'def _dilate_1px(mask2d):\n'
        '    """Dilate a binary mask by 1px with a 3x3 max-filter (pure numpy,\n'
        '    no scipy — keeps the generator dependency-free). v14: the bare\n'
        '    (alpha > 0.02) tiled mask is a 1-2px skeleton while the head\'s\n'
        '    finest feature map is 128x128, so the skeleton is sub-pixel and\n'
        '    caps IoU ~0.15 even for a perfect prediction. Dilation gives\n'
        '    strokes + a 1px border (~4-6px at 256px, 2-3px at 128x128)."""\n'
        '    p = np.pad(mask2d, 1, mode="constant")\n'
        '    out = np.zeros_like(mask2d)\n'
        '    for dy in range(3):\n'
        '        for dx in range(3):\n'
        '            out = np.maximum(out, p[dy:dy + mask2d.shape[0],\n'
        '                                    dx:dx + mask2d.shape[1]])\n'
        '    return out\n'
        '\n'
        '\n'
        'def overlay_tiled_watermark(frames, rng):\n'
        '    """Apply ONE static tiled watermark to every frame of a clip (real\n'
        '    watermarks do not move). Returns (watermarked_frames, mask) — mask is\n'
        '    1.0 where the watermark alpha > 0.02, DILATED by 1px (3x3 max-filter),\n'
        '    else 0.0. v14: the bare skeleton was 1-2px wide (sub-pixel at the\n'
        '    head\'s 128x128 finest map) — dilation gives strokes + a 1px border.\n'
        '    The pasted-logo path (overlay_logo) is UNCHANGED."""\n'
        '    n, fh, fw, _ = frames.shape\n'
        '    layer, alpha = make_tiled_watermark(rng, fw, fh)\n'
        '    rgb = np.array(layer.convert("RGB"), dtype=np.float32)\n'
        '    a = alpha[..., None]\n'
        '    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)\n'
        '    mask = np.repeat(_dilate_1px((alpha > 0.02).astype(np.float32))[None], n, axis=0)\n'
        '    return wm, mask',
        "dilate tiled GT mask")

    # --- generate_clip comment: FAINT -> VISIBLE ---
    t = rep_once(t,
        "    # v13 mix (v12's, NOT v8's 60/20/20): 50% tiled FAINT watermark\n"
        "    # only, 20% pasted logos only, 30% CLEAN frames as hard negatives\n"
        "    # (mask all zeros — v7's mask fired >0.5 falsely in sky/texture,\n"
        "    # so the head must learn \"no watermark here\"). No \"both\" case: the\n"
        "    # faint tiled watermark is the target the detection head must\n"
        "    # learn. static=True forces pasted logos to stay still (tiled\n"
        "    # watermarks are always static) — used with static clips so\n"
        "    # detection must work from appearance alone.",
        "    # v14 mix (same as v13/v12): 50% tiled VISIBLE watermark\n"
        "    # (opacity 0.15-0.45, 1px-dilated GT mask) only, 20% pasted logos\n"
        "    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's\n"
        "    # mask fired >0.5 falsely in sky/texture, so the head must learn\n"
        "    # \"no watermark here\"). No \"both\" case: the visible tiled\n"
        "    # watermark is the target the detection head must learn.\n"
        "    # static=True forces pasted logos to stay still (tiled\n"
        "    # watermarks are always static) — used with static clips so\n"
        "    # detection must work from appearance alone.",
        "mix comment FAINT -> VISIBLE")

    # --- loss-weight comments: v13 -> v14 (weights UNCHANGED) ---
    t = rep_once(t,
        "POS_WEIGHT = 25.0  # v13 (v12 midpoint): between v8's 50 (over-fired, mask_mean",
        "POS_WEIGHT = 25.0  # v14 (kept from v13/v12): between v8's 50 (over-fired, mask_mean",
        "POS_WEIGHT comment")
    t = rep_once(t,
        "DICE_WEIGHT = 2.0  # v13 (kept from v8/v12): Dice weight in the mask loss",
        "DICE_WEIGHT = 2.0  # v14 (kept from v8/v12): Dice weight in the mask loss",
        "DICE_WEIGHT comment")
    t = rep_once(t,
        "AMP_WEIGHT = 1.0   # v13 (kept from v8/v12): amplitude-penalty weight",
        "AMP_WEIGHT = 1.0   # v14 (kept from v8/v12): amplitude-penalty weight",
        "AMP_WEIGHT comment")
    t = rep_once(t,
        "FP_WEIGHT = 1.0    # v13 (v12): false-positive penalty, mean(mask^2) over",
        "FP_WEIGHT = 1.0    # v14 (kept from v13/v12): false-positive penalty, mean(mask^2) over",
        "FP_WEIGHT comment")

    # --- CHANGE 3: v14_losses — positive-only Dice/IoU in the parts dict ---
    start = t.index("def v14_losses(out, batch):")
    end = t.index("def setup_data():")
    v14_losses = '''def v14_losses(out, batch):
    """v14 losses: v13's loss terms UNCHANGED (mask: BCE pos_weight 25 +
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
    # v14 MONITOR FIX: positive-only Dice/IoU (see docstring).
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


'''
    t = t[:start] + v14_losses + t[end:]

    # --- crops Drive fallback comment: v13 NEW -> v14 kept ---
    t = rep_once(t,
        "    # v13 NEW: if the zip was not uploaded to /content, look in the\n"
        "    # v13 Drive folder (place logodet3k_crops.zip in",
        "    # v14 (kept from v13): if the zip was not uploaded to /content, look in the\n"
        "    # v14 Drive folder (place logodet3k_crops.zip in",
        "crops fallback comment")
    t = rep_once(t,
        '    """Zip the v13 deliverables for download + Drive (skips missing files)."""',
        '    """Zip the v14 deliverables for download + Drive (skips missing files)."""',
        "zip docstring")

    # --- remaining v13 mentions in prints / config / summary ---
    t = rep_once(t,
        "    # --- Load v7 final checkpoint + FULL UNFREEZE (v13) ------",
        "    # --- Load v7 final checkpoint + FULL UNFREEZE (v14, same as v13) ------",
        "freeze comment")
    t = rep_once(t,
        "        f\"FAIL FAST: {V7_CKPT} is missing — v13 fine-tunes from the v7 \"",
        "        f\"FAIL FAST: {V7_CKPT} is missing — v14 fine-tunes from the v7 \"",
        "fail-fast message")
    t = rep_once(t,
        "    # v13: NO frozen parameters — every param trains (encoder +",
        "    # v14: NO frozen parameters — every param trains (encoder +",
        "full-unfreeze comment")
    t = rep_once(t, 'print(f"v13 fine-tune checkpoint already complete ({V14_CKPT}) — skipping to eval")',
                 'print(f"v14 fine-tune checkpoint already complete ({V14_CKPT}) — skipping to eval")',
                 "resume print")
    t = rep_once(t, 'print(f"v13 fine-tune done in {train_time / 60:.1f} min")',
                 'print(f"v14 fine-tune done in {train_time / 60:.1f} min")',
                 "done print")
    t = rep_once(t,
        "            # v13 single-frame training (kept from v7): 70% of batches are",
        "            # v14 single-frame training (kept from v7): 70% of batches are",
        "loop comment")
    # --- history append: None-safe rounding (dice_pos/iou_pos can be null) ---
    t = rep_once(t,
        '            history.append({"step": step, "clip_len": clip_len, "static": static,\n'
        '                            **{k: round(v, 4) for k, v in parts.items()}})',
        '            history.append({"step": step, "clip_len": clip_len, "static": static,\n'
        '                            **{k: (round(v, 4) if isinstance(v, float) else v)\n'
        '                               for k, v in parts.items()}})',
        "history None-safe rounding")
    # --- log line: dice_pos / iou_pos (positive-only headline metrics) ---
    t = rep_once(t,
        '            if step % LOG_EVERY == 0:\n'
        '                el = time.time() - t0\n'
        '                done = step - start_step + 1\n'
        '                print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
        '                      f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
        '                      f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
        '                      f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
        '                      f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
        '                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)',
        '            if step % LOG_EVERY == 0:\n'
        '                el = time.time() - t0\n'
        '                done = step - start_step + 1\n'
        '                # v14: headline Dice/IoU are POSITIVE-only (dice_pos /\n'
        '                # iou_pos); the batch "dice" is kept for continuity but\n'
        '                # is inflated by clean batches (see v14_losses).\n'
        '                _dp = f"{parts[\'dice_pos\']:.4f}" if parts[\'dice_pos\'] is not None else "n/a"\n'
        '                _ip = f"{parts[\'iou_pos\']:.4f}" if parts[\'iou_pos\'] is not None else "n/a"\n'
        '                print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
        '                      f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
        '                      f"dice_pos {_dp} iou_pos {_ip} "\n'
        '                      f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
        '                      f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
        '                      f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
        '                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)',
        "log line dice_pos/iou_pos")
    # --- config loss string ---
    t = rep_once(t,
        '                               "loss": "v13 full-unfreeze fine-tune from v7 (2500 steps, "\n'
        '                                       "backbone lr 1e-5, head lr 5e-5, mask loss: BCE "\n'
        '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
        '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
        '                                       "0.5x temporal, mix 50% tiled (0.05-0.20) / 20% "\n'
        '                                       "pasted / 30% clean hard negatives)"}},',
        '                               "loss": "v14 data/target-fix fine-tune from v7 (2500 steps, "\n'
        '                                       "backbone lr 1e-5, head lr 5e-5, mask loss: BCE "\n'
        '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
        '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
        '                                       "0.5x temporal, mix 50% tiled (0.15-0.45, 1px-dilated "\n'
        '                                       "GT) / 20% pasted / 30% clean hard negatives)"}},',
        "config loss string")
    # --- CHANGE 3 (eval): positive-only mask IoU/F1 ---
    t = rep_once(t,
        "    model.eval()\n"
        "    eval_rng = random.Random(999)\n"
        "    psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []\n"
        "    per_clip = []",
        "    model.eval()\n"
        "    eval_rng = random.Random(999)\n"
        "    psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []\n"
        "    ious_pos, f1s_pos, ious03_pos, f1s03_pos = [], [], [], []\n"
        "    per_clip = []",
        "eval pos lists")
    t = rep_once(t,
        "            psnrs.append(p)\n"
        "            ssims.append(s)\n"
        "            ious.append(iou)\n"
        "            f1s.append(f1)\n"
        "            ious03.append(iou3)\n"
        "            f1s03.append(f13)\n"
        "            flicks.append(fl)\n"
        "            per_clip.append({\"clip\": i, \"psnr\": round(p, 2), \"ssim\": round(s, 3),\n"
        "                             \"mask_iou\": round(iou, 3), \"mask_f1\": round(f1, 3),\n"
        "                             \"flicker\": round(fl, 4)})",
        "            psnrs.append(p)\n"
        "            ssims.append(s)\n"
        "            ious.append(iou)\n"
        "            f1s.append(f1)\n"
        "            ious03.append(iou3)\n"
        "            f1s03.append(f13)\n"
        "            flicks.append(fl)\n"
        "            # v14 MONITOR FIX: headline mask IoU/F1 are POSITIVE clips\n"
        "            # only — a clean clip scores IoU 1.0 by the empty/empty\n"
        "            # convention (mask_iou_f1 returns 1.0, 1.0 when the union\n"
        "            # is empty) and inflates the mean. The all-clip means are\n"
        "            # kept as mask_iou_all / mask_f1_all for comparability.\n"
        "            has_logo = bool(batch[\"mask\"].sum() > 0)\n"
        "            if has_logo:\n"
        "                ious_pos.append(iou)\n"
        "                f1s_pos.append(f1)\n"
        "                ious03_pos.append(iou3)\n"
        "                f1s03_pos.append(f13)\n"
        "            per_clip.append({\"clip\": i, \"psnr\": round(p, 2), \"ssim\": round(s, 3),\n"
        "                             \"mask_iou\": round(iou, 3), \"mask_f1\": round(f1, 3),\n"
        "                             \"has_logo\": has_logo, \"flicker\": round(fl, 4)})",
        "eval per-clip positive tracking")
    t = rep_once(t,
        "    eval_metrics = {\"psnr\": round(float(np.mean(psnrs)), 2),\n"
        "                    \"ssim\": round(float(np.mean(ssims)), 3),\n"
        "                    \"mask_iou\": round(float(np.mean(ious)), 3),\n"
        "                    \"mask_f1\": round(float(np.mean(f1s)), 3),\n"
        "                    \"mask_iou_03\": round(float(np.mean(ious03)), 3),\n"
        "                    \"mask_f1_03\": round(float(np.mean(f1s03)), 3),\n"
        "                    \"flicker\": round(float(np.mean(flicks)), 4)}\n"
        "    print(f\"\\nEVAL MEAN ({EVAL_CLIPS} held-out clips): {eval_metrics}\")",
        "    _npos = len(ious_pos)  # v14: clips that actually had a logo\n"
        "    eval_metrics = {\"psnr\": round(float(np.mean(psnrs)), 2),\n"
        "                    \"ssim\": round(float(np.mean(ssims)), 3),\n"
        "                    \"mask_iou\": round(float(np.mean(ious_pos)), 3) if _npos else 0.0,\n"
        "                    \"mask_f1\": round(float(np.mean(f1s_pos)), 3) if _npos else 0.0,\n"
        "                    \"mask_iou_03\": round(float(np.mean(ious03_pos)), 3) if _npos else 0.0,\n"
        "                    \"mask_f1_03\": round(float(np.mean(f1s03_pos)), 3) if _npos else 0.0,\n"
        "                    \"mask_iou_all\": round(float(np.mean(ious)), 3),\n"
        "                    \"mask_f1_all\": round(float(np.mean(f1s)), 3),\n"
        "                    \"eval_pos_clips\": _npos,\n"
        "                    \"flicker\": round(float(np.mean(flicks)), 4)}\n"
        "    print(f\"\\nEVAL MEAN ({EVAL_CLIPS} held-out clips, {_npos} with a logo — \"\n"
        "          f\"mask IoU/F1 are positive-only): {eval_metrics}\")",
        "eval_metrics positive-only")
    # --- summary: v13 baseline in prints + JSON ---
    t = rep_once(t,
        "    # The DENSE test is the key one: v7 removed only 0-20% of the\n"
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321. The bar is dense frac>0.5 >= 0.10 at 512px AND real\n"
        "    # mask_mean <= 0.30 (the anti-over-fire guard — v8 was ~0.47)\n"
        "    # AND the wordmark visually illegible in the compare image\n"
        "    # (human judgement — the script can only check the numbers).",
        "    # The DENSE test is the key one: v7 removed only 0-20% of the\n"
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321, v13 0.0226. The bar is dense frac>0.5 >= 0.10 at 512px\n"
        "    # AND real mask_mean <= 0.30 (the anti-over-fire guard — v8 was\n"
        "    # ~0.47) AND the wordmark visually illegible in the compare image\n"
        "    # (human judgement — the script can only check the numbers).",
        "summary comment")
    t = rep_once(t,
        '    print("VIDEO LOGO REMOVAL — v13 FULL-UNFREEZE FINE-TUNE RESULTS")',
        '    print("VIDEO LOGO REMOVAL — v14 DATA/TARGET-FIX FINE-TUNE RESULTS")',
        "results header")
    t = rep_once(t,
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}]")',
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}]")',
        "PSNR print v13")
    t = rep_once(t,
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}]")',
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}] (positive-only)")',
        "IoU print v13")
    t = rep_once(t,
        '    print(f"  v13 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        '    print(f"  v14 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        "ft time print")
    t = rep_once(t,
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "real_image_eval": real_results, "real_accepted": real_ok,\n'
        '         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
        '         "dense_bar": 0.10, "real_mean": round(real_mean, 4),\n'
        '         "real_mean_bar": 0.30,\n'
        '         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,\n'
        '         "v12_dense_frac": V12_DENSE_FRAC,',
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "v13_baseline": V13_BASELINE,\n'
        '         "real_image_eval": real_results, "real_accepted": real_ok,\n'
        '         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
        '         "dense_bar": 0.10, "real_mean": round(real_mean, 4),\n'
        '         "real_mean_bar": 0.30,\n'
        '         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,\n'
        '         "v12_dense_frac": V12_DENSE_FRAC,\n'
        '         "v13_dense_frac": V13_DENSE_FRAC,',
        "summary json")

    # --- sanity ---
    assert "checkpoint_v13" not in t, "checkpoint_v13 left"
    assert "bg-removal-v13" not in t, "bg-removal-v13 left"
    assert "demo_v13" not in t and "bg_removal_v13" not in t, "v13 file left"
    assert "training_curves_v13" not in t, "training_curves_v13 left"
    assert "eval_results_v13" not in t, "eval_results_v13 left"
    assert "results_summary_v13" not in t, "results_summary_v13 left"
    assert "V13_CKPT" not in t and "ck13" not in t, "V13_CKPT/ck13 left"
    assert "v13_step" not in t, "v13_step left"
    assert "def v13_losses" not in t, "v13_losses left"
    assert "v13_losses(" not in t, "v13_losses call left"
    assert "def v14_losses" in t, "v14_losses missing"
    assert "dice_pos" in t and "iou_pos" in t, "positive-only monitor missing"
    assert "_dilate_1px" in t, "_dilate_1px missing"
    assert "0.15 + 0.30 * rng.random()" in t, "new opacity missing"
    assert "rng.randint(18, 40)" in t, "new font size missing"
    assert "V13_BASELINE" in t and "V13_DENSE_FRAC" in t, "v13 baseline missing"
    assert "mode < 0.5" in t and "mode < 0.7" in t, "v12 mix missing"
    assert "FP_WEIGHT" in t, "FP_WEIGHT missing"
    assert "mask_iou_all" in t and "eval_pos_clips" in t, "eval positive-only missing"
    return t


def main():
    src = SRC.read_text()
    out = build(src)
    (HERE / "v14_train.py").write_text(out)
    print("wrote v14_train.py")


if __name__ == "__main__":
    main()
