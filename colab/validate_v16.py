#!/usr/bin/env python3
"""Local validation for v16_train.py + bg_removal_v16_colab.ipynb
(torch CPU, no training, no GPU).

Checks (same bar as the v15 validation, plus the v16-specific ones):
  1. param split: backbone 21.86M / head 0.47M exact.
  2. gradients finite in ALL modules after a v16_losses backward pass.
  3. dice_pos / iou_pos are floats on a positive batch and None on an
     all-clean batch (monitor fix).
  4. tiled watermark opacity in [0.08, 0.45] across seeds (kept from v15).
  5. LARGE DIAGONAL watermark: opacity in [0.10, 0.35]; mask is
     diagonal (PCA principal-axis angle 15-45 deg), spans the frame
     (bbox width >= 65% of the frame, height >= 25%); strokes thick
     (median vertical run >= 5px, vs 2-4px for tiled); the rendered
     watermark is clearly visible (mean |input - clean| over
     GT-positive pixels > 20/255 averaged over seeds — well above
     JPEG-noise level ~3-14); dilated mask is a superset of the bare
     mask with every extra pixel within Chebyshev distance 1.
  6. MIX: over 200 sampled generate_clip calls, tiled and
     large-diagonal batches occur roughly half each of the 50%
     watermark share (25% / 25% overall).
  7. v16 recipe values: STEPS 6000, backbone LR 5e-5, head LR 5e-5,
     v15 baseline recorded (PSNR 40.14, IoU 0.533, dense 0.0042).
  8. notebook: 28 cells; model/generator/loss cells match v16_train.py
     verbatim; all Python code cells compile; no stale v15 OUTPUT
     identifiers (base-checkpoint v15 references are intentional).
  9. Drive-space patch (kept from v15): CKPT_EVERY == 1500
     (checkpoints at 1500/3000/4500/6000 + final); the outputs zip is
     gone from the script AND the notebook (no zip_outputs, no
     bg_removal_v16_outputs filename, no stale 500-step interval);
     the training loop uses CKPT_EVERY in both.
"""
import json
import math
import os
import random
import sys
from pathlib import Path

import torch

# v16_train.py mkdirs /content/output at import; /content may not exist
# on this VM (Colab always has it) — create it first, no code change.
os.makedirs("/content/output/samples", exist_ok=True)

sys.path.insert(0, "/home/hatch/workspace/bg-removal-colab")
import v16_train as V

HERE = Path("/home/hatch/workspace/bg-removal-colab")
CHECKS = []


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    CHECKS.append(bool(cond))
    # NOTE: non-aborting on purpose — every section runs and the final
    # summary reports the exact pass/fail count, so one failed check
    # (e.g. visibility) never hides the other results.


# --- 1. param split ---
model = V.VideoLogoRemoval(base=V.BASE, temp_channels=V.TEMP_CHANNELS)
backbone, head = [], []
for name, p in model.named_parameters():
    (head if name.split(".")[0] in V.HEAD_PREFIXES else backbone).append(p)
n_b = sum(p.numel() for p in backbone) / 1e6
n_h = sum(p.numel() for p in head) / 1e6
print(f"backbone: {n_b:.2f}M  head: {n_h:.2f}M  total: {n_b + n_h:.2f}M")
check(abs(n_b - 21.86) < 0.01, "backbone 21.86M exact")
check(abs(n_h - 0.47) < 0.01, "head 0.47M exact")

# --- 2. gradients finite in ALL modules + 3. monitor fix ---
torch.manual_seed(0)
B, T, H, W = 2, 1, 256, 256
wm = torch.rand(B, T, 3, H, W)
clean = torch.rand(B, T, 3, H, W)
mask = torch.zeros(B, T, 1, H, W)
mask[0, :, :, 100:140, 60:200] = 1.0  # clip 0 positive, clip 1 clean
batch = {"watermarked": wm, "clean": clean, "mask": mask}
out = model.forward_clip(wm)
loss, parts = V.v16_losses(out, batch)
check(isinstance(parts["dice_pos"], float), "dice_pos is a float (positive batch)")
check(isinstance(parts["iou_pos"], float), "iou_pos is a float (positive batch)")
check(0.0 <= parts["dice_pos"] <= 1.0, f"dice_pos in [0,1] ({parts['dice_pos']:.4f})")
check(0.0 <= parts["iou_pos"] <= 1.0, f"iou_pos in [0,1] ({parts['iou_pos']:.4f})")
loss.backward()
bad = [n for n, p in model.named_parameters()
       if p.grad is not None and not torch.isfinite(p.grad).all()]
check(not bad, f"gradients finite in ALL modules ({len(bad)} bad)")
mods = set()
for n, p in model.named_parameters():
    if p.grad is not None:
        mods.add(n.split(".")[0])
print("modules with grads:", sorted(mods))
for m in ("stem", "stage1", "gru", "detect", "up1", "up2", "up3", "out_conv"):
    check(m in mods, f"grads flow into {m}")

# all-clean batch -> dice_pos / iou_pos None (no crash, no fake number)
batch_clean = {"watermarked": wm, "clean": clean,
               "mask": torch.zeros(B, T, 1, H, W)}
loss2, parts2 = V.v16_losses(model.forward_clip(wm), batch_clean)
check(parts2["dice_pos"] is None, "dice_pos None on all-clean batch")
check(parts2["iou_pos"] is None, "iou_pos None on all-clean batch")
# history-append line must survive None values
hist = {"step": 1, **{k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in parts2.items()}}
check(hist["dice_pos"] is None, "history stores null for dice_pos on clean batch")

# --- 4. tiled opacity range across seeds (kept from v15) ---
opacities = []
for seed in range(8):
    rng = random.Random(seed)
    layer, alpha = V.make_tiled_watermark(rng, 256, 256)
    opacities.append(float(alpha.max()))
print("tiled sampled max-alpha (== opacity):", [round(o, 3) for o in opacities])
# allow one uint8 quantization step below 0.08: the rotation
# renormalization sets peak alpha to floor(255*opacity)/255, so a sampled
# opacity of 0.0804 lands at 20/255 = 0.078 — still the sampled value.
check(all(0.08 - 1 / 255 <= o <= 0.45 for o in opacities),
      "tiled opacity in [0.08, 0.45] for all seeds (1 uint8 step tolerance)")
check(any(o < 0.15 for o in opacities),
      "faint tiled samples exist below v14's 0.15 floor (floor actually lowered)")

# --- 5. LARGE DIAGONAL watermark checks ---
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

diag_opacities, visibilities, bare_visibilities, angles, widths, heights, med_runs = [], [], [], [], [], [], []
for seed in range(8):
    rng = random.Random(seed)
    layer, alpha = V.make_large_diagonal_watermark(rng, 256, 256)
    diag_opacities.append(float(alpha.max()))
    bare = (alpha > 0.02).astype(np.float32)
    dil = V._dilate_1px(bare)
    # diagonal: PCA principal-axis angle of the mask pixels
    ys, xs = np.nonzero(bare > 0)
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1).astype(np.float64)
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, int(np.argmax(vals))]
    ang = math.degrees(math.atan2(vy, vx))
    ang = ((ang + 90) % 180) - 90  # normalize to [-90, 90]
    angles.append(abs(ang))
    # span: bbox of the mask
    widths.append(int(xs.max() - xs.min() + 1))
    heights.append(int(ys.max() - ys.min() + 1))
    # stroke thickness: median vertical run of the dilated mask
    runs = []
    for col in dil.T:
        cur = 0
        for v in col:
            if v > 0:
                cur += 1
            else:
                if cur > 0:
                    runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
    med_runs.append(float(np.median(runs)) if runs else 0.0)
    # visibility: mean |watermarked - clean| over GT-positive (dilated
    # mask) pixels, on random frames (deterministic per seed). Also
    # record the same number over the BARE mask (the watermark's own
    # pixels — the dilation halo is a training-target aid, not watermark)
    # so the report can show both; the check itself uses the dilated
    # mask, as specified.
    np.random.seed(seed)
    frames = np.random.randint(0, 256, (1, 256, 256, 3), dtype=np.uint8)
    wm_f, m_dil = V.overlay_large_diagonal_watermark(frames, random.Random(seed))
    delta = np.abs(wm_f.astype(np.float32) - frames.astype(np.float32))
    visibilities.append(float(delta[0][m_dil[0] > 0].mean()))
    bare_visibilities.append(float(delta[0][bare > 0].mean()))
print("diag sampled max-alpha (== opacity):", [round(o, 3) for o in diag_opacities])
print("diag PCA |angle| deg:", [round(a, 1) for a in angles])
print("diag bbox width/height px:", list(zip(widths, heights)))
print("diag median vertical run px:", [round(r, 1) for r in med_runs])
print("diag visibility mean |d| /255 (dilated GT mask):",
      [round(v, 1) for v in visibilities],
      "avg:", round(float(np.mean(visibilities)), 1))
print("diag visibility mean |d| /255 (bare mask, for reference):",
      [round(v, 1) for v in bare_visibilities],
      "avg:", round(float(np.mean(bare_visibilities)), 1))
check(all(0.10 - 1 / 255 <= o <= 0.35 for o in diag_opacities),
      "large-diagonal opacity in [0.10, 0.35] for all seeds (1 uint8 step tolerance)")
check(all(15 <= a <= 45 for a in angles),
      "large-diagonal mask is diagonal (PCA angle 15-45 deg, about -30)")
check(all(w >= 0.65 * 256 for w in widths),
      "large-diagonal mask spans the frame (bbox width >= 65% of 256px)")
check(all(h >= 0.25 * 256 for h in heights),
      "large-diagonal mask has diagonal extent (bbox height >= 25% of 256px)")
check(all(r >= 5.0 for r in med_runs),
      "large-diagonal strokes are thick (median vertical run >= 5px, vs 2-4px tiled)")
check(float(np.mean(visibilities)) > 20.0,
      f"large-diagonal watermark clearly visible (mean |d| {np.mean(visibilities):.1f}/255 > 20, JPEG noise is ~3-14)")

# dilation check on one large-diagonal sample
rng = random.Random(7)
layer, alpha = V.make_large_diagonal_watermark(rng, 256, 256)
bare = (alpha > 0.02).astype(np.float32)
dil = V._dilate_1px(bare)
check(bool(((dil > 0) & (bare == 0)).any()), "dilated large-diag mask has extra pixels")
check(bool(((dil > 0) | (bare > 0)).sum() == (dil > 0).sum()),
      "dilated large-diag mask is a superset of the bare mask")
pad = np.pad(bare, 1, mode="constant")
win = sliding_window_view(pad, (3, 3))
near = win.max(axis=(2, 3)) > 0
check(bool(((dil > 0) <= near).all()),
      "every dilated large-diag pixel is within 1px of a bare pixel")
check(float(dil.mean()) > float(bare.mean()), "dilated large-diag mask covers more area")
# the returned overlay mask must equal the dilated mask for the same seed
np.random.seed(7)
frames = np.random.randint(0, 256, (1, 256, 256, 3), dtype=np.uint8)
_, m2 = V.overlay_large_diagonal_watermark(frames, random.Random(7))
check(bool((m2[0] == dil).all()),
      "overlay_large_diagonal_watermark returns the dilated mask")

# --- 6. MIX: tiled vs large-diagonal roughly half each of the 50% share ---
# Count BATCHES, not overlay calls: the pasted branch can call
# overlay_logo twice in one batch (30% of pasted batches paste 2
# logos), so a per-call counter over-counts pasted and under-counts
# clean. Each generate_clip call contributes at most one entry per
# type; an empty set means a clean hard-negative batch.
bank = [V.random_logo(random.Random(1000 + i)) for i in range(3)]
counts = {"tiled": 0, "diag": 0, "pasted": 0, "clean": 0}
_orig_tiled = V.overlay_tiled_watermark
_orig_diag = V.overlay_large_diagonal_watermark
_orig_logo = V.overlay_logo
current = set()


def _count_tiled(frames, rng):
    current.add("tiled")
    return _orig_tiled(frames, rng)


def _count_diag(frames, rng):
    current.add("diag")
    return _orig_diag(frames, rng)


def _count_logo(frames, logo, rng, static=False):
    current.add("pasted")
    return _orig_logo(frames, logo, rng, static=static)


V.overlay_tiled_watermark = _count_tiled
V.overlay_large_diagonal_watermark = _count_diag
V.overlay_logo = _count_logo
try:
    for i in range(200):
        current.clear()
        rng = random.Random(5000 + i)
        np.random.seed(6000 + i)
        clean = np.random.randint(0, 256, (1, 256, 256, 3), dtype=np.uint8)
        V.generate_clip(clean, bank, rng, static=False)
        if not current:
            counts["clean"] += 1
        for t in current:
            counts[t] += 1
finally:
    V.overlay_tiled_watermark = _orig_tiled
    V.overlay_large_diagonal_watermark = _orig_diag
    V.overlay_logo = _orig_logo
print("mix counts over 200 generate_clip calls:", counts)
# n=200, p=0.25 -> mean 50, sd ~6.1; use a wide [30, 70] band (3+ sigma)
check(30 <= counts["tiled"] <= 70,
      f"tiled share ~25% ({counts['tiled']}/200)")
check(30 <= counts["diag"] <= 70,
      f"large-diagonal share ~25% ({counts['diag']}/200)")
check(0.6 <= counts["tiled"] / max(counts["diag"], 1) <= 1.67,
      "tiled and large-diagonal roughly half each of the 50% share")
check(25 <= counts["pasted"] <= 55,
      f"pasted share ~20% ({counts['pasted']}/200)")
check(45 <= counts["clean"] <= 75,
      f"clean share ~30% ({counts['clean']}/200)")

# --- 7. v16 recipe values ---
check(V.STEPS == 6000, f"STEPS == 6000 ({V.STEPS})")
check(V.LR_BACKBONE == 5e-5, f"backbone LR == 5e-5 ({V.LR_BACKBONE})")
check(V.LR_HEAD == 5e-5, f"head LR == 5e-5 ({V.LR_HEAD})")
check(V.POS_WEIGHT == 25.0 and V.DICE_WEIGHT == 2.0
      and V.AMP_WEIGHT == 1.0 and V.FP_WEIGHT == 1.0,
      "loss weights unchanged (BCE pw 25 + Dice x2 + amp x1 + FP x1)")
check(V.V15_BASELINE == {"psnr": 40.14, "mask_iou": 0.533},
      "v15 baseline recorded (PSNR 40.14, IoU 0.533)")
check(V.V15_DENSE_FRAC == 0.0042, "v15 dense frac recorded (0.0042)")
check(V.V14_BASELINE == {"psnr": 34.74, "mask_iou": 0.286},
      "v14 baseline kept (PSNR 34.74, IoU 0.286)")

# --- 8. notebook checks ---
nb = json.loads((HERE / "bg_removal_v16_colab.ipynb").read_text())
cells = nb["cells"]
check(len(cells) == 28, f"notebook has 28 cells ({len(cells)})")
script = (HERE / "v16_train.py").read_text()


def src_of(cell):
    return "".join(cell.get("source", []))


a = script.index("# ------------------------------------------------------------------- ffc")
b = script.index("# ------------------------------------------------------------------ logos")
c = script.index("# ------------------------------------------------------------------ losses")
d = script.index("def setup_data():")
check(src_of(cells[10]) == script[a:b].rstrip() + "\n", "cell 10 == model slice from v16_train.py")
check(src_of(cells[11]) == script[b:c].rstrip() + "\n", "cell 11 == generator slice from v16_train.py")
check(src_of(cells[12]) == script[c:d].rstrip() + "\n", "cell 12 == loss slice from v16_train.py")
full = "\n".join(src_of(c) for c in cells)
for stale in ("demo_v15", "bg_removal_v15_outputs", "training_curves_v15",
              "eval_results_v15", "results_summary_v15", "checkpoint_v15_step",
              "v15_step", "def v15_losses", "v15_losses(", "v15_train.py",
              "V15_CKPT",
              "bg_removal_v16_outputs", "zip_outputs", "step % 500"):
    check(stale not in full, f"no stale v15 output identifier: {stale}")
for want in ("def v16_losses", "0.08 + 0.37 * rng.random()",
             "0.10 + 0.25 * rng.random()", "rng.randint(48, 90)",
             "make_large_diagonal_watermark", "overlay_large_diagonal_watermark",
             "restore_v15", "V15_SRC_CKPT", "BASE_CKPT", "V15_BASELINE",
             "STEPS = 6000", "CKPT_EVERY = 1500", "step % CKPT_EVERY",
             "mode < 0.25"):
    check(want in full, f"v16 marker present in notebook: {want}")
for i, cell in enumerate(cells):
    if cell["cell_type"] == "code":
        lines = [ln.lstrip() for ln in src_of(cell).splitlines() if ln.strip()]
        if any(ln.startswith("!") or ln.startswith("%") for ln in lines):
            continue
        try:
            compile(src_of(cell), f"cell {i}", "exec")
        except SyntaxError as e:
            check(False, f"cell {i} compiles: {e}")
            break
else:
    check(True, "all Python code cells compile")

# --- 9. Drive-space patch (kept from v15): checkpoint interval + no outputs zip ---
check(V.CKPT_EVERY == 1500, f"CKPT_EVERY == 1500 ({V.CKPT_EVERY})")
check(V.STEPS % V.CKPT_EVERY == 0,
      "6000 steps divisible by 1500 (intermediates at 1500/3000/4500/6000 + final)")
check([s for s in range(V.CKPT_EVERY, V.STEPS + 1, V.CKPT_EVERY)]
      == [1500, 3000, 4500, 6000],
      "intermediate checkpoints land at 1500/3000/4500/6000")
check(not hasattr(V, "zip_outputs"), "zip_outputs() removed from the script")
check("zip_outputs" not in script, "no zip_outputs reference in v16_train.py")
check("bg_removal_v16_outputs" not in script,
      "no outputs-zip filename in v16_train.py")
check("step % 500" not in script, "no stale 500-step interval in v16_train.py")
check("step % CKPT_EVERY" in script, "training loop uses CKPT_EVERY (script)")
check("step % CKPT_EVERY" in full, "training loop uses CKPT_EVERY (notebook)")
check("bg_removal_v16_outputs" not in full,
      "no outputs-zip filename in notebook")
check("zip -r" not in full, "no shell zip command left in notebook")

n_pass = sum(CHECKS)
print(f"\nv16 VALIDATION: {n_pass}/{len(CHECKS)} checks passed")
if n_pass < len(CHECKS):
    print("FAILED checks are listed above with FAIL — see the report for"
          " the visibility analysis (dilated-mask mean vs the >20 target).")
sys.exit(0 if n_pass == len(CHECKS) else 1)
