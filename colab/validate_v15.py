#!/usr/bin/env python3
"""Local validation for v15_train.py + bg_removal_v15_colab.ipynb
(torch CPU, no training, no GPU).

Checks (same bar as the v14 validation, plus the v15-specific ones):
  1. param split: backbone 21.86M / head 0.47M exact.
  2. gradients finite in ALL modules after a v15_losses backward pass.
  3. dice_pos / iou_pos are floats on a positive batch and None on an
     all-clean batch (monitor fix).
  4. tiled watermark opacity in [0.08, 0.45] across seeds (faint end
     restored — v14's 0.15 floor taught a too-high threshold).
  5. dilated GT mask: superset of the bare (alpha > 0.02) mask, every
     extra pixel within Chebyshev distance 1 of a bare pixel, and
     strictly more pixels (strokes + 1px border).
  6. bare-mask stroke width sanity: median horizontal run >= 2px.
  7. v15 recipe values: STEPS 6000, backbone LR 5e-5, head LR 5e-5.
  8. notebook: 28 cells; model/generator/loss cells match v15_train.py
     verbatim; all Python code cells compile; no stale v14 OUTPUT
     identifiers (base-checkpoint v14 references are intentional).
  9. Drive-space patch: CKPT_EVERY == 1500 (checkpoints at
     1500/3000/4500/6000 + final); the outputs zip is gone from the
     script AND the notebook (no zip_outputs, no bg_removal_v15_outputs
     filename, no stale 500-step interval); the training loop uses
     CKPT_EVERY in both.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/hatch/workspace/bg-removal-colab")
import v15_train as V

HERE = Path("/home/hatch/workspace/bg-removal-colab")
CHECKS = []


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
    CHECKS.append(bool(cond))
    assert cond, label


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
loss, parts = V.v15_losses(out, batch)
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
loss2, parts2 = V.v15_losses(model.forward_clip(wm), batch_clean)
check(parts2["dice_pos"] is None, "dice_pos None on all-clean batch")
check(parts2["iou_pos"] is None, "iou_pos None on all-clean batch")
# history-append line must survive None values
hist = {"step": 1, **{k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in parts2.items()}}
check(hist["dice_pos"] is None, "history stores null for dice_pos on clean batch")

# --- 4. opacity range across seeds ---
import random
opacities = []
for seed in range(8):
    rng = random.Random(seed)
    layer, alpha = V.make_tiled_watermark(rng, 256, 256)
    opacities.append(float(alpha.max()))
print("sampled max-alpha (== opacity):", [round(o, 3) for o in opacities])
# allow one uint8 quantization step below 0.08: the rotation
# renormalization sets peak alpha to floor(255*opacity)/255, so a sampled
# opacity of 0.0804 lands at 20/255 = 0.078 — still the sampled value.
check(all(0.08 - 1 / 255 <= o <= 0.45 for o in opacities),
      "tiled opacity in [0.08, 0.45] for all seeds (1 uint8 step tolerance)")
check(any(o < 0.15 for o in opacities),
      "faint samples exist below v14's 0.15 floor (floor actually lowered)")

# --- 5+6. dilation check on one sample ---
rng = random.Random(7)
frames = np.random.randint(0, 256, (1, 256, 256, 3), dtype=np.uint8)
wm_f, m_dil = V.overlay_tiled_watermark(frames, rng)
# recompute the bare mask with the same rng state is impossible (rng
# advanced), so rebuild it from the returned watermarked frame: the bare
# mask is (alpha > 0.02); recover alpha by re-running the generator with
# a fresh identical rng and comparing — instead, verify the structural
# property directly: dilate the dilated mask's EROSION is not available,
# so check dilation against an independent reimplementation.
layer, alpha = V.make_tiled_watermark(random.Random(7), 256, 256)
bare = (alpha > 0.02).astype(np.float32)
dil = V._dilate_1px(bare)
check(bool(((dil > 0) & (bare == 0)).any()), "dilated mask has extra pixels")
check(bool(((dil > 0) | (bare > 0)).sum() == (dil > 0).sum()),
      "dilated mask is a superset of the bare mask")
# every dilated pixel within Chebyshev distance 1 of a bare pixel
from numpy.lib.stride_tricks import sliding_window_view
pad = np.pad(bare, 1, mode="constant")
win = sliding_window_view(pad, (3, 3))
near = win.max(axis=(2, 3)) > 0
check(bool(((dil > 0) <= near).all()),
      "every dilated pixel is within 1px of a bare pixel")
check(float(dil.mean()) > float(bare.mean()), "dilated mask covers more area")
# stroke width sanity: horizontal runs across ALL rows (a single row
# can fall entirely in a gap between diagonal text rows)
runs = []
for row in bare:
    cur = 0
    for v in row:
        if v > 0:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
med = float(np.median(runs)) if runs else 0.0
print(f"bare-mask horizontal runs: n={len(runs)} median={med:.1f} max={max(runs) if runs else 0}")
check(med >= 2.0, "median bare stroke run >= 2px (strokes 2-4px)")
# the returned overlay mask must equal the dilated mask for the same seed
rng2 = random.Random(7)
_, m2 = V.overlay_tiled_watermark(frames, rng2)
check(bool((m2[0] == dil).all()),
      "overlay_tiled_watermark returns the dilated mask")

# --- 7. v15 recipe values ---
check(V.STEPS == 6000, f"STEPS == 6000 ({V.STEPS})")
check(V.LR_BACKBONE == 5e-5, f"backbone LR == 5e-5 ({V.LR_BACKBONE})")
check(V.LR_HEAD == 5e-5, f"head LR == 5e-5 ({V.LR_HEAD})")
check(V.POS_WEIGHT == 25.0 and V.DICE_WEIGHT == 2.0
      and V.AMP_WEIGHT == 1.0 and V.FP_WEIGHT == 1.0,
      "loss weights unchanged (BCE pw 25 + Dice x2 + amp x1 + FP x1)")
check(V.V14_BASELINE == {"psnr": 34.74, "mask_iou": 0.286},
      "v14 baseline recorded (PSNR 34.74, IoU 0.286)")
check(V.V14_DENSE_FRAC == 0.0001, "v14 dense frac recorded (0.0001)")

# --- 8. notebook checks ---
nb = json.loads((HERE / "bg_removal_v15_colab.ipynb").read_text())
cells = nb["cells"]
check(len(cells) == 28, f"notebook has 28 cells ({len(cells)})")
script = (HERE / "v15_train.py").read_text()


def src_of(cell):
    return "".join(cell.get("source", []))


a = script.index("# ------------------------------------------------------------------- ffc")
b = script.index("# ------------------------------------------------------------------ logos")
c = script.index("# ------------------------------------------------------------------ losses")
d = script.index("def setup_data():")
check(src_of(cells[10]) == script[a:b].rstrip() + "\n", "cell 10 == model slice from v15_train.py")
check(src_of(cells[11]) == script[b:c].rstrip() + "\n", "cell 11 == generator slice from v15_train.py")
check(src_of(cells[12]) == script[c:d].rstrip() + "\n", "cell 12 == loss slice from v15_train.py")
full = "\n".join(src_of(c) for c in cells)
for stale in ("demo_v14", "bg_removal_v14_outputs", "training_curves_v14",
              "eval_results_v14", "results_summary_v14", "checkpoint_v14_step",
              "v14_step", "def v14_losses", "v14_losses(", "v14_train.py",
              "V14_CKPT",
              "bg_removal_v15_outputs", "zip_outputs", "step % 500"):
    check(stale not in full, f"no stale v14 output identifier: {stale}")
for want in ("def v15_losses", "0.08 + 0.37 * rng.random()", "restore_v14",
             "V14_SRC_CKPT", "BASE_CKPT", "V14_BASELINE", "STEPS = 6000",
             "CKPT_EVERY = 1500", "step % CKPT_EVERY"):
    check(want in full, f"v15 marker present in notebook: {want}")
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

# --- 9. Drive-space patch: checkpoint interval + no outputs zip ---
check(V.CKPT_EVERY == 1500, f"CKPT_EVERY == 1500 ({V.CKPT_EVERY})")
check(V.STEPS % V.CKPT_EVERY == 0,
      "6000 steps divisible by 1500 (intermediates at 1500/3000/4500/6000 + final)")
check([s for s in range(V.CKPT_EVERY, V.STEPS + 1, V.CKPT_EVERY)]
      == [1500, 3000, 4500, 6000],
      "intermediate checkpoints land at 1500/3000/4500/6000")
check(not hasattr(V, "zip_outputs"), "zip_outputs() removed from the script")
check("zip_outputs" not in script, "no zip_outputs reference in v15_train.py")
check("bg_removal_v15_outputs" not in script,
      "no outputs-zip filename in v15_train.py")
check("step % 500" not in script, "no stale 500-step interval in v15_train.py")
check("step % CKPT_EVERY" in script, "training loop uses CKPT_EVERY (script)")
check("step % CKPT_EVERY" in full, "training loop uses CKPT_EVERY (notebook)")
check("bg_removal_v15_outputs" not in full,
      "no outputs-zip filename in notebook")
check("zip -r" not in full, "no shell zip command left in notebook")

print(f"\nALL v15 VALIDATION CHECKS PASSED ({len(CHECKS)}/{len(CHECKS)})")
