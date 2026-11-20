#!/usr/bin/env python3
"""Local validation for v14_train.py (torch CPU, no training, no GPU).

Checks (same bar as the v13 validation, plus the v14-specific ones):
  1. param split: backbone 21.86M / head 0.47M exact.
  2. gradients finite in ALL modules after a v14_losses backward pass.
  3. dice_pos / iou_pos are floats on a positive batch and None on an
     all-clean batch (monitor fix).
  4. tiled watermark opacity in [0.15, 0.45] across seeds (visible).
  5. dilated GT mask: superset of the bare (alpha > 0.02) mask, every
     extra pixel within Chebyshev distance 1 of a bare pixel, and
     strictly more pixels (strokes + 1px border).
  6. bare-mask stroke width sanity: median horizontal run >= 2px.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/hatch/workspace/bg-removal-colab")
import v14_train as V


def check(cond, label):
    print(("PASS " if cond else "FAIL ") + label)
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
loss, parts = V.v14_losses(out, batch)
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
loss2, parts2 = V.v14_losses(model.forward_clip(wm), batch_clean)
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
# allow one uint8 quantization step below 0.15: the rotation
# renormalization sets peak alpha to floor(255*opacity)/255, so a sampled
# opacity of 0.1504 lands at 38/255 = 0.149 — still the sampled value.
check(all(0.15 - 1 / 255 <= o <= 0.45 for o in opacities),
      "tiled opacity in [0.15, 0.45] for all seeds (1 uint8 step tolerance)")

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
print("\nALL v14 VALIDATION CHECKS PASSED")
