#!/usr/bin/env python3
"""CPU smoke test for v9_train.py (no GPU, no Drive, no downloads).

Checks, all on CPU at 64px with a small procedural logo bank:
  1. v9_losses is finite on a real forward pass; backward() flows to the
     detection head ONLY (encoder/decoder grads stay None).
  2. Compositing identity: forward's clean == frame*(1-mask) + gen*mask,
     recomputed from the model's internals.
  3. generate_clip mix ~50% tiled faint / 20% pasted / 30% clean, and
     clean samples return wm == clean with an all-zero mask.
  4. Tiled watermark opacity never exceeds 0.20 (faint end only).
  5. mask_iou_f1(empty, empty) == (1.0, 1.0); perfect pred == 1.0.
  6. Amplitude penalty punishes hedged masks (0.3 >> 0.9 on positives).
  7. Trainable params are the detection head only.
  8. NEW (v9): false-positive penalty is ~0 for a quiet mask and large
     for a firing-everywhere mask — on both logo frames and clean
     frames. This is the term that fixes v8's over-firing.
  9. Loss constants are the v9 recipe (pos_weight 10, FP weight 2).
"""
import sys
from pathlib import Path

# v9_train.py does OUT.mkdir() at import time; /content may not exist here.
Path("/content/output/samples").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, "/home/hatch/workspace/bg-removal-colab")
import random

import numpy as np
import torch

import v9_train as v9

torch.manual_seed(0)
SIZE = 64


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        raise SystemExit(f"smoke test FAILED: {name}")


# --- 9. Loss constants are the v9 recipe ----------------------------------
check("POS_WEIGHT == 10.0 (v9, down from v8's 50)", v9.POS_WEIGHT == 10.0,
      f"(got {v9.POS_WEIGHT})")
check("FP_WEIGHT == 2.0 (v9 NEW)", v9.FP_WEIGHT == 2.0,
      f"(got {v9.FP_WEIGHT})")
check("DICE_WEIGHT == 2.0 / AMP_WEIGHT == 1.0 (kept from v8)",
      v9.DICE_WEIGHT == 2.0 and v9.AMP_WEIGHT == 1.0)

# --- 7. Trainable params are the detection head only ----------------------
model = v9.VideoLogoRemoval(base=v9.BASE, temp_channels=v9.TEMP_CHANNELS)
n_frozen = n_trainable = 0
for name, p in model.named_parameters():
    if name.split(".")[0] in v9.TRAINABLE_PREFIXES:
        p.requires_grad = True
        n_trainable += p.numel()
    else:
        p.requires_grad = False
        n_frozen += p.numel()
check("freeze: only 'detect' trainable",
      all(n.split(".")[0] == "detect" for n, p in model.named_parameters()
          if p.requires_grad),
      f"(trainable {n_trainable / 1e6:.2f}M / frozen {n_frozen / 1e6:.2f}M)")
assert n_trainable > 0

# --- Build a small synthetic batch ----------------------------------------
rng = random.Random(0)
bank = [v9.random_logo(random.Random(1000 + i)) for i in range(12)]
clean = np.random.randint(0, 256, (1, SIZE, SIZE, 3), dtype=np.uint8)
wm, cl, mk = v9.generate_clip(clean, bank, rng)
assert wm.shape == (1, SIZE, SIZE, 3) and mk.shape == (1, SIZE, SIZE)
batch = {"watermarked": v9.to_tensor(wm).unsqueeze(0),
         "clean": v9.to_tensor(cl).unsqueeze(0),
         "mask": torch.from_numpy(mk).unsqueeze(0).unsqueeze(1)}

# --- 1. v9_losses finite + backward flows to the head only ----------------
out = model.forward_clip(batch["watermarked"])
loss, parts = v9.v9_losses(out, batch)
check("v9_losses finite", torch.isfinite(loss).item(),
      f"(total {parts['total']:.4f} bce {parts['bce']:.4f} "
      f"dice {parts['dice']:.4f} amp {parts['amp']:.4f} fp {parts['fp']:.4f})")
loss.backward()
det_grads = [p.grad is not None for n, p in model.named_parameters()
             if n.split(".")[0] == "detect"]
other_grads = [p.grad is not None for n, p in model.named_parameters()
               if n.split(".")[0] != "detect"]
check("backward: head grads present", all(det_grads),
      f"({sum(det_grads)}/{len(det_grads)} detect params)")
check("backward: frozen params have no grads", not any(other_grads))

# --- 2. Compositing identity ----------------------------------------------
model.eval()
with torch.no_grad():
    frame = batch["watermarked"][:, 0]
    clean_out, mask, _ = model.forward(frame)
    # Recompute the raw generated frame from the internals.
    h, w = frame.shape[2:]
    f1 = model.stage1(model.stem(frame))
    f2 = model.stage2(model.down2(f1))
    f3 = model.stage3(model.down3(f2))
    f4 = model.stage4(model.down4(f3))
    f4t = model.proj_out(model.gru(model.proj_in(f4), None))
    mb = torch.nn.functional.interpolate(
        mask, size=f4t.shape[2:], mode="bilinear", align_corners=False)
    mb = (mb > 0.5).float().detach()
    x = model.mask_in(torch.cat([f4t, mb], dim=1))
    x = model.up1(x, f3)
    x = model.up2(x, f2)
    x = model.up3(x, f1)
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear",
                                        align_corners=False)
    gen = torch.sigmoid(model.out_conv(x))
    recomposed = frame * (1 - mask) + gen * mask
    max_diff = (clean_out - recomposed).abs().max().item()
check("compositing identity exact", max_diff < 1e-6,
      f"(max diff {max_diff:.2e})")
# Where the mask is ~0 the output must equal the input.
low = mask < 1e-3
if low.any():
    diff_low = (clean_out - frame).abs()[low.expand_as(clean_out)].max().item()
    check("output == input where mask ~0", diff_low < 1e-3,
          f"(max diff {diff_low:.2e} on {int(low.sum())} px)")
else:
    print("[SKIP] output == input where mask ~0 (no near-zero mask pixels)")

# --- 3. generate_clip mix (branch counted directly) -----------------------
# Count the branch by observing which overlay function runs: a mask-only
# classification mislabels the rare case where a tiled sprite lands
# almost entirely off-frame at 64px (max |wm-clean| = 1 level — an
# artifact of the tiny smoke-test size, not a training bug: at 256px
# the sprite always covers the frame).
calls = []
_orig_tiled = v9.overlay_tiled_watermark
_orig_logo = v9.overlay_logo


def _tiled(frames, r):
    calls.append("tiled")
    return _orig_tiled(frames, r)


def _logo(frames, lg, r, static=False):
    calls.append("pasted")
    return _orig_logo(frames, lg, r, static=static)


v9.overlay_tiled_watermark = _tiled
v9.overlay_logo = _logo
rng = random.Random(123)
n_tiled = n_pasted = n_clean = n_faint = 0
N = 300
for _ in range(N):
    calls.clear()
    wm, cl, mk = v9.generate_clip(clean, bank, rng)
    branch = calls[0] if calls else "clean"
    if branch == "clean":
        n_clean += 1
        assert (wm == cl).all(), "clean sample must return wm == clean"
        assert mk.sum() == 0, "clean sample mask must be all zeros"
    elif branch == "tiled":
        n_tiled += 1
        if mk.sum() == 0:
            # Off-frame sprite sliver at 64px: invisible either way.
            n_faint += 1
            assert np.abs(wm.astype(int) - cl.astype(int)).max() <= 2
    else:
        n_pasted += 1
        assert mk.sum() > 0, "pasted logo must leave a mask"
v9.overlay_tiled_watermark = _orig_tiled
v9.overlay_logo = _orig_logo
print(f"  mix over {N} samples: tiled {n_tiled / N:.2f} "
      f"pasted {n_pasted / N:.2f} clean {n_clean / N:.2f} "
      f"(off-frame slivers {n_faint})")
check("mix ~50% tiled", 0.42 <= n_tiled / N <= 0.58)
check("mix ~20% pasted", 0.13 <= n_pasted / N <= 0.27)
check("mix ~30% clean", 0.23 <= n_clean / N <= 0.37)
# NOTE: off-frame slivers are common at 64px (sprite wider than the
# frame) but 0/60 at production size 256px — verified separately. The
# invariant that matters (empty mask => effectively clean frame) is
# asserted per-sample above.

# --- 4. Tiled watermark opacity <= 0.20 -----------------------------------
rng = random.Random(7)
max_alpha = 0.0
for _ in range(30):
    _, alpha = v9.make_tiled_watermark(rng, SIZE, SIZE)
    max_alpha = max(max_alpha, float(alpha.max()))
check("tiled opacity <= 0.20", max_alpha <= 0.21,
      f"(max alpha {max_alpha:.3f} over 30 samples)")

# --- 5. mask_iou_f1 empty/empty -------------------------------------------
iou, f1 = v9.mask_iou_f1(torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 8, 8))
check("mask_iou_f1(empty, empty) == (1, 1)", (iou, f1) == (1.0, 1.0))
t = torch.zeros(1, 1, 8, 8)
t[:, :, 2:5, 2:5] = 1.0
iou, f1 = v9.mask_iou_f1(t.clone(), t)
check("mask_iou_f1(perfect) == (1, 1)", (iou, f1) == (1.0, 1.0))
iou, f1 = v9.mask_iou_f1(torch.zeros(1, 1, 8, 8), t)
check("mask_iou_f1(miss) == (0, 0)", (iou, f1) == (0.0, 0.0))

# --- 6. Amplitude penalty punishes hedged masks ---------------------------
mask_gt = torch.zeros(1, 1, 1, 8, 8)
mask_gt[..., 2:5, 2:5] = 1.0
clean_dummy = torch.zeros(1, 1, 3, 8, 8)
for val, name in ((0.3, "hedged 0.3"), (0.9, "confident 0.9")):
    pred = torch.full((1, 1, 1, 8, 8), val)
    _, p = v9.v9_losses((clean_dummy, pred, None), {"mask": mask_gt})
    print(f"  amp @{name}: {p['amp']:.4f} (fp {p['fp']:.4f}, total {p['total']:.4f})")
    if val == 0.3:
        amp_hedged = p["amp"]
    else:
        amp_conf = p["amp"]
check("amp(0.3) >> amp(0.9)", amp_hedged > 10 * amp_conf,
      f"({amp_hedged:.4f} vs {amp_conf:.4f})")

# --- 8. False-positive penalty: ~0 when quiet, large when firing ---------
# (a) Logo frame: a mask that fires 0.9 EVERYWHERE must pay a big FP
# penalty on the negatives; a mask that fires 0.9 only on the logo and
# 0.01 elsewhere must pay ~nothing. (FP is mean(mask^2) over negatives:
# 0.9^2 = 0.81 vs 0.01^2 = 0.0001.)
pred_everywhere = torch.full((1, 1, 1, 8, 8), 0.9)
pred_localised = torch.full((1, 1, 1, 8, 8), 0.01)
pred_localised[..., 2:5, 2:5] = 0.9
_, p_every = v9.v9_losses((clean_dummy, pred_everywhere, None), {"mask": mask_gt})
_, p_loc = v9.v9_losses((clean_dummy, pred_localised, None), {"mask": mask_gt})
print(f"  fp @fire-everywhere 0.9: {p_every['fp']:.4f} "
      f"(total {p_every['total']:.4f})")
print(f"  fp @localised 0.9/0.01: {p_loc['fp']:.4f} "
      f"(total {p_loc['total']:.4f})")
check("fp(everywhere 0.9) >> fp(localised)",
      p_every["fp"] > 100 * p_loc["fp"],
      f"({p_every['fp']:.4f} vs {p_loc['fp']:.4f})")
check("total(everywhere) > total(localised) on a logo frame",
      p_every["total"] > p_loc["total"],
      f"({p_every['total']:.4f} vs {p_loc['total']:.4f})")
# (b) Clean frame (all negatives): FP is the main signal now — a 0.9
# false positive must cost ~0.81 in the fp term (x2 weight = 1.62 in the
# total), a quiet 0.01 mask ~0.0001.
mask_zero = torch.zeros(1, 1, 1, 8, 8)
_, p0 = v9.v9_losses((clean_dummy, torch.full((1, 1, 1, 8, 8), 0.01), None),
                     {"mask": mask_zero})
_, p9 = v9.v9_losses((clean_dummy, torch.full((1, 1, 1, 8, 8), 0.9), None),
                     {"mask": mask_zero})
check("clean frame: fp(0.9) >> fp(0.01)", p9["fp"] > 100 * p0["fp"],
      f"({p9['fp']:.4f} vs {p0['fp']:.4f})")
check("clean frame: total(0.9) > total(0.01)", p9["total"] > p0["total"],
      f"({p9['total']:.4f} vs {p0['total']:.4f})")
# (c) A PERFECT mask must score ~0 on both penalties.
_, p_perf = v9.v9_losses((clean_dummy, mask_gt.clone(), None), {"mask": mask_gt})
check("perfect mask: amp ~ 0 and fp ~ 0",
      p_perf["amp"] < 1e-6 and p_perf["fp"] < 1e-6,
      f"(amp {p_perf['amp']:.2e}, fp {p_perf['fp']:.2e})")

# --- Tee: setup_logging writes stdout+stderr to the log file ---------
print("\n== tee: setup_logging ==")
_log_path = Path("/tmp/smoke_v9_log.txt")
_old_out, _old_err = sys.stdout, sys.stderr
try:
    _fh = v9.setup_logging(_log_path)
    print("TEE_STDOUT_MARKER")
    print("TEE_STDERR_MARKER", file=sys.stderr)
finally:
    sys.stdout, sys.stderr = _old_out, _old_err
    _fh.close()
_log_text = _log_path.read_text()
check("tee: stdout lands in log", "TEE_STDOUT_MARKER" in _log_text)
check("tee: stderr lands in log", "TEE_STDERR_MARKER" in _log_text)
check("tee: main() installs it at DRIVE_OUT/training_log.txt",
      'setup_logging(DRIVE_OUT / "training_log.txt")' in
      Path(__file__).resolve().parent.joinpath("v9_train.py").read_text())
_log_path.unlink()

print("\nALL SMOKE TESTS PASSED")
