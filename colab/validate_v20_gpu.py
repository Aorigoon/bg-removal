#!/usr/bin/env python3
"""validate_v20_gpu.py — CPU checks for kaggle_train_v20_gpu.py
+ kernel-metadata-v20-gpu.json.

Runs WITHOUT CUDA (is_available patched to True) and WITHOUT Kaggle
(fixtures under a temp dir). v20 = v19.1 recipe + MULTI-SCALE
training (each batch 256px or 512px, 50/50) + base v19 (fallback
v17, then v7). Differences from the v19 validator:
  * Multi-scale checks (v18 patterns, re-proven): the size-choice
    line is ~50/50 over 200 draws; make_batch + real_clip work at
    256 AND 512 on fixtures; gradients are finite at BOTH sizes
    (512 uses 1 frame to keep the CPU check fast); the loader
    works at 512 on fixtures AND the local dataset copy; the
    inlined ts_generate_clip contract is checked at 512 too; the
    blend-fallback probes check overlay_watermark_synth at 512.
  * Base resolution is v19 first (nested-mount fixture +
    100 MB gate + source markers for the v19/v17/v7 chain).
  * The push dir holds ONLY the script + metadata (v20 ships no
    reference copies) — the validator checks the 2 files exist and
    that NO helper .py file is present; the self-contained probe
    (b) expects REALISTIC_BLEND False even with the push dir on
    the path, and the fallback probe (b) loads the real
    realistic_blend module from data-fix/ instead.
  * Everything else is the v19.1 validator unchanged: the inlined
    template generator equivalence, the dense-GT loader routes
    (template placement PRIMARY), the letter-coverage fabricated
    cases, the import audit, and the metadata checks (7 sources).

Usage: python validate_v20_gpu.py
"""
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "kaggle_train_v20_gpu.py"
META = HERE / "kernel-metadata-v20-gpu.json"
PUSH = HERE.parent / "bg-removal-colab-v20-gpu"
TEMPLATES_LOCAL = HERE / "data-fix" / "templates"
REAL_LOCAL = HERE / "data-fix" / "real-watermark-dataset"
REAL_V2_LOCAL = HERE / "data-fix" / "real-watermark-dataset-v2"

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))


def patch_cuda():
    """CUDA is NOT available on this VM — patch is_available so the
    module's import-time CUDA assert passes. torch.device("cuda")
    itself is lazy and needs no driver; all real compute in the
    checks below runs on CPU."""
    torch.cuda.is_available = lambda: True


def load_module(path, name="v20"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def populate_templates(mod, templates_dir=TEMPLATES_LOCAL):
    """Fill mod.TEMPLATES from a local templates/ dir (the in-process
    equivalent of setup_templates(), which resolves the Kaggle mount)."""
    mod.TEMPLATES.clear()
    for name, fname in mod.TEMPLATE_FILES.items():
        mod.TEMPLATES[name] = mod.load_template(str(Path(templates_dir) / fname))
    return mod.TEMPLATES


def main():
    src = SCRIPT.read_text()
    print("== source checks ==")
    stale = ["checkpoint_v13", "checkpoint_v14", "checkpoint_v15",
             "checkpoint_v16", "checkpoint-v16",
             "/kaggle/working/v13", "demo_v13", "training_curves_v13",
             "eval_results_v13", "results_summary_v13",
             "/kaggle/working/v17", "demo_v17", "training_curves_v17",
             "eval_results_v17", "results_summary_v17",
             "checkpoint_v17_step", "v17_step",
             "zip_outputs", "bg_removal_v13_outputs",
             "bg_removal_v17_outputs", "step % 500",
             "def v13_losses", "def v16_losses", "def v17_losses",
             "v13_losses(", "v16_losses(", "v17_losses(",
             "def restore_v7(", 'DEVICE = "cpu"', "import zipfile",
             "torch_xla", "xm.", "xm.save", "xm.optimizer_step",
             "xm.mark_step", "xla_device", "Kaggle TPU",
             "bg-removal-v17-tpu", "kernel-metadata-v17-tpu",
             "kaggle_train_v17_tpu", "bg-removal-v17-gpu",
             "kernel-metadata-v17-gpu", "kaggle_train_v17_gpu",
             "bg-removal-v18-gpu", "kernel-metadata-v18-gpu",
             "kaggle_train_v18_gpu", "training_curves_v18",
             "eval_results_v18", "results_summary_v18", "demo_v18",
             "checkpoint_v18_step", "v18_losses", "V18_CKPT",
             "V16_CKPT", "V17_CKPT", "v16_found",
             "/kaggle/working/v19", "demo_v19", "training_curves_v19",
             "eval_results_v19", "results_summary_v19",
             "checkpoint_v19_step", "v19_step",
             "def v19_losses", "v19_losses(", "V19_CKPT",
             "bg-removal-v19-gpu", "kernel-metadata-v19-gpu",
             "kaggle_train_v19_gpu"]
    for s in stale:
        check(f"no stale {s!r}", s not in src)
    check("zero torch_xla references", "torch_xla" not in src)
    check("zero xm. references", "xm." not in src)
    check("zero XLA word", re.search(r"\bxla\b", src, re.I) is None)
    check("zero TPU word", re.search(r"\bTPU\b", src) is None)
    markers = ["def v20_losses", "v20_losses(out, batch)",
               "torch.save({", "opt.step()",
               'DEVICE = torch.device("cuda")', "STEPS = 6000",
               "LR_BACKBONE = 5e-5", "CKPT_EVERY = 1500",
               "REAL_BATCH_FRAC = 0.0",
               "TRAIN_SIZES = (256, 512)", "MAX_TRAIN_SIZE = 512",
               "batch_size_px = 512 if rng.random() < 0.5 else 256",
               "from realistic_blend import apply_realistic_watermark",
               "# v19.1: INLINED template_synth",
               "def ts_generate_clip", "def generate(",
               "def load_template(", "class Template",
               "ts_generate_clip(frames, tpl, rng)",
               "def setup_templates", "def load_dense_gt",
               "def letter_coverage", "def _dense_gt_from_template",
               "TEMPLATE_FILES",
               'TEMPLATES["dreamstime_b"]',
               "zainislamicstudio/watermark-templates",
               "dense_gt_mask.png", "letter_coverage_512",
               "DENSE_GT_SOURCE", "dense_letter_coverage_bar",
               "load_real_watermark_dataset", "def real_mask_eval",
               "def real_clip", "def overlay_watermark_synth",
               "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
               "V20_CKPT", "V19_SRC_CKPT", "V17_BASELINE", "V18_BASELINE",
               "V19_BASELINE",
               "V16_BASELINE", "V15_BASELINE",
               "V17_SRC_CKPT", "checkpoint_v17.pt", "checkpoint_v19.pt",
               "base checkpoint: v19 final", "base checkpoint: v17 fallback",
               "falling back to v7",
               "v19_found.stat().st_size >= 100_000_000",
               "mode < 0.25", "0.08 + 0.37 * rng.random()",
               "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
               "rng.randint(48, 90)", "make_large_diagonal_watermark",
               "overlay_large_diagonal_watermark", "dice_pos",
               "iou_pos", "real_frac", "eval_results_v20.json",
               "results_summary_v20.json", "real_mask_eval.json",
               "zainislamicstudio/real-watermark-dataset",
               "zainislamicstudio/checkpoint-v17",
               "zainislamicstudio/checkpoint-v19",
               "return crops_ok, crops_dir, davis_dir, real_in",
               "real_train=real_train",
               '"base_checkpoint_name": BASE_NAME',
               "Kaggle GPU kernel", "kernel-metadata-v20-gpu.json",
               "torch.cuda.is_available()"]
    for mk in markers:
        check(f"marker {mk!r}", mk in src)
    check("compiles", compile(src, str(SCRIPT), "exec") is not None)

    print("== v20 (kept from v19.1): no template_synth import (check a) ==")
    # Code-level import statements only (the string "template_synth"
    # still appears in comments/log strings — those are not imports).
    check("no code-level import template_synth",
          re.search(r"^[ \t]*(import|from)[ \t]+template_synth\b", src, re.M) is None)
    check("no from-template_synth import anywhere",
          "from template_synth import" not in src)
    check("inlined section marker present",
          "# v19.1: INLINED template_synth" in src)
    check("old fail-fast import block gone",
          "FAIL FAST: template_synth.py is missing" not in src)

    print("== import + recipe constants ==")
    patch_cuda()
    # v19.1: the module is SELF-CONTAINED — the template generator is
    # inlined, so the import must succeed with NO helper file on the
    # path (no sys.path manipulation here). realistic_blend.py is NOT
    # in this dir, so REALISTIC_BLEND is False here (the graceful
    # fallback); the subprocess section below verifies it turns True
    # when the file IS present.
    m = load_module(SCRIPT)
    check("DEVICE is cuda", str(m.DEVICE) == "cuda", f"got {m.DEVICE}")
    check("no template_synth module attribute",
          not hasattr(m, "template_synth"))
    check("inlined ts_generate_clip present",
          callable(getattr(m, "ts_generate_clip", None)))
    check("inlined generate present",
          callable(getattr(m, "generate", None)))
    check("inlined load_template present",
          callable(getattr(m, "load_template", None)))
    check("inlined Template class present",
          hasattr(m, "Template"))
    check("REALISTIC_BLEND False without any helper file on the path",
          m.REALISTIC_BLEND is False)
    check("TEMPLATE_FILES has the 3 templates",
          sorted(m.TEMPLATE_FILES) == ["depositphotos", "dreamstime_b",
                                       "dreamstime_z"],
          f"got {sorted(m.TEMPLATE_FILES)}")
    check("TEMPLATES empty before setup_templates()",
          m.TEMPLATES == {})
    consts = {"STEPS": 6000, "LR_BACKBONE": 5e-5, "LR_HEAD": 5e-5,
              "BATCH_SIZE": 2, "SIZE": 256, "CLIP_LEN": 8,
              "CKPT_EVERY": 1500, "REAL_BATCH_FRAC": 0.0,
              "POS_WEIGHT": 25, "DICE_WEIGHT": 2.0, "AMP_WEIGHT": 1.0,
              "FP_WEIGHT": 1.0}
    for k, v in consts.items():
        check(f"const {k} == {v}", getattr(m, k) == v, f"got {getattr(m, k)}")
    check("const TRAIN_SIZES == (256, 512)", tuple(m.TRAIN_SIZES) == (256, 512),
          f"got {m.TRAIN_SIZES}")
    check("const MAX_TRAIN_SIZE == 512", m.MAX_TRAIN_SIZE == 512,
          f"got {m.MAX_TRAIN_SIZE}")
    check("V17_BASELINE", m.V17_BASELINE == {"psnr": 39.95, "mask_iou": 0.433},
          f"got {m.V17_BASELINE}")
    check("V17_DENSE_FRAC", m.V17_DENSE_FRAC == 0.0152)
    check("V17_REAL_MEAN", m.V17_REAL_MEAN == 0.3224)
    check("V18_BASELINE", m.V18_BASELINE == {"psnr": 41.53, "mask_iou": 0.589},
          f"got {m.V18_BASELINE}")
    check("V18_DENSE_FRAC", m.V18_DENSE_FRAC == 0.0021)
    check("V18_REAL_MEAN", m.V18_REAL_MEAN == 0.5834)
    check("V19_BASELINE", m.V19_BASELINE == {"psnr": 38.78, "mask_iou": 0.447},
          f"got {m.V19_BASELINE}")
    check("V19_DENSE_COV512", m.V19_DENSE_COV512 == 0.1579)
    check("V19_DENSE_COV256", m.V19_DENSE_COV256 == 0.4748)
    check("V19_REAL_MEAN", m.V19_REAL_MEAN == 0.2653)
    check("V16_BASELINE", m.V16_BASELINE == {"psnr": 43.54, "mask_iou": 0.663},
          f"got {m.V16_BASELINE}")
    check("V16_DENSE_FRAC", m.V16_DENSE_FRAC == 0.0013)
    check("V16_REAL_MEAN", m.V16_REAL_MEAN == 0.0144)
    check("V15_BASELINE", m.V15_BASELINE == {"psnr": 40.14, "mask_iou": 0.533},
          f"got {m.V15_BASELINE}")
    check("V15_DENSE_FRAC", m.V15_DENSE_FRAC == 0.0042)
    ckpt_steps = list(range(m.CKPT_EVERY, m.STEPS + 1, m.CKPT_EVERY))
    check("CKPT steps [1500, 3000, 4500, 6000]", ckpt_steps == [1500, 3000, 4500, 6000],
          f"got {ckpt_steps}")

    print("== param split ==")
    model = m.VideoLogoRemoval(base=64, temp_channels=256, blocks=2)
    bb = sum(p.numel() for n, p in model.named_parameters()
             if n.split(".")[0] not in m.HEAD_PREFIXES)
    hd = sum(p.numel() for n, p in model.named_parameters()
             if n.split(".")[0] in m.HEAD_PREFIXES)
    check("backbone 21,862,147 (21.86M)", bb == 21862147, f"got {bb}")
    check("head 466,369 (0.47M)", hd == 466369, f"got {hd}")
    check("total 22,328,516 (22.33M)", bb + hd == 22328516, f"got {bb + hd}")

    print("== gradients finite in all modules (256 AND 512) ==")
    # v20 MULTI-SCALE: the model must train at BOTH sizes — one real
    # forward+backward at each size (tiled watermark direct — guarantees
    # a positive mask, no bank needed). 512 uses 1 frame to keep the
    # CPU check fast (the training loop uses batch 2 x clip_len 1/8).
    for px, n_frames in ((256, 2), (512, 1)):
        torch.manual_seed(0)
        rng = random.Random(0)
        clip = np.random.randint(0, 255, (n_frames, px, px, 3), dtype=np.uint8)
        wm, mk = m.overlay_tiled_watermark(clip, rng)
        batch = {"watermarked": m.to_tensor(wm).unsqueeze(0),
                 "clean": m.to_tensor(clip).unsqueeze(0),
                 "mask": torch.from_numpy(mk).unsqueeze(1).unsqueeze(0),
                 "real": torch.zeros(1)}
        out = model.forward_clip(batch["watermarked"])
        check(f"{px}px: output shape is [{px}x{px}]",
              tuple(out[0].shape) == (1, n_frames, 3, px, px))
        model.zero_grad(set_to_none=True)
        loss, parts = m.v20_losses(out, batch)
        check(f"{px}px: loss finite", torch.isfinite(loss).item(), f"loss={loss.item():.4f}")
        check(f"{px}px: dice_pos float on positive batch (model forward)",
              isinstance(parts["dice_pos"], float), f"dice_pos={parts['dice_pos']}")
        loss.backward()
        bad = []
        for name, p in model.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all().item():
                bad.append(name)
        check(f"{px}px: all param grads finite", not bad, f"bad={bad[:5]}")
        for mod_name in ("stem", "stage1", "gru", "detect", "up1", "up2", "up3", "out_conv"):
            gs = [p.grad.abs().mean().item() for n, p in model.named_parameters()
                  if n.startswith(mod_name) and p.grad is not None]
            check(f"{px}px: grad flows in {mod_name}", len(gs) > 0 and all(math.isfinite(g) for g in gs),
                  f"mean|g|={np.mean(gs):.2e}" if gs else "no params")

    print("== dice_pos / iou_pos on fabricated batches ==")
    # clean batch: mask all zeros -> dice_pos / iou_pos None
    B, T, H, W = 2, 1, 64, 64
    clean_out = torch.rand(B, T, 3, H, W, requires_grad=True)
    mask_pred = torch.rand(B, T, 1, H, W, requires_grad=True)
    clean_b = {"clean": torch.rand(B, T, 3, H, W),
               "mask": torch.zeros(B, T, 1, H, W),
               "real": torch.zeros(B)}
    _, p_clean = m.v20_losses((clean_out, mask_pred, None), clean_b)
    check("dice_pos None on all-clean batch", p_clean["dice_pos"] is None)
    check("iou_pos None on all-clean batch", p_clean["iou_pos"] is None)
    # positive batch: dice_pos / iou_pos are floats
    pos_b = {"clean": torch.rand(B, T, 3, H, W),
             "mask": (torch.rand(B, T, 1, H, W) > 0.5).float(),
             "real": torch.zeros(B)}
    _, p_pos = m.v20_losses((clean_out, mask_pred, None), pos_b)
    check("dice_pos float on positive batch", isinstance(p_pos["dice_pos"], float),
          f"dice_pos={p_pos['dice_pos']:.4f}")
    check("iou_pos float on positive batch", isinstance(p_pos["iou_pos"], float),
          f"iou_pos={p_pos['iou_pos']:.4f}")

    print("== real-sample recon gating (kept, inactive in v20) ==")
    # mixed batch: clip 0 synthetic, clip 1 real
    torch.manual_seed(1)
    co = torch.rand(B, T, 3, H, W)
    mp = torch.rand(B, T, 1, H, W)
    cl_t = torch.rand(B, T, 3, H, W)
    mk_t = (torch.rand(B, T, 1, H, W) > 0.7).float()
    mixed = {"clean": cl_t, "mask": mk_t, "real": torch.tensor([0.0, 1.0])}
    _, p_mix = m.v20_losses((co, mp, None), mixed)
    synth_only = {"clean": cl_t[:1], "mask": mk_t[:1], "real": torch.zeros(1)}
    _, p_syn = m.v20_losses((co[:1], mp[:1], None), synth_only)
    for k in ("l1", "hole", "temp"):
        check(f"mixed {k} == synthetic-only {k}",
              abs(p_mix[k] - p_syn[k]) < 1e-6, f"{p_mix[k]:.6f} vs {p_syn[k]:.6f}")
    check("real_frac 0.5 on mixed batch", abs(p_mix["real_frac"] - 0.5) < 1e-9,
          f"got {p_mix['real_frac']}")
    # all-real batch: recon terms exactly 0.0
    all_real = {"clean": cl_t, "mask": mk_t, "real": torch.ones(B)}
    _, p_ar = m.v20_losses((co, mp, None), all_real)
    for k in ("l1", "hole", "temp"):
        check(f"all-real {k} == 0.0 exactly", p_ar[k] == 0.0, f"got {p_ar[k]}")
    check("all-real mask loss finite", math.isfinite(p_ar["mask"]),
          f"mask={p_ar['mask']:.4f}")
    # real clips contribute to the mask loss: changing the real clip's
    # GT mask must change the mask loss
    mixed2 = {"clean": cl_t, "mask": mk_t.clone(), "real": torch.tensor([0.0, 1.0])}
    mixed2["mask"][1] = 1.0 - mixed2["mask"][1]
    _, p_mix2 = m.v20_losses((co, mp, None), mixed2)
    check("mask loss moves when the real clip's mask flips",
          abs(p_mix2["mask"] - p_mix["mask"]) > 1e-6,
          f"{p_mix['mask']:.4f} -> {p_mix2['mask']:.4f}")
    # missing "real" key: treated as all-synthetic (defensive path)
    _, p_nokey = m.v20_losses((co, mp, None), {"clean": cl_t, "mask": mk_t})
    check("missing 'real' key -> all-synthetic", p_nokey["real_frac"] == 0.0)

    print("== tiled watermark (v16 recipe kept) ==")
    opacities = []
    for seed in range(8):
        r2 = random.Random(seed)
        _layer, alpha = m.make_tiled_watermark(r2, 256, 256)
        opacities.append(float(alpha.max()))
    check("tiled opacity in [0.08, 0.45] (+1 uint8 step)",
          all(0.07 <= o <= 0.46 for o in opacities),
          f"sampled {[round(o, 3) for o in opacities]}")
    check("faint tiled samples exist below v14's 0.15 floor",
          any(o < 0.15 for o in opacities))

    print("== large-diagonal watermark (v16 recipe kept) ==")
    d_op, d_ang, d_w, d_h, d_stroke = [], [], [], [], []
    for seed in range(8):
        r2 = random.Random(100 + seed)
        layer, alpha = m.make_large_diagonal_watermark(r2, 256, 256)
        d_op.append(float(alpha.max()))
        ys, xs = np.where(alpha > 0.02)
        d_w.append(int(xs.max() - xs.min() + 1))
        d_h.append(int(ys.max() - ys.min() + 1))
        # PCA angle of the mask pixels
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        pts -= pts.mean(axis=0)
        cov = np.cov(pts.T)
        w_, v_ = np.linalg.eigh(cov)
        ang = abs(math.degrees(math.atan2(v_[1, 1], v_[0, 1])))
        d_ang.append(min(ang, 180 - ang))  # acute angle to the horizontal
        # median stroke run: scan several rows, collect all runs
        runs = []
        for ry in (64, 96, 128, 160, 192):
            row = (alpha[ry] > 0.02).astype(np.int8)
            cur = 0
            for v in row:
                if v:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            if cur:
                runs.append(cur)
        if runs:
            d_stroke.append(float(np.median(runs)))
    check("diag opacity in [0.10, 0.35] (+1 uint8 step)",
          all(0.09 <= o <= 0.36 for o in d_op),
          f"sampled {[round(o, 3) for o in d_op]}")
    check("diag PCA angle 20-45 deg",
          all(20 <= a <= 45 for a in d_ang),
          f"angles {[round(a, 1) for a in d_ang]}")
    check("diag bbox spans the frame (width >= 200px)",
          all(w >= 200 for w in d_w), f"widths {d_w}")
    check("diag strokes thick (median run >= 8px)",
          d_stroke and all(s >= 8 for s in d_stroke),
          f"median runs {d_stroke}")

    print("== visibility (bar: mean |d| > 10 — v16 proved >20 unreachable) ==")
    vis = []
    for seed in range(8):
        r2 = random.Random(200 + seed)
        photo = np.random.randint(40, 220, (1, 256, 256, 3), dtype=np.uint8)
        wm2, mk2 = m.overlay_large_diagonal_watermark(photo, r2)
        d = np.abs(wm2.astype(np.float32) - photo.astype(np.float32)).mean(axis=3)[0]
        vis.append(float(d[mk2[0] > 0.5].mean()))
    check("large-diag visibility mean |d| > 10",
          float(np.mean(vis)) > 10, f"mean={np.mean(vis):.1f} per-seed={[round(v, 1) for v in vis]}")

    print("== dilation ==")
    base_mask = np.zeros((32, 32), dtype=np.float32)
    base_mask[10, 10] = 1.0
    base_mask[20, 5:8] = 1.0
    dil = m._dilate_1px(base_mask)
    check("dilated is a strict superset",
          bool(((dil > 0) & (base_mask == 0)).any()) and bool(((dil > 0) | (base_mask > 0)).all() == ((dil > 0)).all()),
          f"bare={int((base_mask > 0).sum())} dilated={int((dil > 0).sum())}")
    # every extra pixel is within Chebyshev distance 1 of a bare pixel
    check("dilated extras within Chebyshev distance 1",
          _dilate_check(base_mask, dil))

    print("== templates resolve from the local templates/ dir ==")
    check("local templates/ dir exists", TEMPLATES_LOCAL.is_dir(),
          str(TEMPLATES_LOCAL))
    for name, fname in m.TEMPLATE_FILES.items():
        check(f"local template PNG {fname}",
              (TEMPLATES_LOCAL / fname).is_file())
        check(f"local template JSON {fname.replace('.png', '.json')}",
              (TEMPLATES_LOCAL / fname.replace(".png", ".json")).is_file())
    populate_templates(m)
    check("TEMPLATES populated (3)", sorted(m.TEMPLATES) ==
          ["depositphotos", "dreamstime_b", "dreamstime_z"])
    check("dreamstime_b is a sprite", m.TEMPLATES["dreamstime_b"].is_sprite is True)
    check("dreamstime_z is full-frame", m.TEMPLATES["dreamstime_z"].is_sprite is False)
    check("depositphotos is full-frame", m.TEMPLATES["depositphotos"].is_sprite is False)
    check("dreamstime_b size (324, 166)",
          m.TEMPLATES["dreamstime_b"].size == (324, 166),
          f"got {m.TEMPLATES['dreamstime_b'].size}")
    check("dreamstime_z size (800, 579)",
          m.TEMPLATES["dreamstime_z"].size == (800, 579),
          f"got {m.TEMPLATES['dreamstime_z'].size}")
    check("depositphotos size (800, 584)",
          m.TEMPLATES["depositphotos"].size == (800, 584),
          f"got {m.TEMPLATES['depositphotos'].size}")
    check("dreamstime_b has no footer", m.TEMPLATES["dreamstime_b"].footer is None)
    check("dreamstime_z has a footer", m.TEMPLATES["dreamstime_z"].footer is not None)
    check("depositphotos has a footer", m.TEMPLATES["depositphotos"].footer is not None)
    check("all template peaks > 0",
          all(t.peak > 0 for t in m.TEMPLATES.values()),
          f"peaks={{k: round(v.peak, 3) for k, v in m.TEMPLATES.items()}}")

    print("== inlined generate()/ts_generate_clip() == original module (check b) ==")
    # The inlined code must behave IDENTICALLY to data-fix/template_synth.py:
    # same seeded inputs -> exactly equal watermarked images + masks.
    # (This also proves the script's _dilate_1px — used by the inlined
    # code in place of the module's omitted copy — is identical in effect.)
    orig_spec = importlib.util.spec_from_file_location(
        "template_synth_orig", HERE / "data-fix" / "template_synth.py")
    orig = importlib.util.module_from_spec(orig_spec)
    orig_spec.loader.exec_module(orig)
    for tname in ("dreamstime_b", "dreamstime_z", "depositphotos"):
        tpl_orig = orig.load_template(str(TEMPLATES_LOCAL / f"{tname}_template.png"))
        tpl_inl = m.load_template(str(TEMPLATES_LOCAL / f"{tname}_template.png"))
        check(f"equivalence {tname}: template alpha identical",
              np.array_equal(tpl_orig.alpha, tpl_inl.alpha))
        check(f"equivalence {tname}: template peak identical",
              tpl_orig.peak == tpl_inl.peak)
        check(f"equivalence {tname}: template is_sprite identical",
              tpl_orig.is_sprite == tpl_inl.is_sprite)
        np.random.seed(123)
        clean = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        wm_o, mk_o = orig.generate(clean, tpl_orig, random.Random(7))
        wm_i, mk_i = m.generate(clean, tpl_inl, random.Random(7))
        check(f"equivalence {tname}: generate() watermarked identical",
              np.array_equal(wm_o, wm_i))
        check(f"equivalence {tname}: generate() mask identical",
              np.array_equal(mk_o, mk_i))
        frames = np.random.randint(0, 255, (2, 256, 256, 3), dtype=np.uint8)
        wmc_o, mkc_o = orig.generate_clip(frames, tpl_orig, random.Random(7))
        wmc_i, mkc_i = m.ts_generate_clip(frames, tpl_inl, random.Random(7))
        check(f"equivalence {tname}: generate_clip() watermarked identical",
              np.array_equal(wmc_o, wmc_i))
        check(f"equivalence {tname}: generate_clip() mask identical",
              np.array_equal(mkc_o, mkc_i))

    print("== inlined ts_generate_clip contract (v19.1, at 256 AND 512) ==")
    for tname in ("dreamstime_b", "dreamstime_z", "depositphotos"):
        for px in (256, 512):
            r5 = random.Random(11)
            fr = np.random.randint(0, 255, (2, px, px, 3), dtype=np.uint8)
            wm3, mk3 = m.ts_generate_clip(fr, m.TEMPLATES[tname], r5)
            check(f"{tname} @{px}: watermarked shape [2,{px},{px},3] uint8",
                  wm3.shape == (2, px, px, 3) and wm3.dtype == np.uint8,
                  f"got {wm3.shape} {wm3.dtype}")
            check(f"{tname} @{px}: mask shape [2,{px},{px}] float32",
                  mk3.shape == (2, px, px) and mk3.dtype == np.float32,
                  f"got {mk3.shape} {mk3.dtype}")
            check(f"{tname} @{px}: mask has positives",
                  int((mk3 > 0.5).sum()) > 0, f"mk_pos={int((mk3 > 0.5).sum())}")
            check(f"{tname} @{px}: same watermark on both frames",
                  bool((mk3[0] == mk3[1]).all()))

    print("== mix bands + template fractions over 200 generate_clip calls ==")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # fake bank: 3 small RGBA logos (bank holds PIL Images, not paths)
        bank = []
        for i in range(3):
            im = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
            dr = ImageDraw.Draw(im)
            dr.ellipse([8, 4, 56, 28], fill=(255, 0, 0, 255))
            bank.append(im)
        # monkeypatch the three overlay entry points to record the branch
        calls = {"tpl_tiled": 0, "gen_tiled": 0, "tpl_diag": 0,
                 "gen_diag": 0, "pasted": 0}
        tpl_names = {"dreamstime_z": 0, "depositphotos": 0, "dreamstime_b": 0}
        # v19.1: REALISTIC_BLEND is False in-process (no helper file on
        # the path) — load the real module from data-fix/ explicitly so
        # the generic 50% goes through apply_realistic_watermark.
        rb_spec = importlib.util.spec_from_file_location(
            "realistic_blend_real", HERE / "data-fix" / "realistic_blend.py")
        rb_mod = importlib.util.module_from_spec(rb_spec)
        rb_spec.loader.exec_module(rb_mod)
        old_rb_flag, old_rb_fn = m.REALISTIC_BLEND, m.apply_realistic_watermark
        m.apply_realistic_watermark = rb_mod.apply_realistic_watermark
        m.REALISTIC_BLEND = True
        orig_gen_clip = m.ts_generate_clip
        orig_blend = m.apply_realistic_watermark
        orig_logo = m.overlay_logo

        def rec_gen_clip(frames, template, rng, **kw):
            tpl_names[template.name] += 1
            if template.name == "dreamstime_b":
                calls["tpl_diag"] += 1
            else:
                calls["tpl_tiled"] += 1
            return orig_gen_clip(frames, template, rng, **kw)

        def rec_blend(frames, rng, style=None, **kw):
            calls["gen_tiled" if style == "tiled" else "gen_diag"] += 1
            return orig_blend(frames, rng, style=style, **kw)

        def rec_logo(frames, logo, rng, static=False):
            calls["pasted"] += 1
            return orig_logo(frames, logo, rng, static=static)

        m.ts_generate_clip = rec_gen_clip
        m.apply_realistic_watermark = rec_blend
        m.overlay_logo = rec_logo
        counts = {"tiled": 0, "diag": 0, "pasted": 0, "clean": 0}
        r3 = random.Random(42)
        try:
            for _ in range(200):
                before = dict(calls)
                clip3 = np.random.randint(0, 255, (1, 64, 64, 3), dtype=np.uint8)
                m.generate_clip(clip3, bank, r3)
                fired = [k for k in calls if calls[k] > before[k]]
                if not fired:
                    counts["clean"] += 1
                elif fired[0] in ("tpl_tiled", "gen_tiled"):
                    counts["tiled"] += 1
                elif fired[0] in ("tpl_diag", "gen_diag"):
                    counts["diag"] += 1
                else:
                    counts["pasted"] += 1  # per-batch: pasted may call twice
        finally:
            m.ts_generate_clip = orig_gen_clip
            m.overlay_logo = orig_logo
            m.apply_realistic_watermark = old_rb_fn
            m.REALISTIC_BLEND = old_rb_flag
        for k, exp in (("tiled", 50), ("diag", 50), ("pasted", 40), ("clean", 60)):
            check(f"mix {k} in band {exp}±18", abs(counts[k] - exp) <= 18,
                  f"got {counts[k]}/200")
        print(f"    mix counts: {counts}")
        print(f"    template calls: {calls}  templates used: {tpl_names}")
        n_tiled = calls["tpl_tiled"] + calls["gen_tiled"]
        n_diag = calls["tpl_diag"] + calls["gen_diag"]
        frac_tiled = calls["tpl_tiled"] / n_tiled if n_tiled else 0.0
        frac_diag = calls["tpl_diag"] / n_diag if n_diag else 0.0
        check("tiled template fraction in [0.3, 0.7]",
              0.3 <= frac_tiled <= 0.7,
              f"{calls['tpl_tiled']}/{n_tiled} = {frac_tiled:.2f}")
        check("diagonal template fraction in [0.3, 0.7]",
              0.3 <= frac_diag <= 0.7,
              f"{calls['tpl_diag']}/{n_diag} = {frac_diag:.2f}")
        check("both tiled templates appear",
              tpl_names["dreamstime_z"] > 0 and tpl_names["depositphotos"] > 0,
              f"{tpl_names}")
        check("dreamstime_b template appears",
              tpl_names["dreamstime_b"] > 0, f"{tpl_names}")
        check("generic tiled renderer still used",
              calls["gen_tiled"] > 0, f"gen_tiled={calls['gen_tiled']}")
        check("generic diagonal renderer still used",
              calls["gen_diag"] > 0, f"gen_diag={calls['gen_diag']}")

    print("== fixtures: DAVIS folders + real-watermark dataset ==")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # fake DAVIS: 2 folders x 4 frames
        davis = td / "davis"
        folders = []
        for fi in range(2):
            f = davis / f"vid{fi}"
            f.mkdir(parents=True)
            for ti in range(4):
                Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(f / f"{ti:05d}.jpg")
            folders.append(f)
        bank = []
        for i in range(3):
            im = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
            ImageDraw.Draw(im).ellipse([8, 4, 56, 28], fill=(0, 0, 255, 255))
            bank.append(im)
        # fake real-watermark dataset: 30 train + 30 eval (spec format)
        real_root = td / "real-watermark-dataset"
        (real_root / "images").mkdir(parents=True)
        (real_root / "masks").mkdir(parents=True)
        manifest = []
        for i in range(60):
            rid = f"real_{i:03d}"
            img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(img).save(real_root / "images" / f"{rid}.jpg")
            mk_arr = np.zeros((64, 64), dtype=np.uint8)
            mk_arr[20:30, 10:54] = 255  # a diagonal-ish band
            Image.fromarray(mk_arr).save(real_root / "masks" / f"{rid}.png")
            manifest.append({"id": rid, "source": "dreamstime",
                             "width": 64, "height": 64,
                             "mask_frac": float((mk_arr > 0).mean()),
                             "split": "train" if i < 30 else "eval",
                             "proposal_confidence": 0.9})
        (real_root / "manifest.json").write_text(json.dumps(manifest))
        train, ev = m.load_real_watermark_dataset(real_root, 64)
        check("loader: 30 train entries", len(train) == 30, f"got {len(train)}")
        check("loader: 30 eval entries", len(ev) == 30, f"got {len(ev)}")
        # loader returns (image uint8 [64,64,3], mask float32 [64,64] 0.0/1.0)
        check("loader: train masks binary 0.0/1.0 float32",
              all(set(np.unique(e[1])) <= {0.0, 1.0} and e[1].dtype == np.float32
                  for e in train))
        check("loader: image/mask shapes 64x64",
              all(e[0].shape == (64, 64, 3) and e[1].shape == (64, 64)
                  for e in train + ev))
        check("loader: mask content matches manifest mask_frac",
              abs(float(train[0][1].mean()) - manifest[0]["mask_frac"]) < 1e-6
              and abs(float(ev[0][1].mean()) - manifest[30]["mask_frac"]) < 1e-6,
              f"train0={float(train[0][1].mean()):.4f} manifest={manifest[0]['mask_frac']:.4f}")
        # fail-fast: wrong eval count
        bad_root = td / "bad-real"
        shutil.copytree(real_root, bad_root)
        bad_manifest = [e for e in manifest if e["split"] == "train"] + manifest[30:45]
        (bad_root / "manifest.json").write_text(json.dumps(bad_manifest))
        try:
            m.load_real_watermark_dataset(bad_root, 64)
            check("loader fails fast on 15 eval (not 30)", False, "no error raised")
        except AssertionError as e:
            check("loader fails fast on 15 eval (not 30)", "30" in str(e), str(e)[:80])
        # missing dir -> FileNotFoundError on the manifest read (loud fail)
        try:
            m.load_real_watermark_dataset(td / "nope", 64)
            check("loader fails fast on missing dir", False, "no error raised")
        except FileNotFoundError:
            check("loader fails fast on missing dir", True)

        print("== real-batch mix over 200 make_batch calls (v19: ZERO) ==")
        r4 = random.Random(7)
        n_real_batches = 0
        max_real_per_batch = 0
        for _ in range(200):
            b = m.make_batch(folders, bank, r4, 2, 1, 64, real_train=train)
            rs = int(b["real"].sum().item())
            max_real_per_batch = max(max_real_per_batch, rs)
            n_real_batches += 1 if rs > 0 else 0
            assert b["watermarked"].shape == (2, 1, 3, 64, 64)
            assert b["mask"].shape == (2, 1, 1, 64, 64)
        check("real batches == 0 (REAL_BATCH_FRAC 0.0)",
              n_real_batches == 0, f"got {n_real_batches}/200")
        check("max real clips per batch == 0", max_real_per_batch == 0,
              f"max={max_real_per_batch}")
        # real_train=None -> no real clips at all
        b0 = m.make_batch(folders, bank, random.Random(1), 2, 1, 64)
        check("real_train=None -> zero real clips", int(b0["real"].sum().item()) == 0)
        check("batch carries 'real' key", "real" in b0)

        print("== v20 MULTI-SCALE: size choice, make_batch, real_clip ==")
        # size-choice line as written: 512 if rng.random() < 0.5 else 256
        r5 = random.Random(0)
        n512 = sum(1 for _ in range(200)
                   if (512 if r5.random() < 0.5 else 256) == 512)
        check("size choice ~50/50 over 200 draws (band 82-118)",
              82 <= n512 <= 118, f"got {n512}/200 at 512")
        # make_batch at BOTH sizes on fixtures (fake DAVIS folders)
        for px in (256, 512):
            bb = m.make_batch(folders, bank, random.Random(11), 2, 1, px,
                              real_train=train)
            check(f"make_batch @{px}: watermarked shape (2,1,3,{px},{px})",
                  tuple(bb["watermarked"].shape) == (2, 1, 3, px, px),
                  f"got {tuple(bb['watermarked'].shape)}")
            check(f"make_batch @{px}: mask shape (2,1,1,{px},{px})",
                  tuple(bb["mask"].shape) == (2, 1, 1, px, px))
            check(f"make_batch @{px}: clean shape (2,1,3,{px},{px})",
                  tuple(bb["clean"].shape) == (2, 1, 3, px, px))
        # real_clip resize: fixtures loaded at 512, clipped at 256 and 512
        train512, _ev512 = m.load_real_watermark_dataset(real_root, 512)
        check("loader fixtures at 512: 30 train", len(train512) == 30,
              f"got {len(train512)}")
        for px in (256, 512):
            wm_c, cl_c, mk_c = m.real_clip(train512, random.Random(5), 1, px)
            check(f"real_clip @{px}: shapes ({px}x{px})",
                  wm_c.shape == (1, px, px, 3) and cl_c.shape == (1, px, px, 3)
                  and mk_c.shape == (1, px, px),
                  f"got {wm_c.shape} {mk_c.shape}")
            check(f"real_clip @{px}: mask binary 0.0/1.0",
                  set(np.unique(mk_c)) <= {0.0, 1.0})
            check(f"real_clip @{px}: mask has positives",
                  float(mk_c.sum()) > 0, f"sum={float(mk_c.sum())}")

        print("== find_input_dir / find_input_file (nested mount) ==")
        inp = td / "input"
        nested = inp / "datasets" / "zainislamicstudio" / "real-watermark-dataset"
        nested.mkdir(parents=True)
        (nested / "manifest.json").write_text("{}")
        ck_dir = inp / "datasets" / "zainislamicstudio" / "checkpoint-v17"
        ck_dir.mkdir(parents=True)
        (ck_dir / "checkpoint_v17.pt").write_bytes(b"x" * 100)
        ck19_dir = inp / "datasets" / "zainislamicstudio" / "checkpoint-v19"
        ck19_dir.mkdir(parents=True)
        (ck19_dir / "checkpoint_v19.pt").write_bytes(b"x" * 100)
        tpl_dir = inp / "datasets" / "zainislamicstudio" / "watermark-templates"
        tpl_dir.mkdir(parents=True)
        for fname in m.TEMPLATE_FILES.values():
            shutil.copy(TEMPLATES_LOCAL / fname, tpl_dir / fname)
            shutil.copy(TEMPLATES_LOCAL / fname.replace(".png", ".json"),
                        tpl_dir / fname.replace(".png", ".json"))
        old_data = m.DATA
        m.DATA = inp
        try:
            check("find_input_dir resolves nested dataset",
                  m.find_input_dir("real-watermark-dataset") == nested)
            check("find_input_file resolves nested v17 checkpoint",
                  m.find_input_file("checkpoint_v17.pt") == ck_dir / "checkpoint_v17.pt")
            check("find_input_file resolves nested v19 checkpoint",
                  m.find_input_file("checkpoint_v19.pt") == ck19_dir / "checkpoint_v19.pt")
            check("find_input_dir resolves nested watermark-templates",
                  m.find_input_dir("watermark-templates") == tpl_dir)
            check("find_input_dir returns None when missing",
                  m.find_input_dir("does-not-exist") is None)
            # base-resolution gate: the 100-byte fixtures are BELOW the
            # 100 MB gate, so main() would fall through v19 -> v17 -> v7
            # — the gate arithmetic itself must hold.
            small = ck_dir / "checkpoint_v17.pt"
            check("base gate: 100-byte file fails the 100 MB gate",
                  not (small.stat().st_size >= 100_000_000))
            check("base gate: 268 MB passes the 100 MB gate",
                  268_162_425 >= 100_000_000)

            print("== setup_templates (nested mount fixtures) ==")
            m.TEMPLATES.clear()
            tpl = m.setup_templates()
            check("setup_templates loads 3 templates",
                  sorted(tpl) == ["depositphotos", "dreamstime_b", "dreamstime_z"],
                  f"got {sorted(tpl)}")
            check("setup_templates: dreamstime_b is a sprite",
                  tpl["dreamstime_b"].is_sprite is True)
            check("setup_templates: dreamstime_z has a footer",
                  tpl["dreamstime_z"].footer is not None)
            check("setup_templates: peaks > 0",
                  all(t.peak > 0 for t in tpl.values()))
            # fail-fast: missing PNG
            (tpl_dir / "depositphotos_template.png").unlink()
            m.TEMPLATES.clear()
            try:
                m.setup_templates()
                check("setup_templates fails fast on missing PNG", False,
                      "no error raised")
            except AssertionError as e:
                check("setup_templates fails fast on missing PNG",
                      "FAIL FAST" in str(e), str(e)[:100])
            shutil.copy(TEMPLATES_LOCAL / "depositphotos_template.png",
                        tpl_dir / "depositphotos_template.png")
            # fail-fast: missing JSON
            (tpl_dir / "dreamstime_z_template.json").unlink()
            m.TEMPLATES.clear()
            try:
                m.setup_templates()
                check("setup_templates fails fast on missing JSON", False,
                      "no error raised")
            except AssertionError as e:
                check("setup_templates fails fast on missing JSON",
                      "FAIL FAST" in str(e), str(e)[:100])
            shutil.copy(TEMPLATES_LOCAL / "dreamstime_z_template.json",
                        tpl_dir / "dreamstime_z_template.json")
            # fail-fast: missing dir
            shutil.rmtree(tpl_dir)
            m.TEMPLATES.clear()
            try:
                m.setup_templates()
                check("setup_templates fails fast on missing dir", False,
                      "no error raised")
            except AssertionError as e:
                check("setup_templates fails fast on missing dir",
                      "FAIL FAST" in str(e), str(e)[:100])
            # restore TEMPLATES for the later sections
            populate_templates(m)
        finally:
            m.DATA = old_data

    print("== local real-watermark dataset copy (309 train / 30 eval) ==")
    check("local dataset dir exists", REAL_LOCAL.is_dir(), str(REAL_LOCAL))
    check("local dataset manifest exists", (REAL_LOCAL / "manifest.json").is_file())
    check("local dataset images/ exists", (REAL_LOCAL / "images").is_dir())
    check("local dataset masks/ exists", (REAL_LOCAL / "masks").is_dir())
    _man = json.loads((REAL_LOCAL / "manifest.json").read_text())
    _splits = {"train": 0, "eval": 0}
    for _e in _man:
        _splits[_e["split"]] = _splits.get(_e["split"], 0) + 1
    check("local manifest: 309 train", _splits.get("train") == 309,
          f"got {_splits.get('train')}")
    check("local manifest: 30 eval", _splits.get("eval") == 30,
          f"got {_splits.get('eval')}")
    check("local images/ count 339",
          len(list((REAL_LOCAL / "images").glob("*"))) == 339)
    check("local masks/ count 339",
          len(list((REAL_LOCAL / "masks").glob("*"))) == 339)
    lt, le = m.load_real_watermark_dataset(REAL_LOCAL, 256)
    check("loader on local copy: 309 train", len(lt) == 309, f"got {len(lt)}")
    check("loader on local copy: 30 eval", len(le) == 30, f"got {len(le)}")
    check("loader local: train shapes 256x256",
          all(e[0].shape == (256, 256, 3) and e[1].shape == (256, 256)
              for e in lt[:5] + le[:5]))
    check("loader local: masks binary 0.0/1.0 float32",
          all(set(np.unique(e[1])) <= {0.0, 1.0} and e[1].dtype == np.float32
              for e in lt[:5] + le[:5]))
    del lt, le  # free memory before the 512px load (339 images at 512px)
    lt512, le512 = m.load_real_watermark_dataset(REAL_LOCAL, 512)
    check("loader on local copy at 512: 309 train", len(lt512) == 309, f"got {len(lt512)}")
    check("loader on local copy at 512: 30 eval", len(le512) == 30, f"got {len(le512)}")
    check("loader local at 512: train shapes 512x512",
          all(e[0].shape == (512, 512, 3) and e[1].shape == (512, 512)
              for e in lt512[:3] + le512[:3]))
    check("loader local at 512: masks binary 0.0/1.0 float32",
          all(set(np.unique(e[1])) <= {0.0, 1.0} and e[1].dtype == np.float32
              for e in lt512[:3] + le512[:3]))

    print("== letter_coverage metric (fabricated cases) ==")
    gt = np.ones((10, 10), dtype=np.float32)
    check("perfect mask -> 1.0",
          m.letter_coverage(np.ones((10, 10), dtype=np.float32), gt) == 1.0)
    check("empty mask -> 0.0",
          m.letter_coverage(np.zeros((10, 10), dtype=np.float32), gt) == 0.0)
    half = np.zeros((10, 10), dtype=np.float32)
    half[:5, :] = 1.0
    check("half mask -> 0.5",
          abs(m.letter_coverage(half, gt) - 0.5) < 1e-9,
          f"got {m.letter_coverage(half, gt)}")
    check("threshold: pred exactly 0.5 -> 0.0",
          m.letter_coverage(np.full((10, 10), 0.5, dtype=np.float32), gt) == 0.0)
    check("threshold: pred 0.51 -> 1.0",
          m.letter_coverage(np.full((10, 10), 0.51, dtype=np.float32), gt) == 1.0)
    check("empty GT -> 0.0",
          m.letter_coverage(np.ones((10, 10), dtype=np.float32),
                            np.zeros((10, 10), dtype=np.float32)) == 0.0)
    check("torch input works",
          m.letter_coverage(torch.ones(10, 10), gt) == 1.0)
    check("torch input with batch/channel dims squeezes",
          m.letter_coverage(torch.ones(1, 1, 10, 10), gt) == 1.0)
    gt4 = np.zeros((4, 4), dtype=np.float32)
    gt4[0, 0] = gt4[0, 1] = gt4[1, 0] = gt4[1, 1] = 1.0
    pred4 = np.zeros((4, 4), dtype=np.float32)
    pred4[0, 0] = pred4[0, 1] = pred4[1, 0] = 1.0
    check("partial GT: 3/4 letters covered -> 0.75",
          abs(m.letter_coverage(pred4, gt4) - 0.75) < 1e-9,
          f"got {m.letter_coverage(pred4, gt4)}")
    try:
        m.letter_coverage(np.ones((8, 8), dtype=np.float32), gt)
        check("shape mismatch raises", False, "no error raised")
    except AssertionError:
        check("shape mismatch raises", True)

    print("== dense-GT loader routes (v19.1: template placement PRIMARY) ==")
    check("local v2 mask exists",
          (REAL_V2_LOCAL / "masks" / "dreamstime_103752677.png").is_file())
    # TEMPLATES must hold the REAL templates (re-populate explicitly —
    # earlier sections may have cleared/refilled them with fixtures).
    populate_templates(m)
    orig_urlopen = urllib.request.urlopen

    def _boom(*a, **k):
        raise urllib.error.URLError("test-forced failure")

    old_gt_file = m.DENSE_GT_FILE
    # Route 1 (PRIMARY): template placement wins EVEN when the push-dir
    # file exists. urlopen is patched to raise, proving GitHub is never
    # even attempted on this path.
    urllib.request.urlopen = _boom
    m.DENSE_GT_FILE = REAL_V2_LOCAL / "masks" / "dreamstime_103752677.png"
    m.DENSE_GT = None
    m.DENSE_GT_SOURCE = None
    try:
        gt_tpl = m.load_dense_gt(REAL_LOCAL)
        check("template-placement PRIMARY: source template_placement",
              m.DENSE_GT_SOURCE == "template_placement",
              f"got {m.DENSE_GT_SOURCE}")
        check("template-placement PRIMARY: shape (533, 800)",
              gt_tpl.shape == (533, 800), f"got {gt_tpl.shape}")
        check("template-placement PRIMARY: non-empty and tight (frac < 0.05)",
              0.001 < float(gt_tpl.mean()) < 0.05,
              f"got {float(gt_tpl.mean()):.4f}")
        # centroid near the v1 loose stripe's centroid (footer excluded)
        loose = np.asarray(Image.open(
            REAL_LOCAL / "masks" / "dreamstime_103752677.png").convert("L")) > 0
        band = loose[: int(0.9 * loose.shape[0]), :]
        ys, xs = np.where(band)
        cy, cx = float(ys.mean()), float(xs.mean())
        tys, txs = np.where(gt_tpl > 0.5)
        tcy, tcx = float(tys.mean()), float(txs.mean())
        dist = math.hypot(tcy - cy, tcx - cx)
        check("template-placement PRIMARY: centroid within 100px of the stripe centroid",
              dist < 100, f"stripe=({cy:.0f},{cx:.0f}) placed=({tcy:.0f},{tcx:.0f}) dist={dist:.0f}px")
    finally:
        urllib.request.urlopen = orig_urlopen
        m.DENSE_GT_FILE = old_gt_file
        m.DENSE_GT = None
        m.DENSE_GT_SOURCE = None
    # Route 2 (fallback): TEMPLATES empty -> the push-dir file is used.
    saved_templates = dict(m.TEMPLATES)
    m.TEMPLATES.clear()
    m.DENSE_GT_FILE = REAL_V2_LOCAL / "masks" / "dreamstime_103752677.png"
    m.DENSE_GT = None
    m.DENSE_GT_SOURCE = None
    try:
        gt_mask = m.load_dense_gt()
        check("push-dir fallback: source push_dir",
              m.DENSE_GT_SOURCE == "push_dir", f"got {m.DENSE_GT_SOURCE}")
        check("push-dir fallback: shape (533, 800)",
              gt_mask.shape == (533, 800), f"got {gt_mask.shape}")
        check("push-dir fallback: frac ~0.0722 (v2 tight)",
              abs(float(gt_mask.mean()) - 0.0722) < 0.002,
              f"got {float(gt_mask.mean()):.4f}")
        check("push-dir fallback: binary 0.0/1.0 float32",
              set(np.unique(gt_mask)) <= {0.0, 1.0} and gt_mask.dtype == np.float32)
    finally:
        m.TEMPLATES.update(saved_templates)
        m.DENSE_GT_FILE = old_gt_file
        m.DENSE_GT = None
        m.DENSE_GT_SOURCE = None
    # All routes fail: TEMPLATES empty + no push-dir file + GitHub
    # forced to fail -> fail fast (AssertionError).
    m.TEMPLATES.clear()
    m.DENSE_GT_FILE = Path("/nonexistent/dense_gt_mask.png")
    urllib.request.urlopen = _boom
    m.DENSE_GT = None
    m.DENSE_GT_SOURCE = None
    try:
        m.load_dense_gt(REAL_LOCAL)
        check("all-routes-fail: raises AssertionError", False, "no error raised")
    except AssertionError as e:
        check("all-routes-fail: raises AssertionError",
              "FAIL FAST" in str(e), str(e)[:100])
    finally:
        urllib.request.urlopen = orig_urlopen
        m.TEMPLATES.update(saved_templates)
        m.DENSE_GT_FILE = old_gt_file
        m.DENSE_GT = None
        m.DENSE_GT_SOURCE = None

    print("== push dir (2 files ONLY — the script is self-contained by design) ==")
    check("push dir exists", PUSH.is_dir(), str(PUSH))
    expected_push = ["kaggle_train_v20_gpu.py", "kernel-metadata.json"]
    for fn in expected_push:
        check(f"push dir has {fn}", (PUSH / fn).is_file())
    check("push script == built script",
          (PUSH / "kaggle_train_v20_gpu.py").read_bytes() == SCRIPT.read_bytes())
    check("push metadata == built metadata",
          (PUSH / "kernel-metadata.json").read_bytes() == META.read_bytes())
    # v20: NO helper files in the push dir — Kaggle uploads only the
    # code file, so they would never arrive; the script must not need them.
    for fn in ("template_synth.py", "realistic_blend.py", "dense_gt_mask.png"):
        check(f"push dir has NO {fn} (by design — only the script uploads)",
              not (PUSH / fn).exists())

    print("== self-contained import (subprocess, v20 — kept from v19.1) ==")
    # v19.1: the script must import with NO helper file on the path
    # (the template generator is inlined — the old fail-fast import
    # of template_synth is gone). (a) no PYTHONPATH, no push dir:
    # import succeeds, REALISTIC_BLEND is False (graceful fallback),
    # the inlined names exist, and there is NO template_synth
    # attribute. (b) push dir on the path: REALISTIC_BLEND turns True
    # (the graceful import still picks the file up when present).
    probe_self = '''
import sys, json
import torch
torch.cuda.is_available = lambda: True
import importlib.util
out = {"imported": False, "msg": ""}
try:
    spec = importlib.util.spec_from_file_location("v20p", "kaggle_train_v20_gpu.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out["imported"] = True
    out["realistic_blend"] = mod.REALISTIC_BLEND
    out["has_ts_generate_clip"] = callable(getattr(mod, "ts_generate_clip", None))
    out["has_generate"] = callable(getattr(mod, "generate", None))
    out["has_load_template"] = callable(getattr(mod, "load_template", None))
    out["has_template_synth_attr"] = hasattr(mod, "template_synth")
except AssertionError as e:
    out["msg"] = str(e)[:200]
print(json.dumps(out))
'''
    with tempfile.TemporaryDirectory() as td:
        probe_path = Path(td) / "probe_self.py"
        probe_path.write_text(probe_self)
        # (a) NO helper file on the path.
        env_a = dict(os.environ)
        env_a.pop("PYTHONPATH", None)
        r_a = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300,
                             env=env_a)
        ok_a = r_a.returncode == 0
        d_a = json.loads(r_a.stdout.strip().splitlines()[-1]) if ok_a else {}
        check("self-contained (a): probe runs", ok_a,
              r_a.stderr.strip().splitlines()[-1][:120] if not ok_a else "")
        check("self-contained (a): import succeeds with no helper file",
              d_a.get("imported") is True, f"got {d_a}")
        check("self-contained (a): REALISTIC_BLEND False",
              d_a.get("realistic_blend") is False,
              f"got {d_a.get('realistic_blend')}")
        check("self-contained (a): ts_generate_clip present",
              d_a.get("has_ts_generate_clip") is True)
        check("self-contained (a): generate present",
              d_a.get("has_generate") is True)
        check("self-contained (a): load_template present",
              d_a.get("has_load_template") is True)
        check("self-contained (a): NO template_synth attribute",
              d_a.get("has_template_synth_attr") is False)
        # (b) WITH the push dir on PYTHONPATH: v20's push dir ships NO
        # helper files, so REALISTIC_BLEND stays False (the graceful
        # fallback) even with the push dir on the path.
        env_b = dict(os.environ)
        env_b["PYTHONPATH"] = str(PUSH)
        r_b = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300,
                             env=env_b)
        ok_b = r_b.returncode == 0
        d_b = json.loads(r_b.stdout.strip().splitlines()[-1]) if ok_b else {}
        check("self-contained (b): probe runs with push dir", ok_b,
              r_b.stderr.strip().splitlines()[-1][:120] if not ok_b else "")
        check("self-contained (b): import succeeds with push dir",
              d_b.get("imported") is True, f"got {d_b}")
        check("self-contained (b): REALISTIC_BLEND False (push dir ships no helper file)",
              d_b.get("realistic_blend") is False)
        check("self-contained (b): NO template_synth attribute even with push dir",
              d_b.get("has_template_synth_attr") is False)

    print("== realistic_blend fallback (subprocess, both ways) ==")
    probe = '''
import sys, json
from pathlib import Path
import numpy as np
import torch
# No torch_xla on the GPU kernel: patch is_available so the module's
# import-time CUDA assert passes on this CPU-only VM.
torch.cuda.is_available = lambda: True
import importlib.util, random
spec = importlib.util.spec_from_file_location("v20p", "kaggle_train_v20_gpu.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
# v20: populate TEMPLATES from the local templates/ dir (the probe
# runs with cwd=bg-removal-colab, so the relative path resolves).
for name, fn in mod.TEMPLATE_FILES.items():
    mod.TEMPLATES[name] = mod.load_template(str(Path("data-fix/templates") / fn))
rng = random.Random(3)
frames = np.random.randint(0, 255, (2, 256, 256, 3), dtype=np.uint8)
out = {"realistic_blend": mod.REALISTIC_BLEND,
       "templates": sorted(mod.TEMPLATES)}
orig_gen_clip = mod.ts_generate_clip
counts = {"tiled": 0, "diagonal": 0}
def rec_gen_clip(fr, tpl, r, **kw):
    counts["diagonal" if tpl.name == "dreamstime_b" else "tiled"] += 1
    return orig_gen_clip(fr, tpl, r, **kw)
mod.ts_generate_clip = rec_gen_clip
for style in ("tiled", "diagonal"):
    tot_pos = 0
    shapes_ok = True
    for _ in range(20):
        wm, mk = mod.overlay_watermark_synth(frames, rng, style)
        shapes_ok = shapes_ok and list(wm.shape) == [2, 256, 256, 3] \\
            and list(mk.shape) == [2, 256, 256]
        tot_pos += int((mk > 0.5).sum())
    out[style] = {"shapes_ok": shapes_ok, "mk_pos_total": tot_pos,
                  "template_calls": counts[style]}
# v20 MULTI-SCALE: the same synth path must work at 512px too
frames512 = np.random.randint(0, 255, (1, 512, 512, 3), dtype=np.uint8)
for style in ("tiled", "diagonal"):
    wm, mk = mod.overlay_watermark_synth(frames512, rng, style)
    out[style + "_512"] = {"wm_shape": list(wm.shape), "mk_shape": list(mk.shape),
                           "mk_pos": int((mk > 0.5).sum())}
if mod.REALISTIC_BLEND:
    import inspect
    sig = inspect.signature(mod.apply_realistic_watermark)
    out["signature"] = list(sig.parameters)
print(json.dumps(out))
'''
    with tempfile.TemporaryDirectory() as td:
        probe_path = Path(td) / "probe.py"
        probe_path.write_text(probe)
        # (a) NO helper file at all (empty dir on the path): the v16
        # generators serve the generic 50%; the INLINED templates
        # serve the template 50%. (v19.1: template_synth.py is no
        # longer needed anywhere — the old "template_synth only" case
        # is obsolete.)
        empty_dir = Path(td) / "empty"
        empty_dir.mkdir()
        env_a = dict(os.environ)
        env_a["PYTHONPATH"] = str(empty_dir)
        r_a = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300,
                             env=env_a)
        ok_a = r_a.returncode == 0
        d_a = json.loads(r_a.stdout.strip().splitlines()[-1]) if ok_a else {}
        check("fallback (a): runs with no helper file", ok_a,
              r_a.stderr.strip().splitlines()[-1][:120] if not ok_a else "")
        check("fallback (a): REALISTIC_BLEND False",
              d_a.get("realistic_blend") is False, f"got {d_a.get('realistic_blend')}")
        check("fallback (a): 3 templates loaded",
              d_a.get("templates") == ["depositphotos", "dreamstime_b", "dreamstime_z"],
              f"got {d_a.get('templates')}")
        for style in ("tiled", "diagonal"):
            check(f"fallback (a): {style} shapes sane",
                  d_a.get(style, {}).get("shapes_ok") is True)
            check(f"fallback (a): {style} mask has positives",
                  d_a.get(style, {}).get("mk_pos_total", 0) > 0,
                  f"mk_pos_total={d_a.get(style, {}).get('mk_pos_total')}")
            check(f"fallback (a): {style} template calls in [3, 17] of 20",
                  3 <= d_a.get(style, {}).get("template_calls", -1) <= 17,
                  f"template_calls={d_a.get(style, {}).get('template_calls')}")
            check(f"fallback (a): {style} 512px shapes sane",
                  d_a.get(style + "_512", {}).get("wm_shape") == [1, 512, 512, 3]
                  and d_a.get(style + "_512", {}).get("mk_shape") == [1, 512, 512])
            check(f"fallback (a): {style} 512px mask has positives",
                  d_a.get(style + "_512", {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_a.get(style + '_512', {}).get('mk_pos')}")
        # (b) with data-fix/ on sys.path (the REAL realistic_blend module
        # — the v20 push dir ships no helper files, so the real module
        # is loaded from its source dir for this check)
        env_b = dict(os.environ)
        env_b["PYTHONPATH"] = str(HERE / "data-fix")
        r_b = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300,
                             env=env_b)
        ok_b = r_b.returncode == 0
        d_b = json.loads(r_b.stdout.strip().splitlines()[-1]) if ok_b else {}
        check("fallback (b): runs with data-fix on path", ok_b,
              r_b.stderr.strip().splitlines()[-1][:120] if not ok_b else "")
        check("fallback (b): REALISTIC_BLEND True",
              d_b.get("realistic_blend") is True, f"got {d_b.get('realistic_blend')}")
        check("fallback (b): assumed signature matches the real module",
              d_b.get("signature") == ["frames", "rng", "style", "jpeg", "jpeg_quality"],
              f"got {d_b.get('signature')}")
        for style in ("tiled", "diagonal"):
            check(f"fallback (b): {style} shapes sane",
                  d_b.get(style, {}).get("shapes_ok") is True)
            check(f"fallback (b): {style} mask has positives",
                  d_b.get(style, {}).get("mk_pos_total", 0) > 0,
                  f"mk_pos_total={d_b.get(style, {}).get('mk_pos_total')}")
            check(f"fallback (b): {style} template calls in [3, 17] of 20",
                  3 <= d_b.get(style, {}).get("template_calls", -1) <= 17,
                  f"template_calls={d_b.get(style, {}).get('template_calls')}")
            check(f"fallback (b): {style} 512px shapes sane",
                  d_b.get(style + "_512", {}).get("wm_shape") == [1, 512, 512, 3]
                  and d_b.get(style + "_512", {}).get("mk_shape") == [1, 512, 512])
            check(f"fallback (b): {style} 512px mask has positives",
                  d_b.get(style + "_512", {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_b.get(style + '_512', {}).get('mk_pos')}")

    print("== local-module import audit (check d, v20 — kept from v19.1) ==")
    # Every import statement in the script, classified. The script
    # must be self-contained apart from stdlib / torch / numpy / PIL /
    # the mounted Kaggle datasets: local modules are either INLINED
    # (template_synth — gone) or a graceful try/except fallback
    # (realistic_blend) or a try/except + pip-install fallback
    # (imageio, used only for the demo video at the end of main()).
    stdlib_mods = set(getattr(sys, "stdlib_module_names", set()))
    if not stdlib_mods:  # Python < 3.10 fallback
        stdlib_mods = {"io", "json", "math", "random", "shutil",
                       "subprocess", "sys", "time", "urllib", "xml",
                       "pathlib", "os", "re", "tempfile", "importlib"}
    third_party = {"numpy", "torch", "PIL"}
    # AST-based collection: a regex would also match "from ..." prose
    # inside docstrings (the v20_losses docstring has a line starting
    # with "from real clips."). Only real Import/ImportFrom nodes count.
    import ast
    _tree = ast.parse(src)
    import_lines = []
    for _node in ast.walk(_tree):
        if isinstance(_node, ast.Import):
            for _alias in _node.names:
                import_lines.append((_node.lineno, _alias.name.split(".")[0]))
        elif isinstance(_node, ast.ImportFrom):
            if _node.module:
                import_lines.append((_node.lineno, _node.module.split(".")[0]))
    audit = {}
    for ln_no, root in import_lines:
        if root in stdlib_mods:
            cls = "stdlib"
        elif root in third_party:
            cls = "third-party (Kaggle env)"
        elif root == "realistic_blend":
            cls = "local, graceful try/except"
        elif root == "imageio":
            cls = "third-party, try/except + pip fallback"
        elif root == "template_synth":
            cls = "LOCAL — MUST BE GONE (inlined)"
        else:
            cls = "UNKNOWN"
        audit.setdefault(root, []).append((ln_no, cls))
        print(f"    {root} (line {ln_no}): {cls}")
    check("audit: no template_synth import statement",
          "template_synth" not in audit)
    check("audit: realistic_blend import is inside try/except",
          "try:\n    from realistic_blend import apply_realistic_watermark" in src)
    check("audit: imageio imports are inside try/except (demo video only)",
          src.count("import imageio") == 2 and
          "    try:\n        import imageio" in src)
    check("audit: no UNKNOWN imports",
          all(c != "UNKNOWN" for _, cl in audit.items() for _, c in cl),
          f"unknown={[r for r, cl in audit.items() for _, c in cl if c == 'UNKNOWN']}")
    check("audit: every local module is inlined or graceful",
          all(c in ("stdlib", "third-party (Kaggle env)",
                    "local, graceful try/except",
                    "third-party, try/except + pip fallback")
              for _, cl in audit.items() for _, c in cl))

    print("== kernel metadata ==")
    meta = json.loads(META.read_text())
    check("metadata code_file", meta.get("code_file") == "kaggle_train_v20_gpu.py")
    check("metadata enable_gpu", meta.get("enable_gpu") is True)
    check("metadata enable_tpu false", meta.get("enable_tpu") is False)
    check("metadata enable_internet", meta.get("enable_internet") is True)
    check("metadata is_private", meta.get("is_private") is True)
    check("metadata kernel_type script", meta.get("kernel_type") == "script")
    check("metadata language python", meta.get("language") == "python")
    check("metadata id", meta.get("id") == "zainislamicstudio/bg-removal-v20-gpu")
    expected_sources = ["lennelenne/davis2017",
                        "zainislamicstudio/logodet3k-crops",
                        "zainislamicstudio/checkpoint-v7",
                        "zainislamicstudio/checkpoint-v17",
                        "zainislamicstudio/checkpoint-v19",
                        "zainislamicstudio/real-watermark-dataset",
                        "zainislamicstudio/watermark-templates"]
    check("metadata dataset sources (7)",
          meta.get("dataset_sources") == expected_sources,
          f"got {meta.get('dataset_sources')}")
    check("metadata has no checkpoint-v16 source",
          "zainislamicstudio/checkpoint-v16" not in meta.get("dataset_sources", []))

    print()
    print(f"RESULT: {len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("FAILED CHECKS:")
        for f in FAILED:
            print(f"  - {f}")
        sys.exit(1)


def _dilate_check(bare, dil):
    """Every extra dilated pixel is within Chebyshev distance 1 of a bare pixel."""
    ys, xs = np.where((dil > 0) & (bare == 0))
    bys, bxs = np.where(bare > 0)
    for y, x in zip(ys, xs):
        if not np.any((np.abs(bys - y) <= 1) & (np.abs(bxs - x) <= 1)):
            return False
    return True


if __name__ == "__main__":
    main()
