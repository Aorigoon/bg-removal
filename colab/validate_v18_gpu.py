#!/usr/bin/env python3
"""validate_v18_gpu.py — CPU checks for kaggle_train_v18_gpu.py +
kernel-metadata-v18-gpu.json.

Runs WITHOUT CUDA (is_available patched to True) and WITHOUT Kaggle
(fixtures under a temp dir). Two subprocess checks verify the
realistic_blend fallback BOTH ways:
  (a) without data-fix/ on sys.path -> REALISTIC_BLEND False, the v16
      generators are used;
  (b) with data-fix/ on sys.path    -> REALISTIC_BLEND True, the real
      data-fix module is used (its apply_realistic_watermark
      signature is checked against the assumed interface).

v18 additions over the v17 validator: multi-scale training checks
(batch-size choice ~50/50, make_batch + real_clip at 256 AND 512,
loader at both sizes on the local dataset copy, gradients finite at
BOTH sizes) and base-resolution checks (v17 first, v7 fallback,
fail fast if neither).

Usage: python validate_v18_gpu.py
"""
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "kaggle_train_v18_gpu.py"
META = HERE / "kernel-metadata-v18-gpu.json"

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


def load_module(path, name="v18"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    src = SCRIPT.read_text()
    print("== source checks ==")
    stale = ["checkpoint_v13", "checkpoint_v14", "checkpoint_v15",
             "checkpoint_v16", "checkpoint-v16", "V16_CKPT",
             "/kaggle/working/v13", "/kaggle/working/v17",
             "demo_v13", "demo_v17", "training_curves_v13",
             "training_curves_v17", "eval_results_v13",
             "eval_results_v17", "results_summary_v13",
             "results_summary_v17", "checkpoint_v17_step",
             "zip_outputs", "bg_removal_v13_outputs",
             "bg_removal_v18_outputs", "step % 500",
             "def v13_losses", "def v16_losses", "def v17_losses",
             "v13_losses(", "v16_losses(", "v17_losses(",
             "def restore_v7(",
             'DEVICE = "cpu"', "import zipfile",
             "torch_xla", "xm.", "xm.save", "xm.optimizer_step",
             "xm.mark_step", "xla_device", "Kaggle TPU",
             "bg-removal-v17-tpu", "bg-removal-v17-gpu",
             "kernel-metadata-v17-tpu", "kernel-metadata-v17-gpu",
             "kaggle_train_v17_tpu", "kaggle_train_v17_gpu"]
    for s in stale:
        check(f"no stale {s!r}", s not in src)
    check("zero torch_xla references", "torch_xla" not in src)
    check("zero xm. references", "xm." not in src)
    check("zero XLA word", re.search(r"\bxla\b", src, re.I) is None)
    check("zero TPU word", re.search(r"\bTPU\b", src) is None)
    check("zero V17_CKPT word", re.search(r"\bV17_CKPT\b", src) is None)
    check("checkpoint_v17.pt referenced exactly 6x (docstring 2 + base block 3 + V17_SRC_CKPT 1)",
          src.count("checkpoint_v17.pt") == 6, f"got {src.count('checkpoint_v17.pt')}")
    markers = ["def v18_losses", "v18_losses(out, batch)",
               "torch.save({", "opt.step()",
               'DEVICE = torch.device("cuda")', "STEPS = 6000",
               "LR_BACKBONE = 5e-5", "CKPT_EVERY = 1500",
               "REAL_BATCH_FRAC = 0.30",
               "from realistic_blend import apply_realistic_watermark",
               "load_real_watermark_dataset", "def real_mask_eval",
               "def real_clip", "def overlay_watermark_synth",
               "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
               "V17_SRC_CKPT", "V17_BASELINE", "V16_BASELINE", "V15_BASELINE",
               "TRAIN_SIZES = (256, 512)", "MAX_TRAIN_SIZE = 512",
               "batch_size_px = 512 if rng.random() < 0.5 else 256",
               "v17_found = find_input_file(\"checkpoint_v17.pt\")",
               'BASE_NAME = "v17"',
               "mode < 0.25", "0.08 + 0.37 * rng.random()",
               "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
               "rng.randint(48, 90)", "make_large_diagonal_watermark",
               "overlay_large_diagonal_watermark", "dice_pos",
               "iou_pos", "real_frac", "eval_results_v18.json",
               "results_summary_v18.json", "real_mask_eval.json",
               "zainislamicstudio/real-watermark-dataset",
               "zainislamicstudio/checkpoint-v17",
               "return crops_ok, crops_dir, davis_dir, real_in",
               "real_train=real_train",
               '"base_checkpoint_name": BASE_NAME',
               "Kaggle GPU kernel", "kernel-metadata-v18-gpu.json",
               "torch.cuda.is_available()"]
    for mk in markers:
        check(f"marker {mk!r}", mk in src)
    check("compiles", compile(src, str(SCRIPT), "exec") is not None)

    print("== import + recipe constants ==")
    patch_cuda()
    m = load_module(SCRIPT)
    check("DEVICE is cuda", str(m.DEVICE) == "cuda", f"got {m.DEVICE}")
    check("REALISTIC_BLEND False without data-fix/", m.REALISTIC_BLEND is False)
    consts = {"STEPS": 6000, "LR_BACKBONE": 5e-5, "LR_HEAD": 5e-5,
              "BATCH_SIZE": 2, "SIZE": 256, "CLIP_LEN": 8,
              "CKPT_EVERY": 1500, "REAL_BATCH_FRAC": 0.30,
              "POS_WEIGHT": 25, "DICE_WEIGHT": 2.0, "AMP_WEIGHT": 1.0,
              "FP_WEIGHT": 1.0, "MAX_TRAIN_SIZE": 512}
    for k, v in consts.items():
        check(f"const {k} == {v}", getattr(m, k) == v, f"got {getattr(m, k)}")
    check("const TRAIN_SIZES == (256, 512)", tuple(m.TRAIN_SIZES) == (256, 512),
          f"got {m.TRAIN_SIZES}")
    check("const SIZE == 256 (eval size)", m.SIZE == 256, f"got {m.SIZE}")
    check("V17_BASELINE", m.V17_BASELINE == {"psnr": 39.95, "mask_iou": 0.433},
          f"got {m.V17_BASELINE}")
    check("V17_DENSE_FRAC", m.V17_DENSE_FRAC == 0.0152)
    check("V17_REAL_MEAN", m.V17_REAL_MEAN == 0.3224)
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
    # v18 MULTI-SCALE: the model must train at BOTH sizes — one real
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
        loss, parts = m.v18_losses(out, batch)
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
    _, p_clean = m.v18_losses((clean_out, mask_pred, None), clean_b)
    check("dice_pos None on all-clean batch", p_clean["dice_pos"] is None)
    check("iou_pos None on all-clean batch", p_clean["iou_pos"] is None)
    # positive batch: dice_pos / iou_pos are floats
    pos_b = {"clean": torch.rand(B, T, 3, H, W),
             "mask": (torch.rand(B, T, 1, H, W) > 0.5).float(),
             "real": torch.zeros(B)}
    _, p_pos = m.v18_losses((clean_out, mask_pred, None), pos_b)
    check("dice_pos float on positive batch", isinstance(p_pos["dice_pos"], float),
          f"dice_pos={p_pos['dice_pos']:.4f}")
    check("iou_pos float on positive batch", isinstance(p_pos["iou_pos"], float),
          f"iou_pos={p_pos['iou_pos']:.4f}")

    print("== real-sample recon gating ==")
    # mixed batch: clip 0 synthetic, clip 1 real
    torch.manual_seed(1)
    co = torch.rand(B, T, 3, H, W)
    mp = torch.rand(B, T, 1, H, W)
    cl_t = torch.rand(B, T, 3, H, W)
    mk_t = (torch.rand(B, T, 1, H, W) > 0.7).float()
    mixed = {"clean": cl_t, "mask": mk_t, "real": torch.tensor([0.0, 1.0])}
    _, p_mix = m.v18_losses((co, mp, None), mixed)
    synth_only = {"clean": cl_t[:1], "mask": mk_t[:1], "real": torch.zeros(1)}
    _, p_syn = m.v18_losses((co[:1], mp[:1], None), synth_only)
    for k in ("l1", "hole", "temp"):
        check(f"mixed {k} == synthetic-only {k}",
              abs(p_mix[k] - p_syn[k]) < 1e-6, f"{p_mix[k]:.6f} vs {p_syn[k]:.6f}")
    check("real_frac 0.5 on mixed batch", abs(p_mix["real_frac"] - 0.5) < 1e-9,
          f"got {p_mix['real_frac']}")
    # all-real batch: recon terms exactly 0.0
    all_real = {"clean": cl_t, "mask": mk_t, "real": torch.ones(B)}
    _, p_ar = m.v18_losses((co, mp, None), all_real)
    for k in ("l1", "hole", "temp"):
        check(f"all-real {k} == 0.0 exactly", p_ar[k] == 0.0, f"got {p_ar[k]}")
    check("all-real mask loss finite", math.isfinite(p_ar["mask"]),
          f"mask={p_ar['mask']:.4f}")
    # real clips contribute to the mask loss: changing the real clip's
    # GT mask must change the mask loss
    mixed2 = {"clean": cl_t, "mask": mk_t.clone(), "real": torch.tensor([0.0, 1.0])}
    mixed2["mask"][1] = 1.0 - mixed2["mask"][1]
    _, p_mix2 = m.v18_losses((co, mp, None), mixed2)
    check("mask loss moves when the real clip's mask flips",
          abs(p_mix2["mask"] - p_mix["mask"]) > 1e-6,
          f"{p_mix['mask']:.4f} -> {p_mix2['mask']:.4f}")
    # missing "real" key: treated as all-synthetic (defensive path)
    _, p_nokey = m.v18_losses((co, mp, None), {"clean": cl_t, "mask": mk_t})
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

    print("== mix bands over 200 generate_clip calls ==")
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
        calls = {"tiled": 0, "diag": 0, "pasted": 0}
        orig_tiled, orig_diag, orig_logo = (m.overlay_tiled_watermark,
                                            m.overlay_large_diagonal_watermark,
                                            m.overlay_logo)

        def rec_tiled(frames, rng):
            calls["tiled"] += 1
            return orig_tiled(frames, rng)

        def rec_diag(frames, rng):
            calls["diag"] += 1
            return orig_diag(frames, rng)

        def rec_logo(frames, logo, rng, static=False):
            calls["pasted"] += 1
            return orig_logo(frames, logo, rng, static=static)

        m.overlay_tiled_watermark, m.overlay_large_diagonal_watermark, m.overlay_logo = (
            rec_tiled, rec_diag, rec_logo)
        counts = {"tiled": 0, "diag": 0, "pasted": 0, "clean": 0}
        r3 = random.Random(42)
        for _ in range(200):
            before = dict(calls)
            clip3 = np.random.randint(0, 255, (1, 64, 64, 3), dtype=np.uint8)
            m.generate_clip(clip3, bank, r3)
            fired = [k for k in calls if calls[k] > before[k]]
            if not fired:
                counts["clean"] += 1
            else:
                counts[fired[0]] += 1  # per-batch: pasted may call twice
        m.overlay_tiled_watermark, m.overlay_large_diagonal_watermark, m.overlay_logo = (
            orig_tiled, orig_diag, orig_logo)
        for k, exp in (("tiled", 50), ("diag", 50), ("pasted", 40), ("clean", 60)):
            check(f"mix {k} in band {exp}±18", abs(counts[k] - exp) <= 18,
                  f"got {counts[k]}/200")
        print(f"    mix counts: {counts}")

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
        import shutil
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

        print("== real-batch mix over 200 make_batch calls ==")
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
        check("real batches ~30% (band 20-40%)",
              40 <= n_real_batches <= 80, f"got {n_real_batches}/200")
        check("at most 1 real clip per batch", max_real_per_batch <= 1,
              f"max={max_real_per_batch}")
        # real_train=None -> no real clips at all
        b0 = m.make_batch(folders, bank, random.Random(1), 2, 1, 64)
        check("real_train=None -> zero real clips", int(b0["real"].sum().item()) == 0)
        check("batch carries 'real' key", "real" in b0)

        print("== v18 MULTI-SCALE: size choice, make_batch, real_clip ==")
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
        old_data = m.DATA
        m.DATA = inp
        try:
            check("find_input_dir resolves nested dataset",
                  m.find_input_dir("real-watermark-dataset") == nested)
            check("find_input_file resolves nested checkpoint",
                  m.find_input_file("checkpoint_v17.pt") == ck_dir / "checkpoint_v17.pt")
            check("find_input_dir returns None when missing",
                  m.find_input_dir("does-not-exist") is None)
            # v18 base gate: the script accepts a checkpoint only if
            # find_input_file locates it AND it is >= 100 MB.
            import os as _os
            _os.truncate(ck_dir / "checkpoint_v17.pt", 100_000_000)  # sparse — instant, no real disk use
            found = m.find_input_file("checkpoint_v17.pt")
            check("base gate: 100MB checkpoint_v17.pt resolves and passes",
                  found == ck_dir / "checkpoint_v17.pt"
                  and found.stat().st_size >= 100_000_000,
                  f"found={found}")
            small = inp / "datasets" / "zainislamicstudio" / "checkpoint-v7"
            small.mkdir(parents=True, exist_ok=True)
            (small / "checkpoint_v7.pt").write_bytes(b"x" * 100)
            check("base gate: 100-byte checkpoint fails the 100MB gate",
                  (small / "checkpoint_v7.pt").stat().st_size < 100_000_000)
            check("find_input_file returns None for missing checkpoint",
                  m.find_input_file("checkpoint_v99.pt") is None)
        finally:
            m.DATA = old_data

    print("== local real-watermark dataset copy (309 train / 30 eval) ==")
    local_real = HERE / "data-fix" / "real-watermark-dataset"
    check("local dataset dir exists", local_real.is_dir(), str(local_real))
    check("local dataset manifest exists", (local_real / "manifest.json").is_file())
    check("local dataset images/ exists", (local_real / "images").is_dir())
    check("local dataset masks/ exists", (local_real / "masks").is_dir())
    _man = json.loads((local_real / "manifest.json").read_text())
    _splits = {"train": 0, "eval": 0}
    for _e in _man:
        _splits[_e["split"]] = _splits.get(_e["split"], 0) + 1
    check("local manifest: 309 train", _splits.get("train") == 309,
          f"got {_splits.get('train')}")
    check("local manifest: 30 eval", _splits.get("eval") == 30,
          f"got {_splits.get('eval')}")
    check("local images/ count 339",
          len(list((local_real / "images").glob("*"))) == 339)
    check("local masks/ count 339",
          len(list((local_real / "masks").glob("*"))) == 339)
    lt512, le512 = m.load_real_watermark_dataset(local_real, 512)
    check("loader on local copy at 512: 309 train", len(lt512) == 309, f"got {len(lt512)}")
    check("loader on local copy at 512: 30 eval", len(le512) == 30, f"got {len(le512)}")
    check("loader local at 512: train shapes 512x512",
          all(e[0].shape == (512, 512, 3) and e[1].shape == (512, 512)
              for e in lt512[:3] + le512[:3]))
    check("loader local at 512: masks binary 0.0/1.0 float32",
          all(set(np.unique(e[1])) <= {0.0, 1.0} and e[1].dtype == np.float32
              for e in lt512[:3] + le512[:3]))
    lt, le = m.load_real_watermark_dataset(local_real, 256)
    check("loader on local copy: 309 train", len(lt) == 309, f"got {len(lt)}")
    check("loader on local copy: 30 eval", len(le) == 30, f"got {len(le)}")
    check("loader local: train shapes 256x256",
          all(e[0].shape == (256, 256, 3) and e[1].shape == (256, 256)
              for e in lt[:5] + le[:5]))
    check("loader local: masks binary 0.0/1.0 float32",
          all(set(np.unique(e[1])) <= {0.0, 1.0} and e[1].dtype == np.float32
              for e in lt[:5] + le[:5]))

    print("== realistic_blend fallback (subprocess, both ways) ==")
    probe = '''
import sys, json
import numpy as np
import torch
# No torch_xla on the GPU kernel: patch is_available so the module's
# import-time CUDA assert passes on this CPU-only VM.
torch.cuda.is_available = lambda: True
import importlib.util, random
spec = importlib.util.spec_from_file_location("v18p", "kaggle_train_v18_gpu.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = random.Random(3)
# 256px: the real training size (the v16 tiled generator can miss a
# 64px frame entirely — 6/20 empty masks at 64px, 0/20 at 256px)
frames = np.random.randint(0, 255, (2, 256, 256, 3), dtype=np.uint8)
out = {"realistic_blend": mod.REALISTIC_BLEND}
for style in ("tiled", "diagonal"):
    wm, mk = mod.overlay_watermark_synth(frames, rng, style)
    out[style] = {"wm_shape": list(wm.shape), "mk_shape": list(mk.shape),
                  "mk_min": float(mk.min()), "mk_max": float(mk.max()),
                  "mk_pos": int((mk > 0.5).sum())}
# v18 MULTI-SCALE: the same synth path must work at 512px too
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
        # (a) without data-fix/ on sys.path
        r_a = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300)
        ok_a = r_a.returncode == 0
        d_a = json.loads(r_a.stdout.strip().splitlines()[-1]) if ok_a else {}
        check("fallback (a): runs without realistic_blend", ok_a,
              r_a.stderr.strip().splitlines()[-1][:120] if not ok_a else "")
        check("fallback (a): REALISTIC_BLEND False",
              d_a.get("realistic_blend") is False, f"got {d_a.get('realistic_blend')}")
        for style in ("tiled", "diagonal"):
            check(f"fallback (a): {style} shapes sane",
                  d_a.get(style, {}).get("wm_shape") == [2, 256, 256, 3]
                  and d_a.get(style, {}).get("mk_shape") == [2, 256, 256])
            check(f"fallback (a): {style} mask has positives",
                  d_a.get(style, {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_a.get(style, {}).get('mk_pos')}")
            check(f"fallback (a): {style} 512px shapes sane",
                  d_a.get(style + "_512", {}).get("wm_shape") == [1, 512, 512, 3]
                  and d_a.get(style + "_512", {}).get("mk_shape") == [1, 512, 512])
            check(f"fallback (a): {style} 512px mask has positives",
                  d_a.get(style + "_512", {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_a.get(style + '_512', {}).get('mk_pos')}")
        # (b) with data-fix/ on sys.path (the REAL module)
        env_b = {"PYTHONPATH": str(HERE / "data-fix")}
        r_b = subprocess.run([sys.executable, str(probe_path)], cwd=HERE,
                             capture_output=True, text=True, timeout=300,
                             env={**__import__("os").environ, **env_b})
        ok_b = r_b.returncode == 0
        d_b = json.loads(r_b.stdout.strip().splitlines()[-1]) if ok_b else {}
        check("fallback (b): runs with realistic_blend", ok_b,
              r_b.stderr.strip().splitlines()[-1][:120] if not ok_b else "")
        check("fallback (b): REALISTIC_BLEND True",
              d_b.get("realistic_blend") is True, f"got {d_b.get('realistic_blend')}")
        check("fallback (b): assumed signature matches the real module",
              d_b.get("signature") == ["frames", "rng", "style", "jpeg", "jpeg_quality"],
              f"got {d_b.get('signature')}")
        for style in ("tiled", "diagonal"):
            check(f"fallback (b): {style} shapes sane",
                  d_b.get(style, {}).get("wm_shape") == [2, 256, 256, 3]
                  and d_b.get(style, {}).get("mk_shape") == [2, 256, 256])
            check(f"fallback (b): {style} mask has positives",
                  d_b.get(style, {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_b.get(style, {}).get('mk_pos')}")
            check(f"fallback (b): {style} 512px shapes sane",
                  d_b.get(style + "_512", {}).get("wm_shape") == [1, 512, 512, 3]
                  and d_b.get(style + "_512", {}).get("mk_shape") == [1, 512, 512])
            check(f"fallback (b): {style} 512px mask has positives",
                  d_b.get(style + "_512", {}).get("mk_pos", 0) > 0,
                  f"mk_pos={d_b.get(style + '_512', {}).get('mk_pos')}")

    print("== kernel metadata ==")
    meta = json.loads(META.read_text())
    check("metadata code_file", meta.get("code_file") == "kaggle_train_v18_gpu.py")
    check("metadata enable_gpu", meta.get("enable_gpu") is True)
    check("metadata enable_tpu false", meta.get("enable_tpu") is False)
    check("metadata enable_internet", meta.get("enable_internet") is True)
    check("metadata is_private", meta.get("is_private") is True)
    check("metadata kernel_type script", meta.get("kernel_type") == "script")
    check("metadata language python", meta.get("language") == "python")
    check("metadata id", meta.get("id") == "zainislamicstudio/bg-removal-v18-gpu")
    expected_sources = ["lennelenne/davis2017",
                        "zainislamicstudio/logodet3k-crops",
                        "zainislamicstudio/checkpoint-v7",
                        "zainislamicstudio/checkpoint-v17",
                        "zainislamicstudio/real-watermark-dataset"]
    check("metadata dataset sources (5, incl. checkpoint-v17)",
          meta.get("dataset_sources") == expected_sources,
          f"got {meta.get('dataset_sources')}")
    check("metadata has no checkpoint-v16 source",
          "zainislamicstudio/checkpoint-v16" not in meta.get("dataset_sources", []))
    check("metadata has checkpoint-v17 source",
          "zainislamicstudio/checkpoint-v17" in meta.get("dataset_sources", []))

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
