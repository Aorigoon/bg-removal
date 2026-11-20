#!/usr/bin/env python3
"""Build kaggle_train_v17_tpu.py — the v17 FULL TPU training kernel.

Base: kaggle_train_v13_tpu.py (Kaggle lineage + XLA/TPU structure,
proven in form by the v13 TPU build). Recipe: v16 EXACTLY (functions
transplanted VERBATIM from v16_train.py — tiled watermark 0.08-0.45 /
font 18-40, 1px-dilated masks, large-diagonal watermark, 25/25/20/30
mix, dice_pos/iou_pos monitoring, positive-only eval, CKPT_EVERY
1500, no outputs zip, LR backbone 5e-5 / head 5e-5, 6000 steps).

v17 = v16 recipe + the DATA FIX (Zain, 20 Nov — no fine-tuning):
  (1) Hand-labeled REAL watermarks: Kaggle dataset
      zainislamicstudio/real-watermark-dataset (manifest.json +
      images/<id>.jpg + masks/<id>.png, binary 0/255) mixed into
      training — REAL_BATCH_FRAC (0.30) of batches carry ONE real
      clip. Real clips train the DETECTION head only: no clean
      target exists for a real watermarked photo, so v17_losses
      gates the recon terms (L1 + 2x hole + 0.5x temporal) off for
      real clips (mask loss runs on ALL clips).
  (2) Realistic-blending synthetic watermarks: the data-fix module
      realistic_blend.py (apply_realistic_watermark) renders
      synthetic watermarks the way real stock sites do (alpha
      blending with photo texture showing through, feathered
      edges, JPEG recompression). Used when the module is present
      in the kernel push dir; the v16 generators are the fallback
      (never crash on a missing import).
  (3) Base checkpoint: v16 first (Kaggle dataset
      zainislamicstudio/checkpoint-v16), v7 fallback. Fail fast if
      NEITHER exists. The actually-used base is recorded in the
      final checkpoint config + summary.
  (4) NEW diagnostic eval (c): real-mask IoU/F1 on the 30 held-out
      hand-labeled images — the first DIRECT measure of real
      detection. NOT part of the pass/fail bar (unchanged:
      synthetic IoU > 0.3 AND PSNR > 25 AND dense frac>0.5 >= 0.10
      AND real mask_mean <= 0.30 AND wordmark illegible).
  (5) Fail-fast setup_data (smoke pattern, verified tonight):
      DAVIS / crops / real-watermark dataset must ALL mount — no
      DAVIS download fallback, no procedural-crops fallback.
      Checkpoints to /kaggle/working/v17 (Kaggle's own storage —
      NO Drive, NO outputs zip).

TPU notes: XLA structure is the v13 TPU pattern verbatim
(xm.xla_device, map_location="cpu" loads, xm.optimizer_step +
xm.mark_step, xm.save). v17_losses adds boolean-mask indexing
(synth / positive-clip selection) — on XLA each unique mask size
triggers one recompile, but batch size 2 bounds this to a handful
of variants early in training, then cached. The .item() calls in
the parts dict already force per-step syncs, so the bool()
guards add no new sync class.

Generates (in this directory): kaggle_train_v17_tpu.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPU_SRC = HERE / "kaggle_train_v13_tpu.py"
V16_SRC = HERE / "v16_train.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def extract(text, start_marker, end_marker, label):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    assert a < b, f"{label}: bad span {a}..{b}"
    return text[a:b]


V17_DOCSTRING = '''"""Kaggle TPU kernel: bg-removal v17 — FULL-UNFREEZE fine-tune from
checkpoint_v16.pt (fallback: checkpoint_v7.pt), with the DATA FIX:
hand-labeled REAL watermarks + realistic-blending synthetic
watermarks. v13-v16 all failed the same way: synthetic IoU climbed
(0.119 -> 0.286 -> 0.533 -> 0.663) while the real dense test stayed
~0 (dense frac>0.5 0.0226 -> 0.0001 -> 0.0042 -> 0.0013) — the model
learned MY synthetic watermarks (script-pasted text ON TOP of the
image) but real watermarks are BLENDED INTO the photo. v17 fixes
the DATA, not the model: (1) ~300 hand-labeled real stock comps
(Kaggle dataset zainislamicstudio/real-watermark-dataset) mixed
into training — 30% of batches carry one real clip, which trains
the DETECTION head only (no clean target exists, so the recon
terms are gated off for real clips); (2) the realistic-blending
module (realistic_blend.py, data-fix) renders synthetic watermarks
the way real stock sites do (alpha blending, feathered edges, JPEG
recompression) — used when present, with the v16 generators as
fallback. Recipe is otherwise v16 EXACTLY: full unfreeze (backbone
21.86M @ 5e-5, head 0.47M @ 5e-5), 6000 steps, batch 2, 256px, loss
BCE pos_weight 25 + Dice x2 + amp x1 + FP x1 + recon L1 + 2x hole
+ 0.5x temporal, mix 25% tiled / 25% large-diagonal / 20% pasted /
30% clean, 70% single-frame / 30% 8-frame clips, checkpoints every
1500 steps + final to /kaggle/working/v17 (Kaggle's own storage —
NO Drive, NO outputs zip). Eval: synthetic 20 held-out clips
(positive-only IoU/F1) + REAL-image acceptance (3 Shutterstock comps
+ dense Dreamstime) + NEW diagnostic real-mask IoU/F1 on the 30
held-out hand-labeled images. Bar unchanged: synthetic IoU > 0.3
AND PSNR > 25 AND dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30
AND wordmark illegible.

Input discovery: v11's recursive /kaggle/input search is KEPT
(v9/v10 failed because datasets did not mount at their documented
slugs; the v17 smoke test verified the nested layout
/kaggle/input/datasets/<owner>/<slug>/). setup_data FAILS FAST if
ANY dataset is missing — no DAVIS download fallback, no
procedural-crops fallback. Datasets: lennelenne/davis2017,
zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,
zainislamicstudio/checkpoint-v16, zainislamicstudio/real-watermark-dataset.
DEVICE = xm.xla_device() (TPU via torch_xla).

Kernel metadata: kernel-metadata-v17-tpu.json in this directory.
Push with: kaggle kernels push -p <push dir containing
kaggle_train_v17_tpu.py + realistic_blend.py + the metadata>.

v16 checkpoint: ~256 MB (with optimizer state), step 6000, from the
Colab v16 run (PSNR 43.54, IoU 0.663, dense frac 0.0013).
"""'''

# --- v17 new code: realistic-blend import (after the PIL import) ---
REALISTIC_IMPORT = '''
# v17: realistic-blending synthetic watermarks (data-fix module).
# The kernel push dir SHOULD include realistic_blend.py (from
# data-fix/); if it is absent the v16 generators are used instead —
# training never crashes on a missing import. Interface assumed
# (see data-fix/realistic_blend.py):
#   apply_realistic_watermark(frames, rng, style=None, jpeg=True,
#                             jpeg_quality=None)
#     frames: uint8 [n, h, w, 3] clean frames; rng: stdlib
#     random.Random; style: "diagonal" / "tiled" / "footer" / None.
#     Returns (watermarked uint8 [n, h, w, 3], mask float32 [n, h, w]
#     1.0 where alpha > 0.02, 1px-dilated) — the same contract as
#     v16's overlay_tiled_watermark / overlay_large_diagonal_watermark.
try:
    from realistic_blend import apply_realistic_watermark
    REALISTIC_BLEND = True
except ImportError:
    apply_realistic_watermark = None
    REALISTIC_BLEND = False
'''

# --- v17 new code: synthetic overlay dispatch + real clip + batch ---
OVERLAY_SYNTH = '''def overlay_watermark_synth(frames, rng, style):
    """Synthetic watermark overlay for v17: if the data-fix
    realistic-blending module is present, use it — its watermarks
    are alpha-blended (photo texture shows through the letters),
    feathered at the edges, and JPEG-recompressed, like real stock
    comps. Otherwise fall back to the v16 generators (same
    shapes/contract). style: "tiled" or "diagonal". The realistic
    module's "footer" style exists but is NOT used — v17 keeps
    v16's mix exactly (25% tiled / 25% large-diagonal)."""
    if REALISTIC_BLEND:
        return apply_realistic_watermark(frames, rng, style=style)
    if style == "tiled":
        return overlay_tiled_watermark(frames, rng)
    return overlay_large_diagonal_watermark(frames, rng)


'''

REAL_CLIP_FN = '''def real_clip(real_train, rng, clip_len, size):
    """One clip from a HAND-LABELED real watermarked photo: the image
    IS the watermarked input and the hand-drawn mask IS the target.
    Real comps are still images, so the frame is repeated (static
    clip) when clip_len > 1. There is NO clean target for a real
    watermarked photo — the clean slot is the watermarked image
    itself (placeholder); v17_losses gates the recon terms off for
    real clips, so it is never used. Returns (wm, clean, mask) like
    generate_clip."""
    img, mk = rng.choice(real_train)  # (uint8 [S,S,3], float32 [S,S])
    wm = np.repeat(img[None], clip_len, axis=0)
    mask = np.repeat(mk[None], clip_len, axis=0)
    return wm, wm.copy(), (mask > 0.1).astype(np.float32)


'''

MAKE_BATCH_V17 = '''def make_batch(folders, bank, rng, batch_size, clip_len, size, static=False,
               real_train=None):
    """Build a batch. v17: REAL_BATCH_FRAC of batches carry ONE
    real-watermark clip (hand-labeled stock comp) in place of one
    synthetic clip — the model finally sees REAL watermarks in
    training. The batch dict gains a "real" key: float32 [B], 1.0
    where the clip is real (v17_losses gates the recon terms off
    for those clips). Eval/demo call this with real_train=None, so
    eval stays purely synthetic, same as v13-v16."""
    wms, cleans, masks, reals = [], [], [], []
    n_real = 1 if (real_train and rng.random() < REAL_BATCH_FRAC) else 0
    real_slots = {rng.randrange(batch_size)} if n_real else set()
    for i in range(batch_size):
        if i in real_slots:
            wm, cl, mk = real_clip(real_train, rng, clip_len, size)
            reals.append(1.0)
        else:
            folder = rng.choice(folders)
            files = sorted(folder.glob("*.jpg"))
            start = rng.randint(0, max(0, len(files) - clip_len))
            clean = load_frames(folder, start, clip_len, size)
            if static and clip_len > 1:
                # v7 STATIC clip: one frame repeated — no motion cues at all.
                clean = np.repeat(clean[:1], clip_len, axis=0)
            wm, cl, mk = generate_clip(clean, bank, rng, static=static)
            reals.append(0.0)
        wms.append(to_tensor(wm))
        cleans.append(to_tensor(cl))
        masks.append(torch.from_numpy(mk).unsqueeze(1))
    return {"watermarked": torch.stack(wms), "clean": torch.stack(cleans),
            "mask": torch.stack(masks),
            "real": torch.tensor(reals, dtype=torch.float32)}

'''

LOAD_REAL_FN = '''def load_real_watermark_dataset(real_dir, size):
    """Load the hand-labeled real-watermark dataset (data-fix):
    manifest.json + images/<id>.jpg + masks/<id>.png (binary 0/255,
    same size as the image). Manifest entries carry id, source,
    width, height, mask_frac, split ("train"/"eval") and
    proposal_confidence. Returns (train, eval) — lists of
    (image_uint8 [size,size,3], mask_float32 [size,size]) resized to
    SIZE (image LANCZOS, mask NEAREST to keep it binary). Eval is
    the 30-image holdout, NEVER trained on. Fail fast on a
    missing/empty manifest or any missing file."""
    real_dir = Path(real_dir)
    manifest = json.loads((real_dir / "manifest.json").read_text())
    assert manifest, "FAIL FAST: real-watermark manifest.json is empty"
    train, ev = [], []
    for m in manifest:
        img_p = real_dir / "images" / f"{m['id']}.jpg"
        mask_p = real_dir / "masks" / f"{m['id']}.png"
        assert img_p.is_file(), f"FAIL FAST: real image missing: {img_p}"
        assert mask_p.is_file(), f"FAIL FAST: real mask missing: {mask_p}"
        img = np.asarray(Image.open(img_p).convert("RGB").resize(
            (size, size), Image.LANCZOS), dtype=np.uint8)
        mk = np.asarray(Image.open(mask_p).convert("L").resize(
            (size, size), Image.NEAREST), dtype=np.float32) / 255.0
        (ev if m.get("split") == "eval" else train).append(
            (img, (mk > 0.5).astype(np.float32)))
    assert train, ("FAIL FAST: real-watermark dataset has no "
                   "train-split samples")
    assert len(train) >= 20, ("FAIL FAST: real-watermark dataset has "
                              f"only {len(train)} train samples (need >= 20)")
    assert len(ev) == 30, ("FAIL FAST: real-watermark dataset has "
                           f"{len(ev)} eval samples (the spec is exactly 30 "
                           "held-out images)")
    print(f"real-watermark dataset: {len(train)} train + {len(ev)} "
          f"held-out eval samples")
    return train, ev

'''

REAL_MASK_EVAL_FN = '''def real_mask_eval(model, real_eval):
    """DIAGNOSTIC (NOT part of the pass/fail bar): mask IoU/F1 on the
    held-out REAL watermarked images vs their hand-labeled masks —
    the first DIRECT measure of real detection. (The dense test only
    measures mask coverage, not overlap with the true wordmark.)
    Saves compare images for the first 5 to output/real-test/.
    Returns the metrics dict."""
    model.eval()
    local_dir = OUT / "real-test"
    local_dir.mkdir(parents=True, exist_ok=True)
    ious, f1s = [], []
    per_image = []
    with torch.no_grad():
        for i, (img, mk) in enumerate(real_eval):
            x = torch.from_numpy(img.astype(np.float32) / 255.0
                                 ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            clean, mask, _ = model.forward(x)
            gt = torch.from_numpy(mk).unsqueeze(0).unsqueeze(0)
            iou, f1 = mask_iou_f1(mask.cpu(), gt)
            ious.append(iou)
            f1s.append(f1)
            per_image.append({"i": i, "mask_iou": round(iou, 3),
                              "mask_f1": round(f1, 3),
                              "mask_mean": round(float(mask.mean()), 4)})
            print(f"  real-mask eval {i:2d}: IoU {iou:.3f} F1 {f1:.3f} "
                  f"mask_mean {float(mask.mean()):.4f}", flush=True)
            if i < 5:
                clean_np = (clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                mask_np = (mask[0, 0].cpu().numpy() * 255).astype(np.uint8)
                side = np.concatenate([img, clean_np], axis=1)
                Image.fromarray(side).save(local_dir / f"realmask_compare_{i}.png")
                Image.fromarray(mask_np).save(local_dir / f"realmask_mask_{i}.png")
    metrics = {"real_mask_iou": round(float(np.mean(ious)), 3) if ious else 0.0,
               "real_mask_f1": round(float(np.mean(f1s)), 3) if f1s else 0.0,
               "n": len(real_eval)}
    print(f"REAL-MASK EVAL ({len(real_eval)} held-out real images): {metrics}")
    (OUT / "real_mask_eval.json").write_text(
        json.dumps({"mean": metrics, "per_image": per_image}, indent=1))
    save_to_drive_sub(OUT / "real_mask_eval.json", "real-test")
    return metrics


'''

SETUP_DATA_V17 = '''def setup_data():
    """Kaggle inputs, ALL resolved via recursive discovery (v11/v12
    pattern — v9/v10 failed because datasets did not mount at their
    documented slugs; the v17 smoke test verified the nested layout
    /kaggle/input/datasets/<owner>/<slug>/). FAIL FAST if ANY dataset
    is missing — no DAVIS download fallback, no procedural-crops
    fallback: a missing dataset is a failed launch, not a workaround.
    Returns (crops_ok, crops_dir, davis_dir, real_dir)."""
    # Diagnose the mount first — v10 showed /kaggle/input holds only
    # ['datasets'], so resolve the real mount location by search.
    print_input_tree()
    davis_in = find_input_dir("davis2017")
    print(f"DAVIS mount resolved: {davis_in}", flush=True)
    has_frames = davis_in is not None and bool(list(davis_in.rglob("*.jpg")))
    if has_frames:
        n = len(list(davis_in.rglob("*.jpg")))
        print(f"DAVIS ready: {n} frames in {davis_in}")
        davis_dir = davis_in
    else:
        zips = sorted(davis_in.glob("*.zip")) if davis_in is not None else []
        if zips:
            davis_dir = WORK / "davis2017"
            print(f"extracting DAVIS zip {zips[0].name} ...", flush=True)
            subprocess.run(["unzip", "-q", "-o", str(zips[0]), "-d",
                            str(davis_dir)], check=True)
            n = len(list(davis_dir.rglob("*.jpg")))
            assert n > 0, (
                "FAIL FAST: DAVIS zip extracted but no frames found — "
                "see the /kaggle/input tree above.")
            print(f"DAVIS ready: {n} frames extracted to {davis_dir}")
        else:
            raise AssertionError(
                "FAIL FAST: DAVIS dataset did not mount — no frames and "
                "no zip under /kaggle/input (see the tree above). Check "
                "the kernel's dataset_sources (lennelenne/davis2017). "
                "No download fallback in v17 by design.")

    # Crops: resolve the mount the same way (loose PNGs, or a zip).
    # Fail fast if fewer than 100 PNGs — the logo bank needs real
    # crops (v17 does not fall back to procedural-only logos).
    crops_in = find_input_dir("logodet3k-crops")
    crops_zip = None
    if crops_in is not None:
        cand = crops_in / "logodet3k_crops.zip"
        if cand.is_file():
            crops_zip = cand
    if crops_zip is None:
        crops_zip = find_input_file("logodet3k_crops.zip")
    print(f"crops mount resolved: dir={crops_in} zip={crops_zip}", flush=True)
    crops_dir = WORK / "crops"
    crops_ok = False
    if crops_zip is not None and crops_zip.exists():
        crops_dir.mkdir(parents=True, exist_ok=True)
        if len(list(crops_dir.rglob("*.png"))) < 100:
            print(f"extracting crops zip ({crops_zip.stat().st_size / 1e6:.0f} MB) ...")
            subprocess.run(["unzip", "-q", "-o", str(crops_zip), "-d",
                            str(crops_dir)], check=True)
        n_png = len(list(crops_dir.rglob("*.png")))
        if n_png >= 100:
            crops_ok = True
            print(f"LogoDet-3K crops ready: {n_png} PNGs in {crops_dir}")
    elif crops_in is not None and len(list(crops_in.rglob("*.png"))) >= 100:
        crops_dir = crops_in
        n_png = len(list(crops_dir.rglob("*.png")))
        crops_ok = True
        print(f"LogoDet-3K crops ready: {n_png} loose PNGs in {crops_dir}")
    assert crops_ok, (
        "FAIL FAST: logodet3k-crops did not mount — no zip and fewer "
        "than 100 loose PNGs under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/logodet3k-crops). No procedural fallback "
        "in v17 by design.")
    print(f"CROPS_OK = {crops_ok}")

    # v17 DATA FIX: hand-labeled real-watermark dataset (manifest.json
    # + images/ + masks/). Fail fast — v17's whole point is real
    # watermarks in training; without this dataset there is no v17.
    real_in = find_input_dir("real-watermark-dataset")
    assert real_in is not None and (real_in / "manifest.json").is_file(), (
        "FAIL FAST: real-watermark-dataset did not mount — no "
        "manifest.json under /kaggle/input (see the tree above). "
        "Check the kernel's dataset_sources "
        "(zainislamicstudio/real-watermark-dataset).")
    print(f"real-watermark dataset resolved: {real_in}")
    return crops_ok, crops_dir, davis_dir, real_in


'''

# --- v17 main() replacement blocks ---
BASE_CKPT_BLOCK = '''    # --- Base checkpoint: v16 first, v7 fallback + FULL UNFREEZE (v17) ------
    v16_found = find_input_file("checkpoint_v16.pt")
    if v16_found is not None and v16_found.stat().st_size >= 100_000_000:
        BASE_CKPT = v16_found
        BASE_NAME = "v16"
        _base = V16_BASELINE
        print(f"base checkpoint: v16 final ({BASE_CKPT}, "
              f"{v16_found.stat().st_size / 1e6:.0f} MB)")
    else:
        if v16_found is not None:
            print(f"checkpoint_v16.pt found but too small "
                  f"({v16_found.stat().st_size} bytes) — falling back to v7")
        else:
            print("checkpoint_v16.pt not found in /kaggle/input — "
                  "falling back to v7")
        check_v7_checkpoint()  # fail-fast
        BASE_CKPT = V7_CKPT
        BASE_NAME = "v7"
        _base = V7_BASELINE
        print(f"base checkpoint: v7 final fallback ({BASE_CKPT})")
    print(f"device: {DEVICE} (Kaggle TPU kernel — full-unfreeze 6000 steps, base {BASE_NAME})")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(BASE_CKPT, map_location="cpu")
    model.load_state_dict(ck["model"])
    print(f"loaded base checkpoint: {BASE_CKPT} (step {ck.get('step')}, "
          f"base PSNR {_base['psnr']}, IoU {_base['mask_iou']})")
'''

SUMMARY_PRINT_V17 = '''    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v17 DATA-FIX FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}, v15: {V15_BASELINE['psnr']}, v16: {V16_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v7: {V7_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}, v15: {V15_BASELINE['mask_iou']}, v16: {V16_BASELINE['mask_iou']}] (positive-only)")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v7: {V7_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v7: {V7_BASELINE['flicker']}]")
    print(f"  v17 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_NAME} ({BASE_CKPT.name})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos, "
          f"{len(real_train)} real-watermark train images, {len(real_eval)} held-out real eval images")
    print(f"  Renderer     : {'realistic_blend' if REALISTIC_BLEND else 'v16 generators (fallback)'}")
    print("-" * 56)
    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, v7 dense 512px 0.0335, v15 dense 0.0042, v16 dense 0.0013):")
    for n in real_results:
        f256 = real_results[n]["sizes"]["256"]["frac_gt_0.5"]
        f512 = real_results[n]["sizes"]["512"]["frac_gt_0.5"]
        print(f"    {n:12s} 256px: {f256:.4f}   512px: {f512:.4f}")
    print(f"  SHUTTERSTOCK: {'ACCEPTED (>= 2% on all 3 images)' if real_ok else 'NOT ACCEPTED — check the compare images in the kernel output'}")
    print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "
          f"{'ACCEPTED' if dense_ok else 'NOT ACCEPTED'}; wordmark illegibility is a human check")
    print(f"  REAL MASK MEAN: {real_mean:.4f} (bar <= 0.30 — v8 was ~0.47, over-fired everywhere)")
    print(f"  REAL-MASK EVAL (diagnostic, {real_mask_metrics['n']} held-out real images): "
          f"IoU {real_mask_metrics['real_mask_iou']:.3f}  F1 {real_mask_metrics['real_mask_f1']:.3f}")
    print("-" * 56)
    print("  RESULT: " + ("PASS — both bars cleared"
                          if passed else "FAIL — bar not met (see numbers above)"))
    print("=" * 56)
'''

JSON_TAIL_V17 = '''    (OUT / "results_summary_v17.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v7_baseline": V7_BASELINE, "v8_baseline": V8_BASELINE,
         "v15_baseline": V15_BASELINE, "v16_baseline": V16_BASELINE,
         "real_image_eval": real_results, "real_accepted": real_ok,
         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,
         "dense_bar": 0.10, "real_mean": round(real_mean, 4),
         "real_mean_bar": 0.30,
         "real_mask_eval": real_mask_metrics,
         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,
         "v8_dense_frac": V8_DENSE_FRAC, "v8_dense_mean": V8_DENSE_MEAN,
         "v15_dense_frac": V15_DENSE_FRAC, "v16_dense_frac": V16_DENSE_FRAC,
         "base": BASE_NAME, "base_checkpoint": str(BASE_CKPT),
         "synthetic_renderer": "realistic_blend" if REALISTIC_BLEND else "v16",
         "train_minutes": round(train_min, 1), "steps": STEPS,
         "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
         "output_dir": str(WORK),
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders),
                  "real_watermark_train": len(real_train),
                  "real_watermark_eval": len(real_eval),
                  "real_batch_frac": REAL_BATCH_FRAC}},
        indent=1))

    # --- No outputs zip (kept from the v15/v16 Drive-space patch):
    # every deliverable is already in /kaggle/working/v17 individually;
    # the ~1.4 GB zip is not needed on Kaggle (the whole working dir is
    # the kernel output). ---
    save_to_drive(OUT / "results_summary_v17.json")
    print("=" * 56)
    print("KAGGLE v17 RUN COMPLETE — outputs in /kaggle/working/v17 "
          "(download from the kernel's Output tab):")
    print(f"  checkpoint: {V17_CKPT}")
    print(f"  synthetic: {'PASS' if passed else 'FAIL'} "
          f"(IoU {eval_metrics['mask_iou']:.3f} vs 0.3, "
          f"PSNR {eval_metrics['psnr']:.2f} vs 25)")
    print(f"  dense real test: {'ACCEPTED' if dense_ok else 'NOT ACCEPTED'} "
          f"(frac>0.5 {dense_frac512:.4f} vs 0.10, "
          f"real mask_mean {real_mean:.4f} vs 0.30)")
    print(f"  real-mask eval: IoU {real_mask_metrics['real_mask_iou']:.3f} "
          f"F1 {real_mask_metrics['real_mask_f1']:.3f} "
          f"({real_mask_metrics['n']} held-out real images, diagnostic)")
    print("=" * 56)
'''

def build():
    t = TPU_SRC.read_text()
    v16 = V16_SRC.read_text()

    # --- extract verbatim v16 blocks ---
    v16_tiled = extract(v16, "def make_tiled_watermark(rng, w, h):",
                        "def _dilate_1px(mask2d):", "v16 make_tiled")
    v16_dilate_tiled = extract(v16, "def _dilate_1px(mask2d):",
                               "LARGE_DIAG_TEXTS", "v16 dilate+tiled")
    v16_largediag = extract(v16, "LARGE_DIAG_TEXTS",
                            "def generate_clip(clean, bank, rng, static=False):",
                            "v16 large-diag")
    v16_gen = extract(v16, "def generate_clip(clean, bank, rng, static=False):",
                      "def to_tensor(arr):", "v16 generate_clip")
    v16_losses = extract(v16, "def v16_losses(out, batch):",
                         "def setup_data():", "v16 losses")
    v16_eval_a = extract(v16, "    # --- FULL EVAL (a)",
                         "    # --- FULL EVAL (b)", "v16 eval (a)")

    # --- v17 generate_clip: v16's + realistic dispatch ---
    gen17 = rep_once(
        v16_gen,
        """    # v16 mix: 25% tiled + 25% LARGE DIAGONAL wordmark (the two
    # halves of the 50% watermark share — half the batches get the
    # small tiled repeats, half get ONE big diagonal wordmark like
    # the real Dreamstime/Shutterstock comps) / 20% pasted logos
    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's
    # mask fired >0.5 falsely in sky/texture, so the head must learn
    # "no watermark here"). No "both" case: the watermark (tiled
    # or large-diagonal, faint to visible) is the target the
    # detection head must learn.""",
        """    # v17 mix (kept from v16): 25% tiled + 25% LARGE DIAGONAL
    # wordmark (the two halves of the 50% watermark share — half the
    # batches get the small tiled repeats, half get ONE big diagonal
    # wordmark like the real Dreamstime/Shutterstock comps) / 20%
    # pasted logos only, 30% CLEAN frames as hard negatives (mask
    # all zeros — v7's mask fired >0.5 falsely in sky/texture, so
    # the head must learn "no watermark here"). No "both" case: the
    # watermark (tiled or large-diagonal, faint to visible) is the
    # target the detection head must learn. The watermark rendering
    # goes through overlay_watermark_synth: realistic blending when
    # the data-fix module is present, else the v16 generators.
    # Real-watermark clips do NOT come through here — make_batch
    # draws them separately (REAL_BATCH_FRAC of batches).""",
        "gen17 mix comment")
    gen17 = rep_once(gen17, "wm, m = overlay_tiled_watermark(wm, rng)",
                     'wm, m = overlay_watermark_synth(wm, rng, "tiled")',
                     "gen17 tiled dispatch")
    gen17 = rep_once(gen17, "wm, m = overlay_large_diagonal_watermark(wm, rng)",
                     'wm, m = overlay_watermark_synth(wm, rng, "diagonal")',
                     "gen17 diag dispatch")

    # --- v17 losses: v16's + real-sample recon gating ---
    l17 = rep_once(v16_losses, "def v16_losses(out, batch):",
                   "def v17_losses(out, batch):", "losses rename")
    old_doc = extract(l17, '    """v16 losses:', '    clean_out, mask_pred, _ = out',
                      "v16 losses docstring")
    l17 = l17.replace(old_doc, '''    """v17 losses: v16's loss terms UNCHANGED (mask: BCE pos_weight 25 +
    Dice x2 + amplitude penalty x1 + false-positive penalty x1; recon:
    L1 + 2x hole + 0.5x temporal) PLUS real-sample handling: real
    clips (batch["real"] == 1, hand-labeled stock comps) contribute
    ONLY the mask loss — no clean target exists for a real
    watermarked photo, so the recon terms are computed over
    SYNTHETIC clips only (real == 0). The mask loss runs on ALL
    clips: real clips are exactly what teaches the detection head
    to fire on real watermarks. dice_pos / iou_pos (kept from
    v14-v16) are Dice/IoU over POSITIVE clips only (real clips are
    always positive, so they count). None when a batch has no
    positive clip; the log prints "n/a" then and the history
    stores null.
    """
''', 1)
    l17 = rep_once(
        l17,
        '    clean, mask = batch["clean"], batch["mask"]\n',
        '''    clean, mask = batch["clean"], batch["mask"]
    real = batch.get("real")
    if real is None:
        # Defensive: make_batch always carries "real", but an external
        # caller may not — treat as all-synthetic.
        real = torch.zeros(clean.size(0), device=clean.device)
    synth = real < 0.5  # [B] — True where the clip is synthetic
''',
        "losses real/synth")
    l17 = rep_once(
        l17,
        """    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only);
    # averaging over the whole frame dilutes it ~100x.
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    total = mask_total + (l1 + 2.0 * hole) + 0.5 * temp""",
        """    # Recon terms over SYNTHETIC clips only — real clips have no
    # clean target (their "clean" slot is the watermarked image
    # itself, a placeholder). If a batch has no synthetic clip (can
    # only happen with batch size 1 + a real draw), recon is 0.
    if bool(synth.any()):
        co_s, cl_s, mk_s = clean_out[synth], clean[synth], mask[synth]
        l1 = F.l1_loss(co_s, cl_s)
        # Hole loss normalised by mask area (mean over masked pixels
        # only); averaging over the whole frame dilutes it ~100x.
        hole = (F.l1_loss(co_s, cl_s, reduction="none") * mk_s).sum() / mk_s.sum().clamp(min=1)
        temp = (F.l1_loss(co_s[:, 1:] - co_s[:, :-1],
                          cl_s[:, 1:] - cl_s[:, :-1]) if co_s.size(1) > 1
                else co_s.sum() * 0.0)
    else:
        l1 = hole = temp = clean_out.sum() * 0.0
    total = mask_total + (l1 + 2.0 * hole) + 0.5 * temp""",
        "losses recon gating")
    l17 = rep_once(l17, "    # v16 MONITOR FIX: positive-only Dice/IoU (see docstring).",
                   "    # v17 (kept from v16) MONITOR FIX: positive-only Dice/IoU.",
                   "losses monitor comment")
    l17 = rep_once(l17, '"mask_mean": mask_pred.mean().item(),',
                   '"mask_mean": mask_pred.mean().item(),\n'
                   '                   "real_frac": float(real.mean()),',
                   "losses real_frac")

    # --- v17 eval (a): v16's positive-only block, v17 filenames ---
    eval_a17 = rep_all(v16_eval_a, 'eval_results_v16.json',
                       'eval_results_v17.json', "eval filename", minimum=2)
    eval_a17 = rep_once(eval_a17, "# v16 MONITOR FIX: headline mask IoU/F1 are POSITIVE clips",
                        "# v17 (kept from v16) MONITOR FIX: headline mask IoU/F1 are POSITIVE clips",
                        "eval monitor comment")

    # === 1. docstring ===
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V17_DOCSTRING + t[end:]

    # === 2. config ===
    t = rep_once(t, "STEPS = 2500            # v13: full-unfreeze fine-tune steps from v7",
                 "STEPS = 6000            # v17: full-unfreeze fine-tune steps from v16 (same count as v15/v16)",
                 "STEPS")
    t = rep_once(t, "LR_BACKBONE = 1e-5        # v13: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)",
                 "LR_BACKBONE = 5e-5        # v17: encoder + ConvGRU + decoder LR (kept from v15/v16 — 5e-5 lets the backbone adapt; head keeps 5e-5)",
                 "LR_BACKBONE")
    t = rep_once(t, "LR_HEAD = 5e-5            # v13: detection-head LR (same as the v9-v12 head LR)",
                 "LR_HEAD = 5e-5            # v17: detection-head LR (same as v15/v16 / v9-v12 head LR)",
                 "LR_HEAD")
    t = rep_once(t, "SAMPLE_EVERY = 250",
                 "SAMPLE_EVERY = 250\n"
                 "CKPT_EVERY = 1500        # v17 (kept from v15/v16): checkpoints at 1500/3000/4500/6000 + final (no outputs zip — the whole /kaggle/working/v17 dir is the kernel output)\n"
                 "REAL_BATCH_FRAC = 0.30   # v17: fraction of batches that carry ONE real-watermark clip (hand-labeled stock comp) in place of a synthetic clip — 30% of batches, ~15% of clips. Real clips train the detection head only (no clean target — recon gated off in v17_losses).",
                 "CKPT_EVERY + REAL_BATCH_FRAC")
    t = rep_once(t,
                 "# v7 source checkpoint: Kaggle input dataset zainislamicstudio/checkpoint-v7\n"
                 "# (124.8 MB). No Drive link, no download — fail-fast if missing/small.\n"
                 'V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")',
                 "# v7 checkpoint (FALLBACK base): Kaggle input dataset\n"
                 "# zainislamicstudio/checkpoint-v7 (124.8 MB). Used only if the v16\n"
                 "# checkpoint is missing. No Drive link, no download.\n"
                 'V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")\n'
                 "# v16 source checkpoint (preferred base): Kaggle input dataset\n"
                 "# zainislamicstudio/checkpoint-v16. Resolved at runtime via\n"
                 "# find_input_file (nested mount); v7 is the fallback if it is\n"
                 "# missing or too small. Fail fast if NEITHER exists.\n"
                 'V16_CKPT = Path("/kaggle/input/checkpoint-v16/checkpoint_v16.pt")',
                 "V16_CKPT config")
    t = rep_once(t,
                 "# v13 FULL UNFREEZE: no frozen parameters. v8/v11/v12 trained ONLY the\n"
                 "# detection head (0.47M params) and Dice stuck ~0.93-1.0 with IoU\n"
                 "# 0.06-0.09 — the frozen encoder features cannot separate watermark\n"
                 "# from texture, so no head-only training can fix the overlap. All\n"
                 "# 22.33M params train, with differential LRs (backbone 1e-5, head\n"
                 "# 5e-5) so the good v7 features adapt slowly while the head keeps\n"
                 "# its proven 5e-5.",
                 "# v17 FULL UNFREEZE: no frozen parameters (kept from v13-v16).\n"
                 "# v8/v11/v12 trained ONLY the detection head (0.47M params) and Dice\n"
                 "# stuck ~0.93-1.0 with IoU 0.06-0.09 — the frozen encoder features\n"
                 "# cannot separate watermark from texture, so no head-only training\n"
                 "# can fix the overlap. All 22.33M params train, with differential\n"
                 "# LRs (backbone 5e-5, head 5e-5) so the v16 features adapt properly\n"
                 "# while the head keeps its proven 5e-5.",
                 "HEAD_PREFIXES comment")
    t = rep_once(t,
                 "# Fallback (kept from v12): official DAVIS download (same as v7/v8 Colab runs).",
                 "# NO download fallback in v17: setup_data fails fast if DAVIS did not mount (the v17 smoke test proved the mount works). DAVIS_URL/DAVIS_BYTES below are unused, kept for reference.",
                 "DAVIS fallback comment")
    t = rep_once(t, "V8_DENSE_MEAN = 0.47",
                 "V8_DENSE_MEAN = 0.47\n"
                 "# v15 baseline (Colab T4, FULL UNFREEZE — FAILED the full bar but\n"
                 "# SYNTHETIC SOLVED): PSNR 40.14, IoU 0.533, dense frac>0.5 0.0042.\n"
                 'V15_BASELINE = {"psnr": 40.14, "mask_iou": 0.533}\n'
                 "V15_DENSE_FRAC = 0.0042\n"
                 "# v16 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED the\n"
                 "# full bar): PSNR 43.54, IoU 0.663 (best synthetic yet), dense\n"
                 "# frac>0.5 0.0013 (WORSE than v15's 0.0042), real mask_mean 0.0144.\n"
                 "# v16's large-diagonal augmentation improved synthetic IoU again but\n"
                 "# did NOT transfer to the real wordmark — synthetic variety is not\n"
                 "# closing the real gap. v17 fixes the DATA instead. Only PSNR / IoU /\n"
                 "# dense are recorded for v16 (SSIM and F1 were not reported).\n"
                 'V16_BASELINE = {"psnr": 43.54, "mask_iou": 0.663}\n'
                 "V16_DENSE_FRAC = 0.0013\n"
                 "V16_REAL_MEAN = 0.0144",
                 "V15/V16 baselines")

    # === 3. realistic-blend import (after the PIL import) ===
    t = rep_once(t, "from PIL import Image, ImageDraw, ImageFont\n",
                 "from PIL import Image, ImageDraw, ImageFont\n" + REALISTIC_IMPORT,
                 "realistic_blend import")

    # === 4. span transplants ===
    def splice(text, start_marker, end_marker, new_block, label):
        a = text.index(start_marker)
        b = text.index(end_marker, a)
        assert a < b, f"{label}: bad span"
        return text[:a] + new_block + text[b:]

    t = splice(t, "def make_tiled_watermark(rng, w, h):",
               "def overlay_tiled_watermark(frames, rng):",
               v16_tiled, "make_tiled transplant")
    t = splice(t, "def overlay_tiled_watermark(frames, rng):",
               "def generate_clip(clean, bank, rng, static=False):",
               v16_dilate_tiled + v16_largediag + OVERLAY_SYNTH,
               "dilate+tiled+largediag transplant")
    t = splice(t, "def generate_clip(clean, bank, rng, static=False):",
               "def to_tensor(arr):", gen17, "generate_clip v17")
    t = splice(t, "def make_batch(folders, bank, rng, batch_size, clip_len, size, static=False):",
               "# ------------------------------------------------------------------ losses",
               MAKE_BATCH_V17 + REAL_CLIP_FN + LOAD_REAL_FN,
               "make_batch + real loader")
    t = splice(t, "def v13_losses(out, batch):",
               "def setup_data():", l17, "v17_losses")
    t = splice(t, "def setup_data():",
               "def zip_outputs():", SETUP_DATA_V17, "setup_data v17")
    t = splice(t, "def zip_outputs():",
               "def real_image_eval(model):", "", "remove zip_outputs")
    t = rep_once(t, "def main():",
                 REAL_MASK_EVAL_FN + "def main():", "real_mask_eval insert")
    # zipfile import is dead once zip_outputs is gone
    assert t.count("zipfile.") == 0, "zipfile use left after removing zip_outputs"
    t = rep_once(t, "import zipfile\n", "", "remove zipfile import")

    # === 5. main() changes ===
    t = rep_once(t, "    CROPS_OK, CROPS_DIR, DAVIS_DIR = setup_data()",
                 "    CROPS_OK, CROPS_DIR, DAVIS_DIR, REAL_DIR = setup_data()",
                 "setup_data unpack")
    t = rep_once(t, "    folders = find_frame_folders(DAVIS_DIR)",
                 "    # v17 DATA FIX: hand-labeled real watermarks (train split) +\n"
                 "    # the 30-image held-out eval split (never trained on).\n"
                 "    real_train, real_eval = load_real_watermark_dataset(REAL_DIR, SIZE)\n"
                 '    print(f"synthetic renderer: "\n'
                 "          f\"{'realistic_blend (data-fix module)' if REALISTIC_BLEND else 'v16 generators (realistic_blend.py not in push dir)'}\")\n"
                 "\n"
                 "    folders = find_frame_folders(DAVIS_DIR)",
                 "real dataset load")
    t = splice(t, "    # --- Load v7 final checkpoint + FULL UNFREEZE (v13) ------",
               "    # v13: NO frozen parameters",
               BASE_CKPT_BLOCK + "\n", "base checkpoint block")
    t = rep_once(t,
                 "    # v13: NO frozen parameters — every param trains (encoder +\n"
                 "    # ConvGRU + decoder + detection head). Differential LRs:\n"
                 "    # backbone 1e-5 (v7 features are good, they only adapt),\n"
                 "    # head 5e-5 (the proven head LR from v9-v12).",
                 "    # v17: NO frozen parameters — every param trains (encoder +\n"
                 "    # ConvGRU + decoder + detection head). Differential LRs:\n"
                 "    # backbone 5e-5 (v15/v16 recipe kept — 5e-5 lets the backbone\n"
                 "    # adapt; head keeps 5e-5).",
                 "full-unfreeze comment")
    t = rep_once(t,
                 "            batch = {k: v.to(DEVICE) for k, v in\n"
                 "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,\n"
                 "                                static=static).items()}",
                 "            batch = {k: v.to(DEVICE) for k, v in\n"
                 "                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,\n"
                 "                                static=static, real_train=real_train).items()}",
                 "make_batch real_train")
    t = rep_once(t, "loss, parts = v13_losses(out, batch)",
                 "loss, parts = v17_losses(out, batch)", "loss call site")
    t = rep_once(t,
                 '            history.append({"step": step, "clip_len": clip_len, "static": static,\n'
                 '                            **{k: round(v, 4) for k, v in parts.items()}})',
                 '            history.append({"step": step, "clip_len": clip_len, "static": static,\n'
                 '                            **{k: (round(v, 4) if isinstance(v, float) else v)\n'
                 '                               for k, v in parts.items()}})',
                 "history None-safe")
    t = rep_once(t,
                 '                print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
                 '                      f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
                 '                      f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
                 '                      f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
                 '                      f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
                 '                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)',
                 '                # v17: headline Dice/IoU are POSITIVE-only (dice_pos /\n'
                 '                # iou_pos, kept from v14-v16); the batch "dice" is kept\n'
                 '                # for continuity but is inflated by clean batches.\n'
                 '                _dp = f"{parts[\'dice_pos\']:.4f}" if parts[\'dice_pos\'] is not None else "n/a"\n'
                 '                _ip = f"{parts[\'iou_pos\']:.4f}" if parts[\'iou_pos\'] is not None else "n/a"\n'
                 '                print(f"step {step}/{STEPS} total {parts[\'total\']:.4f} "\n'
                 '                      f"mask {parts[\'mask\']:.4f} bce {parts[\'bce\']:.4f} dice {parts[\'dice\']:.4f} "\n'
                 '                      f"dice_pos {_dp} iou_pos {_ip} "\n'
                 '                      f"amp {parts[\'amp\']:.4f} fp {parts[\'fp\']:.4f} "\n'
                 '                      f"l1 {parts[\'l1\']:.4f} hole {parts[\'hole\']:.4f} "\n'
                 '                      f"real_frac {parts[\'real_frac\']:.2f} "\n'
                 '                      f"mask_mean {parts[\'mask_mean\']:.4f} mask_max {parts[\'mask_max\']:.3f} "\n'
                 '                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)',
                 "log line dice_pos/iou_pos/real_frac")
    t = rep_once(t, "            if step % 500 == 0:",
                 "            if step % CKPT_EVERY == 0:", "CKPT_EVERY in loop")
    t = rep_once(t,
                 '                               "loss": "v13 full-unfreeze fine-tune from v7 "\n'
                 '                                       "(2500 steps, backbone lr 1e-5, head lr 5e-5, "\n'
                 '                                       "mask loss: BCE pos_weight 25 + Dice x2 + amplitude "\n'
                 '                                       "penalty x1 + false-positive penalty x1 + recon "\n'
                 '                                       "L1 + 2x hole + 0.5x temporal, mix 50% tiled "\n'
                 '                                       "(0.05-0.20) / 20% pasted / 30% clean hard negatives)"}},',
                 '                               "loss": "v17 data-fix fine-tune (6000 steps, "\n'
                 '                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "\n'
                 '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
                 '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
                 '                                       "0.5x temporal (synthetic clips only — real clips "\n'
                 '                                       "have no clean target), mix 25% tiled (0.08-0.45) "\n'
                 '                                       "/ 25% large-diagonal / 20% pasted / 30% clean "\n'
                 '                                       "hard negatives + 30% of batches carry one "\n'
                 '                                       "real-watermark clip)",\n'
                 '                               "base_checkpoint_name": BASE_NAME,\n'
                 '                               "base_checkpoint": str(BASE_CKPT),\n'
                 '                               "real_watermark_train": len(real_train),\n'
                 '                               "real_batch_frac": REAL_BATCH_FRAC,\n'
                 '                               "synthetic_renderer": "realistic_blend" if REALISTIC_BLEND else "v16"}},',
                 "final config")
    t = splice(t, "    # --- FULL EVAL (a)",
               "    # --- FULL EVAL (b)", eval_a17, "eval (a) positive-only")
    t = rep_once(t, "    real_results = real_image_eval(model)",
                 "    real_results = real_image_eval(model)\n"
                 "\n"
                 "    # --- FULL EVAL (c): REAL-MASK diagnostic (v17, held-out hand-labeled) ---\n"
                 "    real_mask_metrics = real_mask_eval(model, real_eval)",
                 "eval (c) call")
    t = splice(t, '    print("=" * 56)\n    print("VIDEO LOGO REMOVAL — v13 FULL-UNFREEZE FINE-TUNE RESULTS")',
               'if __name__ == "__main__":',
               SUMMARY_PRINT_V17 + JSON_TAIL_V17 + "\n\n",
               "summary + JSON + tail")

    # === 6. global renames (v13 output identifiers -> v17) ===
    for old, new in [
        ("checkpoint_v13_step", "checkpoint_v17_step"),
        ("checkpoint_v13.pt", "checkpoint_v17.pt"),
        ("demo_v13.mp4", "demo_v17.mp4"),
        ("training_curves_v13.json", "training_curves_v17.json"),
        ("v13_step{step}.png", "v17_step{step}.png"),
        ("/kaggle/working/v13", "/kaggle/working/v17"),
        ("V13_CKPT", "V17_CKPT"),
        ("v13 fine-tune", "v17 fine-tune"),
    ]:
        t = rep_all(t, old, new, f"rename {old}")

    # === 7. sanity asserts ===
    for stale in ("checkpoint_v13", "checkpoint_v14", "checkpoint_v15",
                  "/kaggle/working/v13", "demo_v13", "training_curves_v13",
                  "eval_results_v13", "results_summary_v13",
                  "zip_outputs", "bg_removal_v13_outputs",
                  "bg_removal_v17_outputs", "step % 500",
                  "torch.save({", "def v13_losses", "def v16_losses",
                  "v13_losses(", 'DEVICE = "cpu"'):
        assert stale not in t, f"stale identifier left: {stale}"
    assert "opt.step()" not in t.replace("xm.optimizer_step(opt)", ""), \
        "plain opt.step left"
    for want in ("def v17_losses", "v17_losses(out, batch)",
                 "xm.save({", "xm.optimizer_step(opt)", "xm.mark_step()",
                 "DEVICE = xm.xla_device()", "STEPS = 6000",
                 "LR_BACKBONE = 5e-5", "CKPT_EVERY = 1500",
                 "REAL_BATCH_FRAC = 0.30",
                 "from realistic_blend import apply_realistic_watermark",
                 "load_real_watermark_dataset", "def real_mask_eval",
                 "def real_clip", "def overlay_watermark_synth",
                 "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
                 "V16_CKPT", "V16_BASELINE", "V15_BASELINE",
                 "mode < 0.25", "0.08 + 0.37 * rng.random()",
                 "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
                 "rng.randint(48, 90)", "make_large_diagonal_watermark",
                 "overlay_large_diagonal_watermark", "dice_pos",
                 "iou_pos", "real_frac", "eval_results_v17.json",
                 "results_summary_v17.json", "real_mask_eval.json",
                 "zainislamicstudio/real-watermark-dataset",
                 "zainislamicstudio/checkpoint-v16"):
        assert want in t, f"required marker missing: {want}"
    # v16 functions transplanted verbatim
    assert t.count(v16_tiled) == 1, "v16 make_tiled_watermark not verbatim"
    assert t.count(v16_dilate_tiled) == 1, "v16 dilate+tiled not verbatim"
    assert t.count(v16_largediag) == 1, "v16 large-diag block not verbatim"
    assert t.count("xm.save({") >= 2, "xm.save count wrong"
    compile(t, "kaggle_train_v17_tpu.py", "exec")

    out = HERE / "kaggle_train_v17_tpu.py"
    out.write_text(t)
    print(f"wrote {out} ({out.stat().st_size} bytes, {t.count(chr(10)) + 1} lines)")


if __name__ == "__main__":
    build()
