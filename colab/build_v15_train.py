#!/usr/bin/env python3
"""Build v15_train.py (Colab standalone script) from v14_train.py.

v15 change (the diagnosis's prescribed next lever, NOT a loss-weight
tweak and NOT a new architecture): v14 FAILED the bar but got the best
IoU yet — PSNR 34.74 (PASS), synthetic mask IoU 0.286 (bar > 0.3,
missed by 0.014), dense Dreamstime frac>0.5 0.0001 (bar >= 0.10 FAIL —
COLLAPSED vs v13's 0.0226), real mask_mean 0.0198 (PASS). The v14 fix
(opacity 0.15-0.45, font 18-40px, 1px-dilated GT mask) worked on
synthetic data (IoU 0.119 -> 0.286) but taught the model a too-high
visibility threshold, so the real (fainter) wordmark fell below it and
the model barely fires on real images.

v15 changes ONLY these (everything else = v14 exactly):
  1. Backbone LR 1e-5 -> 5e-5 (head stays 5e-5, OneCycleLR list
     max_lr) — v14's 1e-5 could barely move the 21.86M backbone in
     2500 steps.
  2. Steps 2500 -> 6000 (batch 2, 256px; ~34 min training on a T4).
  3. make_tiled_watermark opacity floor 0.15 -> 0.08 (range 0.08-0.45,
     uniform; top kept) — faint watermarks return to training so the
     model stops ignoring faint real wordmarks. Font stays 18-40px,
     1px dilation of the tiled GT mask stays, pasted-logo path
     untouched.
  4. Base checkpoint = v14 final (NOT v7): restore from Drive
     MyDrive/bg-removal-v14/checkpoint_v14.pt first, fall back to v7
     (MyDrive/bg-removal-v7/checkpoint_v7.pt) if the v14 file is
     missing — fail-fast with a clear message if neither exists.
  5. Output folder MyDrive/bg-removal-v15/ everywhere.
Loss weights are UNCHANGED (v12's: BCE pos_weight 25 + Dice x2 +
amplitude x1 + FP penalty x1 + recon L1 + 2x hole + 0.5x temporal) —
the loss is proven sensitive; no loss sweep. Mix, eval, real
acceptance and the bar are v14's exactly.

DRIVE-SPACE PATCH (20 Nov, boyzain340 launch): boyzain340's Drive has
only 3.14 GB free and v15 as built needs ~4.5-5 GB (12 x ~256 MB
checkpoints + ~1.4 GB outputs zip). This builder ALSO applies: (a)
checkpoint interval 500 -> 1500 steps (CKPT_EVERY = 1500: checkpoints
at 1500/3000/4500/6000 + final = 5 x ~256 MB); (b) the outputs zip is
SKIPPED entirely (zip_outputs() removed, call site removed, import
zipfile dropped) — every deliverable is already saved to Drive
individually, so nothing is lost. Recipe UNCHANGED.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v14_train.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


V15_DOCSTRING = '''"""Video Logo Removal — v15 backbone-LR + long fine-tune from v14 (Colab).

Standalone version of the v15 notebook: fine-tunes the v14 final checkpoint
(checkpoint_v14.pt) for 6000 steps, training ALL 22.33M parameters
(encoder + ConvGRU + decoder + detection head) with backbone LR 5e-5 and
head LR 5e-5 — the v14 recipe otherwise unchanged. v15 changes only
three things vs v14: (1) backbone LR 1e-5 -> 5e-5 (v14's 1e-5 could
barely move the 21.86M backbone in 2500 steps); (2) 2500 -> 6000 steps
(~34 min training on a T4); (3) tiled-watermark opacity floor 0.15 ->
0.08 (range 0.08-0.45) — v14's visible-only range taught the model a
too-high visibility threshold, so the real (fainter) Dreamstime wordmark
fell below it and the model barely fired on real images (dense frac
0.0001, real mask_mean 0.0198), even while synthetic IoU jumped to
0.286 (best yet, bar 0.3). The 1px-dilated GT mask, font 18-40px, v12
loss weights and the positive-only monitor are all kept from v14.

Loss keeps v14's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 +
amplitude penalty x1 + false-positive penalty x1) plus the recon terms
(L1 + 2x hole + 0.5x temporal). Mix is v14's: 50% tiled watermarks
(opacity 0.08-0.45, 1px-dilated GT) / 20% pasted logos / 30% CLEAN hard
negatives. Single-frame emphasis kept from v7: 70% 1-frame batches, 30%
8-frame clips (half STATIC).

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v15) immediately after creation. Never only
/content — v4+v5 were lost that way. The v14 source checkpoint is
restored from Drive MyDrive/bg-removal-v14 if it is not local (fallback:
v7 from MyDrive/bg-removal-v7).

Run in a Colab runtime with a T4 GPU (account webmasensei@gmail.com —
aoricstudio's GPU is usage-limited after the v13 run; boyzain340's GPU
is usage-limited too; the v14 checkpoint lives in webmasensei's Drive
MyDrive/bg-removal-v14/):
    %run v15_train.py
or from a shell:  python v15_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25)
— mask IoU/F1 are averaged over POSITIVE clips only (clips that
actually have a logo); the all-clip means are kept as mask_iou_all /
mask_f1_all for comparability; (b) REAL-IMAGE acceptance test: the 3
Shutterstock comps at 256 and 512 PLUS the dense Dreamstime image
(Lago Antorno 103752677) at 512, saved to Drive bg-removal-v15/real-test/.
Acceptance bar: dense frac>0.5 >= 0.10 AND real mask_mean <= 0.30
(anti-over-fire guard) AND the wordmark visually illegible in the
compare image.

Outputs in /content AND Drive: checkpoint_v15.pt, demo_v15.mp4, output/
(eval JSONs, contact sheets, curves, real-test/). NO outputs zip —
skipped by the Drive-space patch (boyzain340's Drive has only 3.14 GB
free; the ~1.4 GB zip would not fit next to the checkpoints).
Checkpoints every 1500 steps (1500/3000/4500/6000) plus the final.
"""'''


def build(text):
    t = text

    # --- blanket version rename: every lowercase "v14" in v14_train.py
    # is a reference to THIS version (output identifiers, comments,
    # prints) — all become v15. The v14-as-PREVIOUS-version strings
    # (base checkpoint path/folder, baselines, restore_v14) are
    # introduced AFTER this step, so they survive. Verified: 77
    # occurrences, all version references (V14_CKPT / ck14 are
    # uppercase / differently-cased and handled separately below).
    assert t.count("v14") == 77, f"expected 77 'v14' occurrences, found {t.count('v14')}"
    t = t.replace("v14", "v15")
    t = rep_all(t, "V14_CKPT", "V15_CKPT", "V14_CKPT -> V15_CKPT", minimum=8)
    t = rep_all(t, "ck14", "ck15", "ck14 -> ck15", minimum=3)

    # --- docstring (replaced AFTER the blanket rename, so its v14
    # mentions as the previous version survive) ---
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V15_DOCSTRING + t[end:]

    # --- CHANGE 1+2: steps + backbone LR ---
    t = rep_once(t,
        "STEPS = 2500            # v15: data/target-fix fine-tune steps from v7",
        "STEPS = 6000            # v15: backbone-LR + long fine-tune steps from v14",
        "STEPS 2500 -> 6000")
    t = rep_once(t,
        "LR_BACKBONE = 1e-5        # v15: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)",
        "LR_BACKBONE = 5e-5        # v15: encoder + ConvGRU + decoder LR (v14's 1e-5 could barely move the 21.86M backbone in 2500 steps — 5e-5 lets it adapt; head keeps 5e-5)",
        "LR_BACKBONE 1e-5 -> 5e-5")
    t = rep_once(t,
        "LR_HEAD = 5e-5            # v15: detection-head LR (same as the v9-v12 head LR)",
        "LR_HEAD = 5e-5            # v15: detection-head LR (same as v14 / v9-v12 head LR)",
        "LR_HEAD comment")
    t = rep_once(t,
        "        print(\"WARNING: no GPU — 2500 steps on CPU will take many hours. \"",
        "        print(\"WARNING: no GPU — 6000 steps on CPU will take many hours. \"",
        "CPU warning steps")
    t = rep_once(t,
        "# 22.33M params train, with differential LRs (backbone 1e-5, head\n"
        "# 5e-5) so the good v7 features adapt slowly while the head keeps\n"
        "# its proven 5e-5.",
        "# 22.33M params train, with differential LRs (backbone 5e-5, head\n"
        "# 5e-5) so the v14 features adapt properly while the head keeps\n"
        "# its proven 5e-5.",
        "full-unfreeze comment LR")

    # --- CHANGE 4: base checkpoint = v14 (fallback v7) ---
    t = rep_once(t,
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v15 SOURCE: v7 final',
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v15 FALLBACK: v7 final (only if no v14 checkpoint)',
        "V7_CKPT comment")
    t = rep_once(t,
        'V15_CKPT = Path("/content/checkpoint_v15.pt")  # v15 OUTPUT',
        'V15_CKPT = Path("/content/checkpoint_v15.pt")  # v15 OUTPUT\n'
        'V14_SRC_CKPT = Path("/content/checkpoint_v14.pt")  # v15 SOURCE: v14 final',
        "V14_SRC_CKPT definition")

    # --- v14 baseline (the run v15 must beat) ---
    t = rep_once(t,
        'V13_BASELINE = {"psnr": 35.70, "mask_iou": 0.119}\n'
        "V13_DENSE_FRAC = 0.0226",
        'V13_BASELINE = {"psnr": 35.70, "mask_iou": 0.119}\n'
        "V13_DENSE_FRAC = 0.0226\n"
        "# v14 baseline (most recent run, Colab T4, FULL UNFREEZE — FAILED\n"
        "# the bar but best IoU yet): PSNR 34.74, IoU 0.286, dense frac>0.5\n"
        "# 0.0001. v14's visible-watermark fix (opacity 0.15-0.45) worked on\n"
        "# synthetic data (IoU 0.119 -> 0.286) but taught the model a\n"
        "# too-high visibility threshold, so the real (fainter) wordmark\n"
        "# fell below it and the model barely fired on real images (real\n"
        "# mask_mean 0.0198). v15 must beat it on mask IoU AND the dense\n"
        "# test. Only PSNR / IoU / dense are recorded for v14 (SSIM and F1\n"
        "# were not reported).\n"
        'V14_BASELINE = {"psnr": 34.74, "mask_iou": 0.286}\n'
        "V14_DENSE_FRAC = 0.0001",
        "v14 baseline")

    # --- mount_drive: DRIVE_V14 + restore_v14 ---
    t = rep_once(t,
        "DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (source checkpoint)",
        "DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (fallback checkpoint)\n"
        "DRIVE_V14 = None       # v14 folder: MyDrive/bg-removal-v14 (v15 source checkpoint)",
        "DRIVE_V14 global")
    t = rep_once(t,
        "    global DRIVE_OUT, DRIVE_V7",
        "    global DRIVE_OUT, DRIVE_V7, DRIVE_V14",
        "mount_drive globals")
    t = rep_once(t,
        '    DRIVE_V7 = root / "bg-removal-v7"  # v7 source checkpoint lives here',
        '    DRIVE_V7 = root / "bg-removal-v7"  # v7 fallback checkpoint lives here\n'
        '    DRIVE_V14 = root / "bg-removal-v14"  # v15 SOURCE: v14 final checkpoint lives here',
        "mount_drive DRIVE_V14")
    t = rep_once(t,
        'def restore_v7(name, dest_dir):\n'
        '    """Copy the v7 source checkpoint from the v7 Drive folder."""\n'
        '    src = DRIVE_V7 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v7)")\n'
        '        return dest\n'
        '    return None',
        'def restore_v7(name, dest_dir):\n'
        '    """Copy the v7 source checkpoint from the v7 Drive folder."""\n'
        '    src = DRIVE_V7 / name\n'
        '    dest = Path(dest_dir) / name\n'
        '    if dest.exists():\n'
        '        return dest\n'
        '    if src.exists():\n'
        '        shutil.copy(src, dest)\n'
        '        print(f"restored {name} from Drive (bg-removal-v7)")\n'
        '        return dest\n'
        '    return None\n'
        '\n'
        '\n'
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
        "restore_v14 function")

    # --- CHANGE 3: make_tiled_watermark — opacity floor 0.15 -> 0.08 ---
    t = rep_once(t,
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.15..0.45\n"
        "    (v15: clearly VISIBLE, like real Shutterstock/Dreamstime comps —\n"
        "    v13's 0.05..0.20 was mostly invisible: pixel change ~3-14 levels,\n"
        "    at/below JPEG noise, so the head had nothing to learn from),\n"
        "    font 18..40px at 256px frames (strokes 2-4px wide).\n"
        "    \"\"\"",
        "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.08..0.45\n"
        "    (v15: faint-to-VISIBLE, like real comps — v14's 0.15..0.45 floor\n"
        "    taught the model a too-high visibility threshold, so the real\n"
        "    (fainter) wordmark fell below it; the 0.08 floor brings faint\n"
        "    watermarks back while the 0.45 top keeps clearly-visible ones),\n"
        "    font 18..40px at 256px frames (strokes 2-4px wide).\n"
        "    \"\"\"",
        "tiled docstring")
    t = rep_once(t,
        "    opacity = 0.15 + 0.30 * rng.random()  # v15: 0.15-0.45, uniform — visible like real comps",
        "    opacity = 0.08 + 0.37 * rng.random()  # v15: 0.08-0.45, uniform — faint end restored (v14's 0.15 floor taught a too-high threshold), top kept",
        "opacity 0.15-0.45 -> 0.08-0.45")

    # --- generate_clip mix comment: range 0.15-0.45 -> 0.08-0.45 ---
    t = rep_once(t,
        "    # v15 mix (same as v13/v12): 50% tiled VISIBLE watermark\n"
        "    # (opacity 0.15-0.45, 1px-dilated GT mask) only, 20% pasted logos",
        "    # v15 mix (same as v14/v13/v12): 50% tiled FAINT-TO-VISIBLE watermark\n"
        "    # (opacity 0.08-0.45, 1px-dilated GT mask) only, 20% pasted logos",
        "mix comment range")
    t = rep_once(t,
        "    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's\n"
        "    # mask fired >0.5 falsely in sky/texture, so the head must learn\n"
        "    # \"no watermark here\"). No \"both\" case: the visible tiled\n"
        "    # watermark is the target the detection head must learn.",
        "    # only, 30% CLEAN frames as hard negatives (mask all zeros — v7's\n"
        "    # mask fired >0.5 falsely in sky/texture, so the head must learn\n"
        "    # \"no watermark here\"). No \"both\" case: the tiled watermark\n"
        "    # (faint to visible) is the target the detection head must learn.",
        "mix comment wording")

    # --- v15_losses docstring: loss terms are v14's (unchanged) ---
    t = rep_once(t,
        '    """v15 losses: v13\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +',
        '    """v15 losses: v14\'s loss terms UNCHANGED (mask: BCE pos_weight 25 +',
        "losses docstring")

    # --- load block: v14 first, v7 fallback, fail-fast if neither ---
    t = rep_once(t,
        '    # --- Load v7 final checkpoint + FULL UNFREEZE (v15, same as v13) ------\n'
        '    restore_v7("checkpoint_v7.pt", "/content")\n'
        '    assert V7_CKPT.exists(), (\n'
        '        f"FAIL FAST: {V7_CKPT} is missing — v15 fine-tunes from the v7 "\n'
        '        f"final checkpoint. It must be in /content or in Drive "\n'
        '        f"MyDrive/bg-removal-v7/. Refusing to train from scratch.")',
        '    # --- Load v14 final checkpoint (fallback v7) + FULL UNFREEZE (v15) ------\n'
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
        '            "MyDrive/bg-removal-v7/) was found — v15 fine-tunes from the "\n'
        '            "v14 final checkpoint. Refusing to train from scratch.")',
        "load block v14-first fallback")
    t = rep_once(t,
        '    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)\n'
        '    ck = torch.load(V7_CKPT, map_location=DEVICE)\n'
        '    model.load_state_dict(ck["model"])\n'
        '    print(f"loaded v7 final checkpoint: {V7_CKPT} (step {ck.get(\'step\')}, "\n'
        '          f"v7 PSNR {V7_BASELINE[\'psnr\']}, IoU {V7_BASELINE[\'mask_iou\']})")',
        '    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)\n'
        '    ck = torch.load(BASE_CKPT, map_location=DEVICE)\n'
        '    model.load_state_dict(ck["model"])\n'
        '    _base = V14_BASELINE if BASE_CKPT == V14_SRC_CKPT else V7_BASELINE\n'
        '    print(f"loaded base checkpoint: {BASE_CKPT} (step {ck.get(\'step\')}, "\n'
        '          f"base PSNR {_base[\'psnr\']}, IoU {_base[\'mask_iou\']})")',
        "model load BASE_CKPT")
    t = rep_once(t,
        "    # backbone 1e-5 (v7 features are good, they only adapt),\n",
        "    # backbone 5e-5 (v14 features adapt at this LR — 1e-5 could\n"
        "    # barely move the 21.86M backbone in 2500 steps),",
        "differential-LR comment")

    # --- config loss string (final checkpoint metadata) ---
    t = rep_once(t,
        '                               "loss": "v15 data/target-fix fine-tune from v7 (2500 steps, "\n'
        '                                       "backbone lr 1e-5, head lr 5e-5, mask loss: BCE "',
        '                               "loss": "v15 backbone-LR + long fine-tune from v14 (6000 steps, "\n'
        '                                       "backbone lr 5e-5, head lr 5e-5, mask loss: BCE "',
        "config loss string")
    t = rep_once(t,
        '                                       "0.5x temporal, mix 50% tiled (0.15-0.45, 1px-dilated "',
        '                                       "0.5x temporal, mix 50% tiled (0.08-0.45, 1px-dilated "',
        "config loss string range")

    # --- summary: dense comment + prints + JSON ---
    t = rep_once(t,
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321, v13 0.0226. The bar is dense frac>0.5 >= 0.10 at 512px",
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321, v13 0.0226, v14 0.0001. The bar is dense frac>0.5 >= 0.10 at 512px",
        "summary dense comment")
    t = rep_once(t,
        '    print("VIDEO LOGO REMOVAL — v15 DATA/TARGET-FIX FINE-TUNE RESULTS")',
        '    print("VIDEO LOGO REMOVAL — v15 BACKBONE-LR + LONG FINE-TUNE RESULTS")',
        "results header")
    t = rep_once(t,
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}]")',
        '    print(f"  PSNR         : {eval_metrics[\'psnr\']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE[\'psnr\']}, v13: {V13_BASELINE[\'psnr\']}, v14: {V14_BASELINE[\'psnr\']}]")',
        "PSNR print v14")
    t = rep_once(t,
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}] (positive-only)")',
        '    print(f"  Mask IoU     : {eval_metrics[\'mask_iou\']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE[\'mask_iou\']}, v13: {V13_BASELINE[\'mask_iou\']}, v14: {V14_BASELINE[\'mask_iou\']}] (positive-only)")',
        "IoU print v14")
    t = rep_once(t,
        '    print(f"  v15 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        '    print(f"  v15 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE} | base {BASE_CKPT.name}")',
        "ft time print base")
    t = rep_once(t,
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "v13_baseline": V13_BASELINE,\n',
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "v13_baseline": V13_BASELINE, "v14_baseline": V14_BASELINE,\n',
        "summary json baseline")
    t = rep_once(t,
        '         "v12_dense_frac": V12_DENSE_FRAC,\n'
        '         "v13_dense_frac": V13_DENSE_FRAC,',
        '         "v12_dense_frac": V12_DENSE_FRAC,\n'
        '         "v13_dense_frac": V13_DENSE_FRAC,\n'
        '         "v14_dense_frac": V14_DENSE_FRAC,',
        "summary json dense frac")

    # --- DRIVE-SPACE PATCH (boyzain340: 3.14 GB free; v15 as built
    # needs ~4.5-5 GB): checkpoint every 1500 steps instead of 500,
    # and skip the outputs zip. Recipe UNCHANGED. ---
    t = rep_once(t,
        "LOG_EVERY = 50\n"
        "SAMPLE_EVERY = 250",
        "LOG_EVERY = 50\n"
        "SAMPLE_EVERY = 250\n"
        "CKPT_EVERY = 1500        # v15 Drive-space patch: 500 -> 1500 (boyzain340 Drive 3.14 GB free; 12 checkpoints + zip would not fit)",
        "CKPT_EVERY = 1500")
    t = rep_once(t,
        "            if step % 500 == 0:",
        "            if step % CKPT_EVERY == 0:",
        "checkpoint interval 500 -> CKPT_EVERY")
    t = rep_once(t,
        "import xml.etree.ElementTree as ET\n"
        "import zipfile\n"
        "from pathlib import Path",
        "import xml.etree.ElementTree as ET\n"
        "from pathlib import Path",
        "drop unused import zipfile")
    t = rep_once(t,
        'def zip_outputs():\n'
        '    """Zip the v15 deliverables for download + Drive (skips missing files)."""\n'
        '    zip_path = Path("/content/bg_removal_v15_outputs.zip")\n'
        '    if zip_path.exists():\n'
        '        zip_path.unlink()\n'
        '    files = [V15_CKPT, Path("/content/demo_v15.mp4")]\n'
        '    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:\n'
        '        for f in files:\n'
        '            if f.exists():\n'
        '                zf.write(f, arcname=f.name)\n'
        '        for f in sorted(OUT.rglob("*")):\n'
        '            if f.is_file():\n'
        '                zf.write(f, arcname=str(f.relative_to("/content")))\n'
        '    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")\n'
        '    save_to_drive(zip_path)',
        '# NOTE (Drive-space patch): the outputs zip is SKIPPED —\n'
        '# boyzain340\'s Drive has only 3.14 GB free and the ~1.4 GB zip\n'
        '# would not fit next to the checkpoints. Every deliverable is\n'
        '# already saved to Drive individually (checkpoints, eval JSONs,\n'
        '# real-test/, demo), so nothing is lost; the zip was only a\n'
        '# convenience bundle.',
        "remove zip_outputs()")
    t = rep_once(t,
        '    # --- Zip everything (also copied to Drive) ---\n'
        '    save_to_drive(OUT / "results_summary_v15.json")\n'
        '    zip_outputs()\n'
        '    print("Done. bg_removal_v15_outputs.zip is in /content AND in Drive "\n'
        '          "(MyDrive/bg-removal-v15/).")',
        '    # --- No outputs zip (Drive-space patch): every deliverable is\n'
        '    # already in /content AND Drive individually; the ~1.4 GB zip\n'
        '    # would not fit on boyzain340\'s Drive (3.14 GB free). ---\n'
        '    save_to_drive(OUT / "results_summary_v15.json")\n'
        '    print("Done. All v15 outputs are in /content AND in Drive "\n'
        '          "(MyDrive/bg-removal-v15/) — no outputs zip (Drive space).")',
        "remove zip call site")

    # --- sanity ---
    for stale in ("demo_v14", "bg_removal_v14", "training_curves_v14",
                  "eval_results_v14", "results_summary_v14", "v14_step",
                  "def v14_losses", "v14_losses(", "V14_CKPT", "ck14",
                  "0.15 + 0.30 * rng.random()", "STEPS = 2500",
                  "LR_BACKBONE = 1e-5", "v14_train.py",
                  "zip_outputs", "bg_removal_v15_outputs", "step % 500"):
        assert stale not in t, f"stale v14 identifier left: {stale}"
    # base-checkpoint v14 references must survive exactly 4x
    assert t.count("checkpoint_v14.pt") == 4, \
        f"checkpoint_v14.pt count {t.count('checkpoint_v14.pt')} (docstring + V14_SRC_CKPT + restore_v14 call + fail-fast)"
    assert t.count("bg-removal-v14") == 6, \
        f"bg-removal-v14 count {t.count('bg-removal-v14')} (docstring x2 + DRIVE_V14 global + mount + restore print + fail-fast)"
    for want in ("def v15_losses", "_dilate_1px", "dice_pos", "iou_pos",
                 "0.08 + 0.37 * rng.random()", "rng.randint(18, 40)",
                 "V14_BASELINE", "V14_DENSE_FRAC", "mask_iou_all",
                 "eval_pos_clips", "restore_v14", "DRIVE_V14", "BASE_CKPT",
                 "V14_SRC_CKPT", "STEPS = 6000", "LR_BACKBONE = 5e-5",
                 "checkpoint_v15.pt", "bg-removal-v15",
                 "CKPT_EVERY = 1500", "step % CKPT_EVERY"):
        assert want in t, f"v15 marker missing: {want}"
    assert "mode < 0.5" in t and "mode < 0.7" in t, "v12 mix missing"
    assert "FP_WEIGHT" in t, "FP_WEIGHT missing"
    assert "POS_WEIGHT = 25.0" in t and "DICE_WEIGHT = 2.0" in t, "loss weights changed!"
    return t


def main():
    src = SRC.read_text()
    out = build(src)
    (HERE / "v15_train.py").write_text(out)
    print("wrote v15_train.py")


if __name__ == "__main__":
    main()
