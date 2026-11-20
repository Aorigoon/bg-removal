#!/usr/bin/env python3
"""Build v13_train.py (Colab standalone script) from v8_train.py.

v13 change (structural, NOT a loss-weight tweak): FULL UNFREEZE — all
22.33M params train (encoder + ConvGRU + decoder + detection head),
differential LRs (backbone 1e-5, head 5e-5). v8/v11/v12 trained the
head only (0.47M) and Dice stuck ~0.93-1.0, IoU 0.06-0.09.
Loss keeps v12's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 +
amplitude penalty x1 + false-positive penalty x1) and adds back recon
terms (L1 + 2x hole + 0.5x temporal) so the unfrozen decoder gets a
real gradient — with the mask-only loss it would get none at all.
Mix is v12's (50% tiled / 20% pasted / 30% clean), not v8's 60/20/20.
Drive-FIRST to MyDrive/bg-removal-v13/ (standing rule). Data loading
is the v7/v8 Colab method: DAVIS download from ETH + crops zip, with
a NEW Drive fallback for the crops zip (MyDrive/bg-removal-v13/
logodet3k_crops.zip) so no Files-panel upload is needed if the zip is
placed there first.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v8_train.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


V13_DOCSTRING = '''"""Video Logo Removal — v13 full-unfreeze fine-tune from v7 (Colab).

Standalone version of the v13 notebook: fine-tunes the v7 final checkpoint
(checkpoint_v7.pt) for 2500 steps, training ALL 22.33M parameters
(encoder + ConvGRU + decoder + detection head) with differential LRs
(backbone 1e-5, head 5e-5). STRUCTURAL change, not another loss-weight
tweak: v8/v11/v12 all trained the detection head ONLY (0.47M trainable,
21.86M frozen) and ALL stalled at synthetic IoU 0.06-0.09 with Dice
stuck ~0.93-1.0 — the loss weights only moved the fire-rate (v8
over-fired at mask_mean ~0.47, v11 under-fired at 0.129, v12 sat
between at 0.212), never the overlap. v13 lets the encoder features
themselves learn to separate watermark from texture.

Loss keeps v12's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 +
amplitude penalty x1 + false-positive penalty x1) and adds back the
reconstruction terms (L1 + 2x hole + 0.5x temporal, same weights as
v7 training) — REQUIRED, because with the mask-only loss the unfrozen
decoder would receive no gradient at all. Mix is v12's: 50% tiled
faint watermarks (opacity 0.05-0.20) / 20% pasted logos / 30% CLEAN
hard negatives. Single-frame emphasis kept from v7: 70% 1-frame
batches, 30% 8-frame clips (half STATIC).

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v13) immediately after creation. Never only
/content — v4+v5 were lost that way. The v7 source checkpoint is
restored from Drive MyDrive/bg-removal-v7 if it is not local.

Run in a Colab runtime with a T4 GPU (account boyzain340@gmail.com —
the v7 checkpoint lives in that account's Drive):
    %run v13_train.py
or from a shell:  python v13_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25);
(b) REAL-IMAGE acceptance test: the 3 Shutterstock comps at 256 and 512
PLUS the dense Dreamstime image (Lago Antorno 103752677) at 512, saved
to Drive bg-removal-v13/real-test/. Acceptance bar: dense frac>0.5 >= 0.10
AND real mask_mean <= 0.30 (anti-over-fire guard) AND the wordmark
visually illegible in the compare image.

Outputs in /content AND Drive: checkpoint_v13.pt, demo_v13.mp4, output/
(eval JSONs, contact sheets, curves, real-test/) and
bg_removal_v13_outputs.zip.
"""'''


def build(text):
    t = text

    # --- docstring ---
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V13_DOCSTRING + t[end:]

    # --- global versioned renames (identifiers + paths only) ---
    for old, new in [
        ("checkpoint_v8_step", "checkpoint_v13_step"),
        ("checkpoint_v8.pt", "checkpoint_v13.pt"),
        ("demo_v8.mp4", "demo_v13.mp4"),
        ("training_curves_v8.json", "training_curves_v13.json"),
        ("eval_results_v8.json", "eval_results_v13.json"),
        ("results_summary_v8.json", "results_summary_v13.json"),
        ("bg_removal_v8_outputs.zip", "bg_removal_v13_outputs.zip"),
        ("bg-removal-v8", "bg-removal-v13"),
        ("v8_step{step}.png", "v13_step{step}.png"),
        ("V8_CKPT", "V13_CKPT"),
        ("ck8 = torch.load", "ck13 = torch.load"),
        ("ck8.get(", "ck13.get("),
        ("ck8[\"model\"]", "ck13[\"model\"]"),
    ]:
        t = rep_all(t, old, new, f"rename {old}")

    # --- config: differential LRs + HEAD_PREFIXES ---
    t = rep_once(t,
        "STEPS = 2500            # v8: detection-head-only fine-tune steps from v7",
        "STEPS = 2500            # v13: full-unfreeze fine-tune steps from v7",
        "STEPS comment")
    t = rep_once(t,
        "LR = 5e-5               # v8: detection-head fine-tune LR",
        "LR_BACKBONE = 1e-5        # v13: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)\n"
        "LR_HEAD = 5e-5            # v13: detection-head LR (same as the v9-v12 head LR)",
        "LR -> differential LRs")
    t = rep_once(t,
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v8 SOURCE: v7 final',
        'V7_CKPT = Path("/content/checkpoint_v7.pt")  # v13 SOURCE: v7 final',
        "V7_CKPT comment")
    t = rep_once(t,
        'V13_CKPT = Path("/content/checkpoint_v13.pt")  # v8 OUTPUT',
        'V13_CKPT = Path("/content/checkpoint_v13.pt")  # v13 OUTPUT',
        "V13_CKPT comment")
    t = rep_once(t,
        "# v8 trainable prefixes: detection head ONLY. Everything else (encoder\n"
        "# stem/stages, downsamples, proj_in, ConvGRU, proj_out, decoder mask_in +\n"
        "# up1/up2/up3 + out_conv) is frozen — the decoder already inpaints cleanly\n"
        "# (sharpening test: the raw generated frame has the wordmark GONE).\n"
        "TRAINABLE_PREFIXES = (\"detect\",)",
        "# v13 FULL UNFREEZE: no frozen parameters. v8/v11/v12 trained ONLY the\n"
        "# detection head (0.47M params) and Dice stuck ~0.93-1.0 with IoU\n"
        "# 0.06-0.09 — the frozen encoder features cannot separate watermark\n"
        "# from texture, so no head-only training can fix the overlap. All\n"
        "# 22.33M params train, with differential LRs (backbone 1e-5, head\n"
        "# 5e-5) so the good v7 features adapt slowly while the head keeps\n"
        "# its proven 5e-5.\n"
        "HEAD_PREFIXES = (\"detect\",)  # these modules get LR_HEAD; the rest get LR_BACKBONE",
        "TRAINABLE_PREFIXES -> HEAD_PREFIXES")

    # --- v12 baseline (most recent run) for the summary comparison ---
    t = rep_once(t,
        "# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense\n"
        "# Dreamstime image (Lago Antorno) was only 0.0335 at 512px — the v8\n"
        "# acceptance bar is dense frac>0.5 >= 0.10 at 512px.\n"
        "V7_REAL_FRAC = 0.0533\n"
        "V7_DENSE_FRAC = 0.0335",
        "# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense\n"
        "# Dreamstime image (Lago Antorno) was only 0.0335 at 512px.\n"
        "V7_REAL_FRAC = 0.0533\n"
        "V7_DENSE_FRAC = 0.0335\n"
        "# v12 baseline (most recent run, Kaggle CPU, head-only — the run v13\n"
        "# must beat on mask IoU): PSNR 33.26, IoU 0.090, dense frac>0.5 0.0321.\n"
        "V12_BASELINE = {\"psnr\": 33.26, \"ssim\": 0.980, \"mask_iou\": 0.090,\n"
        "                \"mask_f1\": 0.117, \"flicker\": 0.0}\n"
        "V12_DENSE_FRAC = 0.0321",
        "v12 baseline")

    # --- Drive folder comment ---
    t = rep_once(t, 'DRIVE_OUT = None       # v8 folder: MyDrive/bg-removal-v13',
                 'DRIVE_OUT = None       # v13 folder: MyDrive/bg-removal-v13',
                 "DRIVE_OUT comment")

    # --- mix: v8 60/20/20 -> v12 50/20/30 ---
    t = rep_once(t,
        "    # v8 mix: 60% tiled FAINT watermark only, 20% pasted logos only, 20%\n"
        "    # CLEAN frames as hard negatives (mask all zeros — v7's mask fired\n"
        "    # >0.5 falsely in sky/texture, so the head must learn \"no watermark\n"
        "    # here\"). No \"both\" case: the faint tiled watermark is the target the\n"
        "    # detection head must learn. static=True forces pasted logos to stay\n"
        "    # still (tiled watermarks are always static) — used with static clips\n"
        "    # so detection must work from appearance alone.\n"
        "    wm = clean.copy()\n"
        "    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)\n"
        "    mode = rng.random()\n"
        "    if mode < 0.6:\n"
        "        wm, m = overlay_tiled_watermark(wm, rng)\n"
        "        mask = np.maximum(mask, m)\n"
        "    elif mode < 0.8:",
        "    # v13 mix (v12's, NOT v8's 60/20/20): 50% tiled FAINT watermark\n"
        "    # only, 20% pasted logos only, 30% CLEAN frames as hard negatives\n"
        "    # (mask all zeros — v7's mask fired >0.5 falsely in sky/texture,\n"
        "    # so the head must learn \"no watermark here\"). No \"both\" case: the\n"
        "    # faint tiled watermark is the target the detection head must\n"
        "    # learn. static=True forces pasted logos to stay still (tiled\n"
        "    # watermarks are always static) — used with static clips so\n"
        "    # detection must work from appearance alone.\n"
        "    wm = clean.copy()\n"
        "    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)\n"
        "    mode = rng.random()\n"
        "    if mode < 0.5:\n"
        "        wm, m = overlay_tiled_watermark(wm, rng)\n"
        "        mask = np.maximum(mask, m)\n"
        "    elif mode < 0.7:",
        "mix 60/20/20 -> 50/20/30")

    # --- loss weights: v12's (POS 25, FP 1.0) ---
    t = rep_once(t,
        'POS_WEIGHT = 50.0  # v8: stronger than v7\'s 20 — faint watermark pixels must not be missed\n'
        'DICE_WEIGHT = 2.0  # v8: Dice weight in the mask-only loss\n'
        'AMP_WEIGHT = 1.0   # v8: amplitude-penalty weight (punishes hedged ~0.3 predictions)\n'
        'MASK_WEIGHT = 1.0  # kept for compute_losses; v8_losses does not use it',
        'POS_WEIGHT = 25.0  # v13 (v12 midpoint): between v8\'s 50 (over-fired, mask_mean\n'
        '# ~0.47, IoU 0.060) and v11\'s 10 (under-fired, IoU 0.084). Keeps missing\n'
        '# a logo pixel expensive (logos cover ~1% of pixels) without rewarding\n'
        '# fire-everywhere.\n'
        'DICE_WEIGHT = 2.0  # v13 (kept from v8/v12): Dice weight in the mask loss\n'
        'AMP_WEIGHT = 1.0   # v13 (kept from v8/v12): amplitude-penalty weight\n'
        'FP_WEIGHT = 1.0    # v13 (v12): false-positive penalty, mean(mask^2) over\n'
        '# GT-negative pixels — punishes firing where there is no logo.\n'
        'MASK_WEIGHT = 1.0  # kept for compute_losses; v13_losses does not use it',
        "loss weights -> v12")

    # --- loss: v8_losses -> v13_losses (mask terms + recon terms) ---
    start = t.index("def v8_losses(out, batch):")
    end = t.index("def setup_data():")
    v13_losses = '''def v13_losses(out, batch):
    """v13 full-unfreeze losses: v12's mask terms UNCHANGED (BCE
    pos_weight 25 + Dice x2 + amplitude penalty x1 + false-positive
    penalty x1) PLUS the reconstruction terms (L1 + 2x hole + 0.5x
    temporal, same weights as compute_losses / v7 training). The recon
    terms are REQUIRED, not optional: with the mask-only loss the
    unfrozen decoder would receive no gradient at all (the mask loss
    never touches the generated frame), so "full unfreeze" would be a
    fiction for ~half the parameters. They also keep PSNR high while
    the encoder adapts.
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
    return total, {"mask": mask_total.item(), "bce": bce.item(),
                   "dice": dice.item(), "amp": amp.item(), "fp": fp.item(),
                   "l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


'''
    t = t[:start] + v13_losses + t[end:]
    t = rep_once(t, "loss, parts = v8_losses(out, batch)",
                 "loss, parts = v13_losses(out, batch)", "loss call site")

    # --- setup_data: Drive fallback for the crops zip ---
    t = rep_once(t,
        '    crops_zip = Path("/content/logodet3k_crops.zip")\n'
        '    crops_dir = DATA / "crops"',
        '    crops_zip = Path("/content/logodet3k_crops.zip")\n'
        '    # v13 NEW: if the zip was not uploaded to /content, look in the\n'
        '    # v13 Drive folder (place logodet3k_crops.zip in\n'
        '    # MyDrive/bg-removal-v13/ before the run and no Files-panel\n'
        '    # upload is needed). Drive is already mounted (mount_drive ran\n'
        '    # first in main).\n'
        '    if not crops_zip.exists() and DRIVE_OUT is not None:\n'
        '        drive_zip = DRIVE_OUT / "logodet3k_crops.zip"\n'
        '        if drive_zip.exists():\n'
        '            print(f"copying crops zip from Drive ({drive_zip}) ...")\n'
        '            shutil.copy(drive_zip, crops_zip)\n'
        '    crops_dir = DATA / "crops"',
        "crops Drive fallback")
    t = rep_once(t,
        '        print("No /content/logodet3k_crops.zip — using procedural-logo fallback")',
        '        print("No /content/logodet3k_crops.zip and none in Drive "\n'
        '              "MyDrive/bg-removal-v13/ — using procedural-logo fallback")',
        "crops fallback message")

    # --- perceptual-loss comment: v13 DOES train the decoder now ---
    t = rep_once(t,
        "# --- Perceptual loss: NOT used in v8 --------------------------------------\n"
        "# v8 trains the detection head only (mask loss); the decoder is frozen, so\n"
        "# no reconstruction loss runs and VGG16 is NOT loaded (saves the ~528 MB\n"
        "# download). perc_loss() below still exists (returns 0) for the older\n"
        "# loss functions, which v8 does not call.",
        "# --- Perceptual loss: NOT used in v13 -------------------------------------\n"
        "# v13 DOES train the decoder (full unfreeze) with recon terms (L1 + 2x\n"
        "# hole + 0.5x temporal, inlined in v13_losses) — but the VGG perceptual\n"
        "# term is still skipped and VGG16 is NOT loaded (saves the ~528 MB\n"
        "# download). perc_loss() below still exists (returns 0) for the older\n"
        "# loss functions, which v13 does not call.",
        "perceptual comment")
    t = rep_once(t,
        '    """Zip the v8 deliverables for download + Drive (skips missing files)."""',
        '    """Zip the v13 deliverables for download + Drive (skips missing files)."""',
        "zip docstring")

    # --- real_image_eval docstring: Drive folder (already renamed by global) ---
    # --- training loop: NaN guard + grad clip + log line ---
    t = rep_once(t,
        "            loss, parts = v13_losses(out, batch)\n"
        "            opt.zero_grad()",
        "            loss, parts = v13_losses(out, batch)\n"
        "            # Loss guard (external_training_runs skill): stop the\n"
        "            # run on a non-finite loss instead of training on NaN.\n"
        "            if not math.isfinite(parts[\"total\"]):\n"
        "                raise RuntimeError(\n"
        "                    f\"NON-FINITE LOSS at step {step} — stopping run\")\n"
        "            opt.zero_grad()",
        "NaN guard")
    t = rep_once(t, "torch.nn.utils.clip_grad_norm_(trainable, 1.0)",
                 "torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
                 "grad clip all params")
    t = rep_once(t,
        "                print(f\"step {step}/{STEPS} total {parts['total']:.4f} \"\n"
        "                      f\"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} \"\n"
        "                      f\"amp {parts['amp']:.4f} \"",
        "                print(f\"step {step}/{STEPS} total {parts['total']:.4f} \"\n"
        "                      f\"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} \"\n"
        "                      f\"amp {parts['amp']:.4f} fp {parts['fp']:.4f} \"\n"
        "                      f\"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} \"",
        "log line fp/l1/hole")

    # --- freeze block -> full unfreeze + differential-LR optimizer ---
    t = rep_once(t,
        "    # --- Load v7 final checkpoint + freeze everything but the head ------",
        "    # --- Load v7 final checkpoint + FULL UNFREEZE (v13) ------",
        "freeze comment")
    t = rep_once(t,
        "        f\"FAIL FAST: {V7_CKPT} is missing — v8 fine-tunes from the v7 \"",
        "        f\"FAIL FAST: {V7_CKPT} is missing — v13 fine-tunes from the v7 \"",
        "fail-fast message")
    t = rep_once(t,
        "    n_frozen = n_trainable = 0\n"
        "    for name, p in model.named_parameters():\n"
        "        if name.split(\".\")[0] in TRAINABLE_PREFIXES:\n"
        "            p.requires_grad = True\n"
        "            n_trainable += p.numel()\n"
        "        else:\n"
        "            p.requires_grad = False\n"
        "            n_frozen += p.numel()\n"
        "    print(f\"frozen (encoder + ConvGRU + decoder): {n_frozen / 1e6:.2f}M params\")\n"
        "    print(f\"trainable (detection head only): {n_trainable / 1e6:.2f}M params\")\n"
        "    assert n_trainable > 0, \"No trainable params — check TRAINABLE_PREFIXES\"\n"
        "\n"
        "    trainable = [p for p in model.parameters() if p.requires_grad]\n"
        "    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)\n"
        "    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,\n"
        "                                                pct_start=0.1)",
        "    # v13: NO frozen parameters — every param trains (encoder +\n"
        "    # ConvGRU + decoder + detection head). Differential LRs:\n"
        "    # backbone 1e-5 (v7 features are good, they only adapt),\n"
        "    # head 5e-5 (the proven head LR from v9-v12).\n"
        "    backbone, head = [], []\n"
        "    for name, p in model.named_parameters():\n"
        "        p.requires_grad = True\n"
        "        (head if name.split(\".\")[0] in HEAD_PREFIXES else backbone).append(p)\n"
        "    n_backbone = sum(p.numel() for p in backbone)\n"
        "    n_head = sum(p.numel() for p in head)\n"
        "    print(f\"trainable (backbone, lr {LR_BACKBONE}): {n_backbone / 1e6:.2f}M params\")\n"
        "    print(f\"trainable (detection head, lr {LR_HEAD}): {n_head / 1e6:.2f}M params\")\n"
        "    assert n_head > 0 and n_backbone > 0, \"param-group split failed — check HEAD_PREFIXES\"\n"
        "\n"
        "    opt = torch.optim.AdamW([{\"params\": backbone, \"lr\": LR_BACKBONE},\n"
        "                             {\"params\": head, \"lr\": LR_HEAD}],\n"
        "                            weight_decay=1e-4)\n"
        "    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD],\n"
        "                                                total_steps=STEPS, pct_start=0.1)",
        "freeze block -> full unfreeze")

    # --- remaining v8 mentions in prints / config / summary ---
    t = rep_once(t, 'print(f"v8 fine-tune checkpoint already complete ({V13_CKPT}) — skipping to eval")',
                 'print(f"v13 fine-tune checkpoint already complete ({V13_CKPT}) — skipping to eval")',
                 "resume print")
    t = rep_once(t, 'print(f"v8 fine-tune done in {train_time / 60:.1f} min")',
                 'print(f"v13 fine-tune done in {train_time / 60:.1f} min")',
                 "done print")
    t = rep_once(t,
        '                               "size": SIZE, "batch": BATCH_SIZE, "lr": LR, "base": BASE,',
        '                               "size": SIZE, "batch": BATCH_SIZE,\n'
        '                               "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "base": BASE,',
        "config lr")
    t = rep_once(t,
        '                               "loss": "v8 detection-head-only fine-tune from v7 (2500 steps, "\n'
        '                                       "lr 5e-5, frozen encoder/ConvGRU/decoder, mask-only "\n'
        '                                       "loss: BCE pos_weight 50 + Dice x2 + amplitude "\n'
        '                                       "penalty x1, faint-heavy mix 60% tiled (0.05-0.20) / "\n'
        '                                       "20% pasted / 20% clean hard negatives)"}},',
        '                               "loss": "v13 full-unfreeze fine-tune from v7 (2500 steps, "\n'
        '                                       "backbone lr 1e-5, head lr 5e-5, mask loss: BCE "\n'
        '                                       "pos_weight 25 + Dice x2 + amplitude penalty x1 + "\n'
        '                                       "false-positive penalty x1 + recon L1 + 2x hole + "\n'
        '                                       "0.5x temporal, mix 50% tiled (0.05-0.20) / 20% "\n'
        '                                       "pasted / 30% clean hard negatives)"}},',
        "config loss string")
    t = rep_once(t,
        "            # v8 single-frame training (kept from v7): 70% of batches are",
        "            # v13 single-frame training (kept from v7): 70% of batches are",
        "loop comment")
    t = rep_once(t,
        "    # The DENSE test is the key one: v7 removed only 0-20% of the\n"
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); the bar is >= 0.10\n"
        "    # at 512px AND the wordmark visually illegible in the compare image\n"
        "    # (human judgement — the script can only check the number).",
        "    # The DENSE test is the key one: v7 removed only 0-20% of the\n"
        "    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); v12 managed\n"
        "    # 0.0321. The bar is dense frac>0.5 >= 0.10 at 512px AND real\n"
        "    # mask_mean <= 0.30 (the anti-over-fire guard — v8 was ~0.47)\n"
        "    # AND the wordmark visually illegible in the compare image\n"
        "    # (human judgement — the script can only check the numbers).",
        "summary comment")
    t = rep_once(t,
        "    dense_frac512 = real_results[\"dense\"][\"sizes\"][\"512\"][\"frac_gt_0.5\"]\n"
        "    dense_ok = dense_frac512 >= 0.10",
        "    dense_frac512 = real_results[\"dense\"][\"sizes\"][\"512\"][\"frac_gt_0.5\"]\n"
        "    real_mean = float(np.mean([\n"
        "        real_results[n][\"sizes\"][s][\"mask_mean\"]\n"
        "        for n in real_results for s in (\"256\", \"512\")]))\n"
        "    dense_ok = dense_frac512 >= 0.10 and real_mean <= 0.30",
        "real_mean bar")
    t = rep_once(t,
        '    print("VIDEO LOGO REMOVAL — v8 DETECTION-HEAD FINE-TUNE RESULTS")',
        '    print("VIDEO LOGO REMOVAL — v13 FULL-UNFREEZE FINE-TUNE RESULTS")',
        "results header")
    t = rep_once(t,
        '    print(f"  v8 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")',
        '    print(f"  v13 ft time  : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        "ft time print")
    t = rep_once(t,
        '    print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "\n'
        '          f"{\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'}; wordmark illegibility is a human check")',
        '    print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "\n'
        '          f"{\'ACCEPTED\' if dense_ok else \'NOT ACCEPTED\'}; wordmark illegibility is a human check")\n'
        '    print(f"  REAL MASK MEAN: {real_mean:.4f} (bar <= 0.30 — v8 was ~0.47, over-fired everywhere)")',
        "real mean print")
    t = rep_once(t,
        '         "v7_baseline": V7_BASELINE,\n'
        '         "real_image_eval": real_results, "real_accepted": real_ok,\n'
        '         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
        '         "dense_bar": 0.10,\n'
        '         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,\n'
        '         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,',
        '         "v7_baseline": V7_BASELINE, "v12_baseline": V12_BASELINE,\n'
        '         "real_image_eval": real_results, "real_accepted": real_ok,\n'
        '         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,\n'
        '         "dense_bar": 0.10, "real_mean": round(real_mean, 4),\n'
        '         "real_mean_bar": 0.30,\n'
        '         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,\n'
        '         "v12_dense_frac": V12_DENSE_FRAC,\n'
        '         "train_minutes": round(train_min, 1), "steps": STEPS,\n'
        '         "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,',
        "summary json")
    t = rep_once(t,
        '    print("Done. bg_removal_v13_outputs.zip is in /content AND in Drive "\n'
        '          "(MyDrive/bg-removal-v13/).")',
        '    print("Done. bg_removal_v13_outputs.zip is in /content AND in Drive "\n'
        '          "(MyDrive/bg-removal-v13/).")',
        "done print (already renamed)")

    # --- sanity ---
    assert "TRAINABLE_PREFIXES" not in t, "TRAINABLE_PREFIXES left"
    assert "v8_losses" not in t, "v8_losses left"
    assert re.search(r'"lr": LR\b', t) is None, '"lr": LR left'
    assert re.search(r'lr=LR\b', t) is None, "lr=LR left"
    assert re.search(r'max_lr=LR\b', t) is None, "max_lr=LR left"
    assert "LR = 5e-5" not in t, "old LR definition left"
    assert "checkpoint_v8" not in t and "bg-removal-v8" not in t, "v8 path left"
    assert "bg_removal_v8" not in t and "demo_v8" not in t, "v8 file left"
    assert "def v13_losses" in t, "v13_losses missing"
    assert "FP_WEIGHT" in t, "FP_WEIGHT missing"
    assert "mode < 0.5" in t and "mode < 0.7" in t, "v12 mix missing"
    return t


def main():
    src = SRC.read_text()
    out = build(src)
    (HERE / "v13_train.py").write_text(out)
    print("wrote v13_train.py")


if __name__ == "__main__":
    main()
