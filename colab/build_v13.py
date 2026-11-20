#!/usr/bin/env python3
"""Build bg-removal v13 Kaggle scripts from the proven v12 script.

Generates (in this directory):
  kaggle_train_v13.py            CPU, full 2500-step run (fallback)
  kaggle_train_v13_tpu.py        TPU, full 2500-step run
  kaggle_train_v13_tpu_smoke.py  TPU, 20-step smoke (no eval/demo/zip)

v13 change (structural, NOT a loss-weight tweak): FULL UNFREEZE — all
22.33M params train (encoder + ConvGRU + decoder + detection head),
differential LRs (backbone 1e-5, head 5e-5). v8/v11/v12 trained the
head only (0.47M) and Dice stuck ~0.93-1.0, IoU 0.06-0.09.
Loss keeps v12's mask weights EXACTLY and adds back recon terms
(L1 + 2x hole + 0.5x temporal) so the unfrozen decoder gets a real
gradient — with the mask-only loss it would get none at all.
Everything else (v11 recursive input discovery, DAVIS fallback,
mix, steps, batch, eval, bar) is unchanged from v12.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v12.py"


def rep_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: expected 1 occurrence, found {n}: {old[:80]!r}"
    return text.replace(old, new)


def rep_all(text, old, new, label, minimum=1):
    n = text.count(old)
    assert n >= minimum, f"{label}: expected >= {minimum}, found {n}: {old[:80]!r}"
    return text.replace(old, new)


V13_DOCSTRING = '''"""Kaggle CPU kernel: bg-removal v13 — FULL-UNFREEZE fine-tune from
checkpoint_v7.pt. STRUCTURAL change, not another loss-weight tweak:
v8/v11/v12 all trained the detection head ONLY (0.47M trainable,
21.86M frozen) and ALL stalled at synthetic IoU 0.06-0.09 with Dice
stuck ~0.93-1.0 — the loss weights only moved the fire-rate (v8
over-fired at mask_mean ~0.47, v11 under-fired at 0.129, v12 sat
between at 0.212), never the overlap. v13 trains ALL 22.33M
parameters (encoder + ConvGRU + decoder + detection head) with
differential LRs (backbone 1e-5, head 5e-5), so the encoder features
themselves can learn to separate watermark from texture. Loss keeps
v12's mask weights EXACTLY (BCE pos_weight 25 + Dice x2 + amplitude
penalty x1 + false-positive penalty x1) and adds back the
reconstruction terms (L1 + 2x hole + 0.5x temporal, same weights as
v7 training) — REQUIRED, because with the mask-only loss the
unfrozen decoder would receive no gradient at all. Mix, steps
(2500), batch (2), 256px and the acceptance bar UNCHANGED from v12.
Restart from v7 (v11/v12 checkpoints are worse than v7 on every mask
metric, so there is nothing worth continuing from).

Input discovery: v11's recursive /kaggle/input search is KEPT
(v9/v10 failed because datasets did not mount at their documented
slugs); DAVIS keeps the ETH download fallback. NO Drive anywhere —
all outputs go to /kaggle/working/v13 (checkpoints every 500 steps
+ final checkpoint_v13.pt + eval + real-test + training_log.txt +
zip). stdout/stderr are tee'd to training_log.txt from the start of
main(). The v7 source checkpoint comes from the Kaggle input dataset
zainislamicstudio/checkpoint-v7 (124.8 MB) — fail-fast if missing.
Crops: zainislamicstudio/logodet3k-crops. DAVIS:
lennelenne/davis2017. DEVICE=cpu, no GPU assert anywhere.

Eval: synthetic 20 held-out clips (PSNR/SSIM/IoU/F1) + REAL-image
acceptance on the 3 Shutterstock comps (Fusine 2743357853, Chicago
92169874, Perth 1156868212) at 256+512 AND the dense Dreamstime image
(Lago Antorno 103752677) at 512. Acceptance bar: dense frac>0.5
>= 0.10 AND real mask_mean <= 0.30 AND the wordmark visually
illegible. Synthetic bar: IoU > 0.3 AND PSNR > 25.

Kernel metadata: kernel-metadata.json in this directory. Push with:
  kaggle kernels push -p <this directory>

v7 checkpoint: ~120 MB, step 3000, from the Colab v7 run.
"""'''


def build_cpu_v13(src_text):
    t = src_text

    # --- docstring: replace the whole module docstring ---
    start = t.index('"""')
    end = t.index('"""', start + 3) + 3
    t = t[:start] + V13_DOCSTRING + t[end:]

    # --- global versioned renames (identifiers + paths only) ---
    for old, new in [
        ("checkpoint_v12_step", "checkpoint_v13_step"),
        ("checkpoint_v12.pt", "checkpoint_v13.pt"),
        ("demo_v12.mp4", "demo_v13.mp4"),
        ("training_curves_v12.json", "training_curves_v13.json"),
        ("eval_results_v12.json", "eval_results_v13.json"),
        ("results_summary_v12.json", "results_summary_v13.json"),
        ("bg_removal_v12_outputs.zip", "bg_removal_v13_outputs.zip"),
        ("v12_step{step}.png", "v13_step{step}.png"),
        ("/kaggle/working/v12", "/kaggle/working/v13"),
        ("V11_CKPT", "V13_CKPT"),
    ]:
        t = rep_all(t, old, new, f"rename {old}")

    # --- config: differential LRs ---
    t = rep_once(t,
        "STEPS = 2500            # v9: rebalanced detection-head-only fine-tune steps from v7",
        "STEPS = 2500            # v13: full-unfreeze fine-tune steps from v7",
        "STEPS comment")
    t = rep_once(t,
        "LR = 5e-5               # v9: detection-head fine-tune LR",
        "LR_BACKBONE = 1e-5        # v13: encoder + ConvGRU + decoder LR (conservative — v7 features are good, they only need to adapt)\n"
        "LR_HEAD = 5e-5            # v13: detection-head LR (same as the v9-v12 head LR)",
        "LR -> differential LRs")
    t = rep_once(t,
        "V13_CKPT = WORK / \"checkpoint_v13.pt\"  # v12 OUTPUT",
        "V13_CKPT = WORK / \"checkpoint_v13.pt\"  # v13 OUTPUT",
        "V13_CKPT comment")
    t = rep_once(t,
        "# v9 trainable prefixes: detection head ONLY. Everything else (encoder\n"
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

    # --- historical v12 comments about the discovery fix: keep accurate ---
    t = rep_all(t, "# v12 fallback: official DAVIS download (same as v7/v8 Colab runs).",
                "# Fallback (kept from v12): official DAVIS download (same as v7/v8 Colab runs).",
                "davis fallback comment")
    t = rep_all(t, "    download). v12: resolve the real mount location first — v10 showed",
                "    download). v11/v12 discovery: resolve the real mount location first — v10 showed",
                "discovery comment")
    t = rep_all(t, "    zip to extract); v12 fallback: official ETH download if the dataset",
                "    zip to extract); fallback (kept from v12): official ETH download if the dataset",
                "setup_data comment")
    t = rep_all(t, '"""Zip the v12 deliverables into /kaggle/working/v13 (kernel output)."""',
                '"""Zip the v13 deliverables into /kaggle/working/v13 (kernel output)."""',
                "zip docstring")

    # --- loss: v9_losses -> v13_losses (mask terms identical + recon) ---
    start = t.index("def v9_losses(out, batch):")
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
    t = rep_once(t, "loss, parts = v9_losses(out, batch)",
                 "loss, parts = v13_losses(out, batch)", "loss call site")
    t = rep_once(t, "MASK_WEIGHT = 1.0  # kept for compute_losses; v9_losses does not use it",
                 "MASK_WEIGHT = 1.0  # kept for compute_losses; v13_losses does not use it",
                 "MASK_WEIGHT comment")

    # --- training loop: NaN guard (external_training_runs skill) + ---
    # --- grad clip over all params + l1/hole in the log line ---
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
        "                      f\"amp {parts['amp']:.4f} fp {parts['fp']:.4f} \"",
        "                print(f\"step {step}/{STEPS} total {parts['total']:.4f} \"\n"
        "                      f\"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} \"\n"
        "                      f\"amp {parts['amp']:.4f} fp {parts['fp']:.4f} \"\n"
        "                      f\"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} \"",
        "log line l1/hole")

    # --- freeze block -> full unfreeze + differential-LR optimizer ---
    t = rep_once(t,
        "    # --- Load v7 final checkpoint + freeze everything but the head ------",
        "    # --- Load v7 final checkpoint + FULL UNFREEZE (v13) ------",
        "freeze comment")
    t = rep_once(t,
        "        f\"FAIL FAST: {V7_CKPT} is missing — v12 fine-tunes from the v7 \"",
        "        f\"FAIL FAST: {V7_CKPT} is missing — v13 fine-tunes from the v7 \"",
        "fail-fast message")
    t = rep_once(t,
        "    print(f\"device: {DEVICE} (Kaggle CPU kernel — 2500 steps take ~3.5h)\")",
        "    print(f\"device: {DEVICE} (Kaggle CPU kernel — full-unfreeze 2500 steps, est ~4-5h)\")",
        "device print")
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

    # --- remaining v12 mentions in prints / config / summary ---
    t = rep_once(t, 'print(f"v12 fine-tune checkpoint already complete ({V13_CKPT}) — skipping to eval")',
                 'print(f"v13 fine-tune checkpoint already complete ({V13_CKPT}) — skipping to eval")',
                 "resume print")
    t = rep_once(t, 'print(f"v12 fine-tune done in {train_time / 60:.1f} min")',
                 'print(f"v13 fine-tune done in {train_time / 60:.1f} min")',
                 "done print")
    t = rep_once(t,
        '                               "size": SIZE, "batch": BATCH_SIZE, "lr": LR, "base": BASE,',
        '                               "size": SIZE, "batch": BATCH_SIZE,\n'
        '                               "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD, "base": BASE,',
        "config lr")
    t = rep_once(t,
        '                               "loss": "v12 rebalanced detection-head-only fine-tune from v7 "\n'
        '                                       "(2500 steps, lr 5e-5, frozen encoder/ConvGRU/decoder, "\n'
        '                                       "mask-only loss: BCE pos_weight 10 + Dice x2 + amplitude "\n'
        '                                       "penalty x1 + false-positive penalty x2, mix 50% tiled "\n'
        '                                       "(0.05-0.20) / 20% pasted / 30% clean hard negatives)"}},',
        '                               "loss": "v13 full-unfreeze fine-tune from v7 "\n'
        '                                       "(2500 steps, backbone lr 1e-5, head lr 5e-5, "\n'
        '                                       "mask loss: BCE pos_weight 25 + Dice x2 + amplitude "\n'
        '                                       "penalty x1 + false-positive penalty x1 + recon "\n'
        '                                       "L1 + 2x hole + 0.5x temporal, mix 50% tiled "\n'
        '                                       "(0.05-0.20) / 20% pasted / 30% clean hard negatives)"}},',
        "config loss string")
    t = rep_once(t,
        '    print("VIDEO LOGO REMOVAL — v12 REBALANCED DETECTION-HEAD FINE-TUNE RESULTS")',
        '    print("VIDEO LOGO REMOVAL — v13 FULL-UNFREEZE FINE-TUNE RESULTS")',
        "results header")
    t = rep_once(t,
        '    print(f"  v12 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")',
        '    print(f"  v13 ft time   : {train_min:.1f} min | {STEPS} steps | lr backbone {LR_BACKBONE} / head {LR_HEAD} | {DEVICE}")',
        "ft time print")
    t = rep_once(t, '         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,',
                 '         "train_minutes": round(train_min, 1), "steps": STEPS,\n'
                 '         "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,',
                 "summary lr")
    t = rep_once(t, '    print("KAGGLE v12 RUN COMPLETE — outputs in /kaggle/working/v13 "',
                 '    print("KAGGLE v13 RUN COMPLETE — outputs in /kaggle/working/v13 "',
                 "complete print")

    # --- sanity: no stray v12 version references or LR left ---
    assert "v12 fine-tune" not in t and "v12 ft time" not in t, "stray v12 print left"
    assert "TRAINABLE_PREFIXES" not in t, "TRAINABLE_PREFIXES left"
    assert "v9_losses" not in t, "v9_losses left"
    assert re.search(r'"lr": LR\b', t) is None, '"lr": LR left'
    assert re.search(r'lr=LR\b', t) is None, "lr=LR left"
    assert re.search(r'max_lr=LR\b', t) is None, "max_lr=LR left"
    assert "LR = 5e-5" not in t, "old LR definition left"
    assert "checkpoint_v12" not in t and "/kaggle/working/v12" not in t, "v12 path left"
    return t


def to_tpu(cpu_text, smoke=False):
    """Apply the v9 -> v9_tpu XLA diff pattern to a v13 CPU script."""
    t = cpu_text
    t = rep_once(t, '"""Kaggle CPU kernel: bg-removal v13',
                 '"""Kaggle TPU kernel: bg-removal v13', "tpu docstring")
    t = rep_once(t,
        "import numpy as np\n",
        "import numpy as np\n"
        "\n"
        "# TPU (torch_xla). Batches are built on the fly by make_batch (no\n"
        "# torch DataLoader), so torch_xla's parallel_loader has nothing to\n"
        "# wrap. The loss is computed on the XLA device; .item() calls force\n"
        "# the sync, so printed metrics are real.\n"
        "import torch_xla.core.xla_model as xm\n",
        "xla import")
    t = rep_once(t,
        'DEVICE = "cpu"  # Kaggle CPU kernel — no GPU, no GPU assert anywhere',
        "DEVICE = xm.xla_device()  # TPU (torch_xla)",
        "tpu device")
    t = rep_once(t, '    print(f"Kaggle CPU kernel — all outputs go to {WORK}")',
                 '    print(f"Kaggle TPU kernel — all outputs go to {WORK}")',
                 "tpu main print")
    t = rep_once(t,
        '    print(f"device: {DEVICE} (Kaggle CPU kernel — full-unfreeze 2500 steps, est ~4-5h)")',
        '    print(f"device: {DEVICE} (Kaggle TPU kernel — full-unfreeze 2500 steps)")',
        "tpu device print")
    # Checkpoint loads: CPU-side (XLA tensors must not be loaded directly).
    t = rep_all(t, "map_location=DEVICE", 'map_location="cpu"', "tpu map_location", minimum=3)
    t = rep_once(t,
        "            opt.step()\n",
        "            xm.optimizer_step(opt)  # TPU: optimizer step via XLA\n"
        "            xm.mark_step()  # TPU: flush the lazy-execution graph each step\n",
        "tpu optimizer step")
    t = rep_all(t, "torch.save({", "xm.save({", "tpu xm.save", minimum=2)
    assert "torch.save({" not in t, "torch.save left in TPU variant"
    assert "opt.step()" not in t.replace("xm.optimizer_step(opt)", ""), "plain opt.step left"
    return t


def to_smoke(tpu_text):
    """20-step smoke variant: short run, no eval/demo/zip."""
    t = tpu_text
    t = rep_once(t, '"""Kaggle TPU kernel: bg-removal v13 — FULL-UNFREEZE fine-tune from',
                 '"""Kaggle TPU SMOKE kernel: bg-removal v13 — 20 steps only, verifies\n'
                 'the XLA path (data, forward, backward, optimizer step, checkpoint\n'
                 'save) before the full 2500-step TPU run. No eval, no demo, no zip.\n'
                 'Full-run header below.\n\n'
                 'Kaggle TPU kernel: bg-removal v13 — FULL-UNFREEZE fine-tune from',
                 "smoke docstring")
    t = rep_once(t,
        "STEPS = 2500            # v13: full-unfreeze fine-tune steps from v7",
        "STEPS = 20              # SMOKE: 20 steps only — XLA path check\n"
        "SMOKE = True            # smoke kernel: skip eval/demo/zip after training",
        "smoke steps")
    t = rep_once(t, "LOG_EVERY = 50", "LOG_EVERY = 5  # SMOKE: log every 5 steps", "smoke log every")
    t = rep_once(t,
        "    # --- FULL EVAL (a): synthetic held-out clips (same as v8) ---",
        "    if SMOKE:\n"
        "        print(\"=\" * 56)\n"
        "        print(\"SMOKE TEST COMPLETE — 20 steps on TPU, loss finite, \"\n"
        "              \"checkpoint saved. Full eval/demo/zip skipped (smoke only).\")\n"
        "        print(\"=\" * 56)\n"
        "        return\n"
        "\n"
        "    # --- FULL EVAL (a): synthetic held-out clips (same as v8) ---",
        "smoke early return")
    return t


def main():
    src = SRC.read_text()
    cpu = build_cpu_v13(src)
    (HERE / "kaggle_train_v13.py").write_text(cpu)
    tpu = to_tpu(cpu)
    (HERE / "kaggle_train_v13_tpu.py").write_text(tpu)
    smoke = to_smoke(tpu)
    (HERE / "kaggle_train_v13_tpu_smoke.py").write_text(smoke)
    print("wrote kaggle_train_v13.py, kaggle_train_v13_tpu.py, kaggle_train_v13_tpu_smoke.py")


if __name__ == "__main__":
    main()
