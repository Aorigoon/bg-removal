#!/usr/bin/env python3
"""Build bg_removal_v6_colab.ipynb from the v4 notebook.

v6 = v4 recipe + improvements, DRIVE-FIRST (standing rule: Drive mounted
before ANY training, every checkpoint straight to Drive — v4+v5 were lost
when the Colab runtime recycled because checkpoints lived only in /content).

Changes vs v4:
- NEW cell 1b: Drive mount + assert (fail fast if unmounted) + DRIVE_OUT
  (/content/drive/MyDrive/bg-removal-v6) + save_to_drive / restore helpers.
- Phase A pretraining 1500 -> 2500 steps.
- NEW Phase C: decoder-only fine-tune, 6000 steps, lr 1e-4, L1 + 2*hole +
  0.5*temp + 0.1*VGG-perceptual (guarded; falls back to L1-only like v5).
- Every checkpoint / eval JSON / contact sheet / demo / zip is copied to
  Drive immediately after creation (copy, not move — local kept for resume).
- Resume logic restores the latest checkpoint from Drive if the local copy
  is gone (runtime recycle).
- Eval + summary unchanged in structure; summary prints the v5 baseline.
"""
import copy
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v4_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v6_colab.ipynb")


def src_of(cell):
    return "".join(cell.get("source", []))


def set_src(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def replace(cell, old, new, expect=1):
    s = src_of(cell)
    n = s.count(old)
    assert n == expect, (
        f"replace failed: found {n}x (expected {expect}x) for {old[:80]!r}")
    set_src(cell, s.replace(old, new))


def md(text, cid):
    return {"cell_type": "markdown", "id": cid, "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text, cid):
    return {"cell_type": "code", "id": cid, "execution_count": None,
            "metadata": {}, "outputs": [],
            "source": text.splitlines(keepends=True)}


nb = json.loads(SRC.read_text())
cells = nb["cells"]
assert len(cells) == 27, f"v4 notebook has {len(cells)} cells, expected 27"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v6 Training + Full Eval (Colab)

Fresh full run (v4 recipe + improvements), **DRIVE-FIRST**: every checkpoint
saves straight to Google Drive as it is created — v4+v5 were LOST when the
Colab runtime recycled because their checkpoints lived only in `/content`.
This notebook FAILS FAST if Drive is not mounted (cell 1 needs the phone tap
on the OAuth prompt before training starts).

Three phases: Phase A detection pretraining (2500 steps, mask-only,
pos_weight 20, decoder frozen) → Phase B joint training (3000 steps) →
Phase C decoder-only fine-tune (6000 steps, lr 1e-4, L1 + hole + temp +
VGG perceptual). Same data + eval as v4 (DAVIS 2017, 80/10 split, 20
held-out clips, bar IoU > 0.3 AND PSNR > 25). v5 baseline: PSNR 21.77,
SSIM 0.741, IoU 0.246, F1 0.339. Estimated total ~2.5h on a T4.
""")

# --- 1. Section heading --------------------------------------------------
replace(cells[1], "## 1. GPU + environment check",
        "## 1. GPU check + Drive mount FIRST (training never starts unmounted)")

# --- NEW: Drive mount cell (inserted after the GPU check, cell 2) --------
drive_cell = code('''# DRIVE-FIRST (standing rule): mount Google Drive BEFORE any training and
# save every checkpoint straight to Drive. /content is temporary — when the
# runtime recycles, everything in it is wiped (v4+v5 were lost this way).
# This cell needs the phone tap (Yes + number) on the OAuth prompt.
import shutil
import time
from pathlib import Path

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), (
    "DRIVE MOUNT FAILED: /content/drive/MyDrive does not exist. "
    "Re-run this cell and approve the Google Drive OAuth prompt on the phone, "
    "then re-run from the top. Training NEVER starts without Drive.")
DRIVE_OUT = DRIVE_ROOT / "bg-removal-v6"
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
# Prove the mount is writable (not just present).
_probe = DRIVE_OUT / ".mount_probe"
_probe.write_text("ok")
assert _probe.read_text() == "ok", "Drive folder is not writable!"
_probe.unlink()
print(f"DRIVE_OK: checkpoints will save to {DRIVE_OUT}")

DRIVE_COPY_FAILED = []


def save_to_drive(local_path):
    """Copy a file to the Drive folder (keeps the local copy for resume).
    Retries once; on failure records it and warns loudly instead of
    silently losing the backup."""
    src = Path(local_path)
    if not src.exists():
        print(f"  WARNING: save_to_drive skipped, missing file: {src}")
        return False
    dest = DRIVE_OUT / src.name
    for attempt in range(2):
        try:
            shutil.copy(src, dest)
            return True
        except Exception as e:
            if attempt == 0:
                time.sleep(5)
            else:
                print(f"  WARNING: Drive copy FAILED for {src.name}: {e!r} "
                      f"-- local copy still in /content")
                DRIVE_COPY_FAILED.append(src.name)
                return False


def restore_from_drive(name, dest_dir):
    """Copy one checkpoint back from Drive into dest_dir (after a recycle)."""
    src = DRIVE_OUT / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive")
        return dest
    return None


def restore_latest_from_drive(pattern, dest_dir):
    """Copy the latest matching checkpoint back from Drive (resume)."""
    cands = sorted(DRIVE_OUT.glob(pattern))
    if not cands:
        return None
    return restore_from_drive(cands[-1].name, dest_dir)
''', "drive-mount-v6")
cells.insert(3, drive_cell)  # after GPU check (old cell 2)

# --- 8 (now 9). Config: longer pretrain + fine-tune config ---------------
c = cells[9]
replace(c, "PRETRAIN_STEPS = 1500", "PRETRAIN_STEPS = 2500  # v6: was 1500")
replace(c, "\nLR = 2e-4",
        "\nLR = 2e-4\nFT_STEPS = 6000  # v6 Phase C decoder fine-tune\n"
        "FT_LR = 1e-4\nPERC_WEIGHT = 0.1  # v6 VGG perceptual term (0 if unavailable)")
replace(c, '(OUT / "samples").mkdir(exist_ok=True)',
        '(OUT / "samples").mkdir(exist_ok=True)\n'
        '# Drive must already be mounted (cell 1) — never train unmounted.\n'
        'assert "DRIVE_OUT" in globals() and DRIVE_OUT.exists(), (\n'
        '    "Drive is not mounted! Run the Drive-mount cell first (it needs the "\n'
        '    "phone tap), then re-run from the top.")')

# --- 11 (now 12). Losses: add perceptual loss + decoder_losses -----------
c = cells[12]
set_src(c, src_of(c) + '''

# --- Perceptual loss (v6): VGG16 feature loss, guarded -------------------
# torchvision ships with Colab; the VGG16 weights (~528MB) download once
# from download.pytorch.org. If anything fails, PERC_NET stays None and the
# fine-tune falls back to L1 + hole + temp (same as v5) with a clear warning.
PERC_NET = None
try:
    from torchvision import models as _tv_models
    try:
        _vgg = _tv_models.vgg16(
            weights=_tv_models.VGG16_Weights.IMAGENET1K_V1).features[:16]
    except Exception:
        _vgg = _tv_models.vgg16(pretrained=True).features[:16]
    PERC_NET = _vgg.to(DEVICE).eval()
    for _p in PERC_NET.parameters():
        _p.requires_grad = False
    print("perceptual loss: VGG16 features ready")
except Exception as e:
    print(f"WARNING: perceptual loss unavailable ({e!r}) "
          f"-- fine-tune uses L1-only (v5 recipe)")


def perc_loss(pred, target):
    """Mean L1 over VGG16 feature maps (frames downsampled to 128px first
    to keep the cost low). Returns 0 if the perceptual net is unavailable."""
    if PERC_NET is None:
        return pred.sum() * 0.0
    b, t, ch, h, w = pred.shape
    pf = PERC_NET(F.interpolate(pred.reshape(b * t, ch, h, w), size=(128, 128),
                                mode="bilinear", align_corners=False))
    tf = PERC_NET(F.interpolate(target.reshape(b * t, ch, h, w), size=(128, 128),
                                mode="bilinear", align_corners=False))
    return F.l1_loss(pf, tf)


def decoder_losses(out, batch):
    """v6 fine-tune losses: L1 + 2*hole + 0.5*temp + 0.1*perc (if available).
    Mask loss weight 0 — detection is frozen, mask only logged."""
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    l1 = F.l1_loss(clean_out, clean)
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    perc = perc_loss(clean_out, clean)
    total = l1 + 2.0 * hole + 0.5 * temp + PERC_WEIGHT * perc
    return total, {"l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "perc": perc.item(), "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}
''')

# --- 13 (now 14). Logo bank: comment only --------------------------------
replace(cells[14], "so v4 takes the crops as a zip instead.",
        "so v4+ takes the crops as a zip instead.")

# --- 14 (now 15). Phase A heading ----------------------------------------
replace(cells[15],
        "## 5. Phase A — detection pretraining (1500 steps, ~20 min on a T4)",
        "## 5. Phase A — detection pretraining (2500 steps, ~28 min on a T4)")

# --- 15 (now 16). Phase A code: Drive copies + restore -------------------
c = cells[16]
replace(c, 'pre_ckpts = sorted(OUT.glob("pretrain_step*.pt"))',
        '# If the runtime recycled mid-run, local checkpoints are gone but the\n'
        '# Drive copies survive — restore the latest one before resuming.\n'
        'restore_latest_from_drive("pretrain_step*.pt", OUT)\n'
        'restore_from_drive("checkpoint_pretrain.pt", "/content")\n'
        'pre_ckpts = sorted(OUT.glob("pretrain_step*.pt"))')
replace(c, '''                       OUT / f"pretrain_step{step}.pt")
            print(f"  saved pretrain checkpoint (step {step})", flush=True)''',
        '''                       OUT / f"pretrain_step{step}.pt")
            save_to_drive(OUT / f"pretrain_step{step}.pt")
            print(f"  saved pretrain checkpoint (step {step})", flush=True)''')
replace(c, '''    (OUT / "pretrain_curves.json").write_text(json.dumps(pretrain_history))
    print(f"pretrain checkpoint saved: {PRETRAIN_CKPT}")''',
        '''    (OUT / "pretrain_curves.json").write_text(json.dumps(pretrain_history))
    save_to_drive(PRETRAIN_CKPT)
    save_to_drive(OUT / "pretrain_curves.json")
    print(f"pretrain checkpoint saved: {PRETRAIN_CKPT}")''')

# --- 17 (now 18). Phase B code: v6 names + Drive copies + restore --------
c = cells[18]
replace(c, '''    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load("/content/checkpoint_pretrain.pt", map_location=DEVICE)''',
        '''    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    restore_from_drive("checkpoint_pretrain.pt", "/content")
    ck = torch.load("/content/checkpoint_pretrain.pt", map_location=DEVICE)''')
replace(c, 'ckpts = sorted(OUT.glob("checkpoint_step*.pt"))',
        'restore_latest_from_drive("checkpoint_step*.pt", OUT)\n'
        'ckpts = sorted(OUT.glob("checkpoint_step*.pt"))')
replace(c, '''        print(f"  saved intermediate checkpoint (step {step})", flush=True)''',
        '''        save_to_drive(OUT / f"checkpoint_step{step}.pt")
        print(f"  saved intermediate checkpoint (step {step})", flush=True)''')
replace(c, '"loss": "Phase A pretrain (1500 steps, mask-only, pos_weight20) + Phase B joint (3000 steps, pos_weight20, mask_weight1.0, thresholded/detached decoder mask) (v4)"',
        '"loss": "v6: Phase A pretrain (2500 steps, mask-only, pos_weight20) + Phase B joint (3000 steps, pos_weight20, mask_weight1.0, thresholded/detached decoder mask)"')
replace(c, '"/content/checkpoint_v4.pt")', '"/content/checkpoint_v6.pt")')
replace(c, '(OUT / "training_curves.json").write_text(json.dumps(history))\nprint("checkpoint saved: /content/checkpoint_v4.pt")',
        '(OUT / "training_curves.json").write_text(json.dumps(history))\nsave_to_drive("/content/checkpoint_v6.pt")\nsave_to_drive(OUT / "training_curves.json")\nprint("checkpoint saved: /content/checkpoint_v6.pt")')

# --- NEW: Phase C cells (inserted before the eval markdown, old cell 18) --
# After the insert above, old cell 18 (eval md) is now index 19.
phase_c_md = md("""## 7. Phase C — decoder fine-tune (6000 steps, ~70 min on a T4)

Decoder-only fine-tune from the Phase B checkpoint (same recipe as v5, longer):
encoder + ConvGRU + detection frozen, decoder trains with L1 + 2*hole +
0.5*temp + 0.1*perceptual (VGG16 features, guarded — falls back to L1-only
if the weights can't download). Detection is frozen, so IoU stays where
Phase B left it; this phase targets PSNR (v5: 21.77, bar 25).
Checkpoints every 500 steps, each copied to Drive immediately.
""", "phase-c-md-v6")
phase_c_code = code('''# --- Phase C: decoder-only fine-tune (v6) --------------------------------
DECODER_PREFIXES = ("mask_in", "up1", "up2", "up3", "out_conv")
FT_CKPT = Path("/content/checkpoint_v6_ft.pt")

if "model" not in globals() or model is None:
    restore_from_drive("checkpoint_v6.pt", "/content")
    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load("/content/checkpoint_v6.pt", map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print("loaded Phase B checkpoint into a fresh model")

n_frozen = n_trainable = 0
for name, p in model.named_parameters():
    if name.split(".")[0] in DECODER_PREFIXES:
        p.requires_grad = True
        n_trainable += p.numel()
    else:
        p.requires_grad = False
        n_frozen += p.numel()
print(f"frozen (encoder + ConvGRU + detection): {n_frozen / 1e6:.2f}M params")
print(f"trainable (decoder only): {n_trainable / 1e6:.2f}M params")
assert n_trainable > 0, "No trainable decoder params — check DECODER_PREFIXES"

trainable = [p for p in model.parameters() if p.requires_grad]
opt_ft = torch.optim.AdamW(trainable, lr=FT_LR, weight_decay=1e-4)
sched_ft = torch.optim.lr_scheduler.OneCycleLR(
    opt_ft, max_lr=FT_LR, total_steps=FT_STEPS, pct_start=0.1)

# Skip / resume logic (same as v5, with Drive restore after a recycle).
ft_history = []
ft_start = 1
ft_done = False
ft_time = 0.0
restore_from_drive("checkpoint_v6_ft.pt", "/content")
restore_latest_from_drive("checkpoint_ft_step*.pt", OUT)
if FT_CKPT.exists():
    ck_ft = torch.load(FT_CKPT, map_location=DEVICE)
    if ck_ft.get("step", 0) >= FT_STEPS:
        model.load_state_dict(ck_ft["model"])
        ft_done = True
        print(f"Phase C already complete ({FT_CKPT}) — skipping to eval")
        curves = OUT / "training_curves_ft.json"
        if curves.exists():
            ft_history = json.loads(curves.read_text())
if not ft_done:
    ft_ckpts = sorted(OUT.glob("checkpoint_ft_step*.pt"))
    if ft_ckpts:
        latest = ft_ckpts[-1]
        print(f"resuming Phase C from {latest}")
        ck = torch.load(latest, map_location=DEVICE)
        model.load_state_dict(ck["model"])
        opt_ft.load_state_dict(ck["opt"])
        sched_ft.load_state_dict(ck["sched"])
        ft_start = ck["step"] + 1
        ft_history = ck.get("history", [])
        print(f"resumed at step {ft_start}")

if not ft_done:
    model.train()
    t0 = time.time()
    for step in range(ft_start, FT_STEPS + 1):
        batch = {k: v.to(DEVICE) for k, v in
                 make_batch(train_folders, bank, rng, BATCH_SIZE, CLIP_LEN, SIZE).items()}
        out = model.forward_clip(batch["watermarked"])
        loss, parts = decoder_losses(out, batch)
        opt_ft.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_ft.step()
        sched_ft.step()
        ft_history.append({"step": step, **{k: round(v, 4) for k, v in parts.items()}})
        if step % LOG_EVERY == 0:
            el = time.time() - t0
            done = step - ft_start + 1
            print(f"ft {step}/{FT_STEPS} total {parts['total']:.4f} "
                  f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "
                  f"perc {parts['perc']:.4f} mask_mean {parts['mask_mean']:.4f} "
                  f"mask_max {parts['mask_max']:.3f} "
                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
        if step % 100 == 0:
            (OUT / "training_curves_ft.json").write_text(json.dumps(ft_history))
        if step % SAMPLE_EVERY == 0:
            with torch.no_grad():
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = out[1][0, :, 0].detach().cpu().numpy()
            save_contact_sheet(wm, co, mk, OUT / "samples" / f"ft_step{step}.png")
        if step % 500 == 0:
            torch.save({"step": step, "model": model.state_dict(),
                        "opt": opt_ft.state_dict(), "sched": sched_ft.state_dict(),
                        "history": ft_history}, OUT / f"checkpoint_ft_step{step}.pt")
            save_to_drive(OUT / f"checkpoint_ft_step{step}.pt")
            print(f"  saved fine-tune checkpoint (step {step})", flush=True)
    ft_time = time.time() - t0
    print(f"Phase C done in {ft_time / 60:.1f} min")
    torch.save({"step": FT_STEPS, "model": model.state_dict(), "opt": opt_ft.state_dict(),
                "config": {"steps": FT_STEPS, "clip_len": CLIP_LEN, "size": SIZE,
                           "batch": BATCH_SIZE, "lr": FT_LR, "base": BASE,
                           "temp_channels": TEMP_CHANNELS, "seed": SEED,
                           "loss": "v6 Phase C decoder-only fine-tune from Phase B "
                                   "(6000 steps, lr 1e-4, frozen encoder/ConvGRU/detection, "
                                   "L1 + 2*hole + 0.5*temp + 0.1*VGG-perc, mask loss weight 0)"}},
               FT_CKPT)
    (OUT / "training_curves_ft.json").write_text(json.dumps(ft_history))
    save_to_drive(FT_CKPT)
    save_to_drive(OUT / "training_curves_ft.json")
    print(f"fine-tune checkpoint saved: {FT_CKPT}")
''', "phase-c-code-v6")
cells.insert(19, phase_c_md)
cells.insert(20, phase_c_code)

# --- Eval markdown renumber (old 18 -> now 21) ----------------------------
replace(cells[21], "## 7. FULL EVAL on 20 held-out clips",
        "## 8. FULL EVAL on 20 held-out clips")

# --- Eval code (old 19 -> now 22): Drive copies --------------------------
c = cells[22]
replace(c, '''(OUT / "eval_results.json").write_text(
    json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))''',
        '''(OUT / "eval_results.json").write_text(
    json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
save_to_drive(OUT / "eval_results.json")
for _p in sorted((OUT / "samples").glob("eval_*.png")):
    save_to_drive(_p)''')

# --- Demo markdown (old 20 -> now 23) ------------------------------------
replace(cells[23], "## 8. Before/after demo video",
        "## 9. Before/after demo video")
replace(cells[23], "`/content/demo_v4.mp4`", "`/content/demo_v6.mp4`")

# --- Demo code (old 21 -> now 24): v6 names + Drive copy -----------------
c = cells[24]
replace(c, 'imageio.mimsave("/content/demo_v4.mp4"',
        'imageio.mimsave("/content/demo_v6.mp4"')
replace(c, 'print(f"demo saved: /content/demo_v4.mp4 "',
        'save_to_drive("/content/demo_v6.mp4")\nprint(f"demo saved: /content/demo_v6.mp4 "')

# --- Summary markdown (old 22 -> now 25) ---------------------------------
replace(cells[25], "## 9. Results summary", "## 10. Results summary")

# --- Summary code (old 23 -> now 26) -------------------------------------
c = cells[26]
replace(c, 'print("VIDEO LOGO REMOVAL — v4 FULL EVAL RESULTS")',
        'print("VIDEO LOGO REMOVAL — v6 FULL EVAL RESULTS")')
replace(c, '''train_min = globals().get("train_time", 0) / 60''',
        '''train_min = globals().get("train_time", 0) / 60
ft_min = globals().get("ft_time", 0) / 60''')
replace(c, '''print(f"  Phase B time : {train_min:.1f} min | {STEPS} steps | {DEVICE}")''',
        '''print(f"  Phase B time : {train_min:.1f} min | {STEPS} steps | {DEVICE}")
print(f"  Phase C time : {ft_min:.1f} min | {FT_STEPS} steps (decoder fine-tune)")
print(f"  v5 baseline  : PSNR 21.77 | SSIM 0.741 | IoU 0.246 | F1 0.339")
print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")''')
replace(c, '''     "train_minutes": round(train_min, 1), "steps": STEPS,''',
        '''     "train_minutes": round(train_min, 1), "steps": STEPS,
     "ft_minutes": round(ft_min, 1), "ft_steps": FT_STEPS,
     "drive_folder": str(DRIVE_OUT),
     "drive_copy_failed": DRIVE_COPY_FAILED,
     "v5_baseline": {"psnr": 21.77, "ssim": 0.741, "mask_iou": 0.246,
                     "mask_f1": 0.339},''')
# results_summary.json write ends the cell; append the Drive copy.
s = src_of(c)
assert s.rstrip().endswith('indent=1))'), "summary cell ending changed"
set_src(c, s.rstrip() + '\nsave_to_drive(OUT / "results_summary.json")\n')

# --- Zip markdown (old 24 -> now 27) -------------------------------------
replace(cells[27], "## 10. Zip everything for download",
        "## 11. Zip everything + copy to Drive")

# --- Zip code (old 25 -> now 28) -----------------------------------------
set_src(cells[28], """%%bash
cd /content
rm -f bg_removal_v6_outputs.zip
zip -r -q bg_removal_v6_outputs.zip checkpoint_v6.pt checkpoint_v6_ft.pt checkpoint_pretrain.pt demo_v6.mp4 output/
ls -la bg_removal_v6_outputs.zip
cp bg_removal_v6_outputs.zip /content/drive/MyDrive/bg-removal-v6/
ls -la /content/drive/MyDrive/bg-removal-v6/bg_removal_v6_outputs.zip
unzip -l bg_removal_v6_outputs.zip | head -40
""")

# --- Done markdown (old 26 -> now 29) ------------------------------------
set_src(cells[29], """**Done.** `bg_removal_v6_outputs.zip` is in `/content` AND in Drive
(`MyDrive/bg-removal-v6/`) — every checkpoint, eval JSON, contact sheet and
the demo video are in that Drive folder too, so a runtime recycle can no
longer lose the run.
""")

assert len(cells) == 30, f"v6 notebook has {len(cells)} cells, expected 30"
DST.write_text(json.dumps(nb, indent=1))
print(f"wrote {DST} ({len(cells)} cells)")
