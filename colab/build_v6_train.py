#!/usr/bin/env python3
"""Build v6_train.py from v5_train.py.

v6 standalone fine-tune script (same recipe as the v6 notebook's Phase C,
for re-runs / the repo record): 6000 steps, VGG perceptual loss (guarded),
DRIVE-FIRST checkpointing (mount + assert first, every checkpoint copied
to Drive immediately, restore from Drive after a recycle).
"""
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/v5_train.py")
DST = Path("/home/hatch/workspace/bg-removal-colab/v6_train.py")

s = SRC.read_text()


def rep(old, new, expect=1):
    global s
    n = s.count(old)
    assert n == expect, f"replace failed: {n}x (expected {expect}x) {old[:80]!r}"
    s = s.replace(old, new)


# --- Docstring -----------------------------------------------------------
start = s.index('"""Video Logo Removal')
end = s.index('"""', start + 3) + 3
s = s[:start] + '''"""Video Logo Removal — v6 decoder-only fine-tune (Colab).

Standalone version of the v6 notebook's Phase C: trains ONLY the inpainting
decoder (6000 steps, lr 1e-4, L1 + 2*hole + 0.5*temp + 0.1*VGG-perceptual)
with encoder + ConvGRU + detection head frozen, starting from the v6
Phase B checkpoint /content/checkpoint_v6.pt. The v6 notebook already
includes this phase — this script is for re-runs and the repo record.

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v6) immediately after creation. Never only
/content — v4+v5 were lost that way.

Run in the SAME Colab runtime where the v6 Phase B finished:
    %run v6_train.py
or from a shell:  python v6_train.py

Outputs in /content AND Drive: checkpoint_v6_ft.pt, demo_v6.mp4, output/
(eval JSONs, contact sheets, curves) and bg_removal_v6_outputs.zip.
"""''' + s[end:]

# --- Config --------------------------------------------------------------
rep("STEPS = 4000            # v5: decoder-only fine-tune steps",
    "STEPS = 6000            # v6: decoder-only fine-tune steps (was 4000)")
rep('LR = 1e-4               # v5: lower LR — the decoder is already trained',
    'LR = 1e-4               # v6: lower LR — the decoder is already trained\n'
    'PERC_WEIGHT = 0.1         # v6 VGG perceptual term (0 if unavailable)')
rep('V4_CKPT = Path("/content/checkpoint_v4.pt")',
    'V6_CKPT = Path("/content/checkpoint_v6.pt")')
rep('V5_CKPT = Path("/content/checkpoint_v5.pt")',
    'V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")')
rep("import subprocess\nimport sys",
    "import shutil\nimport subprocess\nimport sys")
rep('''# v4 baseline (for the summary comparison):
V4_BASELINE = {"psnr": 19.27, "ssim": 0.712, "mask_iou": 0.302,
               "mask_f1": 0.392, "flicker": 0.0}''',
    '''# v5 baseline (for the summary comparison):
V5_BASELINE = {"psnr": 21.77, "ssim": 0.741, "mask_iou": 0.246,
               "mask_f1": 0.339, "flicker": 0.0}

# Drive backup (set by mount_drive() at the start of main()).
DRIVE_OUT = None
DRIVE_COPY_FAILED = []


def mount_drive():
    """Mount Google Drive FIRST and fail fast if it is not there.

    Standing rule: never train unmounted. Needs the phone tap (Yes +
    number) on the OAuth prompt.
    """
    global DRIVE_OUT
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive")
    assert root.exists(), (
        "DRIVE MOUNT FAILED: /content/drive/MyDrive does not exist. "
        "Approve the Google Drive OAuth prompt on the phone and re-run. "
        "Training NEVER starts without Drive.")
    DRIVE_OUT = root / "bg-removal-v6"
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    probe = DRIVE_OUT / ".mount_probe"
    probe.write_text("ok")
    assert probe.read_text() == "ok", "Drive folder is not writable!"
    probe.unlink()
    print(f"DRIVE_OK: checkpoints will save to {DRIVE_OUT}")


def save_to_drive(local_path):
    """Copy a file to the Drive folder (keeps the local copy for resume)."""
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
    return restore_from_drive(cands[-1].name, dest_dir)''')

# --- Perceptual loss + decoder_losses ------------------------------------
start = s.index("def decoder_losses(out, batch):")
end = s.index("def setup_data():")
s = s[:start] + '''# --- Perceptual loss (v6): VGG16 feature loss, guarded -------------------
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
    """v6 loss: L1 + 2*hole + 0.5*temp + 0.1*perc (if available), mask 0.

    Same terms/weights as v5 plus the VGG perceptual term. The detection
    head is frozen and the decoder's mask input is already thresholded +
    detached inside the model, so no mask gradient can flow anywhere.
    Mask mean/max are logged for monitoring only.
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    l1 = F.l1_loss(clean_out, clean)
    # Hole loss normalised by mask area (mean over masked pixels only).
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    perc = perc_loss(clean_out, clean)
    total = (l1 + 2.0 * hole) + 0.5 * temp + PERC_WEIGHT * perc
    return total, {"l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
                   "perc": perc.item(), "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}


''' + s[end:]

# --- setup_data docstring -------------------------------------------------
rep('"""Reuse /content/data if present (v4 already downloaded it); otherwise',
    '"""Reuse /content/data if present (v6 notebook already downloaded it); otherwise')

# --- zip_outputs ----------------------------------------------------------
rep('"""Zip the v5 deliverables for download (skips files that are missing)."""',
    '"""Zip the v6 deliverables for download + Drive (skips missing files)."""')
rep('zip_path = Path("/content/bg_removal_v5_outputs.zip")',
    'zip_path = Path("/content/bg_removal_v6_outputs.zip")')
rep("    files = [V5_CKPT, V4_CKPT, Path(\"/content/demo_v5.mp4\")]",
    "    files = [V6_FT_CKPT, V6_CKPT, Path(\"/content/demo_v6.mp4\")]")
rep('''    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")''',
    '''    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")
    save_to_drive(zip_path)''')

# --- main(): Drive mount first --------------------------------------------
rep('''def main():
    print("device:", DEVICE)

    # --- 1. Data (reuse /content/data from v4 if present) ---''',
    '''def main():
    print("device:", DEVICE)
    mount_drive()  # DRIVE-FIRST: fail fast if Drive is not mounted.

    # --- 1. Data (reuse /content/data from the v6 notebook if present) ---''')

# --- main(): checkpoint load ----------------------------------------------
rep('''    assert V4_CKPT.exists(), (
        f"FAIL FAST: {V4_CKPT} is missing — v5 must start from the v4 "
        f"checkpoint in the SAME Colab runtime where v4 finished. "
        f"Refusing to train from scratch.")''',
    '''    restore_from_drive("checkpoint_v6.pt", "/content")
    assert V6_CKPT.exists(), (
        f"FAIL FAST: {V6_CKPT} is missing — v6 fine-tune must start from "
        f"the v6 Phase B checkpoint in the SAME Colab runtime where Phase B "
        f"finished (or its Drive copy). Refusing to train from scratch.")''')
rep('''    ck = torch.load(V4_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print(f"loaded v4 checkpoint: {V4_CKPT} (step {ck.get('step')}, "
          f"v4 eval PSNR {V4_BASELINE['psnr']}, IoU {V4_BASELINE['mask_iou']})")''',
    '''    ck = torch.load(V6_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print(f"loaded v6 Phase B checkpoint: {V6_CKPT} (step {ck.get('step')}, "
          f"v5 baseline PSNR {V5_BASELINE['psnr']}, IoU {V5_BASELINE['mask_iou']})")''')

# --- main(): resume / checkpoints -----------------------------------------
rep("    if V5_CKPT.exists():\n        ck5 = torch.load(V5_CKPT, map_location=DEVICE)",
    "    restore_from_drive(\"checkpoint_v6_ft.pt\", \"/content\")\n"
    "    restore_latest_from_drive(\"checkpoint_ft_step*.pt\", OUT)\n"
    "    if V6_FT_CKPT.exists():\n        ck5 = torch.load(V6_FT_CKPT, map_location=DEVICE)")
rep('print(f"v5 checkpoint already complete ({V5_CKPT}) — skipping to eval")',
    'print(f"v6 fine-tune checkpoint already complete ({V6_FT_CKPT}) — skipping to eval")')
rep("training_curves_v5.json", "training_curves_ft.json", expect=3)
rep("checkpoint_v5_step", "checkpoint_ft_step", expect=2)
rep('''                        "history": history}, OUT / f"checkpoint_ft_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)''',
    '''                        "history": history}, OUT / f"checkpoint_ft_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_ft_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)''')
rep('''        print(f"v5 training done in {train_time / 60:.1f} min")''',
    '''        print(f"v6 fine-tune done in {train_time / 60:.1f} min")''')
rep('''                               "loss": "v5 decoder-only fine-tune from v4 (4000 steps, lr 1e-4, "
                                       "frozen encoder/ConvGRU/detection, L1 + 2*hole + 0.5*temp, "
                                       "mask loss weight 0)"}},
                   V5_CKPT)
        (OUT / "training_curves_ft.json").write_text(json.dumps(history))
        print(f"checkpoint saved: {V5_CKPT}")''',
    '''                               "loss": "v6 decoder-only fine-tune from Phase B (6000 steps, lr 1e-4, "
                                       "frozen encoder/ConvGRU/detection, L1 + 2*hole + 0.5*temp + 0.1*VGG-perc, "
                                       "mask loss weight 0)"}},
                   V6_FT_CKPT)
        (OUT / "training_curves_ft.json").write_text(json.dumps(history))
        save_to_drive(V6_FT_CKPT)
        save_to_drive(OUT / "training_curves_ft.json")
        print(f"checkpoint saved: {V6_FT_CKPT}")''')
# Log line: add perc to the step print.
rep('''            print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                      f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "''',
    '''            print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                      f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "
                      f"perc {parts['perc']:.4f} "''')
rep('''                save_contact_sheet(wm, co, mk, OUT / "samples" / f"v5_step{step}.png")''',
    '''                save_contact_sheet(wm, co, mk, OUT / "samples" / f"ft_step{step}.png")''')

# --- main(): eval / demo / summary ----------------------------------------
rep("    # --- 3. FULL EVAL on 20 held-out clips (same as v4) ---",
    "    # --- 3. FULL EVAL on 20 held-out clips (same as v6 notebook) ---")
rep('''    (OUT / "eval_results_v5.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))''',
    '''    (OUT / "eval_results_v6.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v6.json")
    for _p in sorted((OUT / "samples").glob("eval_*.png")):
        save_to_drive(_p)''')
rep('imageio.mimsave("/content/demo_v5.mp4", demo_frames, fps=8,',
    'imageio.mimsave("/content/demo_v6.mp4", demo_frames, fps=8,')
rep('''    print(f"demo saved: /content/demo_v5.mp4 "''',
    '''    save_to_drive("/content/demo_v6.mp4")
    print(f"demo saved: /content/demo_v6.mp4 "''')
rep('print("VIDEO LOGO REMOVAL — v5 DECODER FINE-TUNE RESULTS")',
    'print("VIDEO LOGO REMOVAL — v6 DECODER FINE-TUNE RESULTS")')
rep("[v4: {V4_BASELINE[", "[v5: {V5_BASELINE[", expect=5)
rep('"v4_baseline": V4_BASELINE,', '"v5_baseline": V5_BASELINE,')
rep('''    print(f"  v5 train time: {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")''',
    '''    print(f"  v6 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")''')
rep('''         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,''',
    '''         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,''')
rep('(OUT / "results_summary_v5.json").write_text(json.dumps(',
    '(OUT / "results_summary_v6.json").write_text(json.dumps(')
rep('''    # --- 6. Zip everything for download ---
    zip_outputs()
    print("Done. Download bg_removal_v5_outputs.zip from the Files panel.")''',
    '''    # --- 6. Zip everything (also copied to Drive) ---
    save_to_drive(OUT / "results_summary_v6.json")
    zip_outputs()
    print("Done. bg_removal_v6_outputs.zip is in /content AND in Drive "
          "(MyDrive/bg-removal-v6/).")''')

# Final sweep: no v4/v5 leftovers except historical mentions in comments.
assert "checkpoint_v4" not in s and "checkpoint_v5" not in s, "stale ckpt refs"
assert "demo_v5" not in s and "V4_CKPT" not in s and "V5_CKPT" not in s
assert "V4_BASELINE" not in s
DST.write_text(s)
print(f"wrote {DST} ({len(s.splitlines())} lines)")
