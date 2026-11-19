#!/usr/bin/env python3
"""Build v8_train.py from v7_train.py.

v8 = DETECTION-HEAD-ONLY fine-tune from the v7 final checkpoint
(checkpoint_v7.pt). v7 (PSNR 35.25, SSIM 0.979 on synthetic eval) FIXED
detection on Shutterstock comps (Fusine frac>0.5 0.0533, up 10x from v6)
and kept the rest of the image pixel-perfect — but on the dense
Dreamstime test (Lago Antorno 103752677) it removed only 0-20% of the
diagonal wordmark: the mask fired only 0.1-0.5 over the text strokes
(frac>0.5 just 3.35%), so the composite blended the watermarked input
back in. The SHARPENING test proved the decoder is NOT the bottleneck —
the raw generated frame has the wordmark GONE — so v8 retrains only the
detection head to fire STRONGLY on faint watermarks:

1. MASK-ONLY loss: BCE pos_weight 50 + Dice x2 + amplitude penalty
   mean((1-mask)^2) over GT-positive pixels (punishes hedged ~0.3
   predictions on real watermark pixels). No reconstruction loss — the
   decoder is frozen, and VGG16 is NOT loaded (saves the 528 MB
   download).
2. FAINT-HEAVY mix: 60% tiled faint watermarks (opacity 0.05-0.20,
   weighted to the faintest), 20% pasted logos, 20% CLEAN frames as
   hard negatives (mask target all zeros — v7's mask fired >0.5
   falsely in sky/texture).
3. Single-frame emphasis kept from v7: 70% 1-frame batches, 30%
   8-frame clips (half STATIC). 2500 steps, lr 5e-5.
4. DRIVE-FIRST (standing rule): folder MyDrive/bg-removal-v8/, every
   checkpoint + eval + demo copied to Drive immediately. Source
   checkpoint restored from Drive MyDrive/bg-removal-v7/.
5. EVAL: (a) synthetic held-out 20 clips, same bar (IoU > 0.3 AND
   PSNR > 25); (b) REAL-IMAGE acceptance: the 3 Shutterstock comps at
   256 AND 512 PLUS the dense Dreamstime image (Lago Antorno
   103752677) at 512. Acceptance bar: dense frac>0.5 >= 0.10
   (v7: 0.0335) AND the wordmark visually illegible.

Also fixes a metric artifact the new mix exposes: mask_iou_f1 now
returns (1.0, 1.0) when both prediction and target are empty (a clean
hard-negative clip with no false positives is perfect agreement, not
IoU 0).
"""
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/v7_train.py")
DST = Path("/home/hatch/workspace/bg-removal-colab/v8_train.py")

s = SRC.read_text()


def rep(old, new, expect=1):
    global s
    n = s.count(old)
    assert n == expect, f"replace failed: {n}x (expected {expect}x) {old[:80]!r}"
    s = s.replace(old, new)


# --- Docstring -----------------------------------------------------------
start = s.index('"""Video Logo Removal')
end = s.index('"""', start + 3) + 3
s = s[:start] + '''"""Video Logo Removal — v8 detection-head-only fine-tune from v7 (Colab).

Standalone version of the v8 notebook: fine-tunes the v7 final checkpoint
(checkpoint_v7.pt) for 2500 steps, lr 5e-5, training ONLY the detection
head (encoder + ConvGRU + decoder frozen). v7 (PSNR 35.25, SSIM 0.979 on
synthetic eval) FIXED detection on Shutterstock comps (Fusine frac>0.5
0.0533, up 10x from v6) and kept the rest of the image pixel-perfect —
but on the dense Dreamstime test (Lago Antorno 103752677) it removed
only 0-20% of the diagonal wordmark: the mask fired only 0.1-0.5 over
the text strokes (frac>0.5 just 3.35%), so the composite blended the
watermarked input back in. The SHARPENING test proved the decoder is
NOT the bottleneck — the raw generated frame has the wordmark GONE —
so v8 retrains only the detection head to fire STRONGLY on faint
watermarks:

1. MASK-ONLY loss: BCE pos_weight 50 + Dice x2 + amplitude penalty
   mean((1-mask)^2) over GT-positive pixels (punishes hedged ~0.3
   predictions on real watermark pixels). No reconstruction loss —
   the decoder is frozen, and VGG16 is NOT loaded (saves the 528 MB
   download).
2. FAINT-HEAVY mix: 60% tiled faint watermarks (opacity 0.05-0.20,
   weighted to the faintest), 20% pasted logos, 20% CLEAN frames as
   hard negatives (mask target all zeros — v7's mask fired >0.5
   falsely in sky/texture).
3. SINGLE-FRAME emphasis kept from v7: 70% 1-frame batches, 30%
   8-frame clips (half STATIC).

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v8) immediately after creation. Never only
/content — v4+v5 were lost that way. The v7 source checkpoint is
restored from Drive MyDrive/bg-removal-v7 if it is not local.

Run in a Colab runtime with a T4 GPU:
    %run v8_train.py
or from a shell:  python v8_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25);
(b) REAL-IMAGE acceptance test: the 3 Shutterstock comps at 256 and 512
PLUS the dense Dreamstime image (Lago Antorno 103752677) at 512, saved
to Drive bg-removal-v8/real-test/. Acceptance bar: dense frac>0.5 >= 0.10
(v7: 0.0335) AND the wordmark visually illegible in the compare image.

Outputs in /content AND Drive: checkpoint_v8.pt, demo_v8.mp4, output/
(eval JSONs, contact sheets, curves, real-test/) and
bg_removal_v8_outputs.zip.
"""''' + s[end:]

# --- Config --------------------------------------------------------------
rep("STEPS = 3000            # v7: fine-tune steps from v6",
    "STEPS = 2500            # v8: detection-head-only fine-tune steps from v7")
rep("LR = 1e-4               # v7: fine-tune LR",
    "LR = 5e-5               # v8: detection-head fine-tune LR")
rep('''V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")  # v7 SOURCE: v6 final
V7_CKPT = Path("/content/checkpoint_v7.pt")  # v7 OUTPUT''',
    '''V7_CKPT = Path("/content/checkpoint_v7.pt")  # v8 SOURCE: v7 final
V8_CKPT = Path("/content/checkpoint_v8.pt")  # v8 OUTPUT''')
rep('''# v7 trainable prefixes: detection head + decoder. Everything else
# (encoder stem/stages, downsamples, proj_in, ConvGRU, proj_out) is frozen.
TRAINABLE_PREFIXES = ("detect", "mask_in", "up1", "up2", "up3", "out_conv")''',
    '''# v8 trainable prefixes: detection head ONLY. Everything else (encoder
# stem/stages, downsamples, proj_in, ConvGRU, proj_out, decoder mask_in +
# up1/up2/up3 + out_conv) is frozen — the decoder already inpaints cleanly
# (sharpening test: the raw generated frame has the wordmark GONE).
TRAINABLE_PREFIXES = ("detect",)''')
rep('''# v6 baseline (for the summary comparison):
V6_BASELINE = {"psnr": 22.76, "ssim": 0.783, "mask_iou": 0.577,
               "mask_f1": 0.679, "flicker": 0.0}
# v6 real-image result (Fusine comp): mask frac>0.5 was 0.0053 — the
# acceptance test must beat this visibly on all 3 images.
V6_REAL_FRAC = 0.0053''',
    '''# v7 baseline (for the summary comparison):
V7_BASELINE = {"psnr": 35.25, "ssim": 0.979, "mask_iou": 0.232,
               "mask_f1": 0.320, "flicker": 0.0}
# v7 real-image results: Fusine frac>0.5 was 0.0533 at 256px; the dense
# Dreamstime image (Lago Antorno) was only 0.0335 at 512px — the v8
# acceptance bar is dense frac>0.5 >= 0.10 at 512px.
V7_REAL_FRAC = 0.0533
V7_DENSE_FRAC = 0.0335''')
rep('''    ("perth-night",
     "https://www.shutterstock.com/image-photo/perth-city-skyline-night-water-reflection-260nw-1156868212.jpg"),
]''',
    '''    ("perth-night",
     "https://www.shutterstock.com/image-photo/perth-city-skyline-night-water-reflection-260nw-1156868212.jpg"),
    # v8: the dense real test — one large diagonal "dreamstime" wordmark
    # across the frame (Dreamstime comp, photo ID 103752677). v7 removed
    # only 0-20% of it; the bar is frac>0.5 >= 0.10 at 512px.
    ("dense",
     "https://thumbs.dreamstime.com/b/aerial-view-lago-antorno-dolomites-lake-mountain-landscape-alps-peak-misurina-cortina-di-ampezzo-italy-reflected-103752677.jpg"),
]''')
rep('''DRIVE_OUT = None       # v7 folder: MyDrive/bg-removal-v7
DRIVE_V6 = None        # v6 folder: MyDrive/bg-removal-v6 (source checkpoint)''',
    '''DRIVE_OUT = None       # v8 folder: MyDrive/bg-removal-v8
DRIVE_V7 = None        # v7 folder: MyDrive/bg-removal-v7 (source checkpoint)''')

# --- mount_drive: v8 folder + v7 source folder ---------------------------
rep('''    global DRIVE_OUT, DRIVE_V6
    from google.colab import drive''',
    '''    global DRIVE_OUT, DRIVE_V7
    from google.colab import drive''')
rep('''    DRIVE_OUT = root / "bg-removal-v7"
    DRIVE_V6 = root / "bg-removal-v6"  # v6 source checkpoint lives here''',
    '''    DRIVE_OUT = root / "bg-removal-v8"
    DRIVE_V7 = root / "bg-removal-v7"  # v7 source checkpoint lives here''')

# --- restore_v6 -> restore_v7 --------------------------------------------
rep('''def restore_v6(name, dest_dir):
    """Copy the v6 source checkpoint from the v6 Drive folder."""
    src = DRIVE_V6 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v6)")
        return dest
    return None''',
    '''def restore_v7(name, dest_dir):
    """Copy the v7 source checkpoint from the v7 Drive folder."""
    src = DRIVE_V7 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v7)")
        return dest
    return None''')

# --- 2. FAINT-END tiled watermark opacity ---------------------------------
rep("    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.05..0.35,\n    font 12..28px at 256px frames.",
    "    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.05..0.20\n    (v8: faint end only, squared to weight the faintest), font 12..28px\n    at 256px frames.")
rep("    opacity = rng.uniform(0.05, 0.35)",
    "    opacity = 0.05 + 0.15 * rng.random() ** 2  # v8: 0.05-0.20, faint-weighted")

# --- 2b. v8 data mix: 60% tiled faint / 20% pasted / 20% clean -----------
rep('''def generate_clip(clean, bank, rng, static=False):
    # v7 mix: ~40% tiled faint watermark only, ~40% pasted logos only
    # (v6 behavior), ~20% both. Mask = union of watermark pixels
    # (alpha > 0.02) and logo mask. static=True forces pasted logos to
    # stay still (tiled watermarks are always static) — used with static
    # clips so detection must work from appearance alone.
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    mode = rng.random()
    if mode < 0.4:
        wm, m = overlay_tiled_watermark(wm, rng)
        mask = np.maximum(mask, m)
    elif mode < 0.8:
        for _ in range(1 if rng.random() < 0.7 else 2):
            wm, m = overlay_logo(wm, rng.choice(bank), rng, static=static)
            mask = np.maximum(mask, m)
    else:
        wm, m = overlay_tiled_watermark(wm, rng)
        mask = np.maximum(mask, m)
        wm, m = overlay_logo(wm, rng.choice(bank), rng, static=static)
        mask = np.maximum(mask, m)
    return wm, clean, (mask > 0.1).astype(np.float32)''',
    '''def generate_clip(clean, bank, rng, static=False):
    # v8 mix: 60% tiled FAINT watermark only, 20% pasted logos only, 20%
    # CLEAN frames as hard negatives (mask all zeros — v7's mask fired
    # >0.5 falsely in sky/texture, so the head must learn "no watermark
    # here"). No "both" case: the faint tiled watermark is the target the
    # detection head must learn. static=True forces pasted logos to stay
    # still (tiled watermarks are always static) — used with static clips
    # so detection must work from appearance alone.
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    mode = rng.random()
    if mode < 0.6:
        wm, m = overlay_tiled_watermark(wm, rng)
        mask = np.maximum(mask, m)
    elif mode < 0.8:
        for _ in range(1 if rng.random() < 0.7 else 2):
            wm, m = overlay_logo(wm, rng.choice(bank), rng, static=static)
            mask = np.maximum(mask, m)
    # else: clean hard negative — wm stays clean, mask stays all zeros.
    return wm, clean, (mask > 0.1).astype(np.float32)''')

# --- mask_iou_f1: empty/empty is perfect agreement (clean clips) ---------
rep('''def mask_iou_f1(pred, target, thresh=0.5):
    p = (pred > thresh).float()
    t = (target > 0.5).float()
    inter = (p * t).sum()
    iou = (inter / ((p + t) > 0).float().sum().clamp(min=1)).item()
    f1 = (2 * inter / (p.sum() + t.sum()).clamp(min=1)).item()
    return iou, f1''',
    '''def mask_iou_f1(pred, target, thresh=0.5):
    p = (pred > thresh).float()
    t = (target > 0.5).float()
    inter = (p * t).sum()
    union = ((p + t) > 0).float().sum()
    if union == 0:
        # v8: both empty — a clean hard-negative clip with no false
        # positives is perfect agreement, not IoU 0.
        return 1.0, 1.0
    iou = (inter / union).item()
    f1 = (2 * inter / (p.sum() + t.sum()).clamp(min=1)).item()
    return iou, f1''')

# --- 1. v8 mask-only loss weights -----------------------------------------
rep('''POS_WEIGHT = 20.0  # v4: back to v2's value — v3's 10.0 starved detection (IoU 0.047)
MASK_WEIGHT = 1.0  # v4: back to v2's value — v3's 0.5 halved the detection gradient''',
    '''POS_WEIGHT = 50.0  # v8: stronger than v7's 20 — faint watermark pixels must not be missed
DICE_WEIGHT = 2.0  # v8: Dice weight in the mask-only loss
AMP_WEIGHT = 1.0   # v8: amplitude-penalty weight (punishes hedged ~0.3 predictions)
MASK_WEIGHT = 1.0  # kept for compute_losses; v8_losses does not use it''')

# --- VGG perceptual: NOT loaded in v8 (no reconstruction loss) -----------
rep('''# --- Perceptual loss (v6): VGG16 feature loss, guarded -------------------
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
          f"-- fine-tune uses L1-only (v5 recipe)")''',
    '''# --- Perceptual loss: NOT used in v8 --------------------------------------
# v8 trains the detection head only (mask loss); the decoder is frozen, so
# no reconstruction loss runs and VGG16 is NOT loaded (saves the ~528 MB
# download). perc_loss() below still exists (returns 0) for the older
# loss functions, which v8 does not call.
PERC_NET = None''')

# --- 1b. v8_losses replaces v7_losses -------------------------------------
rep('''def v7_losses(out, batch):
    """v7 fine-tune losses: mask loss back ON (detection trains again) +
    v6 decoder terms (L1 + 2*hole + 0.5*temp + 0.1*perc).

    Losses run on the COMPOSITED output (forward returns it), so untouched
    areas contribute ~0 and the mask head gets gradient signal from
    reconstruction too (where the mask is wrongly 0, the watermarked pixels
    stay and the hole loss punishes it).
    """
    clean_out, mask_pred, _ = out
    clean, mask = batch["clean"], batch["mask"]
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    mask_loss = bce + dice
    l1 = F.l1_loss(clean_out, clean)
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    temp = (F.l1_loss(clean_out[:, 1:] - clean_out[:, :-1],
                      clean[:, 1:] - clean[:, :-1]) if clean_out.size(1) > 1
            else clean_out.sum() * 0.0)
    perc = perc_loss(clean_out, clean)
    total = MASK_WEIGHT * mask_loss + (l1 + 2.0 * hole) + 0.5 * temp + PERC_WEIGHT * perc
    return total, {"mask": mask_loss.item(), "l1": l1.item(),
                   "hole": hole.item(), "temp": temp.item(),
                   "perc": perc.item(), "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}''',
    '''def v8_losses(out, batch):
    """v8 detection-head-only losses: mask loss ONLY (the decoder is
    frozen, so no reconstruction loss). BCE pos_weight 50 + Dice x2 +
    amplitude penalty: mean((1-mask)^2) over GT-positive pixels, which
    punishes hedged ~0.3 predictions on real watermark pixels — v7's mask
    fired only 0.1-0.5 on faint real watermarks, so the composite blended
    the watermarked input back in. On clean hard-negative frames the
    amplitude penalty is 0 (mask.sum() == 0) and BCE pushes the mask to 0
    everywhere (Dice is ~constant on empty targets, so it carries no
    signal there — BCE does the work).
    """
    _, mask_pred, _ = out
    mask = batch["mask"]
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    amp = (((1 - mask_pred) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    total = bce + DICE_WEIGHT * dice + AMP_WEIGHT * amp
    return total, {"mask": total.item(), "bce": bce.item(),
                   "dice": dice.item(), "amp": amp.item(),
                   "total": total.item(),
                   "mask_mean": mask_pred.mean().item(),
                   "mask_max": mask_pred.max().item()}''')

# --- setup_data docstring: stale v6 reference ----------------------------
rep('''    """Reuse /content/data if present (v6 notebook already downloaded it); otherwise''',
    '''    """Reuse /content/data if present (an earlier run already downloaded it); otherwise''')

# --- zip_outputs: v8 names ------------------------------------------------
rep('''    """Zip the v7 deliverables for download + Drive (skips missing files)."""
    zip_path = Path("/content/bg_removal_v7_outputs.zip")''',
    '''    """Zip the v8 deliverables for download + Drive (skips missing files)."""
    zip_path = Path("/content/bg_removal_v8_outputs.zip")''')
rep('''    files = [V7_CKPT, Path("/content/demo_v7.mp4")]''',
    '''    files = [V8_CKPT, Path("/content/demo_v8.mp4")]''')

# --- 5. real_image_eval docstring: 4 images, dense is the key one --------
rep('''    """Acceptance test: run the model on 3 REAL watermarked Shutterstock
    comps (no ground truth — judged by mask coverage + the compare images).
    v6 scored mask frac>0.5 = 0.53% on Fusine (essentially undetected) and
    blurred the whole frame; v7 must do visibly better. Saves
    input/output/mask/compare per image per size to output/real-test/ AND
    Drive bg-removal-v7/real-test/."""''',
    '''    """Acceptance test: run the model on REAL watermarked comps (no
    ground truth — judged by mask coverage + the compare images): the 3
    Shutterstock comps PLUS the dense Dreamstime image (Lago Antorno
    103752677), the key test — v7 removed only 0-20% of its diagonal
    wordmark (frac>0.5 0.0335 at 512px). Bar: dense frac>0.5 >= 0.10 at
    512px AND the wordmark visually illegible. Saves input/output/mask/
    compare per image per size to output/real-test/ AND Drive
    bg-removal-v8/real-test/."""''')

# --- main() head comment: stale v6 reference ------------------------------
rep("    # --- 1. Data (reuse /content/data from the v6 notebook if present) ---",
    "    # --- 1. Data (reuse /content/data from an earlier run if present) ---")

# --- main() tail: v8 fine-tune + eval + demo + summary -------------------
# Replace everything from the v7 checkpoint-load marker to the end of
# main() (data prep above it is unchanged).
marker = "    # --- Load v6 final checkpoint + freeze encoder/GRU"
start = s.index(marker)
end = s.index("\n\nif __name__ == \"__main__\":")
new_tail = '''    # --- Load v7 final checkpoint + freeze everything but the head ------
    restore_v7("checkpoint_v7.pt", "/content")
    assert V7_CKPT.exists(), (
        f"FAIL FAST: {V7_CKPT} is missing — v8 fine-tunes from the v7 "
        f"final checkpoint. It must be in /content or in Drive "
        f"MyDrive/bg-removal-v7/. Refusing to train from scratch.")
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU — 2500 steps on CPU will take many hours. "
              "Run this in a Colab runtime with a T4 instead.")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(V7_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print(f"loaded v7 final checkpoint: {V7_CKPT} (step {ck.get('step')}, "
          f"v7 PSNR {V7_BASELINE['psnr']}, IoU {V7_BASELINE['mask_iou']})")

    n_frozen = n_trainable = 0
    for name, p in model.named_parameters():
        if name.split(".")[0] in TRAINABLE_PREFIXES:
            p.requires_grad = True
            n_trainable += p.numel()
        else:
            p.requires_grad = False
            n_frozen += p.numel()
    print(f"frozen (encoder + ConvGRU + decoder): {n_frozen / 1e6:.2f}M params")
    print(f"trainable (detection head only): {n_trainable / 1e6:.2f}M params")
    assert n_trainable > 0, "No trainable params — check TRAINABLE_PREFIXES"

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                                pct_start=0.1)

    # Skip / resume logic (same pattern as v7, with Drive restore).
    history = []
    start_step = 1
    train_done = False
    train_time = 0.0
    restore_from_drive("checkpoint_v8.pt", "/content")
    restore_latest_from_drive("checkpoint_v8_step*.pt", OUT)
    if V8_CKPT.exists():
        ck8 = torch.load(V8_CKPT, map_location=DEVICE)
        if ck8.get("step", 0) >= STEPS:
            model.load_state_dict(ck8["model"])
            train_done = True
            print(f"v8 fine-tune checkpoint already complete ({V8_CKPT}) — skipping to eval")
            curves = OUT / "training_curves_v8.json"
            if curves.exists():
                history = json.loads(curves.read_text())
    if not train_done:
        ckpts = sorted(OUT.glob("checkpoint_v8_step*.pt"))
        if ckpts:
            latest = ckpts[-1]
            print(f"resuming from {latest}")
            ck = torch.load(latest, map_location=DEVICE)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start_step = ck["step"] + 1
            history = ck.get("history", [])
            print(f"resumed at step {start_step}")

    if not train_done:
        model.train()
        t0 = time.time()
        for step in range(start_step, STEPS + 1):
            # v8 single-frame training (kept from v7): 70% of batches are
            # 1-frame clips (still images, hidden=None); 30% are 8-frame
            # clips, half of which are STATIC (one frame repeated 8x,
            # logo still) so detection cannot lean on motion.
            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN
            static = clip_len == CLIP_LEN and rng.random() < 0.5
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,
                                static=static).items()}
            out = model.forward_clip(batch["watermarked"])
            loss, parts = v8_losses(out, batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            history.append({"step": step, "clip_len": clip_len, "static": static,
                            **{k: round(v, 4) for k, v in parts.items()}})
            if step % LOG_EVERY == 0:
                el = time.time() - t0
                done = step - start_step + 1
                print(f"step {step}/{STEPS} total {parts['total']:.4f} "
                      f"mask {parts['mask']:.4f} bce {parts['bce']:.4f} dice {parts['dice']:.4f} "
                      f"amp {parts['amp']:.4f} "
                      f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
            if step % 100 == 0:
                (OUT / "training_curves_v8.json").write_text(json.dumps(history))
            if step % SAMPLE_EVERY == 0:
                with torch.no_grad():
                    wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    mk = out[1][0, :, 0].detach().cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"v8_step{step}.png")
            if step % 500 == 0:
                torch.save({"step": step, "model": model.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history}, OUT / f"checkpoint_v8_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_v8_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)

        train_time = time.time() - t0
        print(f"v8 fine-tune done in {train_time / 60:.1f} min")
        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                    "config": {"steps": STEPS, "clip_len": "1 (70%) or 8 (30%, half static)",
                               "size": SIZE, "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                               "temp_channels": TEMP_CHANNELS, "seed": SEED,
                               "loss": "v8 detection-head-only fine-tune from v7 (2500 steps, "
                                       "lr 5e-5, frozen encoder/ConvGRU/decoder, mask-only "
                                       "loss: BCE pos_weight 50 + Dice x2 + amplitude "
                                       "penalty x1, faint-heavy mix 60% tiled (0.05-0.20) / "
                                       "20% pasted / 20% clean hard negatives)"}},
                   V8_CKPT)
        (OUT / "training_curves_v8.json").write_text(json.dumps(history))
        save_to_drive(V8_CKPT)
        save_to_drive(OUT / "training_curves_v8.json")
        print(f"checkpoint saved: {V8_CKPT}")

    # --- FULL EVAL (a): synthetic held-out clips (same as v7) ---
    model.eval()
    eval_rng = random.Random(999)
    psnrs, ssims, ious, f1s, ious03, f1s03, flicks = [], [], [], [], [], [], []
    per_clip = []
    with torch.no_grad():
        for i in range(EVAL_CLIPS):
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(eval_folders, bank, eval_rng, 1, CLIP_LEN, SIZE).items()}
            clean_out, mask_pred, _ = model.forward_clip(batch["watermarked"])
            b, t, c, h, w = clean_out.shape
            out_f = clean_out.reshape(b * t, c, h, w)
            clean_f = batch["clean"].reshape(b * t, c, h, w)
            p = psnr(out_f, clean_f)
            s = ssim(out_f, clean_f)
            iou, f1 = mask_iou_f1(mask_pred, batch["mask"])
            iou3, f13 = mask_iou_f1(mask_pred, batch["mask"], thresh=0.3)
            fl = flicker(clean_out, batch["clean"])
            psnrs.append(p)
            ssims.append(s)
            ious.append(iou)
            f1s.append(f1)
            ious03.append(iou3)
            f1s03.append(f13)
            flicks.append(fl)
            per_clip.append({"clip": i, "psnr": round(p, 2), "ssim": round(s, 3),
                             "mask_iou": round(iou, 3), "mask_f1": round(f1, 3),
                             "flicker": round(fl, 4)})
            print(f"clip {i:2d}: PSNR {p:6.2f}  SSIM {s:.3f}  IoU {iou:.3f}  "
                  f"F1 {f1:.3f}  flicker {fl:.4f}", flush=True)
            if i < 5:
                wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                mk = mask_pred[0, :, 0].cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"eval_{i}.png")

    eval_metrics = {"psnr": round(float(np.mean(psnrs)), 2),
                    "ssim": round(float(np.mean(ssims)), 3),
                    "mask_iou": round(float(np.mean(ious)), 3),
                    "mask_f1": round(float(np.mean(f1s)), 3),
                    "mask_iou_03": round(float(np.mean(ious03)), 3),
                    "mask_f1_03": round(float(np.mean(f1s03)), 3),
                    "flicker": round(float(np.mean(flicks)), 4)}
    print(f"\\nEVAL MEAN ({EVAL_CLIPS} held-out clips): {eval_metrics}")
    (OUT / "eval_results_v8.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v8.json")
    for _p in sorted((OUT / "samples").glob("eval_*.png")):
        save_to_drive(_p)

    # --- FULL EVAL (b): REAL-IMAGE acceptance test ---
    real_results = real_image_eval(model)

    # --- Before/after demo video ---

    try:
        import imageio
    except ImportError:
        print("imageio missing — installing ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "imageio", "imageio-ffmpeg"], check=True)
        import imageio

    demo_rng = random.Random(4242)
    demo_frames = []
    with torch.no_grad():
        for i in range(3):
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(eval_folders, bank, demo_rng, 1, 16, SIZE).items()}
            clean_out, mask_pred, _ = model.forward_clip(batch["watermarked"])
            wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            co = (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            for t in range(16):
                left = Image.fromarray(wm[t])
                right = Image.fromarray(co[t])
                d1 = ImageDraw.Draw(left)
                d1.rectangle([0, 0, 118, 20], fill=(0, 0, 0))
                d1.text((6, 4), "WATERMARKED", fill=(255, 255, 0))
                d2 = ImageDraw.Draw(right)
                d2.rectangle([0, 0, 86, 20], fill=(0, 0, 0))
                d2.text((6, 4), "CLEANED", fill=(0, 255, 0))
                demo_frames.append(np.concatenate([np.array(left), np.array(right)], axis=1))

    imageio.mimsave("/content/demo_v8.mp4", demo_frames, fps=8,
                    codec="libx264", quality=8)
    save_to_drive("/content/demo_v8.mp4")
    print(f"demo saved: /content/demo_v8.mp4 "
          f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")

    # --- Results summary — PASS / FAIL against the bar ---

    bar_iou, bar_psnr = 0.3, 25.0
    passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
    # Real-image acceptance (soft bar): the detector must fire on all 3
    # Shutterstock comps at 256px — v7 managed frac>0.5 = 5.33% on Fusine.
    # The DENSE test is the key one: v7 removed only 0-20% of the
    # Dreamstime wordmark (frac>0.5 0.0335 at 512px); the bar is >= 0.10
    # at 512px AND the wordmark visually illegible in the compare image
    # (human judgement — the script can only check the number).
    shutter_names = [n for n in real_results if n != "dense"]
    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
                  for n in shutter_names)
    dense_frac512 = real_results["dense"]["sizes"]["512"]["frac_gt_0.5"]
    dense_ok = dense_frac512 >= 0.10
    train_min = train_time / 60
    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v8 DETECTION-HEAD FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v7: {V7_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v7: {V7_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v7: {V7_BASELINE['mask_iou']}]")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v7: {V7_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v7: {V7_BASELINE['flicker']}]")
    print(f"  v8 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
    print("-" * 56)
    print("  REAL-IMAGE ACCEPTANCE (frac>0.5; v7 Fusine 256px was 0.0533, dense 512px 0.0335):")
    for n in real_results:
        f256 = real_results[n]["sizes"]["256"]["frac_gt_0.5"]
        f512 = real_results[n]["sizes"]["512"]["frac_gt_0.5"]
        print(f"    {n:12s} 256px: {f256:.4f}   512px: {f512:.4f}")
    print(f"  SHUTTERSTOCK: {'ACCEPTED (>= 2% on all 3 images)' if real_ok else 'NOT ACCEPTED — check the compare images in Drive'}")
    print(f"  DENSE (Dreamstime Lago Antorno @512): frac>0.5 = {dense_frac512:.4f} (bar >= 0.10) — "
          f"{'ACCEPTED' if dense_ok else 'NOT ACCEPTED'}; wordmark illegibility is a human check")
    print("-" * 56)
    print("  RESULT: " + ("PASS — both bars cleared"
                          if passed else "FAIL — bar not met (see numbers above)"))
    print("=" * 56)
    (OUT / "results_summary_v8.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v7_baseline": V7_BASELINE,
         "real_image_eval": real_results, "real_accepted": real_ok,
         "dense_accepted": dense_ok, "dense_frac_512": dense_frac512,
         "dense_bar": 0.10,
         "v7_real_frac": V7_REAL_FRAC, "v7_dense_frac": V7_DENSE_FRAC,
         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
        indent=1))

    # --- Zip everything (also copied to Drive) ---
    save_to_drive(OUT / "results_summary_v8.json")
    zip_outputs()
    print("Done. bg_removal_v8_outputs.zip is in /content AND in Drive "
          "(MyDrive/bg-removal-v8/).")
'''
s = s[:start] + new_tail + s[end:]

DST.write_text(s)
print(f"wrote {DST} ({len(s.splitlines())} lines)")
