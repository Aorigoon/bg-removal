#!/usr/bin/env python3
"""Build v7_train.py from v6_train.py.

v7 = fine-tune from the v6 final checkpoint (checkpoint_v6_ft.pt),
IMAGE-focused. v6 (PSNR 22.76, IoU 0.577 on synthetic eval) FAILED on a
real Shutterstock image: the faint diagonal tiled watermark was
essentially not detected (mask 0.53% of pixels) and the decoder blurred
the whole frame. v7 fixes both causes:

1. COMPOSITING in VideoLogoRemoval.forward: the returned frame is
   input*(1-mask_soft) + generated*mask_soft (raw sigmoid mask, NOT
   thresholded), so untouched areas stay pixel-perfect. The decoder's
   thresholded-mask input is unchanged. Losses run on the composited
   output.
2. TILED FAINT WATERMARK augmentation: make_tiled_watermark() draws a
   diagonal repeated-text layer (Shutterstock-style comp), opacity
   0.05-0.35, rotation -30..-45 deg. generate_clip mix: ~40% tiled only,
   ~40% pasted logos only, ~20% both. Mask = union (alpha > 0.02).
3. SINGLE-FRAME training (THE critical fix — diagnostic 19 Nov: v6's
   detector barely fires on a single still frame at all, even on a strong
   opaque logo, because detection leans on ConvGRU temporal memory):
   clip_len randomized per batch, 70% clip_len 1 (still images,
   hidden=None) and 30% clip_len 8. Plus STATIC clips: half of the
   8-frame batches repeat one frame 8x with a static logo, so detection
   must work from appearance alone, not motion.
4. Fine-tune from v6: load checkpoint_v6_ft.pt (from Drive bg-removal-v6
   if not local). Freeze encoder stem/stages + GRU; train detection head
   + decoder. 3000 steps, lr 1e-4. Losses: v6 Phase C terms PLUS mask
   loss back ON (BCE pos_weight 20 + Dice, weight 1.0).
5. DRIVE-FIRST (standing rule): mount first, fail fast, folder
   MyDrive/bg-removal-v7/, every checkpoint + eval + demo copied to
   Drive immediately.
6. EVAL: (a) synthetic held-out 20 clips, same bar (IoU > 0.3 AND
   PSNR > 25); (b) REAL-IMAGE acceptance test on 3 real watermarked
   Shutterstock comps at 256 AND 512, saved to Drive
   bg-removal-v7/real-test/.

Also fixes a latent v6 bug: load_logodet_crops uses ET but v6_train.py
never imported xml.etree.ElementTree (the function was never called, so
it never fired — the notebook imports ET, the script did not).
"""
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/v6_train.py")
DST = Path("/home/hatch/workspace/bg-removal-colab/v7_train.py")

s = SRC.read_text()


def rep(old, new, expect=1):
    global s
    n = s.count(old)
    assert n == expect, f"replace failed: {n}x (expected {expect}x) {old[:80]!r}"
    s = s.replace(old, new)


# --- Docstring -----------------------------------------------------------
start = s.index('"""Video Logo Removal')
end = s.index('"""', start + 3) + 3
s = s[:start] + '''"""Video Logo Removal — v7 fine-tune from v6 (Colab), IMAGE-focused.

Standalone version of the v7 notebook: fine-tunes the v6 final checkpoint
(checkpoint_v6_ft.pt) for 3000 steps, lr 1e-4, training the detection head
+ decoder with the encoder + ConvGRU frozen. v6 (PSNR 22.76, IoU 0.577 on
synthetic eval) FAILED on a real Shutterstock image — the faint diagonal
tiled watermark was essentially not detected (mask 0.53% of pixels) and
the decoder blurred the whole frame. v7 fixes both causes:

1. COMPOSITING: forward() returns input*(1-mask_soft) + generated*mask_soft
   (raw sigmoid mask), so untouched areas stay pixel-perfect.
2. TILED FAINT WATERMARK augmentation (Shutterstock-style): diagonal
   repeated text, opacity 0.05-0.35; generate_clip mix ~40% tiled only,
   ~40% pasted logos, ~20% both.
3. SINGLE-FRAME training (THE critical fix — diagnostic 19 Nov: v6's
   detector barely fires on a single still frame at all, even on a strong
   opaque logo, because detection leans on ConvGRU temporal memory):
   clip_len randomized per batch, 70% 1-frame (still images, hidden=None)
   and 30% 8-frame clips. Plus STATIC clips: half of the 8-frame batches
   repeat one frame 8x with a static logo, so detection must work from
   appearance alone, not motion.
4. Mask loss back ON (BCE pos_weight 20 + Dice, weight 1.0) + v6 decoder
   terms (L1 + 2*hole + 0.5*temp + 0.1*VGG-perc).

DRIVE-FIRST (standing rule): the script mounts Google Drive FIRST and
fails fast if the mount is not there; every checkpoint is copied to
Drive (MyDrive/bg-removal-v7) immediately after creation. Never only
/content — v4+v5 were lost that way. The v6 source checkpoint is
restored from Drive MyDrive/bg-removal-v6 if it is not local.

Run in a Colab runtime with a T4 GPU:
    %run v7_train.py
or from a shell:  python v7_train.py

Eval: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND PSNR > 25);
(b) REAL-IMAGE acceptance test on 3 real watermarked Shutterstock comps
at 256 and 512, saved to Drive bg-removal-v7/real-test/.

Outputs in /content AND Drive: checkpoint_v7.pt, demo_v7.mp4, output/
(eval JSONs, contact sheets, curves, real-test/) and
bg_removal_v7_outputs.zip.
"""''' + s[end:]

# --- Imports: fix latent ET bug + urllib for the real-image eval ---------
rep("import subprocess\nimport sys\nimport time\nimport zipfile",
    "import subprocess\nimport sys\nimport time\nimport urllib.request\n"
    "import xml.etree.ElementTree as ET\nimport zipfile")

# --- Config --------------------------------------------------------------
rep("STEPS = 6000            # v6: decoder-only fine-tune steps (was 4000)",
    "STEPS = 3000            # v7: fine-tune steps from v6")
rep("LR = 1e-4               # v6: lower LR — the decoder is already trained",
    "LR = 1e-4               # v7: fine-tune LR")
rep('''V6_CKPT = Path("/content/checkpoint_v6.pt")
V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")''',
    '''V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")  # v7 SOURCE: v6 final
V7_CKPT = Path("/content/checkpoint_v7.pt")  # v7 OUTPUT''')
rep('''# Decoder module prefixes (same set Phase A froze as "the decoder"):
# mask_in + up1/up2/up3 + out_conv. Everything else is frozen in v5.
DECODER_PREFIXES = ("mask_in", "up1", "up2", "up3", "out_conv")''',
    '''# v7 trainable prefixes: detection head + decoder. Everything else
# (encoder stem/stages, downsamples, proj_in, ConvGRU, proj_out) is frozen.
TRAINABLE_PREFIXES = ("detect", "mask_in", "up1", "up2", "up3", "out_conv")''')
rep('''# v5 baseline (for the summary comparison):
V5_BASELINE = {"psnr": 21.77, "ssim": 0.741, "mask_iou": 0.246,
               "mask_f1": 0.339, "flicker": 0.0}''',
    '''# v6 baseline (for the summary comparison):
V6_BASELINE = {"psnr": 22.76, "ssim": 0.783, "mask_iou": 0.577,
               "mask_f1": 0.679, "flicker": 0.0}
# v6 real-image result (Fusine comp): mask frac>0.5 was 0.0053 — the
# acceptance test must beat this visibly on all 3 images.
V6_REAL_FRAC = 0.0053

# Real-image acceptance test: 3 genuine watermarked Shutterstock comps
# (260nw preview size; the slug in the URL is ignored by the server, only
# the photo ID matters — all three verified downloadable, 19 Nov 2026).
REAL_IMAGES = [
    ("fusine",
     "https://www.shutterstock.com/image-photo/lake-fusine-lago-superiore-di-260nw-2743357853.jpg"),
    ("chicago",
     "https://www.shutterstock.com/image-photo/chicago-skyline-skyscrapers-viewed-lincoln-park-260nw-92169874.jpg"),
    ("perth-night",
     "https://www.shutterstock.com/image-photo/perth-city-skyline-night-water-reflection-260nw-1156868212.jpg"),
]
REAL_SIZES = (256, 512)
REAL_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}''')
rep('''# Drive backup (set by mount_drive() at the start of main()).
DRIVE_OUT = None
DRIVE_COPY_FAILED = []''',
    '''# Drive backup (set by mount_drive() at the start of main()).
DRIVE_OUT = None       # v7 folder: MyDrive/bg-removal-v7
DRIVE_V6 = None        # v6 folder: MyDrive/bg-removal-v6 (source checkpoint)
DRIVE_COPY_FAILED = []''')

# --- mount_drive: v7 folder + v6 source folder ---------------------------
rep('''    global DRIVE_OUT
    from google.colab import drive''',
    '''    global DRIVE_OUT, DRIVE_V6
    from google.colab import drive''')
rep('''    DRIVE_OUT = root / "bg-removal-v6"''',
    '''    DRIVE_OUT = root / "bg-removal-v7"
    DRIVE_V6 = root / "bg-removal-v6"  # v6 source checkpoint lives here''')

# --- New Drive helpers (after restore_latest_from_drive) -----------------
rep('''def restore_latest_from_drive(pattern, dest_dir):
    """Copy the latest matching checkpoint back from Drive (resume)."""
    cands = sorted(DRIVE_OUT.glob(pattern))
    if not cands:
        return None
    return restore_from_drive(cands[-1].name, dest_dir)''',
    '''def restore_latest_from_drive(pattern, dest_dir):
    """Copy the latest matching checkpoint back from Drive (resume)."""
    cands = sorted(DRIVE_OUT.glob(pattern))
    if not cands:
        return None
    return restore_from_drive(cands[-1].name, dest_dir)


def restore_v6(name, dest_dir):
    """Copy the v6 source checkpoint from the v6 Drive folder."""
    src = DRIVE_V6 / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from Drive (bg-removal-v6)")
        return dest
    return None


def save_to_drive_sub(local_path, subdir):
    """Copy a file into a SUBFOLDER of the Drive folder (e.g. real-test/)."""
    src = Path(local_path)
    if not src.exists():
        print(f"  WARNING: save_to_drive_sub skipped, missing file: {src}")
        return False
    dest_dir = DRIVE_OUT / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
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
                DRIVE_COPY_FAILED.append(f"{subdir}/{src.name}")
                return False''')

# --- 1. COMPOSITING in VideoLogoRemoval.forward --------------------------
rep('''        x = self.mask_in(torch.cat([f4t, mb], dim=1))
        x = self.up1(x, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.out_conv(x)), mask, temp''',
    '''        x = self.mask_in(torch.cat([f4t, mb], dim=1))
        x = self.up1(x, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        generated = torch.sigmoid(self.out_conv(x))
        # v7 COMPOSITING: keep the input pixel-perfect where the mask is ~0
        # (v6 regenerated the whole frame and blurred untouched areas).
        # mask here is the RAW sigmoid mask (soft, not thresholded) so the
        # blend is smooth and gradients flow into the detection head.
        composited = frame * (1 - mask) + generated * mask
        return composited, mask, temp''')

# --- 2. TILED FAINT WATERMARK augmentation -------------------------------
rep('''BUG_TEXTS = ["TV", "HD", "4K", "24", "NEWS", "LIVE", "PRO", "MAX"]''',
    '''BUG_TEXTS = ["TV", "HD", "4K", "24", "NEWS", "LIVE", "PRO", "MAX"]
# v7: words for the tiled faint watermark (Shutterstock-style comps use the
# agency name tiled diagonally; generic words keep the model general).
TILED_TEXTS = ["SHUTTERSTOCK", "SHUTTER", "STOCK", "PREVIEW", "SAMPLE",
               "WATERMARK", "DREAMSTIME", "GETTY", "ISTOCK", "ALAMY",
               "123RF", "DEPOSITPHOTOS", "PROOF", "NOT FOR SALE",
               "LICENCED", "DEMO", "DRAFT", "© 2026"]''')

rep('''def generate_clip(clean, bank, rng):
    wm = clean.copy()
    mask = np.zeros(clean.shape[:1] + clean.shape[1:3], dtype=np.float32)
    for _ in range(1 if rng.random() < 0.7 else 2):
        wm, m = overlay_logo(wm, rng.choice(bank), rng)
        mask = np.maximum(mask, m)
    return wm, clean, (mask > 0.1).astype(np.float32)''',
    '''def make_tiled_watermark(rng, w, h):
    """Diagonal repeated-text watermark layer (Shutterstock-style comp).

    Returns (layer_rgba, alpha_mask): layer is an RGBA image with the
    repeated text tiled across the full frame, alpha_mask is float32 in
    [0, 1] (the text alpha). Text rotated -30..-45 deg, opacity 0.05..0.35,
    font 12..28px at 256px frames.
    """
    text = rng.choice(TILED_TEXTS)
    if rng.random() < 0.3:
        text += rng.choice([" ©", " ™", " .COM", ""])
    angle = rng.uniform(-45, -30)
    opacity = rng.uniform(0.05, 0.35)
    font_size = max(8, int(rng.randint(12, 28) * w / 256))
    color = rng.choice([(255, 255, 255), (255, 255, 255), (0, 0, 0),
                        (220, 220, 220), (255, 255, 255)])
    font = _font(font_size)
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    sprite = Image.new("RGBA", (tw + 8, th + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(sprite)
    d.text((4 - bbox[0], 4 - bbox[1]), text, font=font,
           fill=_rgba(color, int(255 * opacity)))
    sprite = sprite.rotate(angle, expand=True, resample=Image.BICUBIC)
    # Rotation resampling softens thin strokes and can halve the peak
    # alpha — renormalize so the EFFECTIVE opacity matches the sampled
    # value (otherwise the faintest samples would be invisible and their
    # masks nearly empty).
    _sp = np.array(sprite)
    _a = _sp[..., 3].astype(np.float32)
    _mx = _a.max()
    if _mx > 0:
        _sp[..., 3] = (_a * (255 * opacity / _mx)).clip(0, 255).astype(np.uint8)
        sprite = Image.fromarray(_sp, "RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gap_x = rng.randint(20, 80)
    gap_y = rng.randint(30, 90)
    step_x = sprite.width + gap_x
    step_y = sprite.height + gap_y
    off_x = rng.randint(-step_x, 0)
    off_y = rng.randint(-step_y, 0)
    for y in range(off_y, h, step_y):
        for x in range(off_x, w, step_x):
            # alpha_composite (NOT paste with the sprite as mask — paste
            # applies the mask alpha a second time and squares it, so a
            # 0.13-opacity watermark would land at ~0.016).
            layer.alpha_composite(sprite, (x, y))
    alpha = np.array(layer.split()[3], dtype=np.float32) / 255.0
    return layer, alpha


def overlay_tiled_watermark(frames, rng):
    """Apply ONE static tiled watermark to every frame of a clip (real
    watermarks do not move). Returns (watermarked_frames, mask) — mask is
    1.0 where the watermark alpha > 0.02, else 0.0."""
    n, fh, fw, _ = frames.shape
    layer, alpha = make_tiled_watermark(rng, fw, fh)
    rgb = np.array(layer.convert("RGB"), dtype=np.float32)
    a = alpha[..., None]
    wm = (frames.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)
    mask = np.repeat((alpha > 0.02).astype(np.float32)[None], n, axis=0)
    return wm, mask


def generate_clip(clean, bank, rng, static=False):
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
    return wm, clean, (mask > 0.1).astype(np.float32)''')

# --- 4. v7 losses: mask loss back ON + v6 decoder terms ------------------
rep('''def setup_data():''',
    '''def v7_losses(out, batch):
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
                   "mask_max": mask_pred.max().item()}


def setup_data():''')

# --- zip_outputs: v7 names ------------------------------------------------
rep('''def zip_outputs():
    """Zip the v6 deliverables for download + Drive (skips missing files)."""
    zip_path = Path("/content/bg_removal_v6_outputs.zip")
    if zip_path.exists():
        zip_path.unlink()
    files = [V6_FT_CKPT, V6_CKPT, Path("/content/demo_v6.mp4")]''',
    '''def zip_outputs():
    """Zip the v7 deliverables for download + Drive (skips missing files)."""
    zip_path = Path("/content/bg_removal_v7_outputs.zip")
    if zip_path.exists():
        zip_path.unlink()
    files = [V7_CKPT, Path("/content/demo_v7.mp4")]''')

# --- 6b. Real-image acceptance test (module-level, called from main) -----
rep('''def main():''',
    '''def real_image_eval(model):
    """Acceptance test: run the model on 3 REAL watermarked Shutterstock
    comps (no ground truth — judged by mask coverage + the compare images).
    v6 scored mask frac>0.5 = 0.53% on Fusine (essentially undetected) and
    blurred the whole frame; v7 must do visibly better. Saves
    input/output/mask/compare per image per size to output/real-test/ AND
    Drive bg-removal-v7/real-test/."""
    model.eval()
    local_dir = OUT / "real-test"
    local_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, url in REAL_IMAGES:
        img_path = local_dir / f"{name}_original.jpg"
        if not img_path.exists():
            print(f"downloading real image {name} ...", flush=True)
            req = urllib.request.Request(url, headers=REAL_UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                img_path.write_bytes(resp.read())
        orig = Image.open(img_path).convert("RGB")
        print(f"real image {name}: {orig.size} from {url}")
        save_to_drive_sub(img_path, "real-test")
        results[name] = {"url": url, "original_size": list(orig.size), "sizes": {}}
        for size in REAL_SIZES:
            small = orig.resize((size, size), Image.LANCZOS)
            x = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0
                                 ).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                clean, mask, _ = model.forward(x)
            clean_np = (clean[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            mask_np = (mask[0, 0].cpu().numpy() * 255).astype(np.uint8)
            stats = {"mask_mean": round(float(mask.mean()), 4),
                     "mask_max": round(float(mask.max()), 3),
                     "frac_gt_0.5": round(float((mask > 0.5).float().mean()), 4),
                     "frac_gt_0.1": round(float((mask > 0.1).float().mean()), 4)}
            print(f"  {name} @{size}: mask mean {stats['mask_mean']:.4f} "
                  f"max {stats['mask_max']:.3f} frac>0.5 {stats['frac_gt_0.5']:.4f} "
                  f"frac>0.1 {stats['frac_gt_0.1']:.4f}", flush=True)
            results[name]["sizes"][str(size)] = stats
            Image.fromarray(np.asarray(small)).save(local_dir / f"{name}_input_{size}.png")
            Image.fromarray(clean_np).save(local_dir / f"{name}_output_{size}.png")
            Image.fromarray(mask_np).save(local_dir / f"{name}_mask_{size}.png")
            side = np.concatenate([np.asarray(small), clean_np], axis=1)
            Image.fromarray(side).save(local_dir / f"{name}_compare_{size}.png")
            for f in (f"{name}_input_{size}.png", f"{name}_output_{size}.png",
                      f"{name}_mask_{size}.png", f"{name}_compare_{size}.png"):
                save_to_drive_sub(local_dir / f, "real-test")
    (local_dir / "real_eval_results.json").write_text(json.dumps(results, indent=1))
    save_to_drive_sub(local_dir / "real_eval_results.json", "real-test")
    return results


def main():''', expect=1)

# --- 3b. STATIC clips: overlay_logo + make_batch -------------------------
rep('''def overlay_logo(frames, logo, rng):
    n, fh, fw, _ = frames.shape
    opacity = rng.uniform(0.3, 1.0)
    size_frac = rng.uniform(0.03, 0.15)
    motion = "static" if rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])''',
    '''def overlay_logo(frames, logo, rng, static=False):
    n, fh, fw, _ = frames.shape
    opacity = rng.uniform(0.3, 1.0)
    size_frac = rng.uniform(0.03, 0.15)
    # v7: static=True forces the logo to stay still (static-clip training).
    motion = "static" if static or rng.random() < 0.5 else rng.choice(["linear", "bounce", "wander"])''')
rep('''def make_batch(folders, bank, rng, batch_size, clip_len, size):
    wms, cleans, masks = [], [], []
    for _ in range(batch_size):
        folder = rng.choice(folders)
        files = sorted(folder.glob("*.jpg"))
        start = rng.randint(0, max(0, len(files) - clip_len))
        clean = load_frames(folder, start, clip_len, size)
        wm, cl, mk = generate_clip(clean, bank, rng)''',
    '''def make_batch(folders, bank, rng, batch_size, clip_len, size, static=False):
    wms, cleans, masks = [], [], []
    for _ in range(batch_size):
        folder = rng.choice(folders)
        files = sorted(folder.glob("*.jpg"))
        start = rng.randint(0, max(0, len(files) - clip_len))
        clean = load_frames(folder, start, clip_len, size)
        if static and clip_len > 1:
            # v7 STATIC clip: one frame repeated — no motion cues at all.
            clean = np.repeat(clean[:1], clip_len, axis=0)
        wm, cl, mk = generate_clip(clean, bank, rng, static=static)''')

# --- main() tail: v7 fine-tune + eval + demo + summary -------------------
# Replace everything from the v6 checkpoint-load marker to the end of
# main() (data prep above it is unchanged).
marker = "    # --- Load v4 + freeze everything except the decoder"
start = s.index(marker)
end = s.index("\n\nif __name__ == \"__main__\":")
new_tail = '''    # --- Load v6 final checkpoint + freeze encoder/GRU -------------------
    restore_v6("checkpoint_v6_ft.pt", "/content")
    assert V6_FT_CKPT.exists(), (
        f"FAIL FAST: {V6_FT_CKPT} is missing — v7 fine-tunes from the v6 "
        f"final checkpoint. It must be in /content or in Drive "
        f"MyDrive/bg-removal-v6/. Refusing to train from scratch.")
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU — 3000 steps on CPU will take many hours. "
              "Run this in a Colab runtime with a T4 instead.")

    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load(V6_FT_CKPT, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print(f"loaded v6 final checkpoint: {V6_FT_CKPT} (step {ck.get('step')}, "
          f"v6 PSNR {V6_BASELINE['psnr']}, IoU {V6_BASELINE['mask_iou']})")

    n_frozen = n_trainable = 0
    for name, p in model.named_parameters():
        if name.split(".")[0] in TRAINABLE_PREFIXES:
            p.requires_grad = True
            n_trainable += p.numel()
        else:
            p.requires_grad = False
            n_frozen += p.numel()
    print(f"frozen (encoder + ConvGRU): {n_frozen / 1e6:.2f}M params")
    print(f"trainable (detection + decoder): {n_trainable / 1e6:.2f}M params")
    assert n_trainable > 0, "No trainable params — check TRAINABLE_PREFIXES"

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                                pct_start=0.1)

    # Skip / resume logic (same pattern as v6, with Drive restore).
    history = []
    start_step = 1
    train_done = False
    train_time = 0.0
    restore_from_drive("checkpoint_v7.pt", "/content")
    restore_latest_from_drive("checkpoint_v7_step*.pt", OUT)
    if V7_CKPT.exists():
        ck7 = torch.load(V7_CKPT, map_location=DEVICE)
        if ck7.get("step", 0) >= STEPS:
            model.load_state_dict(ck7["model"])
            train_done = True
            print(f"v7 fine-tune checkpoint already complete ({V7_CKPT}) — skipping to eval")
            curves = OUT / "training_curves_v7.json"
            if curves.exists():
                history = json.loads(curves.read_text())
    if not train_done:
        ckpts = sorted(OUT.glob("checkpoint_v7_step*.pt"))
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
            # v7 single-frame training (THE critical fix): 70% of batches
            # are 1-frame clips (still images, hidden=None); 30% are
            # 8-frame clips, half of which are STATIC (one frame repeated
            # 8x, logo still) so detection cannot lean on motion.
            clip_len = 1 if rng.random() < 0.7 else CLIP_LEN
            static = clip_len == CLIP_LEN and rng.random() < 0.5
            batch = {k: v.to(DEVICE) for k, v in
                     make_batch(train_folders, bank, rng, BATCH_SIZE, clip_len, SIZE,
                                static=static).items()}
            out = model.forward_clip(batch["watermarked"])
            loss, parts = v7_losses(out, batch)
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
                      f"mask {parts['mask']:.4f} l1 {parts['l1']:.4f} hole {parts['hole']:.4f} "
                      f"temp {parts['temp']:.4f} perc {parts['perc']:.4f} "
                      f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
                      f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
            if step % 100 == 0:
                (OUT / "training_curves_v7.json").write_text(json.dumps(history))
            if step % SAMPLE_EVERY == 0:
                with torch.no_grad():
                    wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                    mk = out[1][0, :, 0].detach().cpu().numpy()
                save_contact_sheet(wm, co, mk, OUT / "samples" / f"v7_step{step}.png")
            if step % 500 == 0:
                torch.save({"step": step, "model": model.state_dict(),
                            "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "history": history}, OUT / f"checkpoint_v7_step{step}.pt")
                save_to_drive(OUT / f"checkpoint_v7_step{step}.pt")
                print(f"  saved intermediate checkpoint (step {step})", flush=True)

        train_time = time.time() - t0
        print(f"v7 fine-tune done in {train_time / 60:.1f} min")
        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
                    "config": {"steps": STEPS, "clip_len": "1 (70%) or 8 (30%, half static)",
                               "size": SIZE, "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                               "temp_channels": TEMP_CHANNELS, "seed": SEED,
                               "loss": "v7 fine-tune from v6_ft (3000 steps, lr 1e-4, "
                                       "frozen encoder/ConvGRU, train detection+decoder, "
                                       "composited output, mask loss ON (pos_weight 20) + "
                                       "L1 + 2*hole + 0.5*temp + 0.1*VGG-perc, "
                                       "tiled faint watermarks 40/40/20 mix)"}},
                   V7_CKPT)
        (OUT / "training_curves_v7.json").write_text(json.dumps(history))
        save_to_drive(V7_CKPT)
        save_to_drive(OUT / "training_curves_v7.json")
        print(f"checkpoint saved: {V7_CKPT}")

    # --- FULL EVAL (a): synthetic held-out clips (same as v6) ---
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
    (OUT / "eval_results_v7.json").write_text(
        json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))
    save_to_drive(OUT / "eval_results_v7.json")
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

    imageio.mimsave("/content/demo_v7.mp4", demo_frames, fps=8,
                    codec="libx264", quality=8)
    save_to_drive("/content/demo_v7.mp4")
    print(f"demo saved: /content/demo_v7.mp4 "
          f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")

    # --- Results summary — PASS / FAIL against the bar ---

    bar_iou, bar_psnr = 0.3, 25.0
    passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
    # Real-image acceptance (soft bar): the detector must fire on all 3 real
    # comps at 256px — v6 managed frac>0.5 = 0.53% on Fusine. The compare
    # images in Drive are the final human judgement.
    real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
                  for n in real_results)
    train_min = train_time / 60
    print("=" * 56)
    print("VIDEO LOGO REMOVAL — v7 FINE-TUNE RESULTS")
    print("=" * 56)
    print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})  [v6: {V6_BASELINE['psnr']}]")
    print(f"  SSIM         : {eval_metrics['ssim']:.3f}  [v6: {V6_BASELINE['ssim']}]")
    print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})  [v6: {V6_BASELINE['mask_iou']}]")
    print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}  [v6: {V6_BASELINE['mask_f1']}]")
    print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
    print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
    print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)  [v6: {V6_BASELINE['flicker']}]")
    print(f"  v7 ft time   : {train_min:.1f} min | {STEPS} steps | lr {LR} | {DEVICE}")
    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")
    print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
          f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
    print("-" * 56)
    print("  REAL-IMAGE ACCEPTANCE (frac>0.5 at 256px; v6 Fusine was 0.0053):")
    for n in real_results:
        f256 = real_results[n]["sizes"]["256"]["frac_gt_0.5"]
        f512 = real_results[n]["sizes"]["512"]["frac_gt_0.5"]
        print(f"    {n:12s} 256px: {f256:.4f}   512px: {f512:.4f}")
    print(f"  REAL-IMAGE: {'ACCEPTED (>= 2% on all 3 images)' if real_ok else 'NOT ACCEPTED — check the compare images in Drive'}")
    print("-" * 56)
    print("  RESULT: " + ("PASS — both bars cleared"
                          if passed else "FAIL — bar not met (see numbers above)"))
    print("=" * 56)
    (OUT / "results_summary_v7.json").write_text(json.dumps(
        {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
         "v6_baseline": V6_BASELINE,
         "real_image_eval": real_results, "real_accepted": real_ok,
         "v6_real_frac": V6_REAL_FRAC,
         "train_minutes": round(train_min, 1), "steps": STEPS, "lr": LR,
         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,
         "data": {"real_logos": len(crops), "procedural_logos": len(synth),
                  "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
        indent=1))

    # --- Zip everything (also copied to Drive) ---
    save_to_drive(OUT / "results_summary_v7.json")
    zip_outputs()
    print("Done. bg_removal_v7_outputs.zip is in /content AND in Drive "
          "(MyDrive/bg-removal-v7/).")
'''
s = s[:start] + new_tail + s[end:]

DST.write_text(s)
print(f"wrote {DST} ({len(s.splitlines())} lines)")
