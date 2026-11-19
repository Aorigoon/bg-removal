#!/usr/bin/env python3
"""Build bg_removal_v7_colab.ipynb from the v6 notebook.

v7 = fine-tune from the v6 final checkpoint (checkpoint_v6_ft.pt),
IMAGE-focused. v6 (PSNR 22.76, IoU 0.577 on synthetic eval) FAILED on a
real Shutterstock image: the faint diagonal tiled watermark was
essentially not detected (mask 0.53% of pixels) and the decoder blurred
the whole frame. Diagnostic (19 Nov): v6's detector barely fires on a
SINGLE still frame at all — even a strong opaque logo was only ~12%
detected — because detection leans on ConvGRU temporal memory built over
8-frame clips. v7 fixes the causes:

1. COMPOSITING in VideoLogoRemoval.forward (input*(1-mask_soft) +
   generated*mask_soft, raw sigmoid mask) — untouched areas stay
   pixel-perfect.
2. TILED FAINT WATERMARK augmentation (Shutterstock-style diagonal
   repeated text, opacity 0.05-0.35); generate_clip mix ~40% tiled only,
   ~40% pasted logos, ~20% both.
3. SINGLE-FRAME training (THE critical fix): 70% clip_len 1, 30%
   clip_len 8, half of the 8-frame batches STATIC (one frame repeated 8x,
   logo still) so detection must work from appearance alone.
4. Fine-tune from v6: freeze encoder + ConvGRU, train detection head +
   decoder, 3000 steps, lr 1e-4, mask loss back ON.
5. DRIVE-FIRST (standing rule): folder MyDrive/bg-removal-v7/, every
   checkpoint + eval + demo copied to Drive immediately.
6. EVAL: (a) synthetic 20 held-out clips, same bar (IoU > 0.3 AND
   PSNR > 25); (b) REAL-IMAGE acceptance test on 3 real watermarked
   Shutterstock comps at 256 AND 512, saved to Drive
   bg-removal-v7/real-test/.

The model/generator/loss cells are sliced VERBATIM from v7_train.py, so
the notebook and the standalone script cannot drift apart. Phase A/B
cells are deleted (v7 fine-tunes from v6, no fresh phases); Phase C is
replaced by the v7 fine-tune; the real-image eval cells are new.
"""
import json
from pathlib import Path

SRC = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v6_colab.ipynb")
DST = Path("/home/hatch/workspace/bg-removal-colab/bg_removal_v7_colab.ipynb")
SCRIPT = Path("/home/hatch/workspace/bg-removal-colab/v7_train.py")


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
assert len(cells) == 30, f"v6 notebook has {len(cells)} cells, expected 30"

# --- Slices from v7_train.py (notebook cells 10/11/12, verbatim) ---------
script = SCRIPT.read_text()
a = script.index("# ------------------------------------------------------------------- ffc")
b = script.index("# ------------------------------------------------------------------ logos")
c = script.index("# ------------------------------------------------------------------ losses")
d = script.index("def setup_data():")
MODEL_SRC = script[a:b].rstrip() + "\n"
GEN_SRC = script[b:c].rstrip() + "\n"
LOSS_SRC = script[c:d].rstrip() + "\n"
assert "composited = frame" in MODEL_SRC, "compositing missing from model slice"
assert "def make_tiled_watermark" in GEN_SRC, "tiled watermark missing from gen slice"
assert "static=False" in GEN_SRC, "static-clip support missing from gen slice"
assert "def v7_losses" in LOSS_SRC, "v7_losses missing from loss slice"

# --- 0. Header -----------------------------------------------------------
set_src(cells[0], """# Video Logo Removal — v7 Fine-Tune from v6 (Colab), IMAGE-focused

Fine-tune of the v6 final checkpoint (`checkpoint_v6_ft.pt`, from Drive
`MyDrive/bg-removal-v6/`), **DRIVE-FIRST**: every checkpoint saves
straight to Google Drive (`MyDrive/bg-removal-v7/`) as it is created.
This notebook FAILS FAST if Drive is not mounted (cell 1 needs the phone
tap on the OAuth prompt before training starts).

Why v7: v6 (PSNR 22.76, IoU 0.577 on synthetic eval) FAILED on a real
Shutterstock image — the faint diagonal watermark was essentially not
detected (mask 0.53% of pixels) and the decoder blurred the whole frame.
Diagnostic: v6's detector barely fires on a SINGLE still frame at all
(even a strong opaque logo was only ~12% detected) because detection
leans on ConvGRU temporal memory built over 8-frame clips. v7 fixes it:
(1) **compositing** — output keeps the input pixel-perfect where the
mask is ~0; (2) **tiled faint watermark** augmentation (Shutterstock
style); (3) **single-frame training** — 70% 1-frame batches + static
clips, so detection works from appearance alone; (4) detection head +
decoder train, encoder + ConvGRU frozen, 3000 steps, mask loss back ON.
Eval: synthetic 20 held-out clips (bar IoU > 0.3 AND PSNR > 25) PLUS a
real-image acceptance test on 3 genuine Shutterstock comps at 256 and
512. v6 baseline: PSNR 22.76, SSIM 0.783, IoU 0.577, F1 0.679.
Estimated total ~45–60 min on a T4.
""")

# --- 3. Drive mount cell: v7 folder + v6 source + subfolder helpers ------
c = cells[3]
c["id"] = "drive-mount-v7"
replace(c, 'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v6"',
        'DRIVE_OUT = DRIVE_ROOT / "bg-removal-v7"\n'
        'DRIVE_V6 = DRIVE_ROOT / "bg-removal-v6"  # v6 source checkpoint lives here')
set_src(c, src_of(c) + '''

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
                return False
''')

# --- 8. Config section heading -------------------------------------------
set_src(cells[8], """## 3. Config + model + data code

Model/generator/loss code is identical to `v7_train.py` (the builder
slices it verbatim from the script, so the two cannot drift apart).
""")

# --- 9. Config: full v7 config -------------------------------------------
set_src(cells[9], """import json
import math
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
STEPS = 3000            # v7: fine-tune steps from v6
LR = 1e-4               # v7: fine-tune LR
PERC_WEIGHT = 0.1       # VGG perceptual term (0 if unavailable)
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 50
SAMPLE_EVERY = 250
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

V6_FT_CKPT = Path("/content/checkpoint_v6_ft.pt")  # v7 SOURCE: v6 final
V7_CKPT = Path("/content/checkpoint_v7.pt")  # v7 OUTPUT
# v7 trainable prefixes: detection head + decoder. Everything else
# (encoder stem/stages, downsamples, proj_in, ConvGRU, proj_out) frozen.
TRAINABLE_PREFIXES = ("detect", "mask_in", "up1", "up2", "up3", "out_conv")

# v6 baseline (for the summary comparison):
V6_BASELINE = {"psnr": 22.76, "ssim": 0.783, "mask_iou": 0.577,
               "mask_f1": 0.679, "flicker": 0.0}
# v6 real-image result (Fusine comp): mask frac>0.5 was 0.0053.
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
                         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
# Drive must already be mounted (cell 1) — never train unmounted.
assert "DRIVE_OUT" in globals() and DRIVE_OUT.exists(), (
    "Drive is not mounted! Run the Drive-mount cell first (it needs the "
    "phone tap), then re-run from the top.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu: {torch.cuda.get_device_name(0)}")
""")

# --- 10/11/12. Model / generator / losses: verbatim from v7_train.py -----
set_src(cells[10], MODEL_SRC)
set_src(cells[11], GEN_SRC)
set_src(cells[12], LOSS_SRC)

# --- Delete Phase A/B cells (15-18): v7 fine-tunes from v6 ---------------
del cells[15:19]
assert len(cells) == 26, f"after deleting Phase A/B: {len(cells)} cells, expected 26"
# Old 19/20 (Phase C md/code) are now 15/16; old 21-29 are now 17-25.

# --- 15/16. Phase C -> v7 fine-tune --------------------------------------
set_src(cells[15], """## 5. v7 fine-tune from v6 (3000 steps, ~20–25 min on a T4)

Fine-tune from the v6 final checkpoint: encoder + ConvGRU frozen,
detection head + decoder train with mask loss back ON (BCE pos_weight 20
+ Dice) + L1 + 2*hole + 0.5*temp + 0.1*perceptual (VGG16 features,
guarded). **Single-frame training (the critical fix):** 70% of batches
are 1-frame clips (still images, hidden=None); 30% are 8-frame clips,
half of which are STATIC (one frame repeated 8x, logo still) so
detection must work from appearance alone, not motion. The v6 source
checkpoint is restored from Drive `MyDrive/bg-removal-v6/` if it is not
in `/content`. Checkpoints every 500 steps, each copied to Drive
(`MyDrive/bg-removal-v7/`) immediately.
""")
cells[15]["id"] = "v7-finetune-md"
set_src(cells[16], '''# --- v7 fine-tune from the v6 final checkpoint --------------------------
restore_v6("checkpoint_v6_ft.pt", "/content")
assert V6_FT_CKPT.exists(), (
    f"FAIL FAST: {V6_FT_CKPT} is missing — v7 fine-tunes from the v6 "
    f"final checkpoint. It must be in /content or in Drive "
    f"MyDrive/bg-removal-v6/. Refusing to train from scratch.")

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
        # v7 single-frame training (THE critical fix): 70% of batches are
        # 1-frame clips (still images, hidden=None); 30% are 8-frame clips,
        # half of which are STATIC (one frame repeated 8x, logo still).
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
''')
cells[16]["id"] = "v7-finetune-code"

# --- 17. Eval markdown: renumber + v7 note --------------------------------
set_src(cells[17], """## 6. FULL EVAL (a) — synthetic held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements — now including the tiled faint watermarks
(40/40/20 mix), so the numbers reflect the new capability too. Metrics:
PSNR, SSIM, mask IoU, mask F1 (also at threshold 0.3), flicker. Five
contact sheets are saved to `output/samples/eval_*.png`.
""")

# --- 18. Eval code: v7 result filename ------------------------------------
replace(cells[18], '(OUT / "eval_results.json")', '(OUT / "eval_results_v7.json")',
        expect=2)  # write_text + save_to_drive

# --- NEW: real-image eval cells (inserted at 19/20) -----------------------
real_md = md("""## 7. FULL EVAL (b) — REAL-IMAGE acceptance test

The acceptance test: run the model on 3 REAL watermarked Shutterstock
comps (Lake Fusine, Chicago skyline, Perth night skyline) at 256 AND
512. No ground truth exists for real comps, so this is judged by mask
coverage (v6 managed frac>0.5 = 0.53% on Fusine — essentially
undetected) plus the side-by-side compare images, saved to
`output/real-test/` AND Drive `MyDrive/bg-removal-v7/real-test/`.
""", "real-eval-md-v7")
real_code = code('''# --- Real-image acceptance test (v7) --------------------------------------
# Same logic as real_image_eval() in v7_train.py, inline so the compare
# images display in the notebook too.
import urllib.request

from IPython.display import Image as IPyImage, display

model.eval()
real_dir = OUT / "real-test"
real_dir.mkdir(parents=True, exist_ok=True)
real_results = {}
for name, url in REAL_IMAGES:
    img_path = real_dir / f"{name}_original.jpg"
    if not img_path.exists():
        print(f"downloading real image {name} ...", flush=True)
        req = urllib.request.Request(url, headers=REAL_UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            img_path.write_bytes(resp.read())
    orig = Image.open(img_path).convert("RGB")
    print(f"real image {name}: {orig.size} from {url}")
    save_to_drive_sub(img_path, "real-test")
    real_results[name] = {"url": url, "original_size": list(orig.size), "sizes": {}}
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
        real_results[name]["sizes"][str(size)] = stats
        Image.fromarray(np.asarray(small)).save(real_dir / f"{name}_input_{size}.png")
        Image.fromarray(clean_np).save(real_dir / f"{name}_output_{size}.png")
        Image.fromarray(mask_np).save(real_dir / f"{name}_mask_{size}.png")
        side = np.concatenate([np.asarray(small), clean_np], axis=1)
        Image.fromarray(side).save(real_dir / f"{name}_compare_{size}.png")
        for f in (f"{name}_input_{size}.png", f"{name}_output_{size}.png",
                  f"{name}_mask_{size}.png", f"{name}_compare_{size}.png"):
            save_to_drive_sub(real_dir / f, "real-test")
        display(IPyImage(str(real_dir / f"{name}_compare_{size}.png")))
(real_dir / "real_eval_results.json").write_text(json.dumps(real_results, indent=1))
save_to_drive_sub(real_dir / "real_eval_results.json", "real-test")
print("real-image eval done — compare images above and in Drive bg-removal-v7/real-test/")
''', "real-eval-code-v7")
cells.insert(19, real_md)
cells.insert(20, real_code)
# Demo md/code are now 21/22; summary 23/24; zip 25/26; done 27.

# --- 21/22. Demo: renumber + v7 names -------------------------------------
set_src(cells[21], """## 8. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v7.mp4`.
""")
replace(cells[22], 'imageio.mimsave("/content/demo_v6.mp4"',
        'imageio.mimsave("/content/demo_v7.mp4"')
replace(cells[22], 'save_to_drive("/content/demo_v6.mp4")',
        'save_to_drive("/content/demo_v7.mp4")')
replace(cells[22], 'print(f"demo saved: /content/demo_v6.mp4 "',
        'print(f"demo saved: /content/demo_v7.mp4 "')

# --- 23/24. Summary: renumber + full v7 summary ---------------------------
set_src(cells[23], """## 9. Results summary — PASS / FAIL against the bar
""")
set_src(cells[24], '''bar_iou, bar_psnr = 0.3, 25.0
passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
# Real-image acceptance (soft bar): the detector must fire on all 3 real
# comps at 256px — v6 managed frac>0.5 = 0.53% on Fusine. The compare
# images in Drive are the final human judgement.
real_ok = all(real_results[n]["sizes"]["256"]["frac_gt_0.5"] >= 0.02
              for n in real_results)
train_min = globals().get("train_time", 0) / 60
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
save_to_drive(OUT / "results_summary_v7.json")
''')

# --- 25/26. Zip: renumber + v7 names --------------------------------------
set_src(cells[25], """## 10. Zip everything + copy to Drive
""")
set_src(cells[26], """%%bash
cd /content
rm -f bg_removal_v7_outputs.zip
zip -r -q bg_removal_v7_outputs.zip checkpoint_v7.pt demo_v7.mp4 output/
ls -la bg_removal_v7_outputs.zip
cp bg_removal_v7_outputs.zip /content/drive/MyDrive/bg-removal-v7/
ls -la /content/drive/MyDrive/bg-removal-v7/bg_removal_v7_outputs.zip
unzip -l bg_removal_v7_outputs.zip | head -40
""")

# --- 27. Done --------------------------------------------------------------
set_src(cells[27], """**Done.** `bg_removal_v7_outputs.zip` is in `/content` AND in Drive
(`MyDrive/bg-removal-v7/`) — the checkpoint, eval JSONs, contact sheets,
real-image test files (`real-test/`) and the demo video are in that Drive
folder too, so a runtime recycle can no longer lose the run.
""")

assert len(cells) == 28, f"v7 notebook has {len(cells)} cells, expected 28"
DST.write_text(json.dumps(nb, indent=1))
print(f"wrote {DST} ({len(cells)} cells)")
