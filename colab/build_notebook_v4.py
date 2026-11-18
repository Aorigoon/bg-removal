#!/usr/bin/env python3
"""Build the Colab notebook for bg-removal v4 training + full eval.

v4 = v3 + the Phase 1 report's own contingency for a failed v3:
detection-head pretraining BEFORE joint training.

Why (v3 diagnosis, 19 Nov 00:23, Colab T4, 3000 steps, 39.7 min):
- PSNR 20.06 (bar >25), mask IoU 0.047 (bar >0.3) — FAIL.
- Per-clip IoU mostly 0.000-0.003: the detection head effectively never
  fired on held-out clips.
- Causes: (1) detection incentive 4x weaker than v2 (pos_weight 10 +
  mask weight 0.5 vs v2's 20 + 1.0); (2) ZERO real logos in training
  (LogoDet-3K direct download too slow: ~100MB of 3GB in the 25-min cap)
  — the head only ever saw procedural logos; (3) honest held-out eval
  (v2's 0.135 IoU leaked: train and eval used the same 90 videos).
- The v3 architecture fix (thresholded + detached decoder mask) DID help
  reconstruction (PSNR 18.4 -> 20.06), so it is kept.

v4 changes:
- Phase A: detection pretraining, 1500 steps, mask loss only
  (pos_weight 20), decoder frozen; val IoU logged so detection learning
  is visible before Phase B starts.
- Phase B: joint training, 3000 steps, pos_weight 20, mask weight 1.0,
  thresholded/detached decoder mask kept.
- Data: LogoDet-3K crops come from an uploaded zip
  (/content/logodet3k_crops.zip, prepared from the Kaggle data-kernel
  output) — the slow direct download is dropped. Procedural fallback
  if the zip is absent.
- Same full eval as v3 (20 held-out clips, PSNR/SSIM/IoU/F1/flicker,
  5 contact sheets, demo video, PASS/FAIL vs IoU > 0.3 AND PSNR > 25).

Outputs:
  ~/workspace/bg-removal-colab/bg_removal_v4_colab.ipynb

Run: python3 build_notebook_v4.py  (validates + compile-checks too)
"""

import sys
from pathlib import Path

import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_notebook as v3  # noqa: E402  (v3 cells + section splitter)

OUT_NB = Path.home() / "workspace/bg-removal-colab/bg_removal_v4_colab.ipynb"

# ------------------------------------------------------------------ cells
# Changed cells are written here. Unchanged cells are reused from the v3
# builder (GPU check, deps, model/datagen/losses/eval extraction, eval).

MD_TITLE = """# Video Logo Removal — v4 Training + Full Eval (Colab)

From-scratch video logo/watermark removal model (22.33M params, encoder +
ConvGRU temporal memory + detection head + LaMa-style FFC inpainting
decoder). This notebook runs the **v4 run**: two phases.

**Why v4?** v3 (Colab T4, 3000 steps) FAILED: PSNR 20.06 (bar >25),
mask IoU 0.047 (bar >0.3). The detection head never fired on held-out
clips — its incentive was 4x weaker than v2 (pos_weight 10 + mask weight
0.5 vs v2's 20 + 1.0) and it saw ZERO real logos (the LogoDet-3K direct
download was too slow). v4 is the Phase 1 report's own contingency:
pretrain the detection head alone, then joint-train.

**Phase A — detection pretraining:** 1500 steps, mask loss only
(pos_weight 20), decoder frozen. Val IoU is logged every 250 steps so
detection learning is visible. Healthy: val IoU > 0.2.

**Phase B — joint training:** 3000 steps, lr 2e-4, pos_weight 20,
mask weight 1.0, thresholded (>0.5) + detached decoder mask (v3's fix,
kept — it lifted PSNR 18.4 → 20.06).

**Success bar:** mask IoU > 0.3 **AND** PSNR > 25 on held-out clips.

**Expected runtime:** ~10 min setup/downloads + ~20 min Phase A +
~40 min Phase B + ~10 min eval/demo ≈ 80 min on a T4. Run all cells top
to bottom (`Runtime > Run all`). Both phases resume automatically from
their latest checkpoints if the runtime restarts.

**Data:**
- DAVIS 2017 trainval 480p — 794 MB, ETH Zurich (clean videos)
- LogoDet-3K crops — from the uploaded `/content/logodet3k_crops.zip`
  (prepared from the Kaggle data-kernel output; upload it via the Files
  panel before running section 2). If the zip is absent, the notebook
  falls back to procedural logos.
"""

MD_DATA = """## 2. Download the data + check the crops zip

- **DAVIS 2017 trainval 480p** (~794 MB, ETH Zurich) — clean videos.
- **LogoDet-3K crops** — upload `logodet3k_crops.zip` to `/content/`
  via the Files panel before running this section (real logos — v3 had
  none, and that was half the failure). If the zip is absent, the
  notebook falls back to procedural logos (scaled to 1500+), so
  training is never blocked.
"""

CELL_DOWNLOAD = """%%bash
mkdir -p /content/data
cd /content/data
# DAVIS 2017 trainval 480p — required. -c resumes a partial download.
wget -q --show-progress --tries=3 --timeout=60 -c \\
  https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip \\
  -O davis2017.zip
ls -la /content/data/
ls -la /content/logodet3k_crops.zip 2>/dev/null || echo "NOTE: no /content/logodet3k_crops.zip — upload it via the Files panel for real logos (else procedural fallback).\""""

CELL_EXTRACT = '''# Verify downloads by size, then extract.
import subprocess
import zipfile
from pathlib import Path

DAVIS_ZIP = Path("/content/data/davis2017.zip")
DAVIS_BYTES = 832766765

# --- DAVIS (required) ---
assert DAVIS_ZIP.exists() and DAVIS_ZIP.stat().st_size == DAVIS_BYTES, (
    f"DAVIS zip missing or incomplete: "
    f"{DAVIS_ZIP.stat().st_size if DAVIS_ZIP.exists() else 'missing'} bytes "
    f"(expected {DAVIS_BYTES}). Re-run the download cell.")
davis_dir = Path("/content/data/davis2017")
if not (davis_dir / "DAVIS").exists() and not list(davis_dir.rglob("*.jpg")):
    print("extracting DAVIS ...")
    subprocess.run(["unzip", "-q", "-o", str(DAVIS_ZIP), "-d", str(davis_dir)],
                   check=True)
print("DAVIS ready:", davis_dir)

# --- LogoDet-3K crops zip (uploaded via the Files panel) ---
CROPS_ZIP = Path("/content/logodet3k_crops.zip")
CROPS_DIR = Path("/content/data/crops")
CROPS_OK = False
if CROPS_ZIP.exists():
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(CROPS_DIR.rglob("*.png"))) < 100:
        print(f"extracting crops zip ({CROPS_ZIP.stat().st_size / 1e6:.0f} MB) ...")
        subprocess.run(["unzip", "-q", "-o", str(CROPS_ZIP), "-d", str(CROPS_DIR)],
                       check=True)
    n_png = len(list(CROPS_DIR.rglob("*.png")))
    if n_png >= 100:
        CROPS_OK = True
        print(f"LogoDet-3K crops ready: {n_png} PNGs in {CROPS_DIR}")
    else:
        print(f"crops zip had only {n_png} PNGs — using procedural fallback")
else:
    print("No /content/logodet3k_crops.zip — using procedural-logo fallback "
          "(upload the zip via the Files panel and re-run from here for real logos)")
print(f"CROPS_OK = {CROPS_OK}")'''

CELL_CONFIG = v3.CELL_CONFIG.replace(
    "STEPS = 3000",
    "STEPS = 3000\nPRETRAIN_STEPS = 1500\nPRETRAIN_LR = 2e-4",
)

MD_DATAPREP = """## 4. Build the logo bank + held-out split

Logo bank: up to 1500 real LogoDet-3K crops (from the uploaded zip) +
300 procedural logos (procedural count is topped up to 1500 total if no
crops zip was uploaded). The last 10 DAVIS videos (sorted order) are
held out for eval only — training never sees them.
"""

CELL_DATAPREP = """torch.manual_seed(SEED)
random.seed(SEED)
rng = random.Random(SEED)
t0 = time.time()

# Real LogoDet-3K crops: from the uploaded zip (prepared from the Kaggle
# data-kernel output). v3's direct download was too slow (~100MB of 3GB
# in 25 min), so v4 takes the crops as a zip instead.
crops = []
if CROPS_OK:
    pngs = sorted(Path(CROPS_DIR).rglob("*.png"))
    random.Random(SEED).shuffle(pngs)
    for p in pngs[:N_LOGODET_CROPS]:
        try:
            crops.append(Image.open(p).convert("RGBA"))
        except OSError:
            continue
    print(f"LogoDet-3K crops (from zip): {len(crops)}")
else:
    print("No crops zip — procedural-only logo bank")

n_synth = max(N_SYNTH_LOGOS, 1500 - len(crops))
synth = [random_logo(random.Random(1000 + i)) for i in range(n_synth)]
bank = crops + synth
print(f"logo bank: {len(crops)} real + {len(synth)} procedural = {len(bank)}")

folders = find_frame_folders(DATA / "davis2017")
print(f"DAVIS videos: {len(folders)}")
assert len(folders) >= 30, f"Only {len(folders)} DAVIS videos — need >= 30"
assert len(bank) >= 1000, f"Logo bank too small: {len(bank)}"

train_folders, eval_folders = folders[:-10], folders[-10:]
print(f"train videos: {len(train_folders)} | held-out eval videos: {len(eval_folders)}")
print(f"data prep took {time.time() - t0:.0f}s")"""

MD_PRETRAIN = """## 5. Phase A — detection pretraining (1500 steps, ~20 min on a T4)

Train ONLY the detection path (encoder + temporal memory + detection
head) on mask prediction. The decoder is frozen — it cannot learn to
inpaint before the head finds logos. This is the Phase 1 report's own
contingency for v3's failure (detection never fired: IoU 0.047).

Val IoU is logged every 250 steps on fresh train-split clips, so we can
SEE detection learning before Phase B starts. A healthy run reaches
val IoU > 0.2 here. Resume: re-running this cell resumes from the
latest `pretrain_step*.pt`; if Phase A already finished, it is skipped.
"""

CELL_PRETRAIN = """# --- Phase A: detection pretraining -------------------------------------
# Mask loss only (BCE pos_weight 20 + Dice), decoder frozen.
PRETRAIN_CKPT = Path("/content/checkpoint_pretrain.pt")

model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params / 1e6:.2f}M")

# Freeze the decoder — detection only in this phase.
DECODER_PREFIXES = ("mask_in", "up1", "up2", "up3", "out_conv")
n_frozen = 0
for name, p in model.named_parameters():
    if name.split(".")[0] in DECODER_PREFIXES:
        p.requires_grad = False
        n_frozen += p.numel()
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"decoder frozen: {n_frozen / 1e6:.2f}M params "
      f"({n_trainable / 1e6:.2f}M trainable)")

trainable = [p for p in model.parameters() if p.requires_grad]
opt_pre = torch.optim.AdamW(trainable, lr=PRETRAIN_LR, weight_decay=1e-4)
sched_pre = torch.optim.lr_scheduler.OneCycleLR(
    opt_pre, max_lr=PRETRAIN_LR, total_steps=PRETRAIN_STEPS, pct_start=0.1)


def mask_loss_only(mask_pred, mask):
    \"\"\"BCE (pos_weight 20) + Dice on the mask — the same mask term as
    compute_losses, without the reconstruction losses.\"\"\"
    eps = 1e-6
    bce = -(
        POS_WEIGHT * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    return bce + dice_loss(mask_pred, mask).mean()


def pretrain_val_iou(n_clips=5):
    \"\"\"Mask IoU on fresh clips from TRAIN videos (diagnostic only — the
    honest metric is the final held-out eval in section 7).\"\"\"
    model.eval()
    vrng = random.Random(12345)
    ious = []
    with torch.no_grad():
        for _ in range(n_clips):
            b = {k: v.to(DEVICE) for k, v in
                 make_batch(train_folders, bank, vrng, 1, CLIP_LEN, SIZE).items()}
            _, mp, _ = model.forward_clip(b["watermarked"])
            iou, _ = mask_iou_f1(mp, b["mask"])
            ious.append(iou)
    model.train()
    return float(np.mean(ious))


# Resume / skip logic.
pretrain_history = []
pretrain_start = 1
pretrain_done = False
pre_ckpts = sorted(OUT.glob("pretrain_step*.pt"))
if PRETRAIN_CKPT.exists():
    ck = torch.load(PRETRAIN_CKPT, map_location=DEVICE)
    if ck.get("step", 0) >= PRETRAIN_STEPS:
        model.load_state_dict(ck["model"])
        pretrain_history = ck.get("history", [])
        pretrain_done = True
        print(f"Phase A already complete ({PRETRAIN_CKPT}) — skipping")
elif pre_ckpts:
    latest = pre_ckpts[-1]
    print(f"resuming Phase A from {latest}")
    ck = torch.load(latest, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    opt_pre.load_state_dict(ck["opt"])
    sched_pre.load_state_dict(ck["sched"])
    pretrain_start = ck["step"] + 1
    pretrain_history = ck.get("history", [])

PRETRAIN_VAL_IOU = None
if not pretrain_done:
    model.train()
    t0 = time.time()
    for step in range(pretrain_start, PRETRAIN_STEPS + 1):
        batch = {k: v.to(DEVICE) for k, v in
                 make_batch(train_folders, bank, rng, BATCH_SIZE, CLIP_LEN, SIZE).items()}
        out = model.forward_clip(batch["watermarked"])
        loss = mask_loss_only(out[1], batch["mask"])
        opt_pre.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_pre.step()
        sched_pre.step()
        rec = {"step": step, "mask_loss": round(loss.item(), 4),
               "mask_mean": round(out[1].mean().item(), 4),
               "mask_max": round(out[1].max().item(), 3)}
        pretrain_history.append(rec)
        if step % LOG_EVERY == 0:
            el = time.time() - t0
            done = step - pretrain_start + 1
            print(f"pretrain {step}/{PRETRAIN_STEPS} mask_loss {loss.item():.4f} "
                  f"mask_mean {rec['mask_mean']:.4f} mask_max {rec['mask_max']:.3f} "
                  f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
        if step % 250 == 0:
            viou = pretrain_val_iou()
            PRETRAIN_VAL_IOU = viou
            pretrain_history[-1]["val_iou"] = round(viou, 3)
            print(f"  [val] train-split mask IoU @ step {step}: {viou:.3f}", flush=True)
        if step % 500 == 0:
            torch.save({"step": step, "model": model.state_dict(),
                        "opt": opt_pre.state_dict(), "sched": sched_pre.state_dict(),
                        "history": pretrain_history},
                       OUT / f"pretrain_step{step}.pt")
            print(f"  saved pretrain checkpoint (step {step})", flush=True)
    pretrain_time = time.time() - t0
    print(f"Phase A done in {pretrain_time / 60:.1f} min")
    if PRETRAIN_VAL_IOU is None:
        PRETRAIN_VAL_IOU = pretrain_val_iou()
    print(f"Phase A final train-split val IoU: {PRETRAIN_VAL_IOU:.3f}")
    torch.save({"step": PRETRAIN_STEPS, "model": model.state_dict(),
                "history": pretrain_history, "val_iou": PRETRAIN_VAL_IOU},
               PRETRAIN_CKPT)
    (OUT / "pretrain_curves.json").write_text(json.dumps(pretrain_history))
    print(f"pretrain checkpoint saved: {PRETRAIN_CKPT}")
else:
    vals = [h.get("val_iou") for h in pretrain_history if h.get("val_iou") is not None]
    PRETRAIN_VAL_IOU = vals[-1] if vals else None
    print(f"Phase A val IoU (from history): {PRETRAIN_VAL_IOU}")"""

MD_TRAIN_B = """## 6. Phase B — joint training (3000 steps, ~40 min on a T4)

Starts from the Phase A weights, decoder unfrozen, all losses on
(pos_weight 20, mask weight 1.0). Same resume support as v3: re-running
this cell resumes from the latest `checkpoint_step*.pt`.
"""

_CELL_TRAIN_B = v3.CELL_TRAIN.replace(
    """model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params / 1e6:.2f}M")""",
    """# Phase B starts from the Phase A model (created + pretrained in section 5).
# If this cell runs alone in a fresh session, rebuild it from the pretrain
# checkpoint instead.
if "model" not in globals() or model is None:
    model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
    ck = torch.load("/content/checkpoint_pretrain.pt", map_location=DEVICE)
    model.load_state_dict(ck["model"])
    print("loaded Phase A pretrain checkpoint into a fresh model")
# Unfreeze the decoder (frozen during Phase A) — everything trains now.
for p in model.parameters():
    p.requires_grad = True
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M (all trainable)")""",
)
assert "Phase B starts from the Phase A model" in _CELL_TRAIN_B
_CELL_TRAIN_B = _CELL_TRAIN_B.replace(
    '"pos_weight10 + mask_weight0.5 + thresholded/detached decoder mask (v3)"',
    '"Phase A pretrain (1500 steps, mask-only, pos_weight20) + Phase B joint '
    '(3000 steps, pos_weight20, mask_weight1.0, thresholded/detached decoder mask) (v4)"',
)
_CELL_TRAIN_B = _CELL_TRAIN_B.replace("checkpoint_v3.pt", "checkpoint_v4.pt")
assert "checkpoint_v4.pt" in _CELL_TRAIN_B and "checkpoint_v3.pt" not in _CELL_TRAIN_B
CELL_TRAIN_B = _CELL_TRAIN_B

MD_EVAL = v3.MD_EVAL.replace("## 6. FULL EVAL", "## 7. FULL EVAL")
MD_DEMO = v3.MD_DEMO.replace("## 7. Before/after", "## 8. Before/after").replace(
    "demo_v3.mp4", "demo_v4.mp4")
CELL_DEMO = v3.CELL_DEMO.replace("demo_v3.mp4", "demo_v4.mp4")

MD_SUMMARY = "## 9. Results summary — PASS / FAIL against the bar"

CELL_SUMMARY = """bar_iou, bar_psnr = 0.3, 25.0
passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
train_min = globals().get("train_time", 0) / 60
pre_min = globals().get("pretrain_time", 0) / 60
pviou = globals().get("PRETRAIN_VAL_IOU")
print("=" * 56)
print("VIDEO LOGO REMOVAL — v4 FULL EVAL RESULTS")
print("=" * 56)
print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})")
print(f"  SSIM         : {eval_metrics['ssim']:.3f}")
print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})")
print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}")
print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)")
print(f"  Pretrain val IoU: {pviou if pviou is None else round(pviou, 3)} (train-split diagnostic)")
print(f"  Phase A time : {pre_min:.1f} min | {PRETRAIN_STEPS} steps")
print(f"  Phase B time : {train_min:.1f} min | {STEPS} steps | {DEVICE}")
print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
      f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
print("-" * 56)
print("  RESULT: " + ("PASS — both bars cleared"
                      if passed else "FAIL — bar not met (see numbers above)"))
print("=" * 56)
(OUT / "results_summary.json").write_text(json.dumps(
    {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
     "pretrain_val_iou": pviou, "pretrain_minutes": round(pre_min, 1),
     "pretrain_steps": PRETRAIN_STEPS,
     "train_minutes": round(train_min, 1), "steps": STEPS,
     "data": {"real_logos": len(crops), "procedural_logos": len(synth),
              "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
    indent=1))"""

MD_ZIP = "## 10. Zip everything for download"

CELL_ZIP = """%%bash
cd /content
rm -f bg_removal_v4_outputs.zip
zip -r -q bg_removal_v4_outputs.zip checkpoint_v4.pt checkpoint_pretrain.pt demo_v4.mp4 output/
ls -la bg_removal_v4_outputs.zip
unzip -l bg_removal_v4_outputs.zip | head -40"""

MD_DONE = """**Done.** Download `bg_removal_v4_outputs.zip` from the Files panel
(left sidebar): it contains the checkpoint, the pretrain checkpoint, the
demo video, the eval sheets, the training curves, and the results JSON.
"""


def build():
    kernel_text = v3.KERNEL.read_text()
    sections = v3.split_sections(kernel_text)
    for needed in ("ffc", "temporal", "detection", "model", "logos",
                   "clean video", "generator", "losses", "eval"):
        assert needed in sections, f"missing kernel section: {needed}"

    # v4 loss weights: back to v2's values. v3's pos_weight 10 + mask 0.5
    # starved detection (IoU 0.047). Assert the replacement actually hit.
    losses = sections["losses"]
    assert "POS_WEIGHT = 10.0" in losses and "MASK_WEIGHT = 0.5" in losses
    losses = losses.replace(
        "POS_WEIGHT = 10.0  # v2 used 20; 10 reduces the over-prediction seen in v2",
        "POS_WEIGHT = 20.0  # v4: back to v2's value — v3's 10.0 starved detection (IoU 0.047)",
    ).replace(
        "MASK_WEIGHT = 0.5  # v2 used 1.0; detection is learnable now, let recon catch up",
        "MASK_WEIGHT = 1.0  # v4: back to v2's value — v3's 0.5 halved the detection gradient",
    )
    assert "POS_WEIGHT = 20.0" in losses and "MASK_WEIGHT = 1.0" in losses

    ssim_code = v3.extract_ssim(v3.EVAL_PY.read_text())
    cell_model = "\n".join(sections[s] for s in
                           ("ffc", "temporal", "detection", "model"))
    cell_datagen = "\n".join(sections[s] for s in
                             ("logos", "clean video", "generator"))
    cell_losses_eval = (
        losses + "\n"
        "# SSIM (from repo video/eval.py — pure torch, no extra deps)\n\n"
        + ssim_code + "\n"
        + sections["eval"]
    )

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }
    cells = [
        ("md", MD_TITLE),
        ("md", v3.MD_SETUP),
        ("code", v3.CELL_GPU),
        ("code", v3.CELL_DEPS),
        ("md", MD_DATA),
        ("code", CELL_DOWNLOAD),
        ("code", CELL_EXTRACT),
        ("md", v3.MD_CODE),
        ("code", CELL_CONFIG),
        ("code", cell_model),
        ("code", cell_datagen),
        ("code", cell_losses_eval),
        ("md", MD_DATAPREP),
        ("code", CELL_DATAPREP),
        ("md", MD_PRETRAIN),
        ("code", CELL_PRETRAIN),
        ("md", MD_TRAIN_B),
        ("code", CELL_TRAIN_B),
        ("md", MD_EVAL),
        ("code", v3.CELL_EVAL),
        ("md", MD_DEMO),
        ("code", CELL_DEMO),
        ("md", MD_SUMMARY),
        ("code", CELL_SUMMARY),
        ("md", MD_ZIP),
        ("code", CELL_ZIP),
        ("md", MD_DONE),
    ]
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(src))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(src))

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT_NB)
    print(f"wrote {OUT_NB} ({OUT_NB.stat().st_size / 1024:.0f} KB, "
          f"{len(nb.cells)} cells)")
    return nb


def verify(nb):
    nbformat.validate(nb)
    print("nbformat validate: OK")

    n_code = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        n_code += 1
        src = cell.source
        first = next((ln for ln in src.splitlines() if ln.strip()), "")
        if first.lstrip().startswith("%%"):
            continue
        py_lines = [ln for ln in src.splitlines()
                    if not ln.lstrip().startswith(("!", "%"))]
        compile("\n".join(py_lines), f"<cell {i}>", "exec")
    print(f"compile check: OK ({n_code} code cells)")

    blob = OUT_NB.read_text()
    for bad in ("token", "password", "api_key", "api-key", "secret",
                "kaggle.json", "/kaggle/", "123.57.42.89"):
        assert bad.lower() not in blob.lower(), f"FORBIDDEN STRING: {bad}"
    print("secret/path scan: OK (no tokens, keys, passwords, /kaggle/ paths, "
          "no dead LogoDet-3K direct URL)")

    for must in ("/content/checkpoint_v4.pt", "/content/checkpoint_pretrain.pt",
                 "/content/demo_v4.mp4", "/content/data", "/content/output",
                 "PRETRAIN_STEPS", "mask_loss_only", "pretrain_val_iou",
                 "POS_WEIGHT = 20.0", "MASK_WEIGHT = 1.0",
                 "/content/logodet3k_crops.zip"):
        assert must in blob, f"MISSING: {must}"
    assert "checkpoint_v3" not in blob and "demo_v3" not in blob
    print("v4 content checks: OK")


if __name__ == "__main__":
    nb = build()
    verify(nb)
    print("BUILD OK")
