#!/usr/bin/env python3
"""Build the Colab notebook for bg-removal v3 training + full eval.

Reads the Kaggle v3 kernel (~/workspace/kaggle-kernels/train-v3/kernel_train_v3.py)
and the repo SSIM code (~/workspace/repos/bg-removal/video/eval.py), and
assembles a single self-contained .ipynb with Colab paths, direct-download
data sourcing, resume support, full eval, a demo video, and a PASS/FAIL
summary. No secrets anywhere.

Outputs:
  ~/workspace/bg-removal-colab/bg_removal_v3_colab.ipynb

Then run: python3 build_notebook.py  (validates + compile-checks too)
"""

import json
import re
import sys
from pathlib import Path

import nbformat

KERNEL = Path.home() / "workspace/kaggle-kernels/train-v3/kernel_train_v3.py"
EVAL_PY = Path.home() / "workspace/repos/bg-removal/video/eval.py"
OUT_DIR = Path.home() / "workspace/bg-removal-colab"
OUT_NB = OUT_DIR / "bg_removal_v3_colab.ipynb"

SECTION_RE = re.compile(
    r"^# -+ (ffc|temporal|detection|model|logos|clean video|generator|losses|eval|main)\s*$"
)


def split_sections(text):
    """Split the kernel file into {section_name: source} by its headers."""
    lines = text.splitlines(keepends=True)
    starts = {}
    for i, line in enumerate(lines):
        m = SECTION_RE.match(line.rstrip("\n"))
        if m:
            starts[m.group(1)] = i
    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    sections = {}
    for j, (name, i) in enumerate(ordered):
        end = ordered[j + 1][1] if j + 1 < len(ordered) else len(lines)
        sections[name] = "".join(lines[i:end]).rstrip() + "\n"
    return sections


def extract_ssim(text):
    """Pull _gaussian_window + ssim out of repo video/eval.py."""
    start = text.index("def _gaussian_window")
    end = text.index("def mask_iou_f1")
    return text[start:end].rstrip() + "\n"


# ------------------------------------------------------------------ cells
# Fresh cells are written here (not extracted). Extracted cells come from
# the v3 kernel verbatim (model / data-gen / losses+eval logic).

MD_TITLE = """# Video Logo Removal — v3 Training + Full Eval (Colab)

From-scratch video logo/watermark removal model (22.33M params, encoder +
ConvGRU temporal memory + detection head + LaMa-style FFC inpainting
decoder). This notebook runs the **v3 run**: fresh training with the fixed
architecture (decoder gets a thresholded >0.5 + detached mask — v2's raw
noisy mask corrupted the reconstruction).

**Config:** 3000 steps, lr 2e-4, pos_weight 10, mask weight 0.5,
clip_len 8, 256px, batch 2.

**Success bar:** mask IoU > 0.3 **AND** PSNR > 25 on held-out clips.

**Expected runtime:** ~15 min setup/downloads + ~2 h training (T4) +
~10 min eval/demo. Run all cells top to bottom (`Runtime > Run all`).
Training resumes automatically from the latest intermediate checkpoint
if the runtime restarts — just re-run the training cell.

**Data (downloaded here, no login needed):**
- DAVIS 2017 trainval 480p — 794 MB, ETH Zurich (clean videos)
- LogoDet-3K — 2.87 GB, official server (real logo crops; if the download
  fails, the notebook falls back to procedural logos, scaled to 1500+)
"""

MD_SETUP = "## 1. GPU + environment check"

CELL_GPU = """!nvidia-smi
import torch, sys
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU! Set Runtime > Change runtime type > T4 GPU, then re-run."
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM: %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))"""

CELL_DEPS = """# Colab already ships torch / numpy / Pillow. Only MP4 writing needs a top-up.
!pip install -q imageio imageio-ffmpeg
import imageio
print("imageio:", imageio.__version__)
try:
    import cv2
    print("cv2 (backup writer):", cv2.__version__)
except ImportError:
    print("cv2 not available (imageio is enough)")"""

MD_DATA = """## 2. Download the data (no login needed)

- **DAVIS 2017 trainval 480p** (~794 MB, ETH Zurich) — clean videos.
- **LogoDet-3K** (~2.87 GB, official server) — real logo crops. The
  download has a 25-minute cap: if it does not finish in time, the
  notebook automatically falls back to procedural logos (scaled to
  1500+), so training is never blocked on it.
"""

CELL_DOWNLOAD = """%%bash
mkdir -p /content/data
cd /content/data
# DAVIS 2017 trainval 480p — required. -c resumes a partial download.
wget -q --show-progress --tries=3 --timeout=60 -c \\
  https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip \\
  -O davis2017.zip
# LogoDet-3K — best effort, 25-min cap. A partial/slow download is fine:
# the fallback (procedural logos) covers it.
timeout 1500 wget -q --show-progress --tries=3 --timeout=60 -c \\
  http://123.57.42.89/Dataset_ict/LogoDet-3K.zip \\
  -O logodet3k.zip || echo "WARNING: LogoDet-3K download did not finish — procedural-logo fallback will be used"
ls -la /content/data/"""

CELL_EXTRACT = '''# Verify downloads by size, then extract.
# DAVIS: extract fully (794 MB zip). LogoDet-3K: extract only a random
# subset of ~8000 xml+image pairs (we only need 1500 crops) — much faster
# than unpacking all 158k images. If the subset yields too few usable
# pairs (unexpected zip layout), fall back to a full unzip.
import random
import subprocess
import zipfile
from pathlib import Path

DAVIS_ZIP = Path("/content/data/davis2017.zip")
LOGODET_ZIP = Path("/content/data/logodet3k.zip")
DAVIS_BYTES = 832766765
LOGODET_BYTES = 3079016292


def extract_logodet_subset(zip_path, out_dir, n_xml=8000, seed=0):
    """Extract n_xml random (xml + sibling image) pairs from the zip."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if len(list(out.rglob("*.xml"))) >= 1000:
        print("LogoDet-3K subset already extracted, reusing it")
        return len(list(out.rglob("*.xml")))
    rng = random.Random(seed)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        name_set = set(names)
        xmls = [n for n in names if n.lower().endswith(".xml")]
        rng.shuffle(xmls)
        picked = []
        for x in xmls:
            if len(picked) >= n_xml:
                break
            stem = x.rsplit(".", 1)[0]
            img = next((stem + e for e in (".jpg", ".jpeg", ".png")
                        if stem + e in name_set), None)
            if img is None:
                continue
            picked.append((x, img))
        print(f"extracting {len(picked)} xml+image pairs ...")
        for x, img in picked:
            z.extract(x, out)
            z.extract(img, out)
    return len(picked)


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

# --- LogoDet-3K (best effort) ---
LOGODET_OK = False
LOGODET_DIR = Path("/content/data/logodet3k")
if LOGODET_ZIP.exists() and LOGODET_ZIP.stat().st_size == LOGODET_BYTES:
    try:
        n_pairs = extract_logodet_subset(LOGODET_ZIP, LOGODET_DIR)
        if n_pairs < 1000:
            print(f"only {n_pairs} usable pairs in subset layout — full unzip ...")
            full_dir = Path("/content/data/logodet3k_full")
            subprocess.run(["unzip", "-q", "-o", str(LOGODET_ZIP), "-d", str(full_dir)],
                           check=True)
            LOGODET_DIR = full_dir
        LOGODET_OK = True
        print("LogoDet-3K ready:", LOGODET_DIR)
    except Exception as e:
        print(f"LogoDet-3K extract failed ({e!r}) — using procedural fallback")
else:
    have = LOGODET_ZIP.stat().st_size if LOGODET_ZIP.exists() else 0
    print(f"LogoDet-3K zip incomplete ({have} / {LOGODET_BYTES} bytes) — "
          f"using procedural-logo fallback")
print(f"LOGODET_OK = {LOGODET_OK}")'''

MD_CODE = """## 3. Config + model + data code

The code below is the v3 Kaggle kernel, adapted only in paths
(`/content/...`) — same model, same losses, same generator.
"""

CELL_CONFIG = """import json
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
STEPS = 3000
CLIP_LEN = 8
SIZE = 256
BATCH_SIZE = 2
LR = 2e-4
BASE = 64
TEMP_CHANNELS = 256
LOG_EVERY = 50
SAMPLE_EVERY = 250
EVAL_CLIPS = 20
N_LOGODET_CROPS = 1500
N_SYNTH_LOGOS = 300
SEED = 0

DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {DEVICE}")
if DEVICE == "cuda":
    print(f"gpu: {torch.cuda.get_device_name(0)}")"""

MD_DATAPREP = """## 4. Build the logo bank + held-out split

Logo bank: up to 1500 real LogoDet-3K crops + 300 procedural logos
(procedural count is topped up to 1500 total if the LogoDet-3K download
fell back). The last 10 DAVIS videos (sorted order) are held out for
eval only — training never sees them.
"""

CELL_DATAPREP = """torch.manual_seed(SEED)
random.seed(SEED)
rng = random.Random(SEED)
t0 = time.time()

crops = []
if LOGODET_OK:
    crops = load_logodet_crops(LOGODET_DIR, N_LOGODET_CROPS, seed=SEED)
    print(f"LogoDet-3K crops: {len(crops)}")
else:
    print("LogoDet-3K unavailable — procedural-only logo bank")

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

MD_TRAIN = """## 5. Train v3 (3000 steps, ~2 h on a T4)

Progress prints every 50 steps. Intermediate checkpoints are saved every
1000 steps; if the runtime restarts, re-running this cell resumes from
the latest one. Training curves are written to
`output/training_curves.json` every 100 steps.
"""

CELL_TRAIN = """model = VideoLogoRemoval(base=BASE, temp_channels=TEMP_CHANNELS).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params / 1e6:.2f}M")
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                            pct_start=0.1)

# Resume from the latest intermediate checkpoint if one exists.
history = []
start_step = 1
ckpts = sorted(OUT.glob("checkpoint_step*.pt"))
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

model.train()
t0 = time.time()
for step in range(start_step, STEPS + 1):
    batch = {k: v.to(DEVICE) for k, v in
             make_batch(train_folders, bank, rng, BATCH_SIZE, CLIP_LEN, SIZE).items()}
    out = model.forward_clip(batch["watermarked"])
    loss, parts = compute_losses(out, batch)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    history.append({"step": step, **{k: round(v, 4) for k, v in parts.items()}})
    if step % LOG_EVERY == 0:
        el = time.time() - t0
        done = step - start_step + 1
        print(f"step {step}/{STEPS} total {parts['total']:.4f} mask {parts['mask']:.4f} "
              f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f} "
              f"mask_mean {parts['mask_mean']:.4f} mask_max {parts['mask_max']:.3f} "
              f"({el:.0f}s, {el / done:.2f}s/step)", flush=True)
    if step % 100 == 0:
        (OUT / "training_curves.json").write_text(json.dumps(history))
    if step % SAMPLE_EVERY == 0:
        with torch.no_grad():
            wm = (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            co = (out[0][0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            mk = out[1][0, :, 0].detach().cpu().numpy()
        save_contact_sheet(wm, co, mk, OUT / "samples" / f"step{step}.png")
    if step % 1000 == 0:
        torch.save({"step": step, "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history}, OUT / f"checkpoint_step{step}.pt")
        print(f"  saved intermediate checkpoint (step {step})", flush=True)

train_time = time.time() - t0
print(f"training done in {train_time / 60:.1f} min")
torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),
            "config": {"steps": STEPS, "clip_len": CLIP_LEN, "size": SIZE,
                       "batch": BATCH_SIZE, "lr": LR, "base": BASE,
                       "temp_channels": TEMP_CHANNELS, "seed": SEED,
                       "loss": "pos_weight10 + mask_weight0.5 + thresholded/detached decoder mask (v3)"}},
           "/content/checkpoint_v3.pt")
(OUT / "training_curves.json").write_text(json.dumps(history))
print("checkpoint saved: /content/checkpoint_v3.pt")"""

MD_EVAL = """## 6. FULL EVAL on 20 held-out clips

Fresh clips from the 10 held-out DAVIS videos (never seen in training),
new random logo placements. Metrics: PSNR, SSIM, mask IoU, mask F1
(also at threshold 0.3), flicker. Five contact sheets are saved to
`output/samples/eval_*.png`.
"""

CELL_EVAL = """model.eval()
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
(OUT / "eval_results.json").write_text(
    json.dumps({"mean": eval_metrics, "per_clip": per_clip}, indent=1))"""

MD_DEMO = """## 7. Before/after demo video

Three 16-frame clips from held-out videos, side by side:
watermarked | cleaned. Saved as `/content/demo_v3.mp4`.
"""

CELL_DEMO = """demo_rng = random.Random(4242)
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

imageio.mimsave("/content/demo_v3.mp4", demo_frames, fps=8,
                codec="libx264", quality=8)
print(f"demo saved: /content/demo_v3.mp4 "
      f"({len(demo_frames)} frames, {len(demo_frames) / 8:.0f}s, 3 clips)")"""

MD_SUMMARY = "## 8. Results summary — PASS / FAIL against the bar"

CELL_SUMMARY = """bar_iou, bar_psnr = 0.3, 25.0
passed = eval_metrics["mask_iou"] > bar_iou and eval_metrics["psnr"] > bar_psnr
train_min = globals().get("train_time", 0) / 60
print("=" * 56)
print("VIDEO LOGO REMOVAL — v3 FULL EVAL RESULTS")
print("=" * 56)
print(f"  PSNR         : {eval_metrics['psnr']:.2f} dB   (bar: > {bar_psnr})")
print(f"  SSIM         : {eval_metrics['ssim']:.3f}")
print(f"  Mask IoU     : {eval_metrics['mask_iou']:.3f}   (bar: > {bar_iou})")
print(f"  Mask F1      : {eval_metrics['mask_f1']:.3f}")
print(f"  Mask IoU @0.3: {eval_metrics['mask_iou_03']:.3f}")
print(f"  Mask F1 @0.3 : {eval_metrics['mask_f1_03']:.3f}")
print(f"  Flicker      : {eval_metrics['flicker']:.4f}   (lower = more stable)")
print(f"  Train time   : {train_min:.1f} min | {STEPS} steps | {DEVICE}")
print(f"  Data         : {len(crops)} real logos + {len(synth)} procedural, "
      f"{len(train_folders)} train videos, {len(eval_folders)} held-out eval videos")
print("-" * 56)
print("  RESULT: " + ("PASS — both bars cleared"
                      if passed else "FAIL — bar not met (see numbers above)"))
print("=" * 56)
(OUT / "results_summary.json").write_text(json.dumps(
    {"eval": eval_metrics, "passed": passed, "bar": {"mask_iou": bar_iou, "psnr": bar_psnr},
     "train_minutes": round(train_min, 1), "steps": STEPS,
     "data": {"real_logos": len(crops), "procedural_logos": len(synth),
              "train_videos": len(train_folders), "eval_videos": len(eval_folders)}},
    indent=1))"""

MD_ZIP = "## 9. Zip everything for download"

CELL_ZIP = """%%bash
cd /content
rm -f bg_removal_v3_outputs.zip
zip -r -q bg_removal_v3_outputs.zip checkpoint_v3.pt demo_v3.mp4 output/
ls -la bg_removal_v3_outputs.zip
unzip -l bg_removal_v3_outputs.zip | head -40"""

MD_DONE = """**Done.** Download `bg_removal_v3_outputs.zip` from the Files panel
(left sidebar): it contains the checkpoint, the demo video, the eval
sheets, the training curves, and the results JSON.
"""


def build():
    kernel_text = KERNEL.read_text()
    sections = split_sections(kernel_text)
    for needed in ("ffc", "temporal", "detection", "model", "logos",
                   "clean video", "generator", "losses", "eval"):
        assert needed in sections, f"missing kernel section: {needed}"
    ssim_code = extract_ssim(EVAL_PY.read_text())

    cell_model = "\n".join(sections[s] for s in
                           ("ffc", "temporal", "detection", "model"))
    cell_datagen = "\n".join(sections[s] for s in
                             ("logos", "clean video", "generator"))
    cell_losses_eval = (
        sections["losses"] + "\n"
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
        ("md", MD_SETUP),
        ("code", CELL_GPU),
        ("code", CELL_DEPS),
        ("md", MD_DATA),
        ("code", CELL_DOWNLOAD),
        ("code", CELL_EXTRACT),
        ("md", MD_CODE),
        ("code", CELL_CONFIG),
        ("code", cell_model),
        ("code", cell_datagen),
        ("code", cell_losses_eval),
        ("md", MD_DATAPREP),
        ("code", CELL_DATAPREP),
        ("md", MD_TRAIN),
        ("code", CELL_TRAIN),
        ("md", MD_EVAL),
        ("code", CELL_EVAL),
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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT_NB)
    print(f"wrote {OUT_NB} ({OUT_NB.stat().st_size / 1024:.0f} KB, "
          f"{len(nb.cells)} cells)")
    return nb


def verify(nb):
    # 1. nbformat validation.
    nbformat.validate(nb)
    print("nbformat validate: OK")

    # 2. Every code cell compiles (magic/shell lines stripped first;
    #    whole-cell %%bash cells are shell, not Python — skipped).
    n_code = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        n_code += 1
        src = cell.source
        first = next((ln for ln in src.splitlines() if ln.strip()), "")
        if first.lstrip().startswith("%%"):
            continue  # shell cell (%%bash) — nothing Python to compile
        py_lines = [ln for ln in src.splitlines()
                    if not ln.lstrip().startswith(("!", "%"))]
        compile("\n".join(py_lines), f"<cell {i}>", "exec")
    print(f"compile check: OK ({n_code} code cells)")

    # 3. No secrets, no /kaggle/ paths.
    blob = OUT_NB.read_text()
    for bad in ("token", "password", "api_key", "api-key", "secret",
                "kaggle.json", "/kaggle/"):
        assert bad.lower() not in blob.lower(), f"FORBIDDEN STRING: {bad}"
    print("secret/path scan: OK (no tokens, keys, passwords, /kaggle/ paths)")

    # 4. Colab paths present.
    assert "/content/checkpoint_v3.pt" in blob
    assert "/content/demo_v3.mp4" in blob
    assert "/content/data" in blob and "/content/output" in blob
    print("Colab paths: OK")


if __name__ == "__main__":
    nb = build()
    verify(nb)
    print("BUILD OK")
