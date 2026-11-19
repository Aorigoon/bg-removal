#!/usr/bin/env python3
"""Build the Kaggle variants of v9 from v9_train.py (the Colab script).

Outputs (same directory):
  kaggle_train_v9.py      — Kaggle CPU kernel: NO Drive, outputs to
                            /kaggle/working/v9, v7 checkpoint from the
                            Kaggle input dataset
                            zainislamicstudio/checkpoint-v7
                            (/kaggle/input/checkpoint-v7/checkpoint_v7.pt,
                            fail-fast if missing or under 100 MB).
  kaggle_train_v9_tpu.py  — same script adapted for Kaggle TPU with
                            torch_xla. UNTESTED — for a later run, not
                            tonight.
  kernel-metadata.json    — Kaggle kernel metadata for the CPU kernel.

Every replacement is asserted (old text must match exactly once, unless
expect says otherwise). Run: python3 build_kaggle_v9.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "v9_train.py"
CPU_OUT = HERE / "kaggle_train_v9.py"
TPU_OUT = HERE / "kaggle_train_v9_tpu.py"
META_OUT = HERE / "kernel-metadata.json"


def rep(s, old, new, expect=1):
    n = s.count(old)
    assert n == expect, f"rep failed (found {n}, expected {expect}): {old[:80]!r}"
    return s.replace(old, new)


# =====================================================================
# 1. CPU kernel: v9_train.py -> kaggle_train_v9.py
# =====================================================================

s = SRC.read_text()
assert "v9_train.py" in s, "source is not v9_train.py"

# --- docstring --------------------------------------------------------
# v9_train.py starts with a shebang line, so find the docstring by its
# own delimiters (not by a fixed offset — that cut the docstring short).
doc_start = s.index('"""')
doc_end = s.index('"""', doc_start + 3) + 3
kaggle_doc = '''"""Kaggle CPU kernel: bg-removal v9 — REBALANCED detection-head-only
fine-tune from checkpoint_v7.pt (NOT v8 — v8's head is corrupted by
over-firing). Same recipe as the Colab v9 (v9_train.py), adapted for a
Kaggle CPU kernel so it can run unattended overnight with NO Drive mounts
and NO permission taps.

Differences from v9_train.py:
  * NO Drive anywhere — all outputs go to /kaggle/working/v9
    (checkpoints every 500 steps + final checkpoint_v9.pt + eval +
    real-test + training_log.txt + zip). The kernel's Output tab is
    the download route. stdout/stderr are tee'd to training_log.txt
    from the start of main(), so a failed run can be diagnosed from
    the CLI via `kaggle kernels output` without opening the website.
  * The v7 source checkpoint comes from the Kaggle input dataset
    zainislamicstudio/checkpoint-v7
    (/kaggle/input/checkpoint-v7/checkpoint_v7.pt, 124.8 MB). The
    script fails fast if the file is missing or under 100 MB. NO
    Drive link, NO download — the checkpoint travels as a dataset,
    so the kernel needs no public link at all.
  * Crops come from the Kaggle input dataset
    zainislamicstudio/logodet3k-crops — same 1500 LogoDet-3K crops
    as the Colab runs, as LOOSE PNGs in /kaggle/input/logodet3k-crops/
    (a logodet3k_crops.zip there is also accepted and extracted).
  * DAVIS comes from the Kaggle input dataset lennelenne/davis2017
    (/kaggle/input/davis2017 — frames, or a zip that is extracted).
  * DEVICE=cpu, no GPU assert anywhere. Kaggle CPU needs no quota and
    the 12h session fits the ~3.5h run (2500 steps at ~5 s/step).

Recipe (identical to v9): freeze encoder + ConvGRU + decoder, train
ONLY the detection head (0.47M params); loss = BCE pos_weight 10 +
Dice x2.0 + amplitude penalty x1.0 + NEW false-positive penalty x2.0
(mean(mask^2) over GT-negative pixels — the key term that fixes v8's
over-firing); mix 50% tiled faint watermarks (opacity 0.05-0.20,
squared to weight the faintest) / 20% pasted logos / 30% CLEAN hard
negatives; 2500 steps, lr 5e-5, batch 2, 256px, 70% single-frame /
30% clip_len 8 (half static).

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
s = s[:doc_start] + kaggle_doc + s[doc_end:]

# --- config paths ------------------------------------------------------
s = rep(s, '''V7_CKPT = Path("/content/checkpoint_v7.pt")  # v9 SOURCE: v7 final (NOT v8)
V9_CKPT = Path("/content/checkpoint_v9.pt")  # v9 OUTPUT
DATA = Path("/content/data")
OUT = Path("/content/output")
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"''',
'''# Kaggle paths: NO Drive — everything lives in /kaggle/working/v9 (the
# kernel's output directory, downloadable when the run finishes). No
# permission taps, no mounts — the kernel runs unattended overnight.
WORK = Path("/kaggle/working/v9")
WORK.mkdir(parents=True, exist_ok=True)
# v7 source checkpoint: Kaggle input dataset zainislamicstudio/checkpoint-v7
# (124.8 MB). No Drive link, no download — fail-fast if missing/small.
V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")
V9_CKPT = WORK / "checkpoint_v9.pt"  # v9 OUTPUT
DATA = Path("/kaggle/input")  # DAVIS lives in DATA / "davis2017"
OUT = WORK / "output"
OUT.mkdir(exist_ok=True)
(OUT / "samples").mkdir(exist_ok=True)
DEVICE = "cpu"  # Kaggle CPU kernel — no GPU, no GPU assert anywhere''')

# --- DAVIS download constants -> Kaggle input note ---------------------
s = rep(s, '''DAVIS_URL = ("https://data.vision.ee.ethz.ch/csergi/share/davis/"
             "DAVIS-2017-trainval-480p.zip")
DAVIS_BYTES = 832766765  # 794 MB''',
'''# DAVIS comes from the Kaggle input dataset lennelenne/davis2017
# (/kaggle/input/davis2017 — extracted frames, DAVIS/JPEGImages/480p/)
# — no download. Crops come from zainislamicstudio/logodet3k-crops
# (see setup_data: loose PNGs, or a zip).
CROPS_ZIP = Path("/kaggle/input/logodet3k-crops/logodet3k_crops.zip")
CROPS_IN = Path("/kaggle/input/logodet3k-crops")''')

# --- Drive helpers -> Kaggle no-op / local helpers ---------------------
start = s.index("# Drive backup (set by mount_drive() at the start of main()).")
end = s.index("# ------------------------------------------------------------------- ffc")
kaggle_helpers = '''# Kaggle: no Drive — /kaggle/working/v9 IS the output. The save/restore
# helpers below are no-ops / local-only so the shared training, eval and
# demo code runs unchanged.
DRIVE_OUT = WORK  # alias kept so shared code still works
DRIVE_COPY_FAILED = []


def save_to_drive(local_path):
    """No-op on Kaggle: files already live in /kaggle/working/v9."""
    return Path(local_path).exists()


def restore_from_drive(name, dest_dir):
    """Local-only restore: look for the file in WORK (same session)."""
    src = WORK / name
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    if src.exists():
        shutil.copy(src, dest)
        print(f"restored {name} from {WORK}")
        return dest
    return None


def restore_latest_from_drive(pattern, dest_dir):
    """Local-only: latest matching checkpoint already in dest_dir."""
    cands = sorted(Path(dest_dir).glob(pattern))
    if not cands:
        return None
    return cands[-1]


def save_to_drive_sub(local_path, subdir):
    """No-op on Kaggle: real-test files already live in OUT/real-test."""
    return Path(local_path).exists()


class Tee:
    """Write to two streams at once (console + log file), flushing each
    write so a crash never loses buffered output."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def setup_logging(log_path):
    """Tee stdout AND stderr to log_path (console keeps working).

    Install FIRST in main() — the log then holds the startup lines
    (device, data paths, checkpoint download), per-500-step progress
    and the final eval + acceptance verdict, so a failed run can be
    diagnosed from the CLI via `kaggle kernels output` without opening
    the website. Returns the file handle (open until process exit)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.stdout, f)
    sys.stderr = Tee(sys.stderr, f)
    return f


def check_v7_checkpoint():
    """Fail-fast check for the v7 source checkpoint (Kaggle input
    dataset zainislamicstudio/checkpoint-v7 — no Drive link, no
    download)."""
    assert V7_CKPT.exists(), (
        f"FAIL FAST: {V7_CKPT} is missing — check the kernel's "
        f"dataset_sources (zainislamicstudio/checkpoint-v7).")
    size = V7_CKPT.stat().st_size
    assert size >= 100_000_000, (
        f"FAIL FAST: {V7_CKPT} is only {size} bytes (< 100 MB) — "
        f"expected the ~125 MB v7 checkpoint.")
    print(f"v7 checkpoint ready: {V7_CKPT} ({size / 1e6:.0f} MB)")


'''
s = s[:start] + kaggle_helpers + s[end:]

# --- setup_data: Kaggle inputs -----------------------------------------
start = s.index("def setup_data():")
end = s.index("def zip_outputs():")
s = s[:start] + '''def setup_data():
    """Kaggle inputs: DAVIS from /kaggle/input/davis2017 (frames, or a
    zip to extract), crops from /kaggle/input/logodet3k-crops (loose
    PNGs, or a logodet3k_crops.zip to extract).
    Returns (crops_ok, crops_dir, davis_dir)."""
    davis_in = DATA / "davis2017"
    has_frames = davis_in.exists() and bool(list(davis_in.rglob("*.jpg")))
    if has_frames:
        n = len(list(davis_in.rglob("*.jpg")))
        print(f"DAVIS ready: {n} frames in {davis_in}")
        davis_dir = davis_in
    else:
        zips = sorted(davis_in.glob("*.zip")) if davis_in.exists() else []
        assert zips, (
            f"No DAVIS frames or zip in {davis_in} — check the kernel's "
            f"dataset_sources (lennelenne/davis2017).")
        davis_dir = WORK / "davis2017"
        if not (davis_dir.exists() and bool(list(davis_dir.rglob("*.jpg")))):
            print(f"extracting DAVIS zip {zips[0].name} ...", flush=True)
            subprocess.run(["unzip", "-q", "-o", str(zips[0]), "-d",
                            str(davis_dir)], check=True)
        print(f"DAVIS ready: extracted to {davis_dir}")

    crops_dir = WORK / "crops"
    crops_ok = False
    if CROPS_ZIP.exists():
        crops_dir.mkdir(parents=True, exist_ok=True)
        if len(list(crops_dir.rglob("*.png"))) < 100:
            print(f"extracting crops zip ({CROPS_ZIP.stat().st_size / 1e6:.0f} MB) ...")
            subprocess.run(["unzip", "-q", "-o", str(CROPS_ZIP), "-d",
                            str(crops_dir)], check=True)
        n_png = len(list(crops_dir.rglob("*.png")))
        if n_png >= 100:
            crops_ok = True
            print(f"LogoDet-3K crops ready: {n_png} PNGs in {crops_dir}")
        else:
            print(f"crops zip had only {n_png} PNGs — using procedural fallback")
    elif CROPS_IN.exists() and len(list(CROPS_IN.rglob("*.png"))) >= 100:
        # Loose PNGs: the dataset was uploaded extracted (no zip).
        crops_dir = CROPS_IN
        n_png = len(list(crops_dir.rglob("*.png")))
        crops_ok = True
        print(f"LogoDet-3K crops ready: {n_png} loose PNGs in {crops_dir}")
    else:
        print(f"No crops zip or PNGs in {CROPS_IN} — using procedural-logo fallback")
    print(f"CROPS_OK = {crops_ok}")
    return crops_ok, crops_dir, davis_dir


''' + s[end:]

# --- zip_outputs: WORK paths -------------------------------------------
start = s.index("def zip_outputs():")
end = s.index("def real_image_eval(model):")
s = s[:start] + '''def zip_outputs():
    """Zip the v9 deliverables into /kaggle/working/v9 (kernel output)."""
    zip_path = WORK / "bg_removal_v9_outputs.zip"
    if zip_path.exists():
        zip_path.unlink()
    files = [V9_CKPT, WORK / "demo_v9.mp4"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if f.exists():
                zf.write(f, arcname=f.name)
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(WORK)))
    print(f"zip saved: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")


''' + s[end:]

# --- real_image_eval docstring ------------------------------------------
s = rep(s, "image per size to output/real-test/ AND Drive bg-removal-v9/real-test/.\"\"\"",
        "image per size to output/real-test/ (kernel output).\"\"\"")

# --- main(): Kaggle adaptations -----------------------------------------
s = rep(s, '''    mount_drive()  # DRIVE-FIRST: fail fast if Drive is not mounted.
    # Tee all output to the Drive log from here on (device, data paths,
    # checkpoint restore, per-500-step progress, eval + verdict).
    setup_logging(DRIVE_OUT / "training_log.txt")
    print("device:", DEVICE)''',
'''    # Tee all output to the log from here on (device, data paths,
    # checkpoint download, per-500-step progress, eval + verdict) — a
    # failed run can be diagnosed from the CLI via
    # `kaggle kernels output` without opening the website.
    setup_logging(WORK / "training_log.txt")
    print("device:", DEVICE)
    print(f"Kaggle CPU kernel — all outputs go to {WORK}")''')
s = rep(s, "    # --- 1. Data (reuse /content/data from an earlier run if present) ---",
        "    # --- 1. Data (Kaggle inputs — no downloads except the checkpoint) ---")
s = rep(s, "    CROPS_OK, CROPS_DIR = setup_data()",
        "    CROPS_OK, CROPS_DIR, DAVIS_DIR = setup_data()")
s = rep(s, '''    # Real LogoDet-3K crops: from the uploaded zip (prepared from the Kaggle
    # data-kernel output). v3's direct download was too slow (~100MB of 3GB
    # in 25 min), so v4 takes the crops as a zip instead.''',
'''    # Real LogoDet-3K crops: from the Kaggle input dataset
    # zainislamicstudio/logodet3k-crops (same 1500 crops as the Colab
    # runs, extracted by setup_data).''')
s = rep(s, '    folders = find_frame_folders(DATA / "davis2017")',
        "    folders = find_frame_folders(DAVIS_DIR)")
s = rep(s, '''    restore_v7("checkpoint_v7.pt", "/content")
    assert V7_CKPT.exists(), (
        f"FAIL FAST: {V7_CKPT} is missing — v9 fine-tunes from the v7 "
        f"final checkpoint. It must be in /content or in Drive "
        f"MyDrive/bg-removal-v7/. Refusing to train from scratch.")
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: no GPU — 2500 steps on CPU will take many hours. "
              "Run this in a Colab runtime with a T4 instead.")''',
'''    check_v7_checkpoint()  # Kaggle dataset input, fail-fast
    assert V7_CKPT.exists(), (
        f"FAIL FAST: {V7_CKPT} is missing — v9 fine-tunes from the v7 "
        f"final checkpoint (Kaggle dataset zainislamicstudio/checkpoint-v7).")
    print(f"device: {DEVICE} (Kaggle CPU kernel — 2500 steps take ~3.5h)")''')
s = rep(s, '''    restore_from_drive("checkpoint_v9.pt", "/content")
    restore_latest_from_drive("checkpoint_v9_step*.pt", OUT)''',
'''    # No cross-run resume on Kaggle (/kaggle/working is fresh per run) —
    # the checks below only matter if the script re-runs in one session.''')
s = rep(s, '    imageio.mimsave("/content/demo_v9.mp4", demo_frames, fps=8,',
        '    imageio.mimsave(str(WORK / "demo_v9.mp4"), demo_frames, fps=8,')
s = rep(s, '    save_to_drive("/content/demo_v9.mp4")',
        '    save_to_drive(WORK / "demo_v9.mp4")')
s = rep(s, '    print(f"demo saved: /content/demo_v9.mp4 "',
        '    print(f"demo saved: {WORK / \'demo_v9.mp4\'} "')
s = rep(s, '''    print(f"  Drive backup : {DRIVE_OUT} (copies failed: {DRIVE_COPY_FAILED or 'none'})")''',
        '''    print(f"  Output dir   : {WORK} (kernel output — download from the Output tab)")''')
s = rep(s, '''         "drive_folder": str(DRIVE_OUT),
         "drive_copy_failed": DRIVE_COPY_FAILED,''',
        '''         "output_dir": str(WORK),''')
s = rep(s, '''    print("Done. bg_removal_v9_outputs.zip is in /content AND in Drive "
          "(MyDrive/bg-removal-v9/).")''',
'''    print("=" * 56)
    print("KAGGLE v9 RUN COMPLETE — outputs in /kaggle/working/v9 "
          "(download from the kernel's Output tab):")
    print(f"  checkpoint: {V9_CKPT}")
    print(f"  zip: {WORK / 'bg_removal_v9_outputs.zip'}")
    print(f"  synthetic: {'PASS' if passed else 'FAIL'} "
          f"(IoU {eval_metrics['mask_iou']:.3f} vs 0.3, "
          f"PSNR {eval_metrics['psnr']:.2f} vs 25)")
    print(f"  dense real test: {'ACCEPTED' if dense_ok else 'NOT ACCEPTED'} "
          f"(frac>0.5 {dense_frac512:.4f} vs 0.10, "
          f"real mask_mean {real_mean:.4f} vs 0.30)")
    print("=" * 56)''')

# --- sanity: no Colab/Drive leftovers -----------------------------------
assert "google.colab" not in s, "colab import left in Kaggle script"
assert "drive.mount" not in s, "drive.mount left in Kaggle script"
assert "/content" not in s, "/content path left in Kaggle script"
assert "MyDrive" not in s, "MyDrive left in Kaggle script"
assert "restore_v7" not in s, "restore_v7 left in Kaggle script"
assert "mount_drive" not in s, "mount_drive left in Kaggle script"
assert 'V7_CKPT = Path("/kaggle/input/checkpoint-v7/checkpoint_v7.pt")' in s
assert 'DEVICE = "cpu"' in s
assert "gdown" not in s, "gdown left in Kaggle script (Drive link revoked)"
assert "drive.google.com" not in s, "Drive link left in Kaggle script"
assert "PLACEHOLDER" not in s, "placeholder left in Kaggle script"
assert "CHECKPOINT_URL" not in s, "CHECKPOINT_URL left in Kaggle script"
assert "def check_v7_checkpoint" in s
assert "100_000_000" in s
assert "def setup_data" in s and "return crops_ok, crops_dir, davis_dir" in s
CPU_OUT.write_text(s)
print(f"wrote {CPU_OUT} ({len(s.splitlines())} lines)")

# =====================================================================
# 2. TPU kernel: kaggle_train_v9.py -> kaggle_train_v9_tpu.py (UNTESTED)
# =====================================================================

t = CPU_OUT.read_text()

# --- docstring: UNTESTED warning ----------------------------------------
t = rep(t, '''"""Kaggle CPU kernel: bg-removal v9 — REBALANCED detection-head-only
fine-tune from checkpoint_v7.pt (NOT v8 — v8's head is corrupted by
over-firing). Same recipe as the Colab v9 (v9_train.py), adapted for a
Kaggle CPU kernel so it can run unattended overnight with NO Drive mounts
and NO permission taps.''',
'''"""Kaggle TPU kernel: bg-removal v9 — REBALANCED detection-head-only
fine-tune from checkpoint_v7.pt (NOT v8 — v8's head is corrupted by
over-firing).

!!! UNTESTED — DO NOT RUN TONIGHT. This is the Kaggle CPU kernel
(kaggle_train_v9.py) adapted for a Kaggle TPU (torch_xla) for a LATER
run. It has never been executed on a TPU: the XLA changes below are
the standard adaptation (xm.xla_device, xm.optimizer_step,
xm.mark_step, xm.save, CPU-side checkpoint loads) but the script has
NOT been smoke-tested on a real TPU, and the earlier TPU smoke test
for this project FAILED with non-finite loss. Treat it as a draft:
run it on a short 10-step TPU test first and watch the loss before
committing a full 2500-step run.

TPU notes:
  * Batches are built on the fly by make_batch (no torch DataLoader),
    so torch_xla's parallel_loader has nothing to wrap — it is
    imported (as pl) for a future DataLoader conversion and is
    deliberately unused here.
  * The loss is computed on the XLA device; .item() calls force the
    sync, so printed metrics are real.
  * Checkpoints load with map_location="cpu" and are saved with
    xm.save (plain torch.save of XLA tensors is not reliable).''')

# --- torch_xla imports ----------------------------------------------------
t = rep(t, '''import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont''',
'''import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
# TPU (torch_xla) — UNTESTED, see the header. pl is imported for a
# future DataLoader conversion; the manual make_batch pipeline has no
# DataLoader to wrap, so it is deliberately unused here.
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl  # noqa: F401''')

# --- DEVICE ----------------------------------------------------------------
t = rep(t, '''    print(f"Kaggle CPU kernel — all outputs go to {WORK}")''',
        '''    print(f"Kaggle TPU kernel (UNTESTED) — all outputs go to {WORK}")''')
t = rep(t, 'DEVICE = "cpu"  # Kaggle CPU kernel — no GPU, no GPU assert anywhere',
        'DEVICE = xm.xla_device()  # TPU (torch_xla) — UNTESTED, see header')
t = rep(t, '    print(f"device: {DEVICE} (Kaggle CPU kernel — 2500 steps take ~3.5h)")',
        '    print(f"device: {DEVICE} (Kaggle TPU kernel — UNTESTED)")')

# --- optimizer step + mark_step --------------------------------------------
t = rep(t, '''            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()''',
'''            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            xm.optimizer_step(opt)  # TPU: optimizer step via XLA
            sched.step()
            xm.mark_step()  # TPU: flush the lazy-execution graph each step''')

# --- checkpoint loads: CPU side --------------------------------------------
t = rep(t, 'map_location=DEVICE', 'map_location="cpu"', expect=3)

# --- checkpoint saves: xm.save ----------------------------------------------
t = rep(t, 'torch.save({', 'xm.save({', expect=2)

# --- sanity ------------------------------------------------------------------
assert "xm.xla_device()" in t
assert "xm.optimizer_step(opt)" in t
assert "xm.mark_step()" in t
assert "xm.save({" in t
assert "torch_xla" in t
assert "UNTESTED" in t
assert "parallel_loader" in t
assert "torch.save({" not in t
TPU_OUT.write_text(t)
print(f"wrote {TPU_OUT} ({len(t.splitlines())} lines)")

# =====================================================================
# 3. kernel-metadata.json
# =====================================================================

meta = {
    "id": "zainislamicstudio/bg-removal-v9-cpu",
    "title": "bg-removal v9 CPU",
    "code_file": "kaggle_train_v9.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": ["lennelenne/davis2017",
                        "zainislamicstudio/logodet3k-crops",
                        "zainislamicstudio/checkpoint-v7"],
    "competition_sources": [],
    "kernel_sources": [],
}
META_OUT.write_text(json.dumps(meta, indent=2) + "\n")
print(f"wrote {META_OUT}")
print("build_kaggle_v9.py OK")
