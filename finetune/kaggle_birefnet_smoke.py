"""
BiRefNet smoke fine-tune — Kaggle kernel script (PREPARATION ONLY, do not push
without approval).

What it does, end to end, inside a Kaggle GPU kernel:
  1. Installs the BiRefNet dependencies (torch is preinstalled in the image).
  2. Clones the official BiRefNet repo (MIT) fresh inside the kernel.
  3. Patches the cloned config.py for a small smoke run (512x512, batch 2,
     task 'General', data under /kaggle/working).
  4. Streams a 500-image subset of P3M-10k (MIT licence, real human hair
     edges, hand-labelled alpha mattes) from Hugging Face and lays it out in
     the BiRefNet dataset format:  datasets/dis/General/TR-P3M-SMOKE/{im,gt}/.
  5. Downloads the official BiRefNet general weights (MIT, 885 MB
     safetensors) from Hugging Face and loads them into the model.
  6. Runs MAX_STEPS training steps with the repo's own PixLoss
     (BCE + IoU + MAE + SSIM), AdamW lr 1e-5, bf16 autocast.
  7. LOSS GUARD: stops immediately (exit code 2) if the loss is NaN/inf.
  8. Saves a checkpoint to /kaggle/working/ (Kaggle output dir) at the
     halfway step and at the end, plus a train_log.json with the loss curve.

Expected cost: ~0.3-0.5 GPU-hours (mostly setup/downloads; the 80 training
steps are only a few minutes). Fits a Kaggle T4/P100 16 GB GPU.

This script is NOT pushed or launched by whoever writes it. Launch only after
explicit approval, with:
    kaggle kernels push -p <dir containing this file + kernel-metadata.json>
"""

import json
import math
import os
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# Config — edit these for the full run (see FINETUNE_PLAN.md)
# --------------------------------------------------------------------------
N_SUBSET = 500            # P3M-10k train images for the smoke run
MAX_STEPS = 80            # training steps (batch 2 -> 160 samples seen)
BATCH_SIZE = 2
IMG_SIZE = 512            # 512x512 keeps a T4/P100 16GB GPU comfortable
LR = 1e-5                 # fine-tune LR (repo uses 1e-5 for non-DIS tasks)
LOG_EVERY = 10
CKPT_EVERY = 40           # checkpoint every N steps (and at the end)
HF_DATASET = "nobg/P3M-10K"          # P3M-10k mirror, MIT licence
WEIGHTS_REPO = "ZhengPeng7/BiRefNet"  # official general weights, MIT
WEIGHTS_FILE = "model.safetensors"    # 885 MB
WEIGHTS_FALLBACK_REPO = "1038lab/BiRefNet"
WEIGHTS_FALLBACK_FILE = "BiRefNet-general.safetensors"
REPO_URL = "https://github.com/ZhengPeng7/BiRefNet.git"

WORK = "/kaggle/working"
REPO_DIR = os.path.join(WORK, "BiRefNet")
DATA_DIR = os.path.join(WORK, "datasets", "dis", "General", "TR-P3M-SMOKE")
CKPT_DIR = os.path.join(WORK, "ckpts", "birefnet-smoke")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    log(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kw)


# --------------------------------------------------------------------------
# 0. Environment
# --------------------------------------------------------------------------
log("=== BiRefNet smoke fine-tune ===")
log(f"python {sys.version.split()[0]} | cwd={os.getcwd()}")
os.makedirs(WORK, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

import torch  # noqa: E402  (Kaggle image ships torch; fail fast if missing)
log(f"torch {torch.__version__} | cuda available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    log(f"GPU: {torch.cuda.get_device_name(0)} | "
        f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    DEVICE = "cuda"
else:
    log("WARNING: no GPU — smoke run will be very slow on CPU")
    DEVICE = "cpu"

# --------------------------------------------------------------------------
# 1. Dependencies (BiRefNet requirements.txt minus torch/torchvision)
# --------------------------------------------------------------------------
run([sys.executable, "-m", "pip", "install", "-q",
     "timm", "kornia", "einops", "safetensors", "datasets",
     "huggingface_hub", "scikit-image", "opencv-python"])
# NOTE (2026-11-22, smoke v1 failed): do NOT pin numpy<2 here. Downgrading
# numpy 2.x -> 1.26.4 breaks binary compatibility with the Kaggle image's
# pandas and `datasets` cannot even be imported (numpy.dtype size changed).
# Kaggle's numpy 2.x stays; nothing in this run needs numpy 1.x.

# --------------------------------------------------------------------------
# 2. Clone BiRefNet fresh inside the kernel
# --------------------------------------------------------------------------
if not os.path.isdir(REPO_DIR):
    run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR])
else:
    log("BiRefNet repo already present, reusing it")
os.chdir(REPO_DIR)
log(f"repo at {REPO_DIR}")

# --------------------------------------------------------------------------
# 3. Patch the cloned config.py for the smoke run.
#    (String edits on the fresh clone only; the local copy is never touched.)
#    - sys_home_dir -> /kaggle/working  (data + weights live under it)
#    - task 'DIS5K' -> 'General'       (uses our custom dataset folder)
#    - size 1024 -> 512, batch 8 -> 2, compile on -> off (T4-friendly)
# --------------------------------------------------------------------------
with open("config.py") as f:
    cfg = f.read()

edits = [
    ("self.sys_home_dir = [os.path.expanduser('~'), '/workspace'][1]",
     "self.sys_home_dir = '/kaggle/working'"),
    ("self.task = ['DIS5K', 'COD', 'HRSOD', 'General', 'General-2K', 'Matting'][0]",
     "self.task = ['DIS5K', 'COD', 'HRSOD', 'General', 'General-2K', 'Matting'][3]"),
    ("self.size = (1024, 1024) if self.task not in ['General-2K'] else (2560, 1440)",
     "self.size = (512, 512)"),
    ("self.batch_size = 8",
     f"self.batch_size = {BATCH_SIZE}"),
    ("self.compile = True",
     "self.compile = False"),
]
for old, new in edits:
    assert old in cfg, f"config.py pattern not found (repo may have changed): {old!r}"
    cfg = cfg.replace(old, new, 1)
with open("config.py", "w") as f:
    f.write(cfg)
log("config.py patched: task=General, size=512, batch=2, compile=False")

# --------------------------------------------------------------------------
# 4. Data: stream N_SUBSET P3M-10k train rows -> datasets/dis/General/TR-P3M-SMOKE/{im,gt}/
#    P3M-10k masks are soft alpha mattes (0-255); BiRefNet's gt loader reads
#    them as greyscale, which is exactly what the matting-style loss wants.
# --------------------------------------------------------------------------
im_dir = os.path.join(DATA_DIR, "im")
gt_dir = os.path.join(DATA_DIR, "gt")
os.makedirs(im_dir, exist_ok=True)
os.makedirs(gt_dir, exist_ok=True)

existing = [p for p in os.listdir(im_dir) if p.endswith(".png")]
if len(existing) >= N_SUBSET:
    log(f"data already present: {len(existing)} images in {im_dir}")
else:
    log(f"streaming {N_SUBSET} rows from {HF_DATASET} (train split)...")
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    t0 = time.time()
    n = 0
    for row in ds:
        name = f"p3m_{n:05d}.png"
        row["image"].convert("RGB").save(os.path.join(im_dir, name))
        row["mask"].convert("L").save(os.path.join(gt_dir, name))
        n += 1
        if n % 100 == 0:
            log(f"  ...{n}/{N_SUBSET} images saved ({time.time() - t0:.0f}s)")
        if n >= N_SUBSET:
            break
    log(f"data ready: {n} images in {DATA_DIR} ({time.time() - t0:.0f}s)")

# --------------------------------------------------------------------------
# 5. Weights: official BiRefNet general checkpoint (MIT) from Hugging Face
# --------------------------------------------------------------------------
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors.torch import load_file as load_safetensors  # noqa: E402

weights_path = None
for repo, fname in [(WEIGHTS_REPO, WEIGHTS_FILE),
                    (WEIGHTS_FALLBACK_REPO, WEIGHTS_FALLBACK_FILE)]:
    try:
        log(f"downloading weights {repo}/{fname} ...")
        weights_path = hf_hub_download(repo_id=repo, filename=fname)
        log(f"weights at {weights_path} "
            f"({os.path.getsize(weights_path) / 1e6:.0f} MB)")
        break
    except Exception as e:  # noqa: BLE001 - fall through to the mirror
        log(f"  download failed ({e}); trying fallback...")
if weights_path is None:
    raise SystemExit("ERROR: could not download BiRefNet general weights")

# --------------------------------------------------------------------------
# 6. Model + data + loss (BiRefNet's own modules, imported from the clone)
# --------------------------------------------------------------------------
sys.path.insert(0, REPO_DIR)
from config import Config  # noqa: E402
from dataset import MyData  # noqa: E402
from loss import PixLoss  # noqa: E402
from models.birefnet import BiRefNet  # noqa: E402
import torch.nn as nn  # noqa: E402

config = Config()
log(f"config: task={config.task} training_set={config.training_set} "
    f"size={config.size} batch={config.batch_size} "
    f"lambdas={config.lambdas_pix_last}")

model = BiRefNet(bb_pretrained=False)  # full weights loaded below; no backbone download
state = load_safetensors(weights_path)
# Tolerate a possible "module." prefix from DDP-saved checkpoints.
if state and all(k.startswith("module.") for k in state):
    state = {k[len("module."):]: v for k, v in state.items()}
missing, unexpected = model.load_state_dict(state, strict=False)
log(f"weights loaded: {len(state)} tensors | missing={len(missing)} "
    f"unexpected={len(unexpected)}")
if missing:
    log(f"  missing (first 10): {missing[:10]}")
if unexpected:
    log(f"  unexpected (first 10): {unexpected[:10]}")
if len(missing) > 20:
    raise SystemExit(f"ERROR: too many missing keys ({len(missing)}) — "
                     "weights do not match this code version, aborting.")
model = model.to(DEVICE)
model.train()

train_set = MyData(datasets=config.training_set, data_size=config.size,
                   is_train=True)
loader = torch.utils.data.DataLoader(
    train_set, batch_size=config.batch_size, shuffle=True,
    num_workers=2, pin_memory=True, drop_last=True)
log(f"dataloader: {len(train_set)} images, {len(loader)} batches/epoch")

pix_loss = PixLoss()
criterion_gdt = nn.BCELoss() if config.out_ref else None
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR, weight_decay=1e-2)

# --------------------------------------------------------------------------
# 7. Smoke training loop — mirrors train.py::_train_batch (single GPU,
#    no accelerate/DDP), with a NaN loss guard and periodic checkpoints.
# --------------------------------------------------------------------------
loss_history = []
step = 0
t_train = time.time()
use_amp = DEVICE == "cuda"
log(f"starting smoke training: {MAX_STEPS} steps, lr={LR}, amp={use_amp}")

data_iter = iter(loader)
while step < MAX_STEPS:
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        batch = next(data_iter)
    inputs, gts, _class_labels = (b.to(DEVICE) for b in batch)

    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=use_amp):
        scaled_preds, _class_preds = model(inputs)
    # Losses run in fp32 OUTSIDE autocast: BCE (used by both the GDT loss
    # and PixLoss) is unsafe to autocast — PyTorch raises RuntimeError.
    # (Colab run 2026-11-22 crashed on step 1 for exactly this.)
    if config.out_ref:
        (outs_gdt_pred, outs_gdt_label), scaled_preds = scaled_preds
        loss_gdt = 0.0
        for _gdt_pred, _gdt_label in zip(outs_gdt_pred, outs_gdt_label):
            _gdt_pred = nn.functional.interpolate(
                _gdt_pred.float(), size=_gdt_label.shape[2:],
                mode="bilinear", align_corners=True).sigmoid()
            loss_gdt = loss_gdt + criterion_gdt(_gdt_pred,
                                                _gdt_label.float().sigmoid())
    loss_pix, loss_dict = pix_loss([p.float() for p in scaled_preds],
                                   torch.clamp(gts, 0, 1),
                                   pix_loss_lambda=1.0)
    loss = loss_pix + (loss_gdt if config.out_ref else 0.0)
    loss.backward()
    optimizer.step()

    step += 1
    lv = loss.item()
    loss_history.append(lv)

    # ---- LOSS GUARD: stop at once on NaN/inf (per external_training_runs) ----
    if not math.isfinite(lv):
        log(f"LOSS GUARD: loss is {lv} at step {step} — ABORTING run")
        with open(os.path.join(CKPT_DIR, "train_log.json"), "w") as f:
            json.dump({"status": "aborted_nan_loss", "step": step,
                       "loss_history": loss_history}, f, indent=2)
        sys.exit(2)

    if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
        parts = " | ".join(f"{k}: {v:.5g}" for k, v in loss_dict.items())
        log(f"step {step}/{MAX_STEPS} loss={lv:.5g} | {parts} | "
            f"elapsed={time.time() - t_train:.0f}s")

    if step % CKPT_EVERY == 0 or step == MAX_STEPS:
        ckpt = os.path.join(CKPT_DIR, f"birefnet_smoke_step{step}.pth")
        torch.save(model.state_dict(), ckpt)
        log(f"checkpoint saved: {ckpt} ({os.path.getsize(ckpt) / 1e6:.0f} MB)")

# --------------------------------------------------------------------------
# 8. Summary
# --------------------------------------------------------------------------
summary = {
    "status": "ok",
    "steps": step,
    "images": N_SUBSET,
    "img_size": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "loss_first": loss_history[0],
    "loss_last": loss_history[-1],
    "loss_mean_last10": sum(loss_history[-10:]) / min(10, len(loss_history)),
    "train_seconds": round(time.time() - t_train, 1),
    "loss_history": loss_history,
}
with open(os.path.join(CKPT_DIR, "train_log.json"), "w") as f:
    json.dump(summary, f, indent=2)
log("=== SMOKE RUN DONE ===")
log(f"steps={step} loss {loss_history[0]:.5g} -> {loss_history[-1]:.5g} "
    f"(mean last 10: {summary['loss_mean_last10']:.5g}) "
    f"in {summary['train_seconds']}s")
log(f"checkpoints + log in {CKPT_DIR} (Kaggle output: /kaggle/working)")
