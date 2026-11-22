#!/usr/bin/env python3
"""Validator for the BiRefNet TPU smoke fine-tune kernel.

Checks (all must pass before pushing):
  1. Canonical files exist in finetune/; push-dir copies are byte-identical.
  2. The TPU script compiles (py_compile) and is self-contained (no local
     helper imports — Kaggle `kernels push` uploads ONLY the code file).
  3. XLA usage is correct: torch_xla import with pip fallback, xm.xla_device(),
     xm.optimizer_step(), xm.mark_step(), xm.save() for checkpoints.
  4. No CUDA/GPU path in the training code (no autocast, no .cuda(), no
     pin_memory=True, no num_workers>0).
  5. Smoke scope: MAX_STEPS in 20..50, N_SUBSET small, loss guard present
     (exit 2 on NaN/inf).
  6. Data is P3M-10k only — no DIS5K (non-commercial) anywhere.
  7. Metadata: TPU on, GPU off, internet on, private, correct id/code_file.

Usage: python3 validate_tpu_smoke.py  (exit 0 = all passed)
"""
import hashlib
import json
import py_compile
import re
import sys
from pathlib import Path

FINETUNE = Path.home() / "workspace/bg-removal-agentic/finetune"
PUSH = Path.home() / "workspace/bg-removal-agentic/finetune-tpu"
SCRIPT = "kaggle_birefnet_smoke_tpu.py"
META_CANON = "kernel-metadata-tpu.json"

passed = 0
failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}  {detail}")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# --- 1. Files exist + push-dir copies byte-identical ---
canon_script = FINETUNE / SCRIPT
canon_meta = FINETUNE / META_CANON
push_script = PUSH / SCRIPT
push_meta = PUSH / "kernel-metadata.json"
check("canonical script exists", canon_script.is_file())
check("canonical metadata exists", canon_meta.is_file())
check("push-dir script exists", push_script.is_file())
check("push-dir metadata exists", push_meta.is_file())
if canon_script.is_file() and push_script.is_file():
    check("push-dir script byte-identical",
          md5(canon_script) == md5(push_script))
if canon_meta.is_file() and push_meta.is_file():
    check("push-dir metadata byte-identical",
          md5(canon_meta) == md5(push_meta))

src = canon_script.read_text() if canon_script.is_file() else ""

# --- 2. Compiles + self-contained ---
try:
    py_compile.compile(str(canon_script), doraise=True)
    check("script compiles (py_compile)", True)
except Exception as e:  # noqa: BLE001
    check("script compiles (py_compile)", False, str(e))

# Local helper imports that would NOT reach the kernel (only the code file
# is uploaded). Allow stdlib + pip packages + BiRefNet modules imported
# AFTER the in-kernel clone (config/dataset/loss/models.*).
local_imports = re.findall(r"^(?:from|import)\s+([a-z_][a-z0-9_]*)",
                           src, re.M)
allowed_local = {"config", "dataset", "loss", "models"}
bad_local = [m for m in local_imports
             if m not in allowed_local
             and m not in {"json", "math", "os", "subprocess", "sys", "time",
                           "torch", "torch_xla", "torchvision",
                           "huggingface_hub", "safetensors", "datasets",
                           "numpy", "cv2", "PIL"}]
check("no local helper imports (self-contained)",
      not bad_local, f"bad imports: {bad_local}")
check("no import of template_synth / other project helpers",
      "template_synth" not in src and "realistic_blend" not in src)

# --- 3. XLA usage ---
check("torch_xla import with pip fallback",
      "import torch_xla.core.xla_model as xm" in src
      and "pip" in src and "torch_xla" in src)
check("xm.xla_device() used", "xm.xla_device()" in src)
check("xm.optimizer_step() used", "xm.optimizer_step(optimizer)" in src)
check("xm.mark_step() used", "xm.mark_step()" in src)
check("xm.save() used for checkpoints", "xm.save(model.state_dict()" in src)
check("XLA probe op before heavy work", "XLA probe matmul OK" in src)
check("XLA metrics report saved", "xla_metrics.txt" in src
      and "metrics_report" in src)

# --- 4. No CUDA/GPU path ---
# "autocast" is mentioned in comments/docstring only (explaining its
# absence); the check is for an actual call.
check("no torch.autocast call (CUDA-only)",
      "torch.autocast(" not in src and "with torch.autocast" not in src)
check("no .cuda() calls", ".cuda()" not in src)
check("no torch.cuda references in code path",
      "torch.cuda" not in src)
check("no pin_memory=True", "pin_memory=True" not in src)
check("num_workers=0", "num_workers=0" in src)
check("no torch.compile enabled", "self.compile = False" in src
      or '"self.compile = False"' in src)

# --- 5. Smoke scope + loss guard ---
m = re.search(r"^MAX_STEPS\s*=\s*(\d+)", src, re.M)
steps = int(m.group(1)) if m else -1
check(f"MAX_STEPS in 20..50 (got {steps})", 20 <= steps <= 50)
m = re.search(r"^N_SUBSET\s*=\s*(\d+)", src, re.M)
nsub = int(m.group(1)) if m else -1
check(f"N_SUBSET small (got {nsub})", 0 < nsub <= 500)
check("loss guard aborts on NaN/inf (exit 2)",
      "math.isfinite(lv)" in src and "sys.exit(2)" in src)
check("checkpoint schedule present",
      "CKPT_EVERY" in src and "birefnet_smoke_tpu_step" in src)
check("train_log.json written", "train_log.json" in src)

# --- 6. Data: P3M-10k only, no DIS5K ---
check("P3M-10k dataset referenced", 'HF_DATASET = "nobg/P3M-10K"' in src)
# "DIS5K" may only appear in the section-3 comment and the two
# config-patch pattern strings (old task line + replacement line);
# it must never be a dataset actually used.
dis5k_lines = [ln for ln in src.splitlines() if "DIS5K" in ln]
dis5k_ok = all(
    ln.strip().startswith("#") or "self.task = ['DIS5K'" in ln
    for ln in dis5k_lines
) and len(dis5k_lines) == 3
check(f"DIS5K only in config-patch comment/patterns ({len(dis5k_lines)} lines)",
      dis5k_ok, f"lines: {dis5k_lines}")
check("weights are the MIT BiRefNet general weights",
      'WEIGHTS_REPO = "ZhengPeng7/BiRefNet"' in src)

# --- 7. Metadata ---
meta = {}
if canon_meta.is_file():
    try:
        meta = json.loads(canon_meta.read_text())
        check("metadata is valid JSON", True)
    except Exception as e:  # noqa: BLE001
        check("metadata is valid JSON", False, str(e))
check("metadata id correct",
      meta.get("id") == "zainislamicstudio/birefnet-smoke-finetune-tpu",
      meta.get("id", ""))
check("metadata code_file correct",
      meta.get("code_file") == SCRIPT, meta.get("code_file", ""))
check("TPU enabled", meta.get("enable_tpu") is True)
check("GPU disabled", meta.get("enable_gpu") is False)
check("internet enabled", meta.get("enable_internet") is True)
check("private", meta.get("is_private") is True)
check("kernel_type script", meta.get("kernel_type") == "script")
check("no dataset sources (data streams from HF)",
      meta.get("dataset_sources") in ([], None))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
