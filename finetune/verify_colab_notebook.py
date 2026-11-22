#!/usr/bin/env python3
"""Verify birefnet_smoke_colab.ipynb (static checks + config-patch test).

Checks (each printed PASS/FAIL, exit code 1 on any failure):
  A. Valid nbformat JSON, 5 code cells, no stored outputs, no execution counts.
  B. Every code cell parses as Python (writefile cell: body after the magic
     line; run cell: shell command, checked by exact match instead).
  C. Grep checks on the whole notebook: no "numpy<2", no "/kaggle/working",
     no "DIS5K".
  D. Drive mount cell comes before the training (writefile) cell.
  E. CKPT_DIR is a Drive path in mount/results cells and in the script.
  F. Training design unchanged: P3M-10k, BiRefNet weights (+ fallback),
     500 imgs, 80 steps, batch 2, 512px, LR 1e-5, ckpt every 40,
     loss guard (exit 2), WORK=/content, sys_home_dir '/content'.
  G. Functional test: run the notebook's config-patch block against a copy
     of the real local BiRefNet config.py and assert the patched values.
  H. Diff summary: adapted script vs kaggle_birefnet_smoke.py (printed for
     eyeball review; the changed regions must be only the intended ones).
"""

import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile

FINETUNE_DIR = os.path.expanduser("~/workspace/bg-removal-agentic/finetune")
NB_PATH = os.path.join(FINETUNE_DIR, "birefnet_smoke_colab.ipynb")
SRC_PATH = os.path.join(FINETUNE_DIR, "kaggle_birefnet_smoke.py")
LOCAL_CONFIG = os.path.expanduser("~/workspace/bg-removal-agentic/birefnet/config.py")

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


with open(NB_PATH) as f:
    raw = f.read()
nb = json.loads(raw)

# --- A. Structure -------------------------------------------------------------
check("A1 valid JSON, nbformat 4", nb.get("nbformat") == 4)
cells = nb.get("cells", [])
check("A2 exactly 5 cells", len(cells) == 5, f"found {len(cells)}")
check("A3 all cells are code cells",
      all(c.get("cell_type") == "code" for c in cells))
check("A4 no stored outputs in any cell",
      all(c.get("outputs") in ([], None) for c in cells))
check("A5 no execution counts",
      all(c.get("execution_count") in (None,) for c in cells))

sources = ["".join(c.get("source", [])) for c in cells]

# --- B. Parse -----------------------------------------------------------------
for i, s in enumerate(sources):
    if s.startswith("%%writefile"):
        body = "\n".join(s.splitlines()[1:])
        try:
            compile(body, f"cell{i} (writefile body)", "exec")
            check(f"B{i} writefile cell body parses as Python", True,
                  f"{len(body.splitlines())} lines")
        except SyntaxError as e:
            check(f"B{i} writefile cell body parses as Python", False, str(e))
    elif s.lstrip().startswith("!"):
        check(f"B{i} run cell is the exact launch command",
              s.strip() == "!python3 /content/birefnet_smoke_colab.py", s.strip())
    else:
        try:
            compile(s, f"cell{i}", "exec")
            check(f"B{i} cell parses as Python", True)
        except SyntaxError as e:
            check(f"B{i} cell parses as Python", False, str(e))

# --- C. Forbidden strings -----------------------------------------------------
for bad in ("numpy<2", "/kaggle/working", "DIS5K"):
    check(f"C no {bad!r} anywhere in notebook", bad not in raw,
          f"{raw.count(bad)} occurrence(s)" if bad in raw else "")

# --- D. Order: mount before training ------------------------------------------
mount_idx = next((i for i, s in enumerate(sources) if "drive.mount" in s), None)
write_idx = next((i for i, s in enumerate(sources) if s.startswith("%%writefile")), None)
check("D mount cell exists", mount_idx is not None)
check("D mount cell is cell 1 (index 0)", mount_idx == 0, f"index {mount_idx}")
check("D mount comes before training cell",
      mount_idx is not None and write_idx is not None and mount_idx < write_idx)

# --- E. Drive checkpoint path ---------------------------------------------------
drive_ckpt = "/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts"
check("E mount cell sets Drive CKPT_DIR", drive_ckpt in sources[mount_idx])
check("E results cell uses Drive CKPT_DIR", drive_ckpt in sources[-1])
script = "\n".join(sources[write_idx].splitlines()[1:])
check("E script CKPT_DIR is the Drive path",
      f'CKPT_DIR = "{drive_ckpt}"' in script)
check("E script never writes checkpoints to /content (only Drive)",
      'os.path.join(WORK, "ckpts"' not in script)

# --- F. Training design unchanged ----------------------------------------------
expect = [
    ("F HF dataset nobg/P3M-10K", 'HF_DATASET = "nobg/P3M-10K"' in script),
    ("F weights ZhengPeng7/BiRefNet", 'WEIGHTS_REPO = "ZhengPeng7/BiRefNet"' in script),
    ("F weights fallback 1038lab/BiRefNet",
     'WEIGHTS_FALLBACK_REPO = "1038lab/BiRefNet"' in script),
    ("F N_SUBSET = 500", "N_SUBSET = 500" in script),
    ("F MAX_STEPS = 80", "MAX_STEPS = 80" in script),
    ("F BATCH_SIZE = 2", "BATCH_SIZE = 2" in script),
    ("F IMG_SIZE = 512", "IMG_SIZE = 512" in script),
    ("F LR = 1e-5", "LR = 1e-5" in script),
    ("F CKPT_EVERY = 40", "CKPT_EVERY = 40" in script),
    ("F loss guard sys.exit(2)", "sys.exit(2)" in script),
    ("F WORK = /content", 'WORK = "/content"' in script),
    ("F sys_home_dir patched to /content",
     "self.sys_home_dir = '/content'" in script),
    ("F task set via regex to General",
     '"self.task = \'General\'"' in script and "re.sub" in script),
    ("F repo URL unchanged",
     'REPO_URL = "https://github.com/ZhengPeng7/BiRefNet.git"' in script),
    ("F PixLoss + GDT terms present",
     "pix_loss(" in script and "loss_gdt" in script),
]
for name, ok in expect:
    check(name, ok)

# --- G. Functional test of the config-patch block ------------------------------
with open(SRC_PATH) as f:
    kaggle_src = f.read()
with open(LOCAL_CONFIG) as f:
    orig_cfg = f.read()

# Extract the patch block from the ADAPTED script (from the config read to the
# "config.py patched" log line) and run it against a copy of the real config.
marker_start = '# 3. Patch the cloned config.py'
marker_end = 'log("config.py patched:'
i0 = script.index(marker_start)
i1 = script.index(marker_end)
patch_block = script[i0:i1]
# patch_block ends right before the log line; append the log line itself.
patch_block += 'log("config.py patched: task=General, size=512, batch=2, compile=False")\n'

tmp = tempfile.mkdtemp(prefix="birefnet-cfgtest-")
shutil.copy(LOCAL_CONFIG, os.path.join(tmp, "config.py"))
harness = (
    "import os, re, sys\n"
    "BATCH_SIZE = 2\n"
    "def log(m): print(m)\n"
    + patch_block
)
harness_path = os.path.join(tmp, "run_patch.py")
with open(harness_path, "w") as f:
    f.write(harness)
proc = subprocess.run([sys.executable, harness_path], cwd=tmp,
                      capture_output=True, text=True)
check("G patch block runs without error on real config.py",
      proc.returncode == 0, proc.stderr.strip().splitlines()[-1] if proc.returncode else proc.stdout.strip())
with open(os.path.join(tmp, "config.py")) as f:
    patched = f.read()
for val in ("self.sys_home_dir = '/content'",
            "self.task = 'General'",
            "self.size = (512, 512)",
            "self.batch_size = 2",
            "self.compile = False"):
    check(f"G patched config contains {val}", val in patched)
try:
    compile(patched, "patched config.py", "exec")
    check("G patched config.py still parses as Python", True)
except SyntaxError as e:
    check("G patched config.py still parses as Python", False, str(e))
shutil.rmtree(tmp, ignore_errors=True)

# --- H. Diff vs Kaggle source (for eyeball review) ------------------------------
diff = list(difflib.unified_diff(
    kaggle_src.splitlines(), script.splitlines(),
    fromfile="kaggle_birefnet_smoke.py", tofile="birefnet_smoke_colab.py (embedded)",
    lineterm=""))
added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
print(f"\n[H] diff vs Kaggle source: +{added} / -{removed} lines")
print("\n".join(diff))

failed = [n for n, ok, _ in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed.")
if failed:
    print("FAILED:", failed)
    sys.exit(1)
print("ALL CHECKS PASSED")
