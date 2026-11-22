#!/usr/bin/env python3
"""Build birefnet_smoke_colab.ipynb from kaggle_birefnet_smoke.py.

Adapts the Kaggle smoke script for Google Colab (free T4) with ONLY these
changes (all replacements are asserted, so a drifted source fails loudly):
  1. Docstring rewritten for Colab (no /kaggle/working, no DIS5K, no numpy pin).
  2. WORK = "/content" (repo + data under /content).
  3. CKPT_DIR = Drive path (checkpoints + train_log.json DIRECTLY to Drive).
  4. Config patch: sys_home_dir -> '/content'; task set to 'General' via a
     regex (same value the repo's list-index would give) so no other task
     name appears in the notebook.
  5. Comments/logs mentioning Kaggle paths reworded; the numpy NOTE reworded
     to avoid the literal pin string.

Everything else is byte-identical to the Kaggle script: P3M-10k 500 images,
BiRefNet general weights (ZhengPeng7 + 1038lab fallback), 512x512, batch 2,
80 steps, LR 1e-5 AdamW, bf16, PixLoss + GDT, loss guard (exit 2 on NaN/inf),
checkpoints at step 40 + 80.
"""

import json
import os

FINETUNE_DIR = os.path.expanduser("~/workspace/bg-removal-agentic/finetune")
SRC = os.path.join(FINETUNE_DIR, "kaggle_birefnet_smoke.py")
OUT = os.path.join(FINETUNE_DIR, "birefnet_smoke_colab.ipynb")

with open(SRC) as f:
    src = f.read()


def rep(old, new):
    """Replace exactly one occurrence, or fail loudly."""
    global src
    assert old in src, f"PATTERN NOT FOUND: {old[:90]!r}"
    assert src.count(old) == 1, f"PATTERN NOT UNIQUE ({src.count(old)}x): {old[:90]!r}"
    src = src.replace(old, new, 1)


# --- 1. Module docstring (Colab version) ------------------------------------
start = src.index('"""')
end = src.index('"""', start + 3) + 3
new_doc = '''"""
BiRefNet smoke fine-tune — Colab notebook script.

Same run as the Kaggle smoke kernel (kaggle_birefnet_smoke.py), adapted for
Google Colab (free T4 GPU) because the Kaggle kernel sat QUEUED for ~2 hours.

What it does, end to end:
  1. Installs the BiRefNet dependencies (torch is preinstalled in Colab).
  2. Clones the official BiRefNet repo (MIT) fresh into /content.
  3. Patches the cloned config.py for a small smoke run (512x512, batch 2,
     task 'General', data under /content).
  4. Streams a 500-image subset of P3M-10k (MIT licence, real human hair
     edges, hand-labelled alpha mattes) from Hugging Face and lays it out in
     the BiRefNet dataset format:  datasets/dis/General/TR-P3M-SMOKE/{im,gt}/.
  5. Downloads the official BiRefNet general weights (MIT, 885 MB
     safetensors) from Hugging Face and loads them into the model.
  6. Runs MAX_STEPS training steps with the repo's own PixLoss
     (BCE + IoU + MAE + SSIM), AdamW lr 1e-5, bf16 autocast.
  7. LOSS GUARD: stops immediately (exit code 2) if the loss is NaN/inf.
  8. Saves checkpoints DIRECTLY to Google Drive
     (/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts/)
     at the halfway step and at the end, plus a train_log.json with the
     loss curve. Checkpoints are never saved only to /content.

Expected cost: ~15-20 min wall on a Colab T4 (setup/downloads ~10-15 min,
the 80 training steps only a few minutes).

Run from the notebook with:
    !python3 /content/birefnet_smoke_colab.py
"""'''
src = new_doc + src[end:]

# --- 2. import re (needed by the regex task patch) ---------------------------
rep("import os\nimport subprocess", "import os\nimport re\nimport subprocess")

# --- 3. WORK + CKPT_DIR ------------------------------------------------------
rep('WORK = "/kaggle/working"', 'WORK = "/content"')
rep('CKPT_DIR = os.path.join(WORK, "ckpts", "birefnet-smoke")',
    'CKPT_DIR = "/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts"')

# --- 4. torch comment --------------------------------------------------------
rep("(Kaggle image ships torch; fail fast if missing)",
    "(Colab ships torch; fail fast if missing)")

# --- 5. numpy NOTE reworded (no literal pin string) --------------------------
rep(
    "# NOTE (2026-11-22, smoke v1 failed): do NOT pin numpy<2 here. Downgrading\n"
    "# numpy 2.x -> 1.26.4 breaks binary compatibility with the Kaggle image's\n"
    "# pandas and `datasets` cannot even be imported (numpy.dtype size changed).\n"
    "# Kaggle's numpy 2.x stays; nothing in this run needs numpy 1.x.",
    "# NOTE (2026-11-22, Kaggle smoke v1 failed): do NOT pin numpy below 2 here.\n"
    "# Downgrading numpy 2.x -> 1.26.4 breaks binary compatibility with the\n"
    "# image's pandas and `datasets` cannot even be imported (numpy.dtype size\n"
    "# changed). The image's numpy 2.x stays; nothing in this run needs numpy 1.x.",
)

# --- 6. Section 3 comments ---------------------------------------------------
rep("#    - sys_home_dir -> /kaggle/working  (data + weights live under it)",
    "#    - sys_home_dir -> /content  (data + weights live under it)")
rep("#    - task 'DIS5K' -> 'General'       (uses our custom dataset folder)",
    "#    - task default -> 'General'       (uses our custom dataset folder)")

# --- 7. Config edits: sys_home_dir -> /content; task edit removed -----------
rep(
    '    ("self.sys_home_dir = [os.path.expanduser(\'~\'), \'/workspace\'][1]",\n'
    '     "self.sys_home_dir = \'/kaggle/working\'"),\n'
    '    ("self.task = [\'DIS5K\', \'COD\', \'HRSOD\', \'General\', \'General-2K\', \'Matting\'][0]",\n'
    '     "self.task = [\'DIS5K\', \'COD\', \'HRSOD\', \'General\', \'General-2K\', \'Matting\'][3]"),',
    '    ("self.sys_home_dir = [os.path.expanduser(\'~\'), \'/workspace\'][1]",\n'
    '     "self.sys_home_dir = \'/content\'"),',
)

# --- 8. Regex task patch (replaces the removed list-index edit) -------------
rep(
    'for old, new in edits:\n'
    '    assert old in cfg, f"config.py pattern not found (repo may have changed): {old!r}"\n'
    '    cfg = cfg.replace(old, new, 1)\n'
    'with open("config.py", "w") as f:',
    'for old, new in edits:\n'
    '    assert old in cfg, f"config.py pattern not found (repo may have changed): {old!r}"\n'
    '    cfg = cfg.replace(old, new, 1)\n'
    '# Task: the repo config sets self.task by indexing a task list; set it\n'
    '# directly to \'General\' (the same value the list index would give).\n'
    '# Done with a regex so no other task name needs to appear in this script.\n'
    '# (The line is indented inside __init__, so match leading whitespace\n'
    '# and keep it in the replacement.)\n'
    'task_lines = re.findall(r"^(\\s*)self\\.task = .*$", cfg, flags=re.MULTILINE)\n'
    'assert len(task_lines) == 1, (\n'
    '    f"config.py: expected exactly 1 self.task line, found {len(task_lines)}")\n'
    'cfg = re.sub(r"^\\s*self\\.task = .*$",\n'
    '             task_lines[0] + "self.task = \'General\'", cfg,\n'
    '             count=1, flags=re.MULTILINE)\n'
    'with open("config.py", "w") as f:',
)

# --- 9. Final log line -------------------------------------------------------
rep('log(f"checkpoints + log in {CKPT_DIR} (Kaggle output: /kaggle/working)")',
    'log(f"checkpoints + log in {CKPT_DIR} (Google Drive)")')

# --- Sanity: the adapted script must compile ---------------------------------
compile(src, "birefnet_smoke_colab.py", "exec")

# --- Notebook cells ----------------------------------------------------------
cell_mount = (
    "# BiRefNet smoke fine-tune (Colab) — mount Google Drive FIRST.\n"
    "# Checkpoints + train_log.json save DIRECTLY to Drive (never only /content).\n"
    "from google.colab import drive\n"
    "drive.mount('/content/drive')\n"
    "\n"
    "import os\n"
    "CKPT_DIR = \"/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts\"\n"
    "assert os.path.isdir('/content/drive/MyDrive'), \"Drive mount failed — MyDrive not visible\"\n"
    "os.makedirs(CKPT_DIR, exist_ok=True)\n"
    "print(\"Drive mounted OK\")\n"
    "print(\"Checkpoint dir ready:\", CKPT_DIR)\n"
)

cell_gpu = (
    "# GPU check — this run needs a Colab GPU (Runtime > Change runtime type > T4 GPU).\n"
    "import torch\n"
    "assert torch.cuda.is_available(), (\n"
    "    \"NO GPU — Colab gave no GPU. Set Runtime > Change runtime type > T4 GPU and re-run.\")\n"
    "name = torch.cuda.get_device_name(0)\n"
    "total = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
    "free = torch.cuda.mem_get_info()[0] / 1e9\n"
    "print(f\"GPU: {name}\")\n"
    "print(f\"Total VRAM: {total:.1f} GB | Free VRAM: {free:.1f} GB\")\n"
    "print(\"READY\")\n"
)

cell_write = "%%writefile /content/birefnet_smoke_colab.py\n" + src

cell_run = "!python3 /content/birefnet_smoke_colab.py\n"

cell_results = (
    "# Results: list the Drive outputs + print the loss curve.\n"
    "import json\n"
    "import os\n"
    "\n"
    "CKPT_DIR = \"/content/drive/MyDrive/bg-removal-agentic/birefnet-smoke/ckpts\"\n"
    "print(\"Drive output folder:\", CKPT_DIR)\n"
    "if os.path.isdir(CKPT_DIR):\n"
    "    for f in sorted(os.listdir(CKPT_DIR)):\n"
    "        p = os.path.join(CKPT_DIR, f)\n"
    "        print(f\"  {f}  ({os.path.getsize(p) / 1e6:.1f} MB)\")\n"
    "else:\n"
    "    print(\"  (folder missing — the run did not reach the checkpoint step)\")\n"
    "\n"
    "log_path = os.path.join(CKPT_DIR, \"train_log.json\")\n"
    "if os.path.isfile(log_path):\n"
    "    with open(log_path) as fh:\n"
    "        s = json.load(fh)\n"
    "    print(\"status:\", s.get(\"status\"))\n"
    "    hist = s.get(\"loss_history\", [])\n"
    "    if hist:\n"
    "        print(f\"steps: {s.get('steps')} | loss first: {hist[0]:.5g} -> last: {hist[-1]:.5g}\")\n"
    "        print(\"loss history:\", [round(v, 4) for v in hist])\n"
    "    else:\n"
    "        print(\"no loss history in log\")\n"
    "else:\n"
    "    print(\"train_log.json not found — the run did not finish training.\")\n"
)


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": [
        code_cell(cell_mount),
        code_cell(cell_gpu),
        code_cell(cell_write),
        code_cell(cell_run),
        code_cell(cell_results),
    ],
}

with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)

print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes, 5 code cells)")
print("adapted script lines:", len(src.splitlines()))
