#!/usr/bin/env python3
"""build_v17_gpu_train.py — build kaggle_train_v17_gpu.py from
kaggle_train_v17_tpu.py by replacing ONLY the device/plumbing
(torch_xla -> CUDA). The recipe is identical: the TPU script is the
source of truth and every replacement below is exact-text with an
assert on the number of occurrences, so a drifted TPU script fails
loudly instead of silently producing a wrong GPU script.

Also writes kernel-metadata-v17-gpu.json (GPU on, TPU off, 4 dataset
sources — checkpoint-v16 is NOT a source: the dataset does not
exist yet; the script still tries find_input_file("checkpoint_v16.pt")
first and falls back to v7).

Usage: python build_v17_gpu_train.py
"""
import difflib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kaggle_train_v17_tpu.py"
DST = HERE / "kaggle_train_v17_gpu.py"
META = HERE / "kernel-metadata-v17-gpu.json"

REPLACEMENTS = [
    # (old, new, expected_count, label)
    ('"""Kaggle TPU kernel: bg-removal v17',
     '"""Kaggle GPU kernel: bg-removal v17', 1, "docstring title"),
    ("procedural-crops fallback. Datasets: lennelenne/davis2017,\n"
     "zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n"
     "zainislamicstudio/checkpoint-v16, zainislamicstudio/real-watermark-dataset.\n"
     "DEVICE = xm.xla_device() (TPU via torch_xla).",
     "procedural-crops fallback. Datasets: lennelenne/davis2017,\n"
     "zainislamicstudio/logodet3k-crops, zainislamicstudio/checkpoint-v7,\n"
     "zainislamicstudio/real-watermark-dataset. (checkpoint-v16 is NOT a\n"
     "kernel source — the dataset does not exist yet; the script still\n"
     "tries find_input_file(\"checkpoint_v16.pt\") first and falls back\n"
     "to v7 if it is missing.)\n"
     "DEVICE = torch.device(\"cuda\") (Kaggle GPU — CUDA).",
     1, "docstring datasets + device line"),
    ("Kernel metadata: kernel-metadata-v17-tpu.json in this directory.",
     "Kernel metadata: kernel-metadata-v17-gpu.json in this directory.",
     1, "metadata filename"),
    ("kaggle_train_v17_tpu.py + realistic_blend.py + the metadata>.",
     "kaggle_train_v17_gpu.py + realistic_blend.py + the metadata>.",
     1, "push line"),
    ("# TPU (torch_xla). Batches are built on the fly by make_batch (no\n"
     "# torch DataLoader), so torch_xla's parallel_loader has nothing to\n"
     "# wrap. The loss is computed on the XLA device; .item() calls force\n"
     "# the sync, so printed metrics are real.",
     "# GPU (CUDA, torch.cuda). Batches are built on the fly by make_batch\n"
     "# (no torch DataLoader). The loss is computed on the CUDA device;\n"
     "# .item() calls force the sync, so printed metrics are real.",
     1, "device comment block"),
    ("import torch_xla.core.xla_model as xm\n", "", 1, "remove xla import"),
    ("DEVICE = xm.xla_device()  # TPU (torch_xla)",
     "DEVICE = torch.device(\"cuda\")  # Kaggle GPU kernel — CUDA (torch.cuda)\n"
     "assert torch.cuda.is_available(), \"CUDA not available — this is a GPU kernel\"",
     1, "device assignment"),
    ('    print(f"Kaggle TPU kernel — all outputs go to {WORK}")',
     '    print(f"Kaggle GPU kernel — all outputs go to {WORK}")',
     1, "kernel banner print"),
    ('    print(f"device: {DEVICE} (Kaggle TPU kernel — full-unfreeze 6000 steps, base {BASE_NAME})")',
     '    print(f"device: {DEVICE} (Kaggle GPU kernel — full-unfreeze 6000 steps, base {BASE_NAME})")\n'
     '    print(f"gpu: {torch.cuda.get_device_name(0)}")',
     1, "device print + gpu name"),
    ("            xm.optimizer_step(opt)  # TPU: optimizer step via XLA\n"
     "            xm.mark_step()  # TPU: flush the lazy-execution graph each step",
     "            opt.step()  # GPU: standard optimizer step",
     1, "optimizer step"),
    ('                xm.save({"step": step, "model": model.state_dict(),',
     '                torch.save({"step": step, "model": model.state_dict(),',
     1, "intermediate checkpoint save"),
    ('        xm.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),',
     '        torch.save({"step": STEPS, "model": model.state_dict(), "opt": opt.state_dict(),',
     1, "final checkpoint save"),
]

META_JSON = {
    "code_file": "kaggle_train_v17_gpu.py",
    "competition_sources": [],
    "dataset_sources": [
        "lennelenne/davis2017",
        "zainislamicstudio/logodet3k-crops",
        "zainislamicstudio/checkpoint-v7",
        "zainislamicstudio/real-watermark-dataset",
    ],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": "zainislamicstudio/bg-removal-v17-gpu",
    "is_private": True,
    "kernel_sources": [],
    "kernel_type": "script",
    "language": "python",
    "title": "bg-removal v17 gpu",
}

# Recipe markers that must survive the transformation untouched.
RECIPE_MARKERS = [
    "STEPS = 6000", "LR_BACKBONE = 5e-5", "LR_HEAD = 5e-5",
    "BATCH_SIZE = 2", "SIZE = 256", "CLIP_LEN = 8",
    "CKPT_EVERY = 1500", "REAL_BATCH_FRAC = 0.30",
    "POS_WEIGHT = 25", "DICE_WEIGHT = 2.0", "AMP_WEIGHT = 1.0",
    "FP_WEIGHT = 1.0", "def v17_losses", "v17_losses(out, batch)",
    "load_real_watermark_dataset", "def real_mask_eval",
    "def real_clip", "def overlay_watermark_synth",
    "mode < 0.25", "0.08 + 0.37 * rng.random()",
    "rng.randint(18, 40)", "0.10 + 0.25 * rng.random()",
    "rng.randint(48, 90)", "make_large_diagonal_watermark",
    "overlay_large_diagonal_watermark", "dice_pos", "iou_pos",
    "real_frac", "eval_results_v17.json", "results_summary_v17.json",
    "real_mask_eval.json", "zainislamicstudio/real-watermark-dataset",
    "checkpoint_v16", "V16_CKPT", "V16_BASELINE",
    '"base_checkpoint_name": BASE_NAME',
    "from realistic_blend import apply_realistic_watermark",
    "step % CKPT_EVERY", "BASE_CKPT", "BASE_NAME",
]


def main():
    src = SRC.read_text()
    out = src
    for old, new, expected, label in REPLACEMENTS:
        n = out.count(old)
        assert n == expected, \
            f"{label}: expected {expected}, found {n}: {old[:70]!r}"
        out = out.replace(old, new)
        print(f"  replaced ({label})")
    # --- no XLA/TPU may survive (word-boundary regex: "OUTPUT" and
    # "output" legitimately contain the substring "tpu") ---
    import re
    assert "torch_xla" not in out, "torch_xla survived"
    assert "xm." not in out, "xm. survived"
    assert re.search(r"\bxla\b", out, re.I) is None, "XLA survived"
    assert re.search(r"\btpu\b", out, re.I) is None, "TPU survived"
    assert "v17-tpu" not in out, "v17-tpu survived"
    assert "kaggle_train_v17_tpu" not in out, "TPU script name survived"
    assert "kernel-metadata-v17-tpu" not in out, "TPU metadata name survived"
    # --- GPU plumbing present ---
    assert out.count("torch.save({") == 2, \
        f"torch.save count wrong: {out.count('torch.save({')}"
    assert "opt.step()" in out, "opt.step() missing"
    assert 'DEVICE = torch.device("cuda")' in out, "CUDA device missing"
    assert "torch.cuda.is_available()" in out, "CUDA assert missing"
    assert "torch.cuda.get_device_name(0)" in out, "gpu name print missing"
    # --- recipe intact ---
    for mk in RECIPE_MARKERS:
        assert mk in out, f"recipe marker lost: {mk!r}"
    compile(out, str(DST), "exec")
    DST.write_text(out)
    META.write_text(json.dumps(META_JSON))
    diff = list(difflib.unified_diff(src.splitlines(), out.splitlines(),
                                     lineterm=""))
    n_add = sum(1 for d in diff if d.startswith("+") and not d.startswith("+++"))
    n_del = sum(1 for d in diff if d.startswith("-") and not d.startswith("---"))
    print(f"wrote {DST} ({len(out.encode())} bytes, {len(out.splitlines())} lines)")
    print(f"wrote {META} ({len(json.dumps(META_JSON))} bytes)")
    print(f"diff vs TPU script: +{n_add} / -{n_del} lines")


if __name__ == "__main__":
    main()
