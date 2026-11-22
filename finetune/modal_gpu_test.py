"""Tiny Modal GPU sanity test (L4) — run BEFORE the first real training job.

Proves the Modal GPU path works end to end from this VM (CLI + proxy +
token + L4 allocation). Costs a few cents (1-2 min of L4 at $0.80/hr).
Run: ~/workspace/custom-connectors/custom.modal/venv/bin/modal run modal_gpu_test.py
"""
import modal

app = modal.App("birefnet-smoke-gpu-test")
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch")


@app.function(gpu="L4", image=image, timeout=300)
def gpu_check():
    import subprocess
    import torch

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total",
         "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    return {
        "nvidia_smi": smi,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else None,
        "total_vram_gb": round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        if torch.cuda.is_available() else None,
    }


@app.local_entrypoint()
def main():
    print(gpu_check.remote())
