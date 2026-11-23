# CPU feasibility: FLUX.2-klein-4B on this VM

Date: 2026-11-22. Measured, not guessed.

## Verdict: CANNOT run on this VM — weights alone exceed total RAM

| Quantity | Measured value | Source |
|---|---|---|
| Model params (BF16) | 3,875,544,576 | HF API `safetensors.parameters.BF16` for `black-forest-labs/FLUX.2-klein-4B` |
| Weights size | 3.88B × 2 bytes = **7.75 GB** | computed from the param count |
| Repo total storage | 23.7 GB (single-file + diffusers copies) | HF API `usedStorage` |
| VM total RAM | 7.7 GiB (7,934 MB) | `free -m` |
| VM cell memory cap | **6.0 GiB** (6,442,450,944 bytes) | runtime `sharedMemoryLimitBytes` |
| RAM available at check | 2.2–5.4 GiB (fluctuates with other agents) | `free -m`, two checks |
| Disk free | 62 GB | `df -h` |
| GPU | none (`torch.cuda.is_available()` False) | torch 2.15.0+cpu |
| CPUs | 4 cores, 1.5 shared | `nproc`, runtime |
| diffusers / transformers / accelerate | NOT installed (safetensors 0.8.0 present) | venv import check |

7.75 GB of weights cannot load into a 6.0 GiB cell cap (or 7.7 GiB
total RAM) — before any activations, VAE/text-encoder working memory,
or the diffusers runtime itself. Disk (62 GB free) is the only
resource that fits, and it does not matter: the model must live in
RAM to run, and CPU offload has no GPU to offload from.

## What was NOT done, and why

No weights were downloaded. Downloading 8–24 GB to prove a load that
the param count already rules out would waste disk and time and leave
a multi-GB file to clean up. There is nothing to clean up: no
download was started.

## Consequence

The diffusion fill runs on Colab (free T4, 16 GB VRAM; the model
needs ~13 GB VRAM with CPU offload). Notebook:
`finetune/flux_fill_bag_demo.ipynb`. No Kaggle GPU is used.
