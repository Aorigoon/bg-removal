# Video logo removal (v1 — building first)

Remove logos/watermarks from VIDEO with temporal consistency (no flicker).
Works on single images too: call `forward_image()` and the temporal memory
starts at zero, so the model behaves like an image model.

## Layout

- `models/video_logo_removal.py` — the model (22.33M params, verified):
  encoder + ConvGRU temporal memory + logo detection head + LaMa-style
  FFC inpainting decoder.
- `data/` — the data pipeline:
  - `logodet3k.py` — LogoDet-3K loader (real logo crops).
  - `synth_logos.py` — procedural transparent logos (no download needed).
  - `clean_videos.py` — clean video sources (DAVIS 2017, mp4, Ken Burns).
  - `synth_video.py` — synthetic pair generator (overlay logos on clips).
  - `dataset.py` — PyTorch dataset (on-the-fly generation).
- `train.py` — training loop (mask BCE+Dice, L1 + hole L1, temporal L1).
- `smoke_test.py` — CPU smoke test, no external data needed.
- `eval.py` — PSNR / SSIM / mask IoU-F1 / flicker metrics.

## Shared code

The logo detection head lives in `shared/logo_detection.py` — it is used
by BOTH this video model and the image logo model (`logo/`), so it is not
duplicated. FFC blocks (`shared/ffc.py`) and the ConvGRU (`shared/temporal.py`)
are shared the same way.

## Kaggle kernels

`kaggle/kernel_data.py` builds the logo bank + sample clips;
`kaggle/kernel_train.py` trains the model. Both are self-contained single
files (Kaggle script kernels run one file) mirroring the repo modules.

## Quick start (from the repo root)

    pip install -r requirements.txt
    python -m video.smoke_test --out /tmp/smoke_out
