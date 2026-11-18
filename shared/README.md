# Shared utilities

Modules used by more than one model (kept here so they are not duplicated):

- `ffc.py` — Fast Fourier Convolution blocks (LaMa-style inpainting).
  Used by the video logo model and the future image models.
- `temporal.py` — ConvGRU temporal memory. Used by every video model.
- `logo_detection.py` — logo mask prediction head (FPN-lite). Used by the
  video logo model (`video/`) and the image logo model (`logo/`).
- `provenance.py` — invisible watermark + ownership metadata for outputs
  (v1: LSB placeholder; robust watermark is a v1.1 item).

Rule: if two models need it, it lives here.
