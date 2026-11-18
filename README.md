# bg-removal (working name)

From-scratch background removal by Aorigoon. Three specialist models, each
trained from scratch, each its own product:

- `video/` — VIDEO LOGO REMOVAL (v1, building first). Removes
  logos/watermarks from video with temporal consistency; also works on
  single images. 22.33M params, from scratch.
- `logo/` — image logo removal (covered by the video model for now;
  dedicated image model in v1.1+).
- `image/` — image background removal (next, video-style architecture).
- `video/` also holds the video background model later (fine-tuned from
  the image model).
- `shared/` — modules used by more than one model (FFC, ConvGRU, logo
  detection head, provenance).
- `kaggle/` — self-contained Kaggle kernels (data + training).

## Rules (Zain)

- True from-scratch: no pretrained backbones, no fine-tuned third-party
  weights. The models must be fully ours.
- Zero spend: free tiers only (Kaggle, Colab, Modal $30/mo credits).
- Provenance preserved: outputs carry an invisible watermark + C2PA
  metadata so the original owner stays identifiable by machines.

See `PLAN.md` for the full plan and `PHASE1_V1_REPORT.md` for the v1
status report.
