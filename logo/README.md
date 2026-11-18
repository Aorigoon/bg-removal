# Logo removal (image)

Detect a logo / watermark in a single image, remove it, inpaint the region.

NOTE: the video logo model (`video/`) already covers this task — it runs
on single images with its temporal memory zeroed. This folder is for the
dedicated image-only model (v1.1+), which will reuse the shared detection
head (`shared/logo_detection.py`) and FFC blocks (`shared/ffc.py`) instead
of duplicating them.

- `data/` — dataset builders (LogoDet-3K loader, synthetic pair maker)
- `models/` — encoder + detection head + inpainting decoder
- `training/` — train scripts (detect -> inpaint -> joint fine-tune)
- `eval/` — detection mAP, inpainting LPIPS/FID, visual checks

See `../PLAN.md` for the full plan.
