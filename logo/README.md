# Logo removal (v1 — building first)

Detect a logo / watermark, remove it, inpaint the region.

- `data/` — dataset builders (LogoDet-3K loader, synthetic pair maker)
- `models/` — encoder + detection head + inpainting decoder (~22M params)
- `training/` — train scripts (detect -> inpaint -> joint fine-tune)
- `eval/` — detection mAP, inpainting LPIPS/FID, visual checks

See `../PLAN.md` for the full v1 plan.
