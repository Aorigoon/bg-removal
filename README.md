# bg-removal (working name)

From-scratch background removal by Aorigoon. Three specialist models, each
trained from scratch, each its own product:

- `logo/` — logo / watermark removal (v1, building first)
- `image/` — image background removal (next)
- `video/` — video background removal (fine-tuned from the image model)
- `shared/` — shared data, eval and provenance utilities

## Rules (Zain)

- True from-scratch: no pretrained backbones, no fine-tuned third-party
  weights. The models must be fully ours.
- Zero spend: free tiers only (Kaggle, Colab, Modal $30/mo credits).
- Provenance preserved: outputs carry an invisible watermark + C2PA
  metadata so the original owner stays identifiable by machines.

See `PLAN.md` for the full plan.
