# Design B — mask-conditioned inpainting LoRA for FLUX.2-klein-4B

Date: 2026-11-23. Status: route 1 (ai-toolkit) CHECKED and CLOSED. Route 2
(custom diffusers+PEFT loop) is the only path. Design doc for the build.

## Why Design B

Design A (domain LoRA, 2,000 steps, 23 Nov) is a measured no-op on fills:
loss flat (first-100 mean 0.668 → last-100 0.709), base-vs-LoRA fills
mean |Δ| 0.046, synth LPIPS/PSNR slightly worse. The retest proved the
model repaints the removed object (05 bag) because Design A never teaches
hole-filling — it only improves domain priors. Design B feeds
(masked image, mask, caption) triples so the model learns the fill task
directly. Data is ready: 1,000 triples in
`finetune/diffusion-data/` (images/ + masks/ + captions.jsonl, manifest
1000/1000, verified 23 Nov).

## Route 1 — ai-toolkit: CLOSED (checked 23 Nov, ai-toolkit main)

- Repo tree scan (1,056 files): exactly 2 mask-related paths —
  `scripts/add_mask_dataset.py` (generates CONTROL images for control-LoRA,
  not inpainting masks) and `toolkit/util/mask.py` (utility).
- `flux2_klein_model.py`: ZERO references to mask/inpaint/control.
  The only "mask" hits in the flux2 code are text-encoder attention masks
  (`prompt_embeds_mask`).
- No klein example config, no inpaint config, no masked dataset mode.
  The old FLUX.1 masked-training options do not extend to klein
  (the FLUX.1 model dir no longer exists in main).
- Conclusion: no turnkey trainer for klein + mask conditioning exists.
  Do not re-check ai-toolkit until a new release mentions klein inpaint.

## Route 2 — custom loop: conditioning spec (VERIFIED from diffusers main)

Source: `huggingface/diffusers`, main branch,
`src/diffusers/pipelines/flux2/pipeline_flux2_klein_inpaint.py`
(1,276 lines, fetched 23 Nov). The inpaint pipeline conditions the
transformer like this:

1. **Masked image latents.** The input image has the hole blacked out,
   then is VAE-encoded (`_encode_vae_image`) → `image_latents_encoded`.
   Packed to (B, seq_len, 128) by `prepare_image_latents`.
2. **Mask latents.** `prepare_mask_latents`: bilinear-interpolate the mask
   to packed latent size (H/(vae_scale_factor·2), W/(vae_scale_factor·2)),
   pack to (B, seq_len, 1).
3. **Sequence concat (NOT channel concat).**
   `latent_model_input = torch.cat([latents, condition_image_latents], dim=1)`
   and `combined_image_ids = torch.cat([latent_image_ids,
   condition_image_ids], dim=1)`. The transformer sees noisy latents +
   masked-image latents as one sequence; `noise_pred` is sliced back to
   `[:, :latents.size(1)]`.
4. **Mask gating.** Each step: `latents = (1 - init_mask) * init_latents_proper
   + init_mask * latents` — outside the mask the latents are forced back to
   the true image latents; inside, the denoised latents are kept.

### The training loop must mirror exactly this

- Per sample: image + mask + caption (caption describes the COMPLETE image).
- Build the masked image (hole → black), VAE-encode it once per sample.
  Pre-encode all 1,000 masked-image latents + masks up front and cache them
  (cheap; avoids re-encoding every step).
- Timestep t: `noisy = (1-t)·x0 + t·noise` (flow matching, same as Design A);
  blend with the mask: `noisy = (1-mask)·x0 + mask·noisy` so noise exists
  ONLY inside the hole (mirrors the pipeline's gating).
- Transformer input: `concat([noisy, masked_image_latents], dim=1)` with
  concat'd position IDs; prompt embeds from Qwen3-4B (same text encoder as
  Design A — reuse the cached weights on the `bgremoval-diffusion` volume).
- Target: flow-matching velocity; loss on the noisy-latent portion only.
  Loss scope: masked region only (focuses learning on the hole; full-image
  loss is the fallback if masked-only is unstable).
- LoRA: same config as Design A (rank 16 / alpha 32, LR 1e-4 cosine +
  5% warmup, batch 1 + grad-accum 4, 512px, bf16 + grad checkpointing +
  adamw8bit, EMA ON 0.99) — reuse `finetune/config_full.yaml` values.
  Base for training: `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0).
  Adapter loads onto the distilled `FLUX.2-klein-4B` inpaint pipeline —
  the same base→distilled transfer Design A already proved loads (0.4 s).
- Reference for loop structure: diffusers
  `examples/dreambooth/train_dreambooth_lora_flux2_klein.py`
  (optimizer/scheduler/PEFT wiring for klein) — T2I, not inpainting,
  so adapt its data/model calls to the conditioning above.

## Smoke test first (non-negotiable, same 4 checks as Design A)

50 steps on 100 triples, Modal L4, profile `modal-second`, ONE container.
Verify: (1) trainer runs end-to-end; (2) peak VRAM logged
(expect ~14 GB, same as Design A); (3) adapter loads onto the distilled
inpaint pipeline and a 05 fill CHANGES the hole vs base
(mean |Δ| inside hole clearly > 0 — Design A failed this in spirit);
(4) real s/step to re-price the full run.

## Full run

2,000 steps on all 1,000 triples. Expected ≈ $0.80–1.00 (Design A price).
Modal profile `modal-second`, L4, ONE container for training + sampling +
eval. Check `modal billing summary --profile modal-second` before AND after
(current: $1.01 metered / $0.00 billed; $28 HARD CAP).

## Eval (same as FULL_TRAINING_PLAN.md §2.8, with two fixes)

- 05 deciding test with the DETAIL mask (bag+strap+handles) AND the plain
  mask — at 3–5 SEEDS each. 05 is knife's-edge (85 px / 0.7% of mask
  flips remove→repaint), so a single fill proves nothing.
- 10 eye cases with OBJECT-FREE prompts (the corrected prompts from the
  23 Nov retest, in `finetune/diffusion-full/eval-retest/retest_prompts.json`).
- 50 held-out synthetic-mask images, LPIPS+PSNR vs base.
- Eye test decides. If the eye test fails but LPIPS improves, NOT a win.

## Open questions (for the build, not blockers)

- Masked-region-only loss vs full-image loss: start masked-only; fall
  back to full-image if the loss is unstable.
- Whether the inpaint-conditioned LoRA transfers base→distilled as cleanly
  as the Design A LoRA did: same transformer weights, same adapter format —
  expect yes; the smoke's check (3) proves or disproves it.
