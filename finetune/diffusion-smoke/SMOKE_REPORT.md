# Diffusion LoRA SMOKE — result (22 Nov 2026, Modal L4, profile modal-second)

**Status: PASS — all 4 smoke checks verified.** Full run NOT started (decided by this result).

## What ran
- Trainer: **ostris/ai-toolkit** (MIT), pinned commit `73c84b091dd0f5647fc6a4b59122a2efc1c8147b`
  (2026-11-18), ai-toolkit version 0.13.43 (from adapter metadata).
- Design: **A — domain LoRA** (image+caption). Design B (mask-conditioned) is NOT
  available turnkey for klein in ai-toolkit: the flux2/klein training path has no mask
  conditioning; the only mask handling is the `control_lora` adapter type, which
  produces a different adapter that does NOT load onto `Flux2KleinInpaintPipeline`.
  Design B would need a custom diffusers+PEFT loop (~1 day).
- Base: `black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0). NEVER klein-9B.
- Config: rank 16 / alpha 32, LR 1e-4 cosine, batch 1 + grad-accum 4, 512px, bf16,
  gradient checkpointing, adamw8bit, 50 steps, 100 images (50 P3M + 50 Unsplash).
  Deviations (smoke-only, documented in `config_smoke.yaml`): EMA OFF (50 steps too
  short for decay 0.99); cosine without warmup (ai-toolkit's cosine path has no warmup
  option); max_loss 100 (ai-toolkit clips above it).
- One function, one container (no extra warm-ups — Zain's rule). App:
  `finetune/modal_smoke.py`, config `finetune/config_smoke.yaml`.
- Two failed attempts before the pass (both free of meaningful cost): (1) Modal
  `add_local_file` must be the last image step (reordered); (2) my wrapper bug
  (`proc.stdout.buffer` on an already-binary stream — fixed to `proc.stdout.read1`).

## The 4 checks (all measured)
1. **Trainer end-to-end: PASS.** 50/50 steps, return code 0, train wall 240.5 s
   (~171 s setup: downloads + TE load/quantize + latent caching; 65.5 s of steps).
   Loss: first 0.7711 → last 0.6587, min 0.3985, max 1.089, NO NaN/inf — loss guard
   never tripped. No clear trend in 50 steps (first-10 mean 0.80, last-10 mean 0.70;
   flow-matching loss is noisy by design — random timesteps per step).
   Adapter saved: `bgfill_klein4b_smoke_v1.safetensors`, 46,223,776 bytes, 160 tensors,
   diffusers-format LoRA keys, metadata confirms step 50 + base `flux2_klein_4b`.
2. **Peak VRAM (training): 13.9 GB** (14,232 MB, nvidia-smi polling) — matches the
   plan's ~13 GB estimate; comfortable on L4 24 GB. Fill phase peak: 1.04 GB
   (sequential CPU offload).
3. **Adapter transfer: PASS.** Adapter loaded onto the DISTILLED klein-4B inpaint
   pipeline in 0.4 s and produced a fill on the 05 handbag case (DETAIL mask,
   bag+strap, 14,229 px). Base fill 15.9 s, LoRA fill 15.1 s, pipeline load 81.2 s.
4. **Speed: 1.312 s/step** (loss-line timestamps, steps 0–50).

## Test fill — verified with my own eyes
- Bag + strap removed cleanly in BOTH fills; jacket/sleeve reconstruction natural.
- Non-hole pixels untouched: mean|Δ| outside mask 0.031 (rounding only).
- **Handles remain:** the DETAIL mask does NOT cover the bag's loop handles the
  woman grips — her hand still holds handles attached to nothing. Mask gap, not a
  fill failure. The §2.8 eval's 05 case will show the same unless the mask is
  improved (handles need to be in the mask).
- **Base vs LoRA: no visible difference** (mean|Δ| 2.18 inside mask) — expected
  after 50 steps; the smoke proves the pipeline, not quality gain.

## Cost (billing summary, profile modal-second)
- Before: $0.00. After: metered $0.17 (Ephemeral Apps $0.14 + Network Egress $0.03),
  fully covered by credits — **Billed Cost $0.00**. Well inside the $28 hard cap.
  (The $0.17 includes all three attempts this month on this workspace.)

## Re-priced full run (2,000 steps, 1,000 triples)
- Training: 2,000 × 1.312 s = 43.7 min. Setup (downloads now cached on the volume):
  ~10–12 min. Fill/eval: ~5 min. Sampling every 250 steps: ~12 min.
- **Total ≈ 1.0–1.2 GPU-h ≈ $0.80–1.00** (plan estimated $1.60–2.40 — the measured
  s/step is faster than the 4090-guide extrapolation).

## Files
- Adapter: `finetune/diffusion-smoke/results/adapter/bgfill_klein4b_smoke_v1.safetensors`
- Test fills: `finetune/diffusion-smoke/results/smoke_fill/` (filled_base.png,
  filled_lora.png, compare_3way.png, compare_crop.png, zoom_hand.png,
  zoom_mask_overlay.png, fill_log.json)
- Summary + log: `finetune/diffusion-smoke/results/smoke_summary.json`,
  `finetune/diffusion-smoke/results/smoke_run.log`
- Modal volume `bgremoval-diffusion` (profile modal-second) holds the same outputs
  plus the HF cache (`/data/hf_cache`: base-4B transformer, Qwen3-4B TE, VAE,
  distilled 4B — reused by the full run) and `optimizer.pt` (step-50 resume state).
- RESOURCES.md updated: ai-toolkit + klein-base-4B + klein-4B (distilled) + diffusers
  moved to §1 (acquired) with dates/pins.

## Recommendation
Smoke passed — the full 2,000-step run is unblocked whenever the 1,000 triples are
ready. Two things to fix first: (1) the DETAIL mask should include loop handles
(mask gap, visible in the test fill); (2) decide EMA on/off for the full run
(smoke ran with EMA off; the plan's §2.5 doesn't specify EMA — ai-toolkit default
in the FLUX example is on with decay 0.99, which is meaningful at 2,000 steps).
