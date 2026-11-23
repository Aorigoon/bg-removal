# Diffusion LoRA FULL Run — Report (2,000 steps, klein-base-4B)

Date: 2026-11-23. Run on Modal profile `modal-second` (workspace zainislamicstudio), L4.
Config: `finetune/config_full.yaml`, runner `finetune/modal_full.py`, trainer ostris/ai-toolkit
pin `73c84b091dd0f5647fc6a4b59122a2efc1c8147b`, Design A (domain LoRA), base
`black-forest-labs/FLUX.2-klein-base-4B`, rank 16 / alpha 32, LR 1e-4 cosine,
batch 1 + grad-accum 4, 512px, bf16 + grad checkpointing + adamw8bit, EMA ON (0.99).

## Bottom line (honest)

**Training ran cleanly. The LoRA does NOT visibly beat the base model. NOT a win.**
- 05 deciding test: base and LoRA fills are nearly identical (mean |Δ| 0.046).
  Both remove the bag body and reconstruct the arm/jacket naturally; both leave
  the strap + gold rings and the loop handles behind.
- Synthetic metrics: LoRA slightly WORSE than base (LPIPS 0.0451 → 0.0462,
  PSNR 31.87 → 31.57).
- The 10 eye cases are INVALID as run (my eval-design bug — see below), so they
  cannot rescue or condemn the LoRA either way.

## Cost

- Billing BEFORE (23 Nov 10:02): metered $0.15, billed $0.00.
- Billing AFTER (23 Nov 07:37 UTC): metered $0.98, billed $0.00.
- **Session cost $0.83** (failed run 1 ~$0.05 + successful run 2 ~$0.78).
  Inside the $28 hard cap; $27.02 of headroom left on modal-second.

## Training (Phase 1)

- App `ap-GXxaHhu4IWBsP8GNVdCSw6`, 06:41–07:37 UTC. Return code 0.
- 2000/2000 steps, wall 2870.6 s (47.8 min), 1.334 s/step.
- Peak VRAM 14.13 GB (L4 24 GB comfortable). Loss guard never tripped (no NaN/inf).
- Loss: first 0.9011 → last 0.6419; EMA first 0.9011 → last 0.6814; min 0.0751,
  max 1.254; 150/2001 steps > 1.0. **No real downward trend: first-100 mean
  0.668 vs last-100 mean 0.709** (flow-matching loss is noisy; the LoRA did not
  measurably improve its training objective over the run).
- 8 checkpoints saved (steps 250/500/750/1000/1250/1500/1750/2000) on the Modal
  volume `bgremoval-diffusion` under `output/bgfill_klein4b_full_v1/`.
- Final adapter (local): `finetune/diffusion-full/adapter/bgfill_klein4b_full_v1.safetensors`,
  46,223,776 bytes. All checkpoints remain on the volume (not downloaded).

## Eval (Phase 2, same container)

- Full GPU (no CPU offload), pipeline load 11.7 s, peak VRAM eval 16.75 GB.
- 05 case: hole 15,912 px (fixed DETAIL mask, bag+strap+handles). Base fill 1.5 s,
  LoRA-2000 fill 1.8 s. (Step-1000 compare skipped in the run — the code looked
  for `_1000` in the filename, the file is `..._000001000.safetensors`. The
  checkpoint exists on the volume; the compare can be made later.)
- 10 eye cases + 50 synth cases, all filled. Eval outputs (local):
  `finetune/diffusion-full/eval/` (05_compare.png, 05_compare_crop.png,
  10 eye compares, eval_results.json). Full summary:
  `finetune/diffusion-full/full_summary.json`; raw log `full_run.log`.

### 05 deciding test — verified with my own eyes + pixel checks

- Bag body: REMOVED in both base and LoRA. Arm/jacket: reconstructed naturally
  (navy sleeve falls to the wrist, pocket area clean) in both.
- Base vs LoRA: mean |Δ| 0.046 — visually identical.
- Strap + gold rings: STILL THERE in both fills. The strap IS in the mask
  (green overlay verified), but it is ~5 px thin and the composite's feathered
  alpha (σ=8) keeps thin structures mostly original — a composite artifact,
  not a model failure.
- Loop handles: STILL VISIBLE in both fills. The handle-fix pixels (1,683 px
  added by the fix) changed only mean |Δ| 15.2 vs 40.0 for the rest of the
  hole; 409/1683 px nearly unchanged — same feathering mechanism, plus partial
  repaint by the model.
- Verdict on 05: **removal is good except the thin parts; the LoRA adds nothing
  over the base.**

### Synthetic (50 held-out, LPIPS alex + PSNR vs original)

- Mean LPIPS base 0.0451 vs LoRA 0.0462 (worse). Mean PSNR base 31.87 vs
  LoRA 31.57 (worse). Per-case: LoRA wins some, loses others; no pattern by
  mask type (SAM vs random). **NOT a win.**

### Eye cases — INVALID as run (my bug, must be re-run to count)

- The eye fills used the BLIP caption of the FULL image as the prompt, and the
  captions describe the object being removed — so the model repaints it:
  eye_03_perfume (caption "chan chan chan..." — BLIP failed) and eye_pic_00
  ("a woman in a canoe...") are near-copies of the original (mean |Δ| 0.48 /
  0.36); eye_01_person (57% hole, "a woman with long hair...") HALLUCINATED
  A NEW WOMAN facing the camera in both fills; eye_02_portrait reconstructed
  the same woman (with a visible mask seam).
- Base-vs-LoRA differences are tiny everywhere (mean |Δ| 0.04–2.10), so the eye
  set cannot distinguish the two models. The fix: prompts must describe the
  scene WITHOUT the object (as the 05 prompt does), then re-run the eval only
  (no retraining needed — the adapter + base are both on the volume).

## What went wrong along the way (all fixed, costs noted)

1. **Run 1 failed in 52 s** (rc=1, no loss lines): `FileNotFoundError:
   '/data/full_data'`. My volume upload used remote path `/data/full_data`,
   but the container mounts the volume AT `/data`, so the data landed at
   `/data/data/full_data`. Re-uploaded to the volume root (`/full_data` etc.),
   deleted the wrong `data/` dir, re-ran. (Lesson: volume-ls paths are relative
   to the volume root, which the container sees at the mount point.)
2. **Prep was interrupted twice by VM restarts + once by an OOM kill.**
   Made `prep_full.py` resume-safe (skips finished stages/cases) and applied
   the chunked SAM attention patch (`probe_handles.patch_sam_attention`) for
   low-memory embeds. Prep finished in 32.2 min total.
3. **Grid-picked eye masks chose background** (sky/floor) for eye_pic_00/03.
   Fixed eye_pic_00 (woman, 14.4%) and eye_pic_02 (camera, 24.3%) with manual
   clicks via `fix_eye_pic.py`; the other three picsum cases stay as
   scene-region fill tests.
4. `modal run` does not accept `--profile` after the subcommand — it must come
   first: `modal --profile modal-second run modal_full.py`.

## What this means / recommended next steps

1. **Design A (domain LoRA) does not teach hole-filling.** The plan §2.9 risk
   materialised: the LoRA learned the look of the training images, not how to
   fill a hole. 2,000 steps changed fill behaviour by ~nothing. Before spending
   more, the decision is: (a) build Design B (mask-conditioned LoRA, custom
   diffusers+PEFT loop, ~1 day — the plan's test-first upgrade), or (b) accept
   the BASE model for fills and fix the two cheap things instead.
2. **Cheap fixes worth doing first (no retraining):** (i) composite feather
   σ=8 → σ=2 (or dilate the mask) so thin parts (strap/handles) are actually
   replaced; (ii) re-run the eye eval with object-free prompts — the current
   eye numbers say nothing about the LoRA.
3. The 05 case proves the base FLUX fill is already good at the hard part
   (arm/jacket/posture). The remaining defects on 05 are mask/composite
   issues, not LoRA issues.

## Files

- `finetune/diffusion-full/adapter/bgfill_klein4b_full_v1.safetensors` (46.2 MB)
- `finetune/diffusion-full/eval/` — 05_compare.png, 05_compare_crop.png,
  05_panel2_base.png, 05_panel3_lora.png, 10 eye compares, eval_results.json
- `finetune/diffusion-full/full_summary.json`, `full_run.log`
- `finetune/modal_full_run2.log` (client log), `finetune/modal_full_run.log`
  (failed run 1), `finetune/prep_full.py`, `finetune/fix_eye_pic.py`,
  `finetune/config_full.yaml`, `finetune/modal_full.py`
- Volume `bgremoval-diffusion` (modal-second): all 8 checkpoints +
  optimizer.pt + full_eval + full_summary.json + full_run.log
