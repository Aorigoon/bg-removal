# Design B full run — report (23 Nov 2026)

**Design:** custom mask-conditioned inpainting LoRA for FLUX.2-klein-4B
(custom diffusers+PEFT loop; `modal_designb.py`). Base for training:
`black-forest-labs/FLUX.2-klein-base-4B` (Apache-2.0). NEVER klein-9B.
Adapter evaluated on the distilled klein-4B inpaint pipeline.

**Status: COMPLETE — 2000/2000 steps, eval done, status ok.**
Run app `ap-THLVpm7DsTa9Fvvca4ZXqP` (resumed run), finished 14:47 UTC 23 Nov.

## What Design B is (and the correction that shaped it)

The diffusers `Flux2KleinInpaintPipeline` does NOT black out the hole in the
condition: it VAE-encodes the FULL unmasked input image and sequence-concats
it with the noisy latents (`ref_images = [image_latents_encoded]`); the mask
only gates the scheduler step. So training mirrors inference exactly:

- condition = FULL clean image latents (x0, same tensor as the noisy source)
- noise blended ONLY inside the hole
- loss = flow-matching velocity MSE, computed ONLY inside the hole
  (masked-region-only first; full-image loss was the fallback, never needed)

LoRA r16/alpha32, LR 1e-4 cosine + 5% warmup, batch 1 + accum 4, 512px,
bf16 + grad checkpointing + adamw8bit, EMA 0.99. Loss guard on (abort on
NaN/inf — never tripped). 1,000 triples (500 P3M-10k + 500 Unsplash;
50% SAM+Detail masks + 50% random masks; captions describe the full image).

## Run history (three interruptions, two resumes)

| Leg | App | Outcome |
|---|---|---|
| Full attempt 2 | `ap-jtfxE0UxsmNxm280qD6bbA` | 1050/2000, killed by VM restart 11:42 UTC (non-detached `modal run` is cancelled minutes after its local client dies) |
| Resume from ckpt-1000 | `ap-Dc0t6kQKOlRbIPqdYVht5C` + `ap-fpxwrddCvBQKP2XklTbw1Q` | FAILED twice on the adapter reload (my hand-rolled key mapping was wrong twice: `base_model.model.`+`.default`, then plain strip — both all-120-unexpected) |
| Resume from ckpt-1000 (dreambooth recipe) | `ap-oMBg0Dhcpg0c2VqgjOVo2Q` | 1000→1880, then **cancelled by Modal at 13:46:43** (`app logs`: "Received a cancellation signal while processing input") ~2 min after the VM restart killed the local detached client — `--detach` gives only ~2 min of grace, NOT indefinite survival |
| Resume from ckpt-1750 | `ap-THLVpm7DsTa9Fvvca4ZXqP` | **1750→2000 + full eval, COMPLETE 14:47 UTC** |

**Resume fix (the durable lesson):** do NOT hand-roll the LoRA key mapping.
Use the exact recipe from the diffusers klein dreambooth example's
`load_model_hook`: `Flux2KleinPipeline.lora_state_dict(dir)` → strip the
`transformer.` prefix → `convert_unet_state_dict_to_peft(...)` →
`set_peft_model_state_dict(transformer, ..., adapter_name="default")`.
Also added: LR-schedule fast-forward (`resume_step` × `lr_sched.step()`),
data reshuffle with seed `1234 + resume_step`, grad-norm check on the first
optimizer step of the resumed run, and intermediate `volume.commit()` calls
after the 05 section and after the eye section of eval (so a mid-eval
cancellation keeps partial results).

## Training numbers (verified from `designb_full.log` + summary)

- 2000/2000 steps. Train wall (resumed leg): 1225.8 s for 250 steps.
  Speed ~5.3 s/opt-step. Peak VRAM train 8.75 GB (nvidia-smi 9.36 GB).
- Loss: finite throughout (min 0.0034, max 1.13, one spike 1.1138 @ step
  1800, recovered). No NaN/inf — guard never tripped.
- Loss trend (logged every 10 steps): steps 0–100 mean 0.195, 100–500
  0.024, 500–1000 0.082, 1000–1500 0.099, 1500–2000 0.110, 1900–2000
  0.122. EMA 0.0531 → 0.0426. **No clean downward trend** — same noisy
  flow-matching behaviour as Design A. The loss curve is not the verdict;
  the eval is.
- Grad norm first (resumed leg) 0.0410 (>0 — gradients flow). Mean 0.154.
- Final adapter (EMA): `bgfill_klein4b_designb_v1.safetensors`,
  33,440,016 bytes, 120 tensors. Raw adapter also saved (`..._raw/`).

## Eval — 05 deciding case (viewed with my own eyes)

Bag body REMOVED vs REPAINTED, 5 seeds × 2 masks, base vs LoRA:

| Mask | Seed | Base | LoRA |
|---|---|---|---|
| detail (15,912 px) | 0 | repaint | repaint |
| detail | 1 | repaint | repaint |
| detail | 2 | repaint | repaint |
| detail | 3 | repaint | repaint |
| detail | 4 | **REMOVED** (arm+hand natural) | **REMOVED** |
| plain (12,200 px) | 0 | repaint | repaint |
| plain | 1 | repaint | repaint |
| plain | 2 | **REMOVED** (navy fill) | repaint |
| plain | 3 | repaint | repaint |
| plain | 4 | repaint | repaint |

**05 split: base 2/10 removed, LoRA 1/10 removed.** The LoRA did not add a
removal anywhere, and on plain seed 2 it repainted the bag where the base
had removed it. The strap + gold rings remain visible in the seed-4
removal (mask-edge remnant). 05 is still knife's-edge: the same model flips
by seed.

## Eval — 10 eye cases (object-free prompts, viewed with my own eyes)

- eye_01_person (57% hole): BOTH good — clean grey wall, hair ghosts at
  edges in both. Tie.
- eye_02_portrait (face): BOTH a dark void where the face was. Tie (both weak).
- eye_03_perfume: BOTH a blank white bottle (label/liquid gone). Tie.
- eye_04_dog (face features): BOTH removed eyes/nose/mouth → fur; LoRA
  marginally cleaner (less tongue ghost). Small LoRA win.
- eye_05_person (person, bag floats): BOTH person gone, bag floats in
  mid-air, ghost shoes remain. Tie (LoRA slightly cleaner sign/bag).
- eye_pic_00 (canoe woman): BOTH left a translucent ghost woman. Tie (both FAIL).
- eye_pic_01/02/03/04 (mountains, cameras, planks, road): identical,
  seamless fills. Tie.

**Eye verdict: 8 ties, 1 small LoRA win (dog), 1 tie-fail (ghost woman).
No case where the LoRA fixed a base failure.**

## Eval — 50 held-out synth (LPIPS + PSNR vs original)

- **LPIPS base 0.0451 → LoRA 0.0264 (41% better, lower is better)**
- **PSNR base 31.87 → LoRA 36.07 (+4.2 dB)**
- LoRA wins LPIPS on 33/50, PSNR on 41/50. Worst LoRA LPIPS 0.234
  (synth_pic_48); best 0.0012 (synth_pic_19).
- Eval peak VRAM 16.82 GB, full-GPU path (no offload fallback needed).

## Verdict — SPLIT, and the mechanism matters

**Design B is a real win for hole-filling, NOT a win for object removal.**

- The mask-conditioning training works: on synthetic masks (where the
  ground truth is the original image) the LoRA reconstructs the masked
  region far better than base. Design A was worse than base on both
  metrics; Design B is much better on both. That is a genuine, measured
  improvement in fill quality.
- But the 05 deciding case did not improve (base 2/10 → LoRA 1/10), and
  the eye cases are ~all ties. The LoRA did not learn "remove the object";
  it learned "reconstruct the original inside the hole, using the
  condition" — because the training target is ALWAYS the original image
  (object present), conditioned on the FULL image (object visible).
  Reconstruction is exactly what the synth metric rewards and exactly
  what 05 punishes. The LoRA is, if anything, a more reliable repainter
  (9/10 repaints vs base 8/10).

**Why this happened (design-level, not a bug):** the (full-condition,
original-target) pair teaches the model that the hole should contain what
the condition shows. True removal training would need either (a) targets
WITHOUT the object (we don't have them — that is the problem itself), or
(b) a blacked-out condition at training (train/inference mismatch, since
the pipeline passes the full condition at inference), or (c) an
inference-side change (pass a masked/blacked-out image as the pipeline
input so the condition has no object to copy). (c) is untested and is a
hypothesis, not a finding. Any of these is a new design decision — not
run here.

## Cost (modal-second, profile `modal-second` only)

- Billing before Design B full work: $1.01. **After: $4.35 metered /
  $0.00 billed.** Design B total ≈ $3.32 (smoke $0.36 + attempt-2 $1.39
  + failed resumes $0.05 + resume-3 $1.10 + resume-4 $0.42).
- $28 hard cap: **$23.65 headroom left.**

## Files (all on the VM)

- `finetune/diffusion-design-b/` — `designb_summary_full.json`,
  `designb_full.log`, `bgfill_klein4b_designb_v1.safetensors` (EMA final,
  33,440,016 bytes), `eval_full/` (31 files: `eval_results.json`, 10 eye
  `*_compare.png`, 10 `05_*_compare.png`, 10 `05_*_crop.png`).
  Smoke files alongside (`designb_summary_smoke.json`, `designb_smoke.log`,
  `05_detail_seed0_compare/crop.png`, `eval_results_smoke.json`).
- `finetune/modal_designb.py` — resume support + intermediate eval commits.
- Modal volume `bgremoval-diffusion`: `output/designb/` (final EMA + raw
  adapters, checkpoints 250–2000, `eval/`, `designb_summary.json`,
  `designb_full.log`).
