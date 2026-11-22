# Full Training Plan — BiRefNet fine-tune + diffusion fill LoRA

Prepared 2026-11-22. **Status: DESIGN ONLY — no training run, no kernel pushed,
no notebook launched.** This document supersedes the time/cost estimates in
`FINETUNE_PLAN.md` §5 (they are wrong — see §1.2) but keeps its licence rules,
data choices, and the smoke-run design.

## 0. Measured facts this plan is built on

### 0.1 The smoke run PASSED (Colab, boyzain340, Tesla T4, 22 Nov 2026)

| Fact | Value |
|------|-------|
| Config | 80 steps, batch 2, 512×512, LR 1e-5, P3M-10k first 500 images |
| Loss | 9.04 → 8.72 (first-10 mean ~11.8, last-8 mean ~6.9 — trend down ~40% excluding spikes) |
| Spike | Loss hit 69 at step 74, recovered immediately (no NaN, guard did not trip) |
| Checkpoints | Step 40 + step 80 saved to Drive, `train_log.json` written |
| Loss guard + checkpoint schedule | Worked as designed |
| **Measured speed** | **220.5 s / 80 steps = 2.756 s/step at 512×512, batch 2, T4** |

Everything in Part 1 is recomputed from **2.756 s/step**. The scaling law used
throughout is: **time/step ∝ pixels/step = image area × batch size**. This is
linear scaling, which is conservative — larger batches/sizes usually utilise
the GPU slightly better, so real times may come in 10–20% lower. Planning
numbers below use the conservative linear value.

Per-sample-pixel constant: 2.756 s / (512² × 2) = **5.26 µs per sample-pixel**.

### 0.2 L4-vs-T4 speed — VERIFIED from published sources (not guessed)

The brief said "L4 roughly 2–3× T4 speed". The evidence supports **~2×**, not 3×:

| Source | Finding |
|--------|---------|
| NVIDIA specs (via cloudpe.com, eurokommerz.at) | T4 FP16 dense 65 TFLOPS, 16 GB, 320 GB/s; L4 FP16 dense 121 TFLOPS, 24 GB, 300 GB/s. **FP16 ratio 121/65 = 1.86×**. Note L4 memory bandwidth is slightly *lower* than T4's (300 vs 320 GB/s). |
| llama.cpp decode benchmark (dev.to, Gemma 4 E2B, same build both cards) | L4 1.25× (BF16) to 1.89× (Q2_K) faster — inference, memory-bound, so this is a lower bound for compute-bound training. |
| DEEP-GAP paper (ResNet, TensorRT inference) | L4 up to 4.4× throughput — inference with small batches, not training; do not use for training estimates. |

**Planning factor used in this document: L4 = 2.0× T4** for bf16 training
(the 1.86 spec ratio rounded up slightly for Ada's better transformer
efficiency). Sensitivity: at 1.86×, all Modal costs below rise ~7%.
No published source supports 3× for training; the brief's "2–3×" is
optimistic and is not used.

Modal L4 price: **$0.80/hr**, per-second billing (verified 22 Nov).
Modal balance: **~$9**.

### 0.3 Platform state (22 Nov)

| Platform | State |
|----------|-------|
| Kaggle GPU | 5.78 h left of 30 h (refresh 28 Nov 00:00 UTC), shared with TS1/FaceBlur. Kernel v2 queued 2+ h without starting; v3 push blocked by **"Maximum batch GPU session count of 2"** (other jobs hold the slots). Queue + session cap are out of our control. |
| Colab free T4 | boyzain340 used today (smoke run); webmasensei GPU-limited; aoricstudio is AI Pro. Free sessions cap at 12 h. |
| Modal L4 | Connected + verified 22 Nov (token expires 2027-02-20). No GPU function run yet. |

---

# PART 1 — Full BiRefNet fine-tune

## 1.1 Recomputed time table (from the measured 2.756 s/step)

Steps/epoch use `drop_last=True`: batch 4 → 2,355 steps/epoch; batch 2 → 4,710.

| # | Config (9,421 imgs) | Total steps | s/step (T4) | **T4 GPU-h** | **L4 GPU-h (÷2)** | **Modal L4 cost** |
|---|---------------------|-------------|-------------|--------------|-------------------|-------------------|
| (a) | **Original plan: 1024, batch 4, 10 ep** | 23,550 | 22.05 | **144.2** | 72.1 | **$57.70** |
| (b1) | 768, batch 4, 5 ep | 11,775 | 12.40 | **40.6** | 20.3 | **$16.24** |
| (b2) | 512, batch 4, 5 ep | 11,775 | 5.51 | **18.0** | 9.0 | **$7.22** |
| (b3) | 512, batch 2, 3 ep | 14,130 | 2.76 | **10.8** | 5.4 | **$4.33** |
| **(b4)** | **512, batch 4, 3 ep ★** | **7,065** | **5.51** | **10.8** | **5.4** | **$4.33** |
| (b5) | 768, batch 2, 3 ep | 14,130 | 6.20 | **24.3** | 12.2 | **$9.74** |
| (b6) | 768, batch 2, 2 ep | 9,420 | 6.20 | **16.2** | 8.1 | **$6.49** |

Notes:
- (b3) and (b4) have identical total compute (same samples × pixels); (b4)
  does it in half the optimizer steps with smoother gradients. (b4) is the
  recommendation (§1.4).
- Times are **training only**. Add ~30 min setup for the full run
  (non-streaming P3M-10k download ~2 GB + weights 885 MB + pip/clone).
  With setup, (b4) on Modal L4 is **~5.9 GPU-h ≈ $4.73**.
- (b5) exceeds the entire $9 Modal balance on its own. (a) is ~5× the
  whole monthly Kaggle quota.

## 1.2 The old estimate was wrong — and why

`FINETUNE_PLAN.md` §5 estimated the 1024 plan at **13–26 GPU-h**, assuming
2–4 s/step at 1024 on a T4. That assumption is impossible: it would make the
1024 run *faster per pixel* than the measured 512 timing (2.756 s/step at
one-quarter the pixels and half the batch). The real figure is **~144 GPU-h
— 5.5–11× the old estimate**. The error came from guessing s/step instead of
measuring it. Lesson recorded: never commit to a full-run budget before the
smoke run measures s/step.

## 1.3 Platform fit per variant

| Variant | Kaggle now (5.78 h) | Kaggle after 28 Nov (30 h fresh) | Colab free T4 (12 h cap) | Modal L4 ($9) |
|---------|---------------------|----------------------------------|--------------------------|---------------|
| (a) 1024/10ep | No | No (144 h) | No | No ($57.70) |
| (b1) 768/5ep | No | No (40.6 h) | No (4 sessions) | No ($16.24) |
| (b2) 512/5ep | No | Yes, but 60% of shared monthly quota | 2 sessions + resume | Yes ($7.22 + setup ≈ $7.60) |
| (b3)/(b4) 512/3ep | No | Yes (10.8 h, 36% of quota) | 1 session, tight (10.8 + 0.5 setup = 11.3 h) | **Yes ($4.33 + setup ≈ $4.73)** |
| (b5) 768/3ep | No | Yes, but 81% of quota | 2–3 sessions | No ($9.74) |
| (b6) 768/2ep | No | Yes (54% of quota) | 2 sessions | Yes ($6.49 + setup ≈ $6.90) |

**Nothing meaningful fits the current 5.78 h Kaggle quota** (even 512/2ep is
7.2 h). Any full run before 28 Nov must be Colab or Modal. Kaggle's queue
(v2 stuck 2+ h) and the 2-session cap make it unreliable even after the
refresh — treat Kaggle as a free fallback, not the plan.

## 1.4 RECOMMENDATION — (b4): 512×512, batch 4, 3 epochs, Modal L4

**Cost: ~5.9 GPU-h ≈ $4.73 (training 5.4 h + setup ~0.5 h). Leaves ~$4.27
of the $9 balance for the diffusion LoRA (Part 2).**

Reasons:
1. **512 is the proven resolution.** The smoke passed at 512; 768/1024
   timings are extrapolations. 1024 is unaffordable at any platform.
2. **3 epochs = 28,263 samples seen — 177× the smoke's exposure.** The smoke's
   loss already fell ~40% (11.8 → 6.9) in just 160 samples, so 3 epochs
   should move hair quality measurably. Diminishing returns set in after
   ~3 epochs for a fine-tune of this size; epochs 4–5 are refinement, not
   transformation.
3. **Batch 4 halves gradient noise vs batch 2** (noise std ∝ 1/√B) — a
   direct answer to the smoke's noisy loss curve (§1.5).
4. **Runs NOW.** No waiting for the 28 Nov refresh, no broken Kaggle queue,
   no Colab 12 h session split. One Modal run, ~6 h wall.
5. **Fits the budget together with the diffusion LoRA.** (b2) 5 epochs
   ($7.60) + diffusion (~$2.00–2.40) = $9.60–10.00 — over budget. (b4)
   + diffusion = ~$6.73–7.13 — fits with ~$2 buffer for retries.
6. **Decision point, not a dead end.** After epoch 3, the AIM-500 eval
   (§1.6) decides: if loss/MAD is still falling steeply, extend to 5 epochs
   from the epoch-3 checkpoint (resume, +~3.6 L4-h ≈ +$2.89). If it has
   plateaued, stop — the extra epochs would buy nothing.
7. **VRAM is safe on L4 24 GB.** Batch 2 at 512 fit a T4 16 GB in the smoke;
   doubling the batch roughly doubles activation memory, staying well under
   24 GB. (On a T4 16 GB, batch 4 would be marginal — one more reason for
   L4, not T4. Fallback if batch 4 ever OOMs: batch 2 + grad-accum 2,
   same effective batch, same total compute.)

What (b4) gives up vs (b5)/(b6) (768): finer hair detail from higher
resolution. Deliberate trade: 768 costs 2.25× the compute per sample, and
the 768 variants either blow the budget or eat most of the shared Kaggle
quota. If the §1.6 hair zoom test shows 512 training was not enough for
fine strands, a 768 top-up epoch (1 epoch, batch 2, ~8.1 L4-h ≈ $6.49) is
a follow-on — decided by evidence, not guessed now.

## 1.5 Training dynamics — LR, spikes, batch size

**LR schedule (replaces the smoke's constant 1e-5):**
- Warmup: linear 0 → 1e-5 over the first 100 steps (protects the loaded
  weights from an early large step).
- Decay: cosine to 1e-6 over the remaining 6,965 steps.
- Peak stays at **1e-5** (proven in the smoke). A higher peak (1.5e-5,
  the sqrt-scaling value for batch 4) was considered and rejected: the
  step-74 spike shows the loss landscape has sharp spots, and a higher LR
  makes spikes more likely. Batch 4's smoother gradients already buy most
  of what a higher LR would.

**Gradient clipping (new — answers the step-74 spike):**
- `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` after
  `loss.backward()`, before `optimizer.step()`.
- Log the grad norm every 10 steps; log a warning if it exceeds 10
  (diagnostic for spike forensics — a spike with a huge grad norm is a
  bad batch; a spike with a normal grad norm is a loss-scale artefact).
- The step-74 spike (loss 69, immediate recovery, no NaN) did no lasting
  damage in the smoke, and one bad step in 7,065 is negligible. Clipping
  is cheap insurance, not a fix for a observed failure.
- Spike-skip (skip the optimizer step when loss > 3× EMA) is an OPTIONAL
  flag, default OFF. Do not enable it without evidence that spikes are
  frequent — skipping steps on a noisy loss can silently discard good
  batches.

**Batch-size effect on loss noise:** gradient noise std scales as 1/√B, so
batch 4 halves the noise vs the smoke's batch 2. The loss curve should be
visibly smoother. Report **both** raw loss and an EMA-smoothed loss
(α = 0.9) in `train_log.json` — the EMA is the trend to judge, the raw
values are the audit trail.

**Loss preset:** keep the smoke's **General lambdas** (BCE 30 + IoU 0.5 +
MAE 100 + SSIM 10) + GDT term. `FINETUNE_PLAN.md` §5 suggested the Matting
preset (IoU 0); that is a second variable. One variable at a time: the
smoke validated General, so the full run keeps General. Matting preset is
the next experiment if the General-preset run plateaus on hair.

## 1.6 Eval plan (before/after vs base weights, same GPU session)

Run the eval **inline after training**, on the same Modal run (~10 min):

| Eval | Data | Metric | Purpose |
|------|------|--------|---------|
| AIM-500 (full, 500 imgs) | MIT, authors' test set | **MAD + MSE on alpha** | Primary number: did the fine-tune help? |
| P3M-500-NP (500 imgs) | MIT, repo's own test set | MAD + MSE on alpha | Directly comparable to BiRefNet's published numbers |
| Hair zoom test | test image 01 (01_hair_light_bg.jpg) | Eye check at 200–400% zoom | The real question: are flyaway strands cleaner, no halo? |
| Regression check | test images 02–05 | Eye check | The fine-tune must not damage what the base already does well |

Procedure:
- Run base weights (the same general checkpoint the run started from)
  through all four evals FIRST, record the numbers — that is the baseline.
- Run the fine-tuned checkpoint through the same evals.
- Per-epoch checkpoint selection: after each epoch, eval a 100-image
  AIM-500 subset (~2 min) and record MAD; the best epoch is marked
  best-on-AIM-500. Full 500-image eval only at the end (on the best
  checkpoint + the final checkpoint).
- **Success bar:** AIM-500 MAD improves vs base (any improvement counts —
  the base is already strong, so even 5–10% relative is a real win), AND
  the hair zoom test shows visibly cleaner strands, AND no regression on
  images 02–05. If MAD does not improve, say so plainly — the run still
  proves the pipeline for future data, but it is not a quality win.

## 1.7 Checkpoint policy

- Save at **every epoch boundary** (3 checkpoints, ~885 MB each fp32,
  ~2.7 GB total) + `train_log.json` + `eval_log.json`.
- Keep all 3 (only 3 epochs — "keep last 3 + best" is the same thing) and
  mark the best-on-AIM-500-subset epoch in the log.
- **Save optimizer state + step count in each checkpoint** (needed for the
  resume/extension to 5 epochs in §1.4 point 6).
- Storage: Modal volume during the run; download the best + final
  checkpoint to the VM afterwards (`~/workspace/bg-removal-agentic/
  finetune/output-full/`). Do not rely on the Modal volume as the only
  copy.

## 1.8 Exact changes to the smoke script / notebook

Base: `kaggle_birefnet_smoke.py` (and its Colab twin
`birefnet_smoke_colab.ipynb` — same changes apply; the Modal version needs
the WORK-path change in point 9).

| # | Change | Detail |
|---|--------|--------|
| 1 | `N_SUBSET = 500` → `9421` | Full P3M-10k train split. |
| 2 | Step loop → **epoch loop** | `for epoch in range(3): for batch in loader:` with a global step counter; `MAX_STEPS` becomes 7,065 (derived, not hardcoded). |
| 3 | `BATCH_SIZE = 2` → `4` | IMG_SIZE stays 512. |
| 4 | LR schedule | Warmup 100 steps + cosine to 1e-6 (torch `LambdaLR` or manual); `scheduler.step()` per optimizer step. |
| 5 | Gradient clipping | `clip_grad_norm_(model.parameters(), 1.0)` + grad-norm logging every 10 steps. |
| 6 | EMA loss | Log EMA (α=0.9) alongside raw loss in `train_log.json`. |
| 7 | Checkpoints per epoch | Save at each epoch boundary (not every 40 steps); include optimizer state + step count. |
| 8 | **Resume support** | `--resume <ckpt>` flag: loads weights + optimizer + step count. Needed for the epoch-3→5 extension and for Colab session splits. |
| 9 | WORK path via env var | `WORK = os.environ.get("BR_WORK", "/kaggle/working")` — Modal uses its volume path, Colab uses `/content`, Kaggle uses `/kaggle/working`. |
| 10 | Data loading | Replace the streaming row-by-row loop with a **non-streaming** `load_dataset` + batched PNG save (streaming 9,421 rows one by one would take ~60–90 min; budget ~20 min with the batched version). |
| 11 | Eval hook | After each epoch: 100-image AIM-500-subset eval (MAD/MSE); at the end: full eval per §1.6. AIM-500 is MIT — fetch from its HF/author source inside the run. |
| 12 | Loss guard | Unchanged (abort exit 2 on NaN/inf). |
| 13 | Loss preset | Unchanged (General lambdas). Matting preset is a future experiment, not this run. |

---

# PART 2 — Diffusion fill LoRA (FLUX.2-klein-4B)

This is the fix for Zain's core complaint: the FLUX.2-klein-4B fill
out-of-the-box was judged not good enough (22 Nov 13:37) — the bag was
removed but the arm/jacket behind it was not reconstructed well. The goal
is a small adapter that teaches the model to reconstruct what was behind
a removed object: skin, fabric, limbs, and the background around them.

## 2.1 What we are training — and the base-vs-distilled rule

- **Training target: `black-forest-labs/FLUX.2-klein-base-4B`** (the
  undistilled base checkpoint, **Apache 2.0** — confirmed by BFL's own
  training doc and the HF LoRA guide). Train on base, then load the
  adapter onto the **distilled** klein-4B for inference: BFL and the HF
  guide both say the adapter transfers and "usually gives even better
  results" on the distilled model.
- **Do NOT train on klein-9B** (any variant — FLUX Non-Commercial licence)
  and do NOT train on the distilled 4B checkpoint itself (distilled models
  are step-compressed; the training signal is degraded).
- Our inference pipeline (`Flux2KleinInpaintPipeline`, 4 steps) uses the
  distilled checkpoint. The smoke test (§2.7) must verify the trained
  adapter loads onto the distilled inpaint pipeline and produces a fill —
  this transfer is documented for T2I, and must be confirmed for the
  inpaint pipeline specifically.

## 2.2 Trainer options — what is verified

| Trainer | klein-4B LoRA support | Evidence | Verdict |
|---------|------------------------|----------|---------|
| **ostris/ai-toolkit (MIT)** | ✅ Supported (`FLUX.2-klein-base-4B` in its model list) | HF LoRA guide uses it; README documents a **Modal path** (`run_modal.py`, `config/examples/modal`, volume storage) | **PRIMARY.** MIT licence, klein-native, Modal-native. |
| **diffusers + PEFT** | ✅ Supported for T2I LoRA | AWS Deadline Cloud ships a working `train_lora.py` (diffusers + peft) for klein; 15–45 min training | **FALLBACK.** More code to write, but no new dependency beyond diffusers (already in use). |
| Kohya sd-scripts | ⚠️ FLUX.1-focused; klein support not verified | — | Not recommended; do not assume it works for klein. |

## 2.3 ⚠️ THE UNVERIFIED ITEM — mask-conditioned inpainting training

Everything in §2.2 is verified for **T2I-style LoRA** (images + captions).
What is **NOT verified** is a turnkey trainer that does **mask-conditioned
inpainting LoRA for klein** — i.e. training where the model sees
(masked image + mask) and learns to fill the hole. I searched for this
specifically (diffusers example scripts, ai-toolkit inpaint modes, Kohya,
community guides) and found no klein + mask-conditioning training path:

- FLUX.1-Fill LoRA trainers exist (community), but FLUX.1-Fill-dev is a
  different model and non-commercial — not usable here.
- In-Context LoRA (IC-LoRA, arXiv research) trains FLUX.1-dev with masked
  concatenated images — a research method, not a turnkey klein trainer.
- fal.ai's FLUX LoRA API uses masks only to *weight* the loss, not as
  inpainting conditioning — a different thing.

Two designs follow from this. **Design A is the plan; Design B is the
test-first upgrade.**

**Design A — domain LoRA (verified feasible, the plan).** Train a T2I LoRA
via ai-toolkit on our domain images + captions (§2.4). The adapter loads
onto the inpaint pipeline (same transformer weights). Expected effect:
better domain priors — skin, fabric, street textures, indoor scenes —
which should improve fill quality, texture, and seam blending. It does
**not** directly teach hole-filling behaviour. This is the honest limit
of Design A, stated upfront.

**Design B — mask-conditioned inpainting LoRA (test first).** Feed
(masked image, mask, caption) triples in training, with the loss on the
full image (or the masked region only). Two routes to test, in order:
1. Check ai-toolkit's current config/docs for a mask/inpaint dataset mode
   that works with klein (its FLUX.1 support has masked-training options;
   whether they extend to klein is the open question — read the repo, do
   not assume).
2. If ai-toolkit has no klein inpaint mode, write a small diffusers+PEFT
   training loop that mirrors `Flux2KleinInpaintPipeline`'s conditioning
   (masked-image latents + mask concatenated to the noisy latents).
   This is real engineering (~1 day) and needs its own 50-step smoke test.

**Decision point:** run the Design A smoke first (§2.7). While it runs,
check ai-toolkit for klein inpaint support. If Design B is available with
less than a day of work, prefer it — it directly teaches the fill task.
If not, ship Design A and judge it on the §2.8 eval.

## 2.4 Training data — image + mask + prompt triples

Built to serve both designs: the image+caption pairs serve Design A; the
masks serve Design B. **Target: 1,000 triples** (500 is the minimum viable;
the smoke uses 100).

| Source | Images | Licence | Role |
|--------|--------|---------|------|
| **P3M-10k train (HF `nobg/P3M-10K`)** | 500 | **MIT** | Portraits — people, clothing, skin, hair. Directly relevant to the arm/jacket case. |
| **Unsplash** (Unsplash Licence) | 500 | **Unsplash Licence** (free commercial + non-commercial use, no attribution required; no resale of unaltered photos — irrelevant to model weights) | Street + indoor scenes — the backgrounds our fills must reconstruct. Fetch via the Unsplash API/dataset, people + street + interior queries. |
| *Excluded:* SA-1B (research licence), LAION (per-image licence unclear), DIS5K (non-commercial), COCO (per-image Flickr licence variance — filtering burden not worth it), DAVIS (CC BY-NC) | — | — | — |

**Masks (for Design B; also used to build the §2.8 synthetic eval):**
- 50% **SAM + Detail object masks** — reuse our own pipeline
  (`agentic/sam_detect.py` `detect_with_details()`): run it on each image,
  pick a prominent object (person, bag, chair, sign), mask it. This is the
  closest match to the real task: the model learns to fill exactly the
  kind of hole our system makes.
- 50% **random masks** — brush strokes, rectangles, irregular blobs
  (standard inpainting augmentation). Keeps the model robust to
  arbitrary hole shapes, not just object-shaped ones.
- Mask size: 5–40% of the image (the handbag case is ~1.5% of pixels but
  the hole + margin crop is larger; giant 50%+ holes are a known failure
  mode of every filler and are out of scope for v1).

**Prompts/captions:** BLIP captions generated locally for each full image
(BLIP is BSD-3-Clause — commercial OK, no new data licence), plus a short
region description ("a woman in a navy suit", "wooden floor, indoor").
Captions describe the *complete* image — that is what the model must
reconstruct.

**Data prep cost:** SAM+Detail masking of 500 images on the VM (CPU,
~1 min/image) ≈ 8 h of background compute, no GPU needed. BLIP captioning
is fast on CPU. This is prep work, not training — do it before the GPU
run so the GPU never idles waiting for data.

## 2.5 LoRA config

| Setting | Value | Source / reason |
|---------|-------|-----------------|
| Base | `black-forest-labs/FLUX.2-klein-base-4B` | BFL: train on base, infer on distilled (§2.1) |
| Rank / alpha | **16 / 32** | ai-toolkit FLUX default rank; IC-LoRA paper used rank 16 for FLUX.1 DiT tasks. Alpha = 2× rank is the standard scaling. |
| Target modules | Transformer attention (`to_q`, `to_k`, `to_v`, `to_out`) + MLP feedforward projections | ai-toolkit's klein config handles the exact module names; for the diffusers fallback, target the DiT attention + FFN linears (verify names against the loaded model in the smoke test — do not guess). |
| LR | **1e-4**, cosine decay, 5% warmup | BFL's LoRA range is 8e-5 to 1e-4; 1e-4 is the top of the range for faster adaptation on a narrow task. |
| Steps | **2,000** (samples every 250 for early stopping) | BFL style range 1,500–2,500. With 1,000 images at effective batch 4, 2,000 steps ≈ 8 epochs — watch the samples for overfitting; stop early if fills get worse. |
| Batch | 1 + grad-accum 4 (effective 4) | Standard for 24 GB LoRA. |
| Resolution | **512** | BFL: "start with 512px for faster iterations". Our fill runs on a 512 working crop anyway — training at the inference resolution is the right match. |
| Precision / memory | bf16, gradient checkpointing, **8-bit Adam** (bitsandbytes) | Standard LoRA memory recipe; needed for the §2.6 VRAM budget. |
| Loss guard | Same rule as BiRefNet: abort on NaN/inf loss | Per `external_training_runs`. |

## 2.6 VRAM — T4 is borderline, L4 is comfortable

| Source | klein-4B LoRA VRAM |
|--------|-------------------|
| Spheron (calculator) | ~13 GB FP16 |
| ai-toolkit guide | 12–16 GB for klein |
| AWS Deadline Cloud docs | 13 GB+ recommended; 512px training on a 24 GB GPU |
| HF LoRA guide | Fits in 24 GB, ~1 h on RTX 4090 |

**Verdict: L4 24 GB is the right card.** A T4 16 GB *might* fit (13 GB
estimate + ~3 GB overhead) with 8-bit Adam + checkpointing at 512, but
the margin is ~3 GB and one OOM kills the run. The OOM lesson from
22 Nov (full-res inpaint inference peaked ~17.4 GB on a T4) applies here
too: training adds optimizer + activation memory on top of inference.
Do not bet the run on 3 GB of headroom — use the L4.

## 2.7 GPU-hours, cost, platform — and the smoke test first

**Time estimate (anchored to published numbers, not guessed):**
- HF guide: ~1 h on an RTX 4090 for a klein-4B LoRA. A 4090 is roughly
  1.5–2× an L4 for diffusion training (bandwidth + tensor throughput),
  so ~1.5–2 h on L4 for the training loop.
- BFL: LoRA takes 1–3 h on consumer GPUs. AWS: 15–45 min training.
- **Planning number: 2–3 GPU-h on Modal L4 including setup**
  (ai-toolkit install + base model download ~8–14 GB + data upload) **and
  the smoke test. Cost: ~$1.60–2.40.**

**Smoke test FIRST (non-negotiable):** 50 steps on 100 images, Modal L4,
~15 min, ~$0.20. It must verify four things before the full run:
1. The trainer runs end-to-end (ai-toolkit or diffusers+PEFT).
2. **Peak VRAM** (log `torch.cuda.max_memory_allocated`) — confirms the
   §2.6 budget on the real card.
3. **The adapter loads onto the distilled inpaint pipeline and produces
   a fill** (1 test fill on the 05 handbag case) — confirms the
   base→distilled transfer for the inpaint pipeline specifically.
4. **Real s/step**, to re-price the full 2,000-step run before committing.

**Platform: Modal L4.** ai-toolkit documents a Modal path
(`run_modal.py`, `config/examples/modal`, volume storage) — the trainer
and the platform fit each other. Colab T4 is the fallback only (VRAM
risk + Drive-mount dance). Kaggle is not recommended (queue broken,
16 GB VRAM risk).

## 2.8 Eval plan (before/after vs the base distilled model)

| Eval | Cases | Metric | Purpose |
|------|-------|--------|---------|
| **The 05 handbag case** (DETAIL mask — bag + strap) | 1 (the case Zain rejected) | **Eye check** | The deciding test: is the arm/jacket reconstructed, no seam, no hallucinated objects? |
| Held-out object removals | 10 (5 from our test images incl. 01 person, 03 perfume, 04 dog; 5 new Unsplash street/indoor) | Eye check, before/after | Does the LoRA generalise beyond one image? |
| Synthetic-mask metric | 50 held-out images, random + SAM masks | **LPIPS + PSNR** vs the original (ground truth exists — the mask was synthetic) | The only numeric metric: report mean LPIPS/PSNR before vs after. LPIPS (BSD) needs the `lpips` package. |

**Success bar:** the eye test on the 05 case passes (Zain judges by eye —
that is the deciding metric), AND LPIPS improves vs base on the synthetic
set (supporting evidence). If the eye test fails but LPIPS improves, the
LoRA is not a win — say so plainly. If both fail, Design B (§2.3) becomes
the next step, not a bigger Design A.

## 2.9 Risks

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Mask-conditioned training (Design B) unavailable for klein | Medium-high (unverified) | Design A is the plan; Design B is test-first (§2.3). |
| LoRA improves texture/seams but **not anatomy** (arm reconstruction needs the base model's priors; 1,000 images may not teach it) | Medium | The §2.8 eye test on the 05 case is the verdict. If anatomy does not improve, the honest answer is that the base model needs a different approach (e.g. a larger adapter, more anatomy-rich data, or a reference-image edit flow) — not a bigger LoRA on the same data. |
| Overfitting to P3M portraits | Medium | 50% Unsplash data; samples every 250 steps; early stopping. |
| Base→distilled adapter transfer fails on the inpaint pipeline | Low (documented for T2I) | Smoke test item 3 (§2.7) verifies it before the full run. |
| VRAM OOM on T4 if run there | Medium | Use L4 (the plan). T4 is fallback only. |
| ai-toolkit version drift (fast-moving repo) | Medium | Pin the commit used; record it in RESOURCES.md. |

---

# 3. Recommended order of operations

Stages are independent (different models, different data) — the order is
set by **value to Zain** and **cost**, not by dependency. The diffusion
fill is his core complaint; the BiRefNet cut is already excellent. So
the fill goes first.

| Step | What | Platform | GPU-h | Cost | Gate |
|------|------|----------|-------|------|------|
| 0 | **Prep (no GPU):** build the 1,000 diffusion triples (SAM+Detail masks + BLIP captions) on the VM; adapt the BiRefNet script per §1.8 | VM (CPU) | 0 | $0 | Data ready before any GPU run |
| 1 | **Diffusion LoRA SMOKE** — 50 steps, 100 images | Modal L4 | ~0.25 | **~$0.20** | §2.7 four checks pass; Design A vs B decided |
| 2 | **Diffusion LoRA FULL** — 2,000 steps, 1,000 triples | Modal L4 | ~2–3 | **~$1.60–2.40** | §2.8 eval: 05 eye test + LPIPS |
| 3 | **BiRefNet FULL** — 512, batch 4, 3 epochs | Modal L4 | ~5.9 | **~$4.73** | §1.6 eval: AIM-500 MAD + hair zoom |
| | **TOTAL** | | **~8.2–9.2** | **~$6.53–7.33 of $9** | **~$1.67–2.47 buffer left** |

**Buffer use (only if evals justify it):**
- BiRefNet extend to 5 epochs from the epoch-3 checkpoint (+~3.6 L4-h,
  ~$2.89) — only if AIM-500 MAD is still falling steeply at epoch 3.
- Diffusion LoRA v2 (more data / Design B) — only if v1 helps but not
  enough on the 05 eye test.
- If both extensions were ever needed, the $9 balance does not cover
  them — that is a decision for Zain, not a silent overrun.

**What does NOT run now:** the 1024 plan (infeasible everywhere — §1.1),
any Kaggle GPU run (queue + session cap — §0.3), any run before its
smoke test. Kaggle after the 28 Nov refresh is the free route for
follow-on runs (30 h fresh; BiRefNet 512/3ep = 10.8 h fits) — but only
if the queue/session-cap issues have cleared by then; do not depend on it.

---

# 4. Licence compliance checklist (both stages)

| Item | Licence | Status |
|------|---------|--------|
| BiRefNet code + general weights | MIT | ✅ Commercial, no user limit |
| P3M-10k (train + 500-NP) | MIT | ✅ |
| AIM-500 | MIT | ✅ |
| FLUX.2-klein-base-4B (training target) | Apache 2.0 | ✅ (BFL doc + HF guide) |
| FLUX.2-klein-4B distilled (inference) | Apache 2.0 | ✅ |
| Unsplash images | Unsplash Licence | ✅ Commercial use allowed |
| BLIP (captioning) | BSD-3-Clause | ✅ |
| ai-toolkit | MIT | ✅ (pin the commit; record in RESOURCES.md) |
| diffusers + PEFT | Apache 2.0 | ✅ |
| LPIPS (eval metric) | BSD | ✅ |
| **DIS5K** | Non-commercial | 🚫 **Not used anywhere in either stage** |
| **klein-9B** (any variant) | FLUX Non-Commercial | 🚫 **Not used** |
| **SA-1B / LAION / COCO / DAVIS** | Research / mixed / NC | 🚫 **Not used** |

Record both stages' acquisitions in `../RESOURCES.md` when the runs
happen (model, date, source, licence) — the same rule as the 22 Nov
RESOURCES.md order.

---

# Sources

- L4/T4 specs + benchmarks: cloudpe.com/blog/nvidia-l4-vs-t4/,
  eurokommerz.at/blog/nvidia-t4-successor-l4-rtx-pro-2000-4000-sff/,
  dev.to/gde/performance-vs-quality-gemma-4-e2b-quantization-on-an-nvidia-l4-and-a-tesla-t4-4b90,
  roboticscenter.ai DEEP-GAP paper page.
- klein LoRA training: docs.bfl.ai/flux_2/flux2_klein_training (BFL
  official — base-vs-distilled, LR 8e-5–1e-4, 1,500–2,500 steps, 512px,
  1–3 h), huggingface.co/blog/black-forest-labs/flux-2-klein-lora
  (24 GB, ~1 h on RTX 4090, ~$0.50, ai-toolkit),
  docs.aws.amazon.com/deadline-cloud/latest/developerguide/flux2-klein-lora.html
  (diffusers + peft train_lora.py, 15–45 min).
- klein LoRA VRAM: spheron.network/tools/gpu-recommender/black-forest-labs/FLUX.2-klein-4B/
  (~13 GB FP16), sanj.dev/post/lora-training-2025-ultimate-guide/
  (ai-toolkit klein 12–16 GB), outputweekly.com/news/how-to-train-your-own-lora
  (AWS 13 GB+).
- ai-toolkit: github.com/ostris/ai-toolkit (MIT; klein-base-4B/9B in model
  list; documented Modal path), huggingface.co/datasets/michaelu0826/ai_toolkit_code.
- In-Context LoRA (research alternative): blog.yixingfu.net/notes/Diffusion/ID/IC_LoRA/
  (rank 16, masked concatenated images, FLUX.1-dev).
- Smoke-run measurements: Colab run 22 Nov 2026 (boyzain340, T4) —
  220.5 s / 80 steps; loss 9.04 → 8.72, spike 69 @ step 74.
