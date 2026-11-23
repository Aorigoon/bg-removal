# Diffusion Fill Eval-Only Retest — Report (23 Nov 2026)

**Question:** does the PLAIN SAM mask (bag body only) remove the 05 handbag,
where the DETAIL mask (bag+strap+handles) made the model repaint it?

**Short answer: NO. The hypothesis is REFUTED.** With the plain mask the
model repaints the full black bag in BOTH the base and the LoRA fill. The
strap stub is not the (sole) cause. Worse: re-running the same case proves
the 05 fill is a knife's-edge sample — it flips bag↔arm on ~85 px of mask
difference, so no single 4-step fill on 05 can be trusted as a verdict.

## Runs

All on Modal profile `modal-second` (workspace zainislamicstudio), L4,
volume `bgremoval-diffusion`. Eval only — no training, adapter untouched.

| Run | What | Result |
|---|---|---|
| `modal_retest.py` (app ap-DjCeLYYK4PwSb5RSZl0PcS) | 05 plain mask + 10 eye cases, object-free prompts, full GPU | ok, 07:55–07:56 UTC |
| `modal_retest_seq.py` (app ap-PdaVSjfOZAp6GrDR38FUWA) | 05 plain mask only, sequential CPU offload FORCED | ok, 08:00–08:01 UTC |

Cost: billing before $0.97 metered → after both runs $1.01 metered,
billed $0.00. **Session cost ≈ $0.04** (estimate in the task was $0.20–0.30;
actual is far lower). $28 hard cap: $26.99 headroom left.

## (a) Did the plain mask remove the bag body?

**NO — in neither fill.** I viewed `05_compare_crop.png` and
`05_panel2_hole_zoom.png` with my own eyes: the full black bag (body,
strap with gold rings, loop handles) is present in the ORIGINAL, in the
BASE fill and in the LoRA fill. The two fills are nearly identical to each
other and to the original bag.

Plain mask verified before the run: `mask_05_plain.png`, 12,200 px, bbox
x[263,370] y[424,607], generated locally with `predict_point` click
(300,530), NO `detect_with_details` pass. The highlight
(`mask_05_plain_highlight.png`) shows bag body only — strap and handles
are NOT in the mask. It matches the 22 Nov Colab plain mask (12,285 px,
same bbox) to 0.7%.

Numbers (12,200-px hole, full GPU): orig-vs-base inside hole 20.914,
orig-vs-LoRA 21.999, base-vs-LoRA 2.127, orig-vs-base outside hole 0.011
(composite perfect — non-hole pixels untouched). The hole pixels changed
by ~21 on average because the model painted a *new* bag, slightly
different in shading from the original.

## (b) Is the arm/jacket reconstructed?

**NO — not in this retest.** The bag covers the arm in both fills. (In the
22 Nov Colab run and the 22 Nov smoke run the arm WAS reconstructed — see
the knife's-edge note below. Same model, same prompt, same seed.)

## (c) Does the strap still dangle?

**YES.** The strap with gold rings is visible in both fills, and the loop
handles near her hand are visible too. They were never in the plain mask,
so this is expected — but note the full run's DETAIL mask *did* include
strap+handles and they still showed there (parent's verification), so the
strap problem is not solved by masking it either.

## (d) Eye cases with object-free prompts — base vs LoRA

Prompts rewritten from the images I viewed (in `retest_prompts.json`;
old BLIP prompts kept alongside for the record). The old prompts named
the removed object ("a woman...", "a black dog...", BLIP garbage for the
perfume); the new ones describe the scene WITHOUT it. Same masks as the
first eye run. All 10 compares in `retest/`.

| Case | What the fill did (base ≈ LoRA in all) | Verdict |
|---|---|---|
| eye_01_person (wall) | Woman gone; bare wall, faint person-shaped ghost outline + hair wisps at the mask edge | removed, ghost outline |
| eye_02_portrait (dark bg) | Face gone; dark head-shaped silhouette remains | removed, silhouette |
| eye_03_perfume | Amber liquid + CHANEL label gone; glass shell + cap remain (unmasked) — still reads as an empty bottle | partial |
| eye_04_dog | Face (nose/eyes/tongue) gone; black fur continues; tiny tongue-tip remnant at mask edge | GOOD |
| eye_05_person (street) | Ghost person repainted — dark jacket smear, bag, pale legs; the UNMASKED bag anchors the repaint | FAIL (repaint) |
| eye_pic_00 (canoe) | Translucent ghost woman repainted in the canoe; red vest gone | FAIL (repaint) |
| eye_pic_01 (mountains) | Peaks continue naturally | GOOD |
| eye_pic_02 (cameras) | Cameras repainted — correct continuation, scene IS cameras | n/a |
| eye_pic_03 (planks) | Planks continue naturally | GOOD |
| eye_pic_04 (hillside) | Green hillside continues naturally | GOOD |

Base-vs-LoRA mean|Δ| inside hole: 0.188–4.489 (median ~1.3). Visually
identical in all 10 cases. **The LoRA does not beat the base anywhere —
this stands.** With correct prompts the eye set is now VALID, and it shows
the pattern clearly: removal works when the surroundings do NOT imply the
object (wall, fur, mountains, planks, hillside); the model repaints a
ghost when unmasked context implies it (a floating bag, a canoe seat, a
person-shaped hole in a street).

## Follow-up experiment: offload path (my own addition)

The 22 Nov Colab run (plain mask) and smoke run (detail mask) REMOVED the
bag; the 23 Nov full run and this retest REPAINT it — with identical
prompt, steps (4), guidance (1.0), seed (0), crop (margin 96 → 512) and
composite (σ=8). The one variable that differed between the pairs was the
offload path (sequential on 22 Nov, full GPU on 23 Nov), so I re-ran the
05 plain-mask fills with sequential CPU offload FORCED
(`modal_retest_seq.py`, 05 only).

**Result: outputs are BIT-IDENTICAL.** `05_compare_crop.png` from the
sequential run has the same sha256 as the full-GPU run
(4d330a23…); all four metrics match to 3 decimals (20.914 / 21.999 /
2.127 / 0.011). Peak VRAM 1.04 GB (vs 16.74 GB full GPU); fills 12.2 s /
7.9 s (vs 1.6 s / 1.9 s). **Offload is definitively NOT the cause.**

## The deeper finding: 05 is a knife's-edge sample

Same model, same prompt, same seed, same crop, same composite — only the
mask differs, and the outcome flips:

| Run | Mask (px) | Bag? |
|---|---|---|
| Colab 22 Nov | plain 12,285 | REMOVED, arm OK |
| Smoke 22 Nov | detail 14,229 | REMOVED, arm OK |
| Full run 23 Nov | detail 15,912 | REPAINTED |
| Retest 23 Nov | plain 12,200 | REPAINTED |
| Retest-seq 23 Nov | plain 12,200 | REPAINTED (bit-identical) |

The Colab mask (12,285) and the retest mask (12,200) differ by **85 px
(0.7%)** — same click, same image, SAM float noise — and give OPPOSITE
results. The 4-step distilled sampler sits on a decision boundary for
this case: "hand + strap + shopfront" can resolve to either "arm" or
"bag", and microscopic input changes tip it. Consequences:

1. The 22 Nov "FLUX removes the bag" result was one lucky sample, not a
   reliable capability. The 23 Nov "FLUX repaints the bag" is equally one
   sample. **Neither single fill proves anything about the base model on
   05.** Judging this case needs several seeds (or more steps).
2. The strap-stub theory is dead: the plain mask (no strap in the hole)
   repaints just as the detail mask does.
3. The eye set (d) is the more reliable evidence, and it says the base
   model is good at scene-continuation fills and unreliable at
   object-removal fills when context implies the object — and the LoRA
   changes nothing either way.

## Files

- `finetune/diffusion-full/eval-retest/` — this report, `mask_05_plain.png`,
  `mask_05_plain_highlight.png`, `retest_prompts.json`
- `finetune/diffusion-full/eval-retest/retest/` — 05_compare.png,
  05_compare_crop.png, 05_panel2_base.png, 05_panel3_lora.png,
  05_panel2_hole_zoom.png, 10 eye compares, eval_results_retest.json,
  retest_run.log
- `finetune/diffusion-full/eval-retest/retest_seq/` — sequential-offload
  05 outputs (bit-identical to the full-GPU ones),
  eval_results_retest_seq.json, retest_run.log
- `finetune/modal_retest.py`, `finetune/modal_retest_seq.py`,
  `finetune/gen_plain_mask.py`, `finetune/modal_retest_run.log`,
  `finetune/modal_retest_seq_run.log`
- Volume `bgremoval-diffusion` (modal-second): `output/retest/`,
  `output/retest_seq/`, `test_case_full/mask_plain.png`,
  `retest_prompts.json`

## Recommended next steps (for the parent, not done here)

1. Do NOT judge the 05 case (or the LoRA) from single fills. If 05
   matters, re-run it at 3–5 seeds and report the split.
2. The real fix for "model repaints the removed object" is Design B
   (mask-conditioned training — the plan's test-first upgrade), not
   another Design A run: the LoRA is measurably a no-op on fills
   (base-vs-LoRA ~1–2 everywhere, synthetic LPIPS slightly worse).
3. Cheap mitigations worth testing before Design B: a negative-prompt /
   object-free prompt that explicitly says what is NOT there, and
   dilating the mask to include the implying context (strap/handles/hand)
   — but note the full run's detail mask already included strap+handles
   and still repainted, so dilation alone is unlikely to fix 05.
