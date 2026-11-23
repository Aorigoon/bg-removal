"""Design B — mask-conditioned inpainting LoRA for FLUX.2-klein-4B (custom diffusers+PEFT loop).

WHY: Design A (domain LoRA, 2,000 steps) is a measured no-op on fills
(base-vs-LoRA mean |d| 0.046, LPIPS slightly worse) — it never taught
hole-filling. Design B feeds (image, mask, caption) triples so the model
learns the fill task directly. Spec: finetune/DESIGN_B_PLAN.md.

CORRECTION TO THE DESIGN DOC (verified 23 Nov from diffusers main AND the
pinned commit c9438378 used by Design A — pipeline_flux2_klein_inpaint.py):
the doc says "the input image has the hole blacked out, then is VAE-encoded
-> image_latents_encoded". That is WRONG. In the actual pipeline
`ref_images = [image_latents_encoded]` where `image_latents_encoded` is the
VAE encoding of the FULL, unmasked input image (prepare_latents encodes
init_image as-is). The mask NEVER enters the transformer; it only gates the
scheduler step (`latents = (1-mask)*clean_noised + mask*latents`).
So the conditioning in this loop is:
  model_input = concat([noisy, x0_clean], dim=1)   # x0 = FULL clean latents
  img_ids     = concat([latent_ids (T=0), cond_ids (T=10)], dim=1)
The hole is taught by TWO things instead:
  (a) the noisy input is blended so noise exists ONLY inside the hole
      (outside = clean x0, mirroring the pipeline's gating), and
  (b) the loss is computed ONLY inside the hole (masked-region MSE on the
      flow-matching velocity target).
Blacking out the condition would create a train/inference mismatch — at
inference the condition DOES contain the removed object (which is exactly
why the base model repaints it). Training must teach the model to follow
the prompt over the reference image in the hole, not to expect a blacked
out condition it will never see.

Loop (mirrors the pipeline + dreambooth klein example):
  - pre-encode ALL triples once: x0 latents (VAE mode + patchify + BN-norm),
    packed masks, Qwen3-4B prompt embeds (layers 9/18/27, chat template).
    Cached per-sample on the volume (/data/designb_cache/) — resume-safe.
  - t ~ Uniform; sigma from FlowMatchEulerDiscreteScheduler;
    noisy = (1-sigma)*x0 + sigma*noise; blend with mask;
    transformer([noisy, x0], t/1000, guidance=None, prompt_embeds, txt_ids,
    img_ids) -> slice [:, :seq] -> MSE vs (noise - x0), masked-region only.
  - LoRA rank 16 / alpha 32 (dreambooth klein target list), LR 1e-4 cosine +
    5% warmup, batch 1 + grad-accum 4, 512px long side (multiples of 16),
    bf16 + grad checkpointing + adamw8bit, EMA 0.99.
  - Loss guard: abort (exit 2) on NaN/inf. Grad-norm assert after step 0
    (PEFT + grad-checkpointing silent-failure guard: LoRA must get grads).
  - Base: black-forest-labs/FLUX.2-klein-base-4B (Apache-2.0). NEVER klein-9B.
    Adapter saved via Flux2KleinPipeline.save_lora_weights (diffusers format)
    so it loads onto the distilled FLUX.2-klein-4B inpaint pipeline.

Modes (one Modal run = one container, per Zain's rule):
  smoke: pre-encode all 1000 + train 50 steps on triples[0:100] + check-3
         (adapter loads onto distilled inpaint pipeline; 05 detail-mask
         fill CHANGES the hole vs base, mean |d| > 0.5). If any check fails,
         STOP — do not proceed to full.
  full:  train 2000 steps on all 1000 triples (cache reused) + full eval:
         05 multi-seed (detail + plain masks x seeds 0-4, base vs LoRA),
         10 eye cases (object-free retest prompts), 50 synth LPIPS+PSNR.

Run from ~/workspace/bg-removal-agentic/finetune:
  modal --profile modal-second run modal_designb.py --mode smoke
  modal --profile modal-second run modal_designb.py --mode full
"""

import json
import math
import os
import subprocess
import threading
import time

import modal

VOLUME_NAME = "bgremoval-diffusion"
BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
DISTILLED_MODEL = "black-forest-labs/FLUX.2-klein-4B"
RUN_NAME = "bgfill_klein4b_designb_v1"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.13.0",
        "torchvision==0.28.0",
        "torchaudio==2.11.0",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install_from_requirements("requirements_smoke.txt")
    .env(
        {
            "HF_HOME": "/data/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "DISABLE_TELEMETRY": "YES",
        }
    )
)

app = modal.App("bgremoval-designb", image=image, volumes={"/data": volume})

# The 05 handbag prompt from the verified Colab notebook — describes the WHOLE
# scene, not the edit; object-free for the hole. Same prompt as Design A, so
# fills are directly comparable.
FILL_PROMPT_05 = (
    "Photorealistic street photo of a blonde businesswoman seen from behind, "
    "walking away down a shopping street in York past dark shopfronts. She wears "
    "a navy blue suit. Her left arm is bent naturally at her side, hand relaxed "
    "and empty at hip height, the navy jacket sleeve falling smoothly to the "
    "wrist. Natural daylight, matching the original photo's lighting, colours and grain."
)

# Dreambooth klein LoRA target list (diffusers-verified for klein).
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"] + [
    "to_qkv_mlp_proj",
    *[f"single_transformer_blocks.{i}.attn.to_out" for i in range(24)],
]


def _log(log_path, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_path, "a") as lf:
        lf.write(line + "\n")


@app.function(gpu="L4", timeout=20000, volumes={"/data": volume})
def run_designb(mode: str, resume_step: int = 0):
    # Timeout 5.5h: measured 7.42 s/opt-step on the full mix -> 2000 steps
    # ~= 4.1h train + ~15min eval. (First full attempt used 14400s and was
    # stopped at step 20 — too tight.)
    # resume_step: continue from a saved EMA checkpoint (e.g. 1000) after an
    # interrupted run — loads the diffusers-format adapter back into the
    # PEFT model, fast-forwards the LR schedule, re-inits EMA from it.
    import codecs
    import gc
    import glob
    import random

    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageFilter

    from diffusers import (
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
        Flux2KleinInpaintPipeline,
        Flux2KleinPipeline,
        Flux2Transformer2DModel,
    )
    from peft import LoraConfig, get_peft_model_state_dict
    from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

    assert mode in ("smoke", "full"), f"mode must be smoke|full, got {mode}"
    is_smoke = mode == "smoke"
    max_steps = 50 if is_smoke else 2000
    n_train = 100 if is_smoke else 1000
    run_tag = "smoke" if is_smoke else "full"
    warmup_steps = max(3, int(0.05 * max_steps))

    out_dir = "/data/output/designb"
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = "/data/designb_cache"
    os.makedirs(cache_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"designb_{run_tag}.log")
    summary = {
        "design": "B (mask-conditioned inpainting LoRA, custom diffusers+PEFT)",
        "mode": mode,
        "base": BASE_MODEL,
        "status": "started",
        "run": RUN_NAME,
        "correction": "condition image is the FULL clean image (pipeline-verified); "
        "hole taught via noise-blend + masked-region-only loss",
    }

    # ---------- Peak VRAM poller ----------
    peak_vram_mb = {"v": 0}
    stop_poll = threading.Event()

    def poll_vram():
        while not stop_poll.is_set():
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                )
                peak_vram_mb["v"] = max(
                    peak_vram_mb["v"], int(r.stdout.strip().split()[0]))
            except Exception:
                pass
            stop_poll.wait(5)

    poller = threading.Thread(target=poll_vram, daemon=True)
    poller.start()

    def log(msg):
        _log(log_path, msg)

    # ---------- Load the triple list ----------
    with open("/data/designb_manifest.json") as f:
        manifest = json.load(f)
    triples = manifest["triples"]  # ordered: p3m_0000..p3m_0499, uns_0000..uns_0499
    assert len(triples) == 1000, f"expected 1000 triples, got {len(triples)}"
    # Smoke set mirrors Design A: 50 P3M + 50 Unsplash (not all-P3M).
    train_triples = (triples[:50] + triples[500:550]) if is_smoke else triples
    assert len(train_triples) == n_train
    log(f"mode={mode}: {n_train} training triples from manifest (1000 total)")

    def cache_path(stem):
        return os.path.join(cache_dir, stem + ".pt")

    def target_hw(img_w, img_h):
        """Long side -> 512, both dims floored to multiples of 16."""
        s = 512 / max(img_w, img_h)
        w = max(int(img_w * s) // 16 * 16, 16)
        h = max(int(img_h * s) // 16 * 16, 16)
        return w, h

    # ---------- Phase 0: pre-encode ALL 1000 triples (resume-safe) ----------
    cached = [t for t in triples if os.path.exists(
        cache_path(t["file"].rsplit(".", 1)[0]))]
    log(f"Phase 0: pre-encode — {len(cached)}/1000 already cached")
    if len(cached) < 1000:
        t0 = time.time()
        vae = AutoencoderKLFlux2.from_pretrained(
            BASE_MODEL, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda")
        vae.eval()
        bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to("cuda")
        bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1)
            + vae.config.batch_norm_eps).to("cuda")
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            BASE_MODEL, subfolder="text_encoder",
            torch_dtype=torch.bfloat16).to("cuda")
        text_encoder.eval()
        tokenizer = Qwen2TokenizerFast.from_pretrained(
            BASE_MODEL, subfolder="tokenizer")
        gen = torch.Generator("cpu").manual_seed(0)
        n_done = 0
        for t in triples:
            stem = t["file"].rsplit(".", 1)[0]
            cp = cache_path(stem)
            if os.path.exists(cp):
                continue
            img = Image.open(f"/data/full_data/{stem}.jpg").convert("RGB")
            mask = Image.open(
                f"/data/full_data_masks/masks/{stem}.png").convert("L")
            w, h = target_hw(img.width, img.height)
            img_r = img.resize((w, h), Image.LANCZOS)
            mask_r = mask.resize((w, h), Image.NEAREST)
            with open(f"/data/full_data/{stem}.txt") as cf:
                caption = cf.read().strip()
            # clean latents x0: VAE mode + patchify + BN-norm (pipeline-identical)
            pix = torch.from_numpy(
                np.array(img_r).astype(np.float32) / 127.5 - 1.0
            ).permute(2, 0, 1).unsqueeze(0).to("cuda", torch.bfloat16)
            with torch.no_grad():
                lat = vae.encode(pix).latent_dist.mode()
            lat = Flux2KleinInpaintPipeline._patchify_latents(lat)
            lat = (lat - bn_mean) / bn_std  # (1, 128, h/16, w/16)
            x0_packed = Flux2KleinInpaintPipeline._pack_latents(
                lat).to("cpu", torch.bfloat16)  # (1, seq, 128)
            # packed mask at latent resolution (pipeline's prepare_mask_latents)
            m = torch.from_numpy(
                (np.array(mask_r) > 127).astype(np.float32)
            ).unsqueeze(0).unsqueeze(0).to("cuda", torch.bfloat16)
            m = F.interpolate(m, size=(h // 16, w // 16), mode="bilinear")
            mask_packed = Flux2KleinInpaintPipeline._pack_latents(
                m).to("cpu", torch.float32)  # (1, seq, 1)
            # prompt embeds (Qwen3-4B, layers 9/18/27, chat template)
            with torch.no_grad():
                pe = Flux2KleinInpaintPipeline._get_qwen3_prompt_embeds(
                    text_encoder, tokenizer, caption,
                    dtype=torch.bfloat16, device="cuda")
            torch.save({
                "x0": x0_packed, "mask": mask_packed,
                "prompt": pe.to("cpu", torch.bfloat16),
                "w": w, "h": h,
            }, cp)
            n_done += 1
            if n_done % 100 == 0:
                log(f"pre-encode {n_done} new triples "
                    f"({len(cached) + n_done}/1000, {time.time() - t0:.0f}s)")
        log(f"Phase 0 done: pre-encoded {n_done} triples in "
            f"{time.time() - t0:.1f}s (cache now 1000/1000)")
        del vae, text_encoder, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        volume.commit()
    else:
        log("Phase 0 done: cache already complete (1000/1000), skipped")

    # text_ids are identical for every sample (L=512) — compute once.
    dummy_pe = torch.zeros(1, 512, 7680)
    text_ids = Flux2KleinInpaintPipeline._prepare_text_ids(dummy_pe).cuda()

    # ---------- Phase 1: train ----------
    log(f"Phase 1: train {max_steps} steps on {n_train} triples "
        f"(batch 1 + accum 4, LR 1e-4 cosine + {warmup_steps} warmup, "
        f"EMA 0.99, masked-region-only loss)")
    torch.cuda.reset_peak_memory_stats()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        BASE_MODEL, subfolder="scheduler")
    sched_sigmas = scheduler.sigmas.to("cuda", torch.float32)
    sched_steps = scheduler.timesteps.to("cuda")

    def get_sigma(timestep):
        idx = (sched_steps == timestep).nonzero().flatten()
        assert len(idx) == 1, f"timestep {timestep} not in schedule"
        return sched_sigmas[idx[0]]

    transformer = Flux2Transformer2DModel.from_pretrained(
        BASE_MODEL, subfolder="transformer", torch_dtype=torch.bfloat16
    ).to("cuda")
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()
    transformer.add_adapter(LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    if resume_step > 0:
        # Resume: load the diffusers-format EMA checkpoint back into the
        # PEFT model — using the EXACT recipe from the diffusers klein
        # dreambooth example (its load_model_hook). Do NOT hand-roll the
        # key mapping: convert_unet_state_dict_to_peft knows the format.
        from diffusers.utils import convert_unet_state_dict_to_peft
        from peft import set_peft_model_state_dict
        ck_dir = (f"/data/output/designb/{RUN_NAME}/checkpoint-"
                  f"{resume_step}")
        log(f"resume: loading checkpoint {resume_step} from {ck_dir}")
        lora_sd = Flux2KleinPipeline.lora_state_dict(ck_dir)
        tsd = {k.replace("transformer.", ""): v
               for k, v in lora_sd.items() if k.startswith("transformer.")}
        tsd = convert_unet_state_dict_to_peft(tsd)
        incompat = set_peft_model_state_dict(
            transformer, tsd, adapter_name="default")
        unexpected = getattr(incompat, "unexpected_keys", None) or []
        log(f"resume: adapter loaded from checkpoint {resume_step} "
            f"({len(tsd)} tensors, unexpected: "
            f"{list(unexpected)[:5] if unexpected else []})")
        assert not unexpected, \
            ("resume adapter did not load cleanly — unexpected keys: "
             f"{list(unexpected)[:5]}")
        summary["resumed_from_step"] = resume_step
    try:
        transformer.enable_input_require_grads()
    except Exception as e:
        # The step-0 grad-norm assert below is the real guard; if grads do
        # not flow the run aborts there with a clear message.
        log(f"note: enable_input_require_grads unavailable ({e})")
    transformer.train()
    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    log(f"LoRA trainable params: "
        f"{sum(p.numel() for p in lora_params) / 1e6:.1f}M "
        f"({len(lora_params)} tensors)")
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(lora_params, lr=1e-4,
                                     betas=(0.9, 0.999), weight_decay=0.0)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if resume_step > 0:
        # Fast-forward the cosine schedule to the resume point (the
        # LambdaLR counter starts at 0; step() it to resume_step).
        for _ in range(resume_step):
            lr_sched.step()
        log(f"resume: LR schedule fast-forwarded to step {resume_step} "
            f"(lr {lr_sched.get_last_lr()[0]:.2e})")

    # EMA shadow (fp32) over LoRA params.
    ema = {n: p.detach().to("cpu", torch.float32)
           for n, p in transformer.named_parameters() if p.requires_grad}

    def ema_update():
        with torch.no_grad():
            for n, p in transformer.named_parameters():
                if p.requires_grad:
                    ema[n].mul_(0.99).add_(p.detach().to("cpu", torch.float32),
                                            alpha=0.01)

    def save_adapter(directory, use_ema):
        os.makedirs(directory, exist_ok=True)
        if use_ema:
            backup = {}
            with torch.no_grad():
                for n, p in transformer.named_parameters():
                    if p.requires_grad:
                        backup[n] = p.detach().clone()
                        p.copy_(ema[n].to(p.device, p.dtype))
        sd = get_peft_model_state_dict(transformer)
        Flux2KleinPipeline.save_lora_weights(
            directory, transformer_lora_layers=sd)
        if use_ema:
            with torch.no_grad():
                for n, p in transformer.named_parameters():
                    if p.requires_grad:
                        p.copy_(backup[n])
        saved = glob.glob(os.path.join(directory, "*.safetensors"))
        assert saved, f"no .safetensors saved in {directory}"
        return saved[0]

    rng = random.Random(1234 + resume_step)
    order = [t["file"].rsplit(".", 1)[0] for t in train_triples]
    rng.shuffle(order)
    losses, grad_norms = [], []
    guard_tripped = None
    t_train0 = time.time()
    step = resume_step
    micro = 0
    optimizer.zero_grad()
    while step < max_steps:
        stem = order[micro % len(order)]
        if micro % len(order) == 0 and micro > 0:
            rng.shuffle(order)
        d = torch.load(cache_path(stem), map_location="cpu", weights_only=True)
        x0 = d["x0"].cuda()            # (1, seq, 128) bf16
        mask_p = d["mask"].cuda()      # (1, seq, 1) fp32
        pe = d["prompt"].cuda()        # (1, 512, 7680) bf16
        seq = x0.shape[1]
        h16, w16 = d["h"] // 16, d["w"] // 16
        # patchified-space views for ids + target
        x0_pf = x0.reshape(1, h16, w16, 128).permute(0, 3, 1, 2)
        latent_ids = Flux2KleinInpaintPipeline._prepare_latent_ids(
            x0_pf).cuda()
        cond_ids = Flux2KleinInpaintPipeline._prepare_image_ids(
            [x0_pf], 1).cuda()
        img_ids = torch.cat([latent_ids, cond_ids], dim=1)
        # flow-matching timestep (uniform) + noise blended ONLY in the hole
        u = torch.rand(1).item()
        idx = int(u * scheduler.config.num_train_timesteps)
        t = sched_steps[idx]
        sigma = get_sigma(t)
        noise = torch.randn_like(x0_pf)
        noisy_pf = (1.0 - sigma) * x0_pf + sigma * noise
        mask4 = mask_p.reshape(1, 1, h16, w16)
        noisy_pf = (1.0 - mask4) * x0_pf + mask4 * noisy_pf
        # dtype: fp32 sigma/mask promote the blend to fp32 — the bf16
        # transformer needs bf16 inputs (the pipeline casts timestep to
        # latents.dtype for the same reason).
        noisy_pf = noisy_pf.to(torch.bfloat16)
        noisy = Flux2KleinInpaintPipeline._pack_latents(noisy_pf)
        cond = x0  # condition = FULL clean latents (pipeline-verified)
        model_input = torch.cat([noisy, cond], dim=1)  # (1, 2*seq, 128)
        guidance = None
        if getattr(transformer.config, "guidance_embeds", False):
            guidance = torch.tensor([1.0], device="cuda",
                                    dtype=torch.bfloat16)
        model_pred = transformer(
            hidden_states=model_input,
            timestep=(t.float() / 1000.0).to(torch.bfloat16).unsqueeze(0),
            guidance=guidance,
            encoder_hidden_states=pe,
            txt_ids=text_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        model_pred = model_pred[:, :seq]  # noisy portion only
        target = Flux2KleinInpaintPipeline._pack_latents(noise - x0_pf)
        sq = (model_pred.float() - target.float()) ** 2
        denom = mask_p.sum() * 128.0
        lv = float(((sq * mask_p).sum() / denom).item())
        if math.isnan(lv) or math.isinf(lv):
            # Guard BEFORE backward/step: never step on a NaN loss.
            guard_tripped = f"loss {lv} at step {step} (micro {micro})"
            log(f"GUARD: {guard_tripped}")
            losses.append((time.time(), step, lv))
            break
        loss = (sq * mask_p).sum() / denom / 4.0  # /4 = grad-accum
        loss.backward()
        micro += 1
        if micro % 4 == 0:
            # grad clip + step
            gn = torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            grad_norms.append(float(gn))
            if step == resume_step:
                # PEFT + grad-checkpointing silent-failure guard (first
                # optimizer step of THIS run — fresh or resumed).
                if not (gn > 0) or math.isnan(float(gn)):
                    guard_tripped = (f"LoRA grad norm {gn} after step {step} — "
                                     "gradients are not flowing to the adapter")
                    log(f"GUARD: {guard_tripped}")
                    break
                log(f"grad check step {step}: LoRA grad norm {float(gn):.4f} "
                    f"(>0 — gradients flow)")
            optimizer.step()
            lr_sched.step()
            optimizer.zero_grad()
            ema_update()
            step += 1
            if step % 10 == 0 or step == 1:
                log(f"step {step}/{max_steps} loss {loss.item() * 4:.4f} "
                    f"grad {float(gn):.3f} lr {lr_sched.get_last_lr()[0]:.2e} "
                    f"({(time.time() - t_train0) / step:.2f}s/step)")
            if not is_smoke and step % 250 == 0:
                ck = os.path.join(out_dir, RUN_NAME,
                                  f"checkpoint-{step}")
                save_adapter(ck, use_ema=True)
                log(f"checkpoint saved: {ck} (EMA)")
                volume.commit()
        losses.append((time.time(), step, lv))
    t_train1 = time.time()
    summary["train_wall_s"] = round(t_train1 - t_train0, 1)
    summary["steps_done"] = step
    summary["peak_vram_gb_train"] = round(
        torch.cuda.max_memory_allocated(0) / 1e9, 2)
    summary["peak_vram_gb_nvidia_smi"] = round(peak_vram_mb["v"] / 1024, 2)
    summary["loss_guard_tripped"] = guard_tripped
    if losses:
        vals = [v for _, _, v in losses]
        summary["loss_first"] = vals[0]
        summary["loss_last"] = vals[-1]
        summary["loss_min"] = min(vals)
        summary["loss_max"] = max(vals)
        ema_l = []
        e = vals[0]
        for v in vals:
            e = 0.9 * e + 0.1 * v
            ema_l.append(round(e, 4))
        summary["loss_ema_first"] = ema_l[0]
        summary["loss_ema_last"] = ema_l[-1]
        summary["loss_first100_mean"] = round(
            sum(vals[:100]) / len(vals[:100]), 4)
        summary["loss_last100_mean"] = round(
            sum(vals[-100:]) / len(vals[-100:]), 4)
        summary["sec_per_opt_step"] = round(
            (t_train1 - t_train0) / max(step, 1), 3)
    summary["grad_norm_first"] = grad_norms[0] if grad_norms else None
    summary["grad_norm_mean"] = round(
        sum(grad_norms) / len(grad_norms), 4) if grad_norms else None
    log(f"training done: {step}/{max_steps} steps, "
        f"wall {summary['train_wall_s']}s, peak VRAM "
        f"{summary['peak_vram_gb_train']}GB, guard={guard_tripped}")

    # Save adapters (raw + EMA). Smoke tests the RAW adapter (EMA is young
    # after 50 steps); full run's official adapter is the EMA one.
    adapter_dir = os.path.join(out_dir, RUN_NAME)
    raw_path = save_adapter(adapter_dir + "_raw", use_ema=False)
    ema_path = save_adapter(adapter_dir, use_ema=True)
    summary["adapter_raw"] = raw_path
    summary["adapter_raw_bytes"] = os.path.getsize(raw_path)
    summary["adapter_ema"] = ema_path
    summary["adapter_ema_bytes"] = os.path.getsize(ema_path)
    log(f"adapters saved: raw {summary['adapter_raw_bytes'] / 1e6:.1f} MB, "
        f"EMA {summary['adapter_ema_bytes'] / 1e6:.1f} MB")
    volume.commit()

    if guard_tripped or step < max_steps:
        summary["status"] = "train_failed"
        with open(os.path.join(out_dir, "designb_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        volume.commit()
        return summary

    # ---------- Phase 2: eval (same container) ----------
    log("Phase 2: eval — load distilled inpaint pipeline")
    del transformer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    eval_dir = os.path.join(out_dir, "eval" if not is_smoke else "eval_smoke")
    os.makedirs(eval_dir, exist_ok=True)
    return eval_phase(
        summary, eval_dir, log_path, is_smoke,
        raw_path if is_smoke else ema_path, out_dir)


def eval_phase(summary, eval_dir, log_path, is_smoke, adapter_path, out_dir):
    """Eval runs INSIDE the training container (same Modal function).

    Smoke: single 05 detail-mask fill, base vs LoRA, seed 0 — check (3).
    Full: 05 multi-seed (detail + plain masks x seeds 0-4), 10 eye cases
    (object-free retest prompts), 50 synth LPIPS+PSNR. Eye test decides.
    """
    import gc
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageFilter

    from diffusers import Flux2KleinInpaintPipeline

    def log(msg):
        _log(log_path, msg)

    MARGIN, WORK_LONG_SIDE = 96, 512

    def working_crop(image, hole):
        H, W = hole.shape
        hys, hxs = np.where(hole)
        cx0 = max(int(hxs.min()) - MARGIN, 0)
        cy0 = max(int(hys.min()) - MARGIN, 0)
        cx1 = min(int(hxs.max()) + 1 + MARGIN, W)
        cy1 = min(int(hys.max()) + 1 + MARGIN, H)
        cw, ch = cx1 - cx0, cy1 - cy0
        scale = WORK_LONG_SIDE / max(cw, ch)
        ww = max(int(round(cw * scale / 16)) * 16, 16)
        hh = max(int(round(ch * scale / 16)) * 16, 16)
        crop_img = Image.fromarray(image[cy0:cy1, cx0:cx1]).resize(
            (ww, hh), Image.LANCZOS)
        crop_hole = Image.fromarray(
            (hole[cy0:cy1, cx0:cx1].astype(np.uint8) * 255), "L"
        ).resize((ww, hh), Image.LANCZOS)
        crop_hole_bin = np.array(crop_hole) > 127
        mask_soft = Image.fromarray(
            (crop_hole_bin.astype(np.uint8) * 255), "L"
        ).filter(ImageFilter.GaussianBlur(6))
        return crop_img, mask_soft, (cx0, cy0, cx1, cy1), (cw, ch)

    def composite(image, hole, result_img, bbox, crop_size):
        cx0, cy0, cx1, cy1 = bbox
        cw, ch = crop_size
        up = np.array(
            result_img.convert("RGB").resize((cw, ch), Image.LANCZOS)
        ).astype(np.float32)
        alpha = cv2.GaussianBlur(
            hole[cy0:cy1, cx0:cx1].astype(np.float32), (0, 0), 8)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        base = image[cy0:cy1, cx0:cx1].astype(np.float32)
        filled = image.copy()
        filled[cy0:cy1, cx0:cx1] = np.round(
            base * (1 - alpha) + up * alpha).astype(np.uint8)
        assert filled.shape == image.shape
        return filled

    def run_fill(pipe, image, hole, prompt, tag, seed=0):
        crop_img, mask_soft, bbox, crop_size = working_crop(image, hole)
        t0 = time.time()
        result = pipe(
            prompt=prompt, image=crop_img, mask_image=mask_soft,
            num_inference_steps=4, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        dt = time.time() - t0
        filled = composite(image, hole, result, bbox, crop_size)
        log(f"fill {tag} (seed {seed}): {dt:.1f}s")
        return filled, dt

    def load_case(img_path, mask_path):
        image = np.array(Image.open(img_path).convert("RGB"))
        hole = np.array(Image.open(mask_path).convert("L")) > 127
        return image, hole

    def hole_stats(filled, orig, hole):
        d = np.abs(filled.astype(np.float32) - orig.astype(np.float32))
        return {
            "hole_mean_intensity": round(float(filled[hole].mean()), 2),
            "orig_hole_mean_intensity": round(float(orig[hole].mean()), 2),
            "mean_abs_diff_vs_orig_in_hole": round(float(d[hole].mean()), 3),
            "mean_abs_diff_vs_orig_out_hole": round(float(d[~hole].mean()), 3),
        }

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        DISTILLED_MODEL, torch_dtype=torch.bfloat16)
    offload = "none (full GPU)"
    try:
        pipe.to("cuda")
        _probe = pipe(
            prompt="a photo", image=Image.new("RGB", (256, 256)),
            mask_image=Image.new("L", (256, 256), 255),
            num_inference_steps=1, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(0),
        ).images[0]
        del _probe
        torch.cuda.empty_cache()
        log("full-GPU fill path OK (probe fill succeeded)")
    except Exception as e:
        log(f"full-GPU fill failed ({e}) — falling back to sequential offload")
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        pipe = Flux2KleinInpaintPipeline.from_pretrained(
            DISTILLED_MODEL, torch_dtype=torch.bfloat16)
        try:
            pipe.enable_sequential_cpu_offload()
            offload = "sequential"
        except Exception as e2:
            log(f"sequential offload unavailable ({e2}) — model offload")
            pipe.enable_model_cpu_offload()
            offload = "model"
    for _opt in ("enable_vae_slicing", "enable_vae_tiling",
                 "enable_attention_slicing"):
        try:
            getattr(pipe, _opt)()
        except Exception as e:
            log(f"note: {_opt} unavailable ({e})")
    log(f"distilled inpaint pipeline loaded in {time.time() - t0:.1f}s "
        f"({offload})")

    eval_results = {"offload": offload,
                    "pipeline_load_s": round(time.time() - t0, 1)}
    with open("/data/eval_manifest.json") as f:
        eval_manifest = json.load(f)

    # --- 05 case (detail mask; smoke: check 3 / full: multi-seed) ---
    img05, hole05_detail = load_case("/data/test_case_full/image.jpg",
                                     "/data/test_case_full/mask_detail.png")
    img05p, hole05_plain = load_case("/data/test_case_full/image.jpg",
                                     "/data/test_case_full/mask_plain.png")
    log(f"05 image {img05.shape[1]}x{img05.shape[0]}, detail hole "
        f"{int(hole05_detail.sum())} px, plain hole "
        f"{int(hole05_plain.sum())} px")
    masks05 = [("detail", hole05_detail)] if is_smoke else [
        ("detail", hole05_detail), ("plain", hole05_plain)]
    seeds05 = [0] if is_smoke else [0, 1, 2, 3, 4]
    rows05 = []
    t0 = time.time()
    pipe.load_lora_weights(adapter_path)
    log(f"adapter loaded onto distilled inpaint pipeline in "
        f"{time.time() - t0:.1f}s")
    for mname, hole05 in masks05:
        for seed in seeds05:
            pipe.unload_lora_weights()
            filled_base, t_b = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                        f"05_{mname}_base", seed)
            pipe.load_lora_weights(adapter_path)
            filled_lora, t_l = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                        f"05_{mname}_lora", seed)
            d = np.abs(filled_base.astype(np.float32)
                       - filled_lora.astype(np.float32))
            row = {"mask": mname, "seed": seed,
                   "hole_px": int(hole05.sum()),
                   "base_vs_lora_mean_abs_diff_in_hole":
                       round(float(d[hole05].mean()), 3),
                   "base": hole_stats(filled_base, img05, hole05),
                   "lora": hole_stats(filled_lora, img05, hole05),
                   "fill_base_s": round(t_b, 1),
                   "fill_lora_s": round(t_l, 1)}
            rows05.append(row)
            Image.fromarray(np.concatenate(
                [img05, filled_base, filled_lora], axis=1)).save(
                os.path.join(eval_dir, f"05_{mname}_seed{seed}_compare.png"))
            hys, hxs = np.where(hole05)
            x0, y0 = max(int(hxs.min()) - 40, 0), max(int(hys.min()) - 40, 0)
            x1, y1 = min(int(hxs.max()) + 41, img05.shape[1]), min(
                int(hys.max()) + 41, img05.shape[0])
            Image.fromarray(np.concatenate(
                [c[y0:y1, x0:x1] for c in
                 (img05, filled_base, filled_lora)], axis=1)).save(
                os.path.join(eval_dir, f"05_{mname}_seed{seed}_crop.png"))
            log(f"05 {mname} seed {seed}: base-vs-LoRA |d| in hole "
                f"{row['base_vs_lora_mean_abs_diff_in_hole']}, hole mean "
                f"base {row['base']['hole_mean_intensity']} vs LoRA "
                f"{row['lora']['hole_mean_intensity']} "
                f"(orig {row['base']['orig_hole_mean_intensity']})")
    eval_results["case_05"] = rows05
    # Intermediate commit so a mid-eval cancellation keeps the 05 results.
    with open(os.path.join(eval_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)
    volume.commit()
    log("05 eval committed to volume")

    if is_smoke:
        # Check (3): the adapter must CHANGE the hole vs base.
        d05 = rows05[0]["base_vs_lora_mean_abs_diff_in_hole"]
        summary["smoke_check3_base_vs_lora_mean_abs_diff"] = d05
        summary["smoke_check3_pass"] = bool(d05 > 0.5)
        log(f"SMOKE CHECK 3: base-vs-LoRA |d| in hole = {d05} "
            f"(gate > 0.5): {'PASS' if d05 > 0.5 else 'FAIL'}")

    if not is_smoke:
        # --- 10 eye cases (object-free prompts) ---
        with open("/data/retest_prompts.json") as f:
            retest_prompts = json.load(f)
        log("eval: 10 held-out eye cases (object-free prompts)")
        eye_rows = []
        for case in eval_manifest["eval_eye"]:
            name = case["name"]
            prompt = retest_prompts[name]["prompt"]
            image, hole = load_case(f"/data/eval_eye/{name}.jpg",
                                    f"/data/eval_eye/{name}_mask.png")
            pipe.unload_lora_weights()
            filled_base, t_b = run_fill(pipe, image, hole, prompt,
                                        f"{name}_base")
            pipe.load_lora_weights(adapter_path)
            filled_lora, t_l = run_fill(pipe, image, hole, prompt,
                                        f"{name}_lora")
            d = np.abs(filled_base.astype(np.float32)
                       - filled_lora.astype(np.float32))
            eye_rows.append({
                "name": name, "mask_frac": case["mask_frac"],
                "base_vs_lora_mean_abs_diff_in_hole":
                    round(float(d[hole].mean()), 3),
                "base": hole_stats(filled_base, image, hole),
                "lora": hole_stats(filled_lora, image, hole),
                "fill_base_s": round(t_b, 1), "fill_lora_s": round(t_l, 1)})
            Image.fromarray(np.concatenate(
                [image, filled_base, filled_lora], axis=1)).save(
                os.path.join(eval_dir, f"{name}_compare.png"))
        eval_results["eye"] = eye_rows
        log("saved 10 eye-case compares")
        with open(os.path.join(eval_dir, "eval_results.json"), "w") as f:
            json.dump(eval_results, f, indent=2)
        volume.commit()
        log("eye eval committed to volume")

        # --- 50 synthetic cases: LPIPS + PSNR ---
        log("eval: 50 synthetic cases (LPIPS + PSNR)")
        import lpips
        loss_fn = lpips.LPIPS(net="alex").cuda().eval()
        for p in loss_fn.parameters():
            p.requires_grad = False

        def to_lpips_tensor(arr):
            t = torch.from_numpy(arr.astype(np.float32) / 127.5 - 1.0)
            return t.permute(2, 0, 1).unsqueeze(0).cuda()

        def psnr(a, b):
            mse = float(np.mean(
                (a.astype(np.float64) - b.astype(np.float64)) ** 2))
            return float("inf") if mse == 0 else 10 * math.log10(
                255.0 ** 2 / mse)

        synth_rows = []
        for case in eval_manifest["eval_synth"]:
            name = case["name"]
            image, hole = load_case(f"/data/eval_synth/{name}.jpg",
                                    f"/data/eval_synth/{name}_mask.png")
            pipe.unload_lora_weights()
            filled_base, _ = run_fill(pipe, image, hole, case["prompt"],
                                      f"{name}_base")
            pipe.load_lora_weights(adapter_path)
            filled_lora, _ = run_fill(pipe, image, hole, case["prompt"],
                                      f"{name}_lora")
            with torch.no_grad():
                lp_base = float(loss_fn(to_lpips_tensor(filled_base),
                                        to_lpips_tensor(image)).item())
                lp_lora = float(loss_fn(to_lpips_tensor(filled_lora),
                                        to_lpips_tensor(image)).item())
            synth_rows.append({
                "name": name, "mask_type": case["mask_type"],
                "mask_frac": case["mask_frac"],
                "lpips_base": round(lp_base, 4),
                "lpips_lora": round(lp_lora, 4),
                "psnr_base": round(psnr(filled_base, image), 2),
                "psnr_lora": round(psnr(filled_lora, image), 2)})
            if len(synth_rows) % 10 == 0:
                log(f"synth {len(synth_rows)}/50 done")
        eval_results["synth"] = synth_rows
        n = len(synth_rows)
        eval_results["synth_mean"] = {
            "lpips_base": round(
                sum(r["lpips_base"] for r in synth_rows) / n, 4),
            "lpips_lora": round(
                sum(r["lpips_lora"] for r in synth_rows) / n, 4),
            "psnr_base": round(
                sum(r["psnr_base"] for r in synth_rows) / n, 2),
            "psnr_lora": round(
                sum(r["psnr_lora"] for r in synth_rows) / n, 2),
        }
        log(f"synth means: LPIPS base "
            f"{eval_results['synth_mean']['lpips_base']} vs LoRA "
            f"{eval_results['synth_mean']['lpips_lora']}; PSNR base "
            f"{eval_results['synth_mean']['psnr_base']} vs LoRA "
            f"{eval_results['synth_mean']['psnr_lora']}")
    eval_results["peak_vram_gb_eval"] = round(
        torch.cuda.max_memory_allocated(0) / 1e9, 2)

    summary["eval"] = eval_results
    summary["status"] = "ok"
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    with open(os.path.join(eval_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)
    with open(os.path.join(out_dir, "designb_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    volume.commit()
    log("volume committed; run complete")
    return summary


@app.local_entrypoint()
def main(mode: str = "smoke", resume_step: int = 0):
    result = run_designb.remote(mode, resume_step)
    print(json.dumps(result, indent=2))
