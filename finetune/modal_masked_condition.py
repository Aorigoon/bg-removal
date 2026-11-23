"""Masked-condition eval (hypothesis c) — inference-side fix for repainting.

NO training. One function, one container (Modal profile modal-second, L4).

Why: Design B full run (2,000 steps, 23 Nov) is a SPLIT verdict — synth
LPIPS 0.0451 -> 0.0264 and PSNR 31.87 -> 36.07 (real hole-filling win), but
the 05 bag case did NOT improve (base removed 2/10, LoRA 1/10 across 5
seeds x 2 masks). Mechanism, VERIFIED from the diffusers source (main
branch AND the exact pinned commit c9438378 used by this image —
key lines identical, only line numbers shift by 4):
  * Flux2KleinInpaintPipeline NEVER blacks out the hole in the input
    image (grep for masked_image / "(1 - mask" = 0 hits).
  * prepare_latents VAE-encodes the FULL image; latents start as
    scale_noise(full_image_latents, t, noise).
  * ref_images = [image_latents_encoded] — the condition IS the full
    image latents (bag visible).
  * Each step: latents = (1 - init_mask) * init_latents_proper
    + init_mask * latents, with init_latents_proper = full-image latents.
  So the model sees the bag in the condition AND in the starting latents
  and must remove it on the prompt alone. It usually repaints instead.

Hypothesis (c): pass a BLACKED-OUT image (hole -> black) as the pipeline
`image` input. Then the condition has no bag to copy, and the starting
latents inside the hole are black + noise instead of bag + noise.
Outside the mask nothing changes: the blacked-out image is pixel-identical
to the original outside the hole, so the gating anchor outside is the same.
Caveat (measured, not blocking): the VAE receptive field means latents
just outside the hole boundary shift slightly; the composite blends the
pipeline output over the ORIGINAL image outside the hole (feather sigma=8),
so the final image outside the hole is exactly the original — the
outside-hole mean|delta| metric checks this per fill.

This run (control + intervention, same seeds, same container):
  1. 05 deciding case, detail mask (15,912 px) + plain mask (12,200 px),
     seeds 0-4, FOUR fills each: base-full (control), LoRA-full (control),
     base-masked, LoRA-masked.
  2. 10 eye cases (object-free prompts from retest_prompts.json), seed 0,
     same four fills each.
  3. Metrics per case: mean|orig-fill| inside the hole for all four fills,
     mean|base_full - base_masked| inside the hole (the intervention's
     effect size), mean|orig-fill| OUTSIDE the hole for all four fills
     (composite / boundary-damage check), hole px, fill times.

Outputs -> volume /data/output/masked_condition/ (downloaded locally to
finetune/diffusion-design-b/eval-masked-condition/): per 05 mask+seed a
5-panel compare (orig | base_full | lora_full | base_masked | lora_masked)
+ crop; per eye case a 5-panel compare; eval_results_masked_condition.json.

Adapter: /data/output/designb/bgfill_klein4b_designb_v1/pytorch_lora_weights.safetensors
(Design B EMA final). Base: black-forest-labs/FLUX.2-klein-4B (distilled
inpaint pipeline, from the volume HF cache).

Run from ~/workspace/bg-removal-agentic/finetune:
  modal --profile modal-second run modal_masked_condition.py
"""

import json
import modal

AI_TOOLKIT_PIN = "73c84b091dd0f5647fc6a4b59122a2efc1c8147b"
VOLUME_NAME = "bgremoval-diffusion"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Same image def as modal_retest.py (already built/cached) — eval needs the
# same torch/diffusers stack; ai-toolkit is unused here but harmless.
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
    .run_commands(
        "git clone https://github.com/ostris/ai-toolkit.git /root/ai-toolkit",
        f"cd /root/ai-toolkit && git checkout {AI_TOOLKIT_PIN} "
        f"&& git log -1 --format='%H %ci %s'",
    )
    .env(
        {
            "HF_HOME": "/data/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "DISABLE_TELEMETRY": "YES",
        }
    )
    .add_local_file("config_full.yaml", "/root/ai-toolkit/config_full.yaml")
)

app = modal.App("bgremoval-masked-condition", image=image, volumes={"/data": volume})

# Same 05 prompt as the full run / smoke / Colab / retest — describes the
# WHOLE scene, object-free.
FILL_PROMPT_05 = (
    "Photorealistic street photo of a blonde businesswoman seen from behind, "
    "walking away down a shopping street in York past dark shopfronts. She wears "
    "a navy blue suit. Her left arm is bent naturally at her side, hand relaxed "
    "and empty at hip height, the navy jacket sleeve falling smoothly to the "
    "wrist. Natural daylight, matching the original photo's lighting, colours and grain."
)

ADAPTER_PATH = "/data/output/designb/bgfill_klein4b_designb_v1/pytorch_lora_weights.safetensors"


@app.function(gpu="L4", timeout=3600, volumes={"/data": volume})
def run_masked_condition():
    import gc
    import os
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageFilter

    out_dir = "/data/output/masked_condition"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "masked_condition_run.log")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as lf:
            lf.write(line + "\n")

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
        return crop_img, mask_soft, crop_hole_bin, (cx0, cy0, cx1, cy1), (cw, ch)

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

    def run_fill(pipe, image, hole, prompt, tag, seed=0, masked_input=False):
        crop_img, mask_soft, crop_hole_bin, bbox, crop_size = working_crop(
            image, hole)
        pipe_image = crop_img
        if masked_input:
            arr = np.array(crop_img).copy()
            arr[crop_hole_bin] = 0
            pipe_image = Image.fromarray(arr)
        t0 = time.time()
        result = pipe(
            prompt=prompt, image=pipe_image, mask_image=mask_soft,
            num_inference_steps=4, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0]
        dt = time.time() - t0
        filled = composite(image, hole, result, bbox, crop_size)
        log(f"fill {tag}: {dt:.1f}s")
        return filled, dt

    def load_case(img_path, mask_path):
        image = np.array(Image.open(img_path).convert("RGB"))
        hole = np.array(Image.open(mask_path).convert("L")) > 127
        return image, hole

    def mean_abs_diff(a, b, mask):
        d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
        return round(float(d[mask].mean()), 3) if mask.any() else 0.0

    def crop_panels(panels, hole, margin=40):
        hys, hxs = np.where(hole)
        x0 = max(int(hxs.min()) - margin, 0)
        y0 = max(int(hys.min()) - margin, 0)
        x1 = min(int(hxs.max()) + margin + 1, panels[0].shape[1])
        y1 = min(int(hys.max()) + margin + 1, panels[0].shape[0])
        return np.concatenate([p[y0:y1, x0:x1] for p in panels], axis=1)

    # ---------- Load the distilled inpaint pipeline (same as retest) ----------
    from diffusers import Flux2KleinInpaintPipeline

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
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
            "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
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
    log(f"pipeline loaded in {time.time() - t0:.1f}s ({offload})")

    results = {"offload": offload, "adapter": ADAPTER_PATH,
               "hypothesis": "c: blacked-out pipeline input (masked condition)"}

    # ---------- 1. 05 deciding case, both masks, seeds 0-4 ----------
    img05 = np.array(Image.open("/data/test_case_full/image.jpg").convert("RGB"))
    log(f"05 image {img05.shape[1]}x{img05.shape[0]}")
    case_05 = []
    for mask_name, mask_path in (("detail", "/data/test_case_full/mask_detail.png"),
                                 ("plain", "/data/test_case_full/mask_plain.png")):
        hole05 = np.array(Image.open(mask_path).convert("L")) > 127
        log(f"05 {mask_name} mask hole {int(hole05.sum())} px "
            f"({hole05.mean() * 100:.2f}%)")
        for seed in range(5):
            # --- base, no LoRA ---
            pipe.unload_lora_weights()
            filled_bf, t_bf = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                       f"05_{mask_name}_s{seed}_base_full",
                                       seed=seed, masked_input=False)
            filled_bm, t_bm = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                       f"05_{mask_name}_s{seed}_base_masked",
                                       seed=seed, masked_input=True)
            # --- Design B LoRA ---
            t0 = time.time()
            pipe.load_lora_weights(ADAPTER_PATH)
            log(f"adapter loaded in {time.time() - t0:.1f}s")
            filled_lf, t_lf = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                       f"05_{mask_name}_s{seed}_lora_full",
                                       seed=seed, masked_input=False)
            filled_lm, t_lm = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                       f"05_{mask_name}_s{seed}_lora_masked",
                                       seed=seed, masked_input=True)
            panels = [img05, filled_bf, filled_lf, filled_bm, filled_lm]
            Image.fromarray(np.concatenate(panels, axis=1)).save(
                os.path.join(out_dir, f"05_{mask_name}_seed{seed}_compare.png"))
            Image.fromarray(crop_panels(panels, hole05)).save(
                os.path.join(out_dir, f"05_{mask_name}_seed{seed}_crop.png"))
            row = {
                "mask": mask_name,
                "seed": seed,
                "hole_px": int(hole05.sum()),
                "fill_s": {"base_full": round(t_bf, 1),
                           "base_masked": round(t_bm, 1),
                           "lora_full": round(t_lf, 1),
                           "lora_masked": round(t_lm, 1)},
                "mean_abs_diff_inside_hole": {
                    "orig_vs_base_full": mean_abs_diff(img05, filled_bf, hole05),
                    "orig_vs_lora_full": mean_abs_diff(img05, filled_lf, hole05),
                    "orig_vs_base_masked": mean_abs_diff(img05, filled_bm, hole05),
                    "orig_vs_lora_masked": mean_abs_diff(img05, filled_lm, hole05),
                    "base_full_vs_base_masked": mean_abs_diff(filled_bf, filled_bm, hole05),
                    "lora_full_vs_lora_masked": mean_abs_diff(filled_lf, filled_lm, hole05),
                },
                "mean_abs_diff_outside_hole": {
                    "orig_vs_base_full": mean_abs_diff(img05, filled_bf, ~hole05),
                    "orig_vs_lora_full": mean_abs_diff(img05, filled_lf, ~hole05),
                    "orig_vs_base_masked": mean_abs_diff(img05, filled_bm, ~hole05),
                    "orig_vs_lora_masked": mean_abs_diff(img05, filled_lm, ~hole05),
                },
            }
            case_05.append(row)
            log(f"05 {mask_name} seed {seed}: inside orig-vs-base_full "
                f"{row['mean_abs_diff_inside_hole']['orig_vs_base_full']} "
                f"orig-vs-base_masked "
                f"{row['mean_abs_diff_inside_hole']['orig_vs_base_masked']} "
                f"orig-vs-lora_masked "
                f"{row['mean_abs_diff_inside_hole']['orig_vs_lora_masked']} "
                f"outside base_masked "
                f"{row['mean_abs_diff_outside_hole']['orig_vs_base_masked']}")
    results["case_05"] = case_05
    volume.commit()
    log("volume committed after 05 section")

    # ---------- 2. 10 eye cases, object-free prompts, seed 0 ----------
    log("eye cases with object-free prompts (seed 0)")
    with open("/data/retest_prompts.json") as f:
        prompts = json.load(f)
    eye_rows = []
    for name, entry in prompts.items():
        image, hole = load_case(f"/data/eval_eye/{name}.jpg",
                                f"/data/eval_eye/{name}_mask.png")
        pipe.unload_lora_weights()
        filled_bf, t_bf = run_fill(pipe, image, hole, entry["prompt"],
                                   f"{name}_base_full",
                                   seed=0, masked_input=False)
        filled_bm, t_bm = run_fill(pipe, image, hole, entry["prompt"],
                                   f"{name}_base_masked",
                                   seed=0, masked_input=True)
        pipe.load_lora_weights(ADAPTER_PATH)
        filled_lf, t_lf = run_fill(pipe, image, hole, entry["prompt"],
                                   f"{name}_lora_full",
                                   seed=0, masked_input=False)
        filled_lm, t_lm = run_fill(pipe, image, hole, entry["prompt"],
                                   f"{name}_lora_masked",
                                   seed=0, masked_input=True)
        panels = [image, filled_bf, filled_lf, filled_bm, filled_lm]
        Image.fromarray(np.concatenate(panels, axis=1)).save(
            os.path.join(out_dir, f"{name}_compare.png"))
        eye_rows.append({
            "name": name,
            "mask_frac": round(float(hole.mean()), 4),
            "fill_s": {"base_full": round(t_bf, 1),
                       "base_masked": round(t_bm, 1),
                       "lora_full": round(t_lf, 1),
                       "lora_masked": round(t_lm, 1)},
            "mean_abs_diff_inside_hole": {
                "orig_vs_base_full": mean_abs_diff(image, filled_bf, hole),
                "orig_vs_lora_full": mean_abs_diff(image, filled_lf, hole),
                "orig_vs_base_masked": mean_abs_diff(image, filled_bm, hole),
                "orig_vs_lora_masked": mean_abs_diff(image, filled_lm, hole),
                "base_full_vs_base_masked": mean_abs_diff(filled_bf, filled_bm, hole),
                "lora_full_vs_lora_masked": mean_abs_diff(filled_lf, filled_lm, hole),
            },
            "mean_abs_diff_outside_hole": {
                "orig_vs_base_full": mean_abs_diff(image, filled_bf, ~hole),
                "orig_vs_lora_full": mean_abs_diff(image, filled_lf, ~hole),
                "orig_vs_base_masked": mean_abs_diff(image, filled_bm, ~hole),
                "orig_vs_lora_masked": mean_abs_diff(image, filled_lm, ~hole),
            },
        })
        log(f"eye {name} done (base_full_vs_base_masked inside hole "
            f"{eye_rows[-1]['mean_abs_diff_inside_hole']['base_full_vs_base_masked']})")
    results["eye"] = eye_rows
    volume.commit()
    log("volume committed after eye section")

    results["peak_vram_gb_eval"] = round(
        torch.cuda.max_memory_allocated(0) / 1e9, 2)
    results["status"] = "ok"
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "eval_results_masked_condition.json"), "w") as f:
        json.dump(results, f, indent=2)
    volume.commit()
    log("volume committed; masked-condition eval complete")
    return results


@app.local_entrypoint()
def main():
    result = run_masked_condition.remote()
    print(json.dumps(result, indent=2))
