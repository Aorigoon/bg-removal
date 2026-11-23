"""Diffusion fill EVAL-ONLY retest — plain SAM mask + object-free eye prompts.

NO training. One function, one container (Modal profile modal-second, L4).

Why: the full run's 05 deciding-test claim ("bag removed in both fills")
is WRONG — the parent verified from 05_panel2_base.png + 05_compare_crop.png
+ 05_panel2_hole_zoom.png that the full black bag, strap with gold rings
and handles are all still there in both fills. Pixel check: inside the
15,912-px DETAIL mask mean|orig-base| = 37.35, outside = 0.03 — the
composite is correct, the model itself repainted a bag inside the hole.

Hypothesis under test: the DETAIL mask (bag+strap+handles) makes the model
repaint the bag — the strap stub entering the hole tells the model to
complete it. On 22 Nov the Colab run with the PLAIN SAM mask (12,285 px,
bag body only) DID remove the bag body and reconstruct the arm/jacket.

This run:
  1. 05 with the PLAIN SAM mask (mask_05_plain.png, 12,200 px, generated
     locally with predict_point click 300,530, NO detect_with_details):
     base vs LoRA-2000 fills, same FILL_PROMPT_05, 4 steps, seed 0, same
     working-crop + composite (feather sigma=8 — DO NOT change; the
     composite is proven fine).
  2. 10 eye cases with OBJECT-FREE prompts (retest_prompts.json) — the
     first eye run used BLIP full-image captions naming the removed object,
     so the model repainted it; that run was invalid. Same masks as before.
  3. Metrics: mean|orig-base| and mean|orig-lora| inside the hole,
     mean|base-lora| inside the hole, mean|orig-base| outside the hole
     (composite check), hole px, fill times.

Outputs -> volume /data/output/retest/ (downloaded locally to
finetune/diffusion-full/eval-retest/): 05_compare.png, 05_compare_crop.png,
05_panel2_base.png, 05_panel3_lora.png, 05_panel2_hole_zoom.png,
10 eye compares, eval_results_retest.json.

Adapter: /data/output/bgfill_klein4b_full_v1/bgfill_klein4b_full_v1.safetensors
(final, step 2000). Base: black-forest-labs/FLUX.2-klein-4B (distilled
inpaint pipeline, from the volume HF cache).

Run from ~/workspace/bg-removal-agentic/finetune:
  modal --profile modal-second run modal_retest.py
"""

import json
import modal

AI_TOOLKIT_PIN = "73c84b091dd0f5647fc6a4b59122a2efc1c8147b"
VOLUME_NAME = "bgremoval-diffusion"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Same image def as modal_full.py (already built/cached) — eval needs the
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

app = modal.App("bgremoval-diffusion-retest", image=image, volumes={"/data": volume})

# Same 05 prompt as the full run / smoke / Colab — describes the WHOLE scene.
FILL_PROMPT_05 = (
    "Photorealistic street photo of a blonde businesswoman seen from behind, "
    "walking away down a shopping street in York past dark shopfronts. She wears "
    "a navy blue suit. Her left arm is bent naturally at her side, hand relaxed "
    "and empty at hip height, the navy jacket sleeve falling smoothly to the "
    "wrist. Natural daylight, matching the original photo's lighting, colours and grain."
)

ADAPTER_PATH = "/data/output/bgfill_klein4b_full_v1/bgfill_klein4b_full_v1.safetensors"


@app.function(gpu="L4", timeout=3600, volumes={"/data": volume})
def run_retest():
    import gc
    import os
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageFilter

    out_dir = "/data/output/retest"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "retest_run.log")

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

    def run_fill(pipe, image, hole, prompt, tag):
        crop_img, mask_soft, bbox, crop_size = working_crop(image, hole)
        t0 = time.time()
        result = pipe(
            prompt=prompt, image=crop_img, mask_image=mask_soft,
            num_inference_steps=4, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(0),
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

    # ---------- Load the distilled inpaint pipeline (same as full run) ----------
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

    results = {"offload": offload, "adapter": ADAPTER_PATH}

    # ---------- 1. 05 with the PLAIN SAM mask ----------
    log("retest 1: 05 handbag, PLAIN SAM mask (bag body only)")
    img05, hole05 = load_case("/data/test_case_full/image.jpg",
                              "/data/test_case_full/mask_plain.png")
    log(f"05 image {img05.shape[1]}x{img05.shape[0]}, "
        f"plain-mask hole {int(hole05.sum())} px "
        f"({hole05.mean() * 100:.2f}%)")
    filled05_base, t_b = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                  "05_plain_base")
    t0 = time.time()
    pipe.load_lora_weights(ADAPTER_PATH)
    log(f"adapter loaded in {time.time() - t0:.1f}s")
    filled05_lora, t_l = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                  "05_plain_lora")
    Image.fromarray(np.concatenate(
        [img05, filled05_base, filled05_lora], axis=1)).save(
        os.path.join(out_dir, "05_compare.png"))
    Image.fromarray(filled05_base).save(
        os.path.join(out_dir, "05_panel2_base.png"))
    Image.fromarray(filled05_lora).save(
        os.path.join(out_dir, "05_panel3_lora.png"))
    hys, hxs = np.where(hole05)
    x0, y0 = max(int(hxs.min()) - 40, 0), max(int(hys.min()) - 40, 0)
    x1, y1 = min(int(hxs.max()) + 41, img05.shape[1]), min(
        int(hys.max()) + 41, img05.shape[0])
    Image.fromarray(np.concatenate(
        [c[y0:y1, x0:x1] for c in
         [img05, filled05_base, filled05_lora]], axis=1)).save(
        os.path.join(out_dir, "05_compare_crop.png"))
    # hole zoom: 300x300 square centred on the hole, from the BASE fill, 2x
    cy, cx = int(hys.mean()), int(hxs.mean())
    zx0, zy0 = max(cx - 150, 0), max(cy - 150, 0)
    zx1, zy1 = min(zx0 + 300, img05.shape[1]), min(zy0 + 300, img05.shape[0])
    Image.fromarray(filled05_base[zy0:zy1, zx0:zx1]).resize(
        (600, 600), Image.LANCZOS).save(
        os.path.join(out_dir, "05_panel2_hole_zoom.png"))
    results["case_05_plain"] = {
        "hole_px": int(hole05.sum()),
        "fill_base_s": round(t_b, 1),
        "fill_lora_s": round(t_l, 1),
        "mean_abs_diff_inside_hole": {
            "orig_vs_base": mean_abs_diff(img05, filled05_base, hole05),
            "orig_vs_lora": mean_abs_diff(img05, filled05_lora, hole05),
            "base_vs_lora": mean_abs_diff(filled05_base, filled05_lora,
                                          hole05),
        },
        "mean_abs_diff_outside_hole": {
            "orig_vs_base": mean_abs_diff(img05, filled05_base, ~hole05),
        },
    }
    log(f"05 plain-mask metrics: {results['case_05_plain']}")

    # ---------- 2. 10 eye cases, OBJECT-FREE prompts ----------
    log("retest 2: 10 eye cases with object-free prompts")
    with open("/data/retest_prompts.json") as f:
        prompts = json.load(f)
    eye_rows = []
    for name, entry in prompts.items():
        image, hole = load_case(f"/data/eval_eye/{name}.jpg",
                                f"/data/eval_eye/{name}_mask.png")
        pipe.unload_lora_weights()
        filled_base, t_b = run_fill(pipe, image, hole, entry["prompt"],
                                    f"{name}_base")
        pipe.load_lora_weights(ADAPTER_PATH)
        filled_lora, t_l = run_fill(pipe, image, hole, entry["prompt"],
                                    f"{name}_lora")
        Image.fromarray(np.concatenate(
            [image, filled_base, filled_lora], axis=1)).save(
            os.path.join(out_dir, f"{name}_compare.png"))
        eye_rows.append({
            "name": name,
            "mask_frac": round(float(hole.mean()), 4),
            "fill_base_s": round(t_b, 1),
            "fill_lora_s": round(t_l, 1),
            "mean_abs_diff_inside_hole": {
                "orig_vs_base": mean_abs_diff(image, filled_base, hole),
                "orig_vs_lora": mean_abs_diff(image, filled_lora, hole),
                "base_vs_lora": mean_abs_diff(filled_base, filled_lora,
                                              hole),
            },
            "mean_abs_diff_outside_hole": {
                "orig_vs_base": mean_abs_diff(image, filled_base, ~hole),
            },
        })
        log(f"eye {name} done "
            f"(base-vs-lora inside hole "
            f"{eye_rows[-1]['mean_abs_diff_inside_hole']['base_vs_lora']})")
    results["eye"] = eye_rows

    results["peak_vram_gb_eval"] = round(
        torch.cuda.max_memory_allocated(0) / 1e9, 2)
    results["status"] = "ok"
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "eval_results_retest.json"), "w") as f:
        json.dump(results, f, indent=2)
    volume.commit()
    log("volume committed; retest complete")
    return results


@app.local_entrypoint()
def main():
    result = run_retest.remote()
    print(json.dumps(result, indent=2))
