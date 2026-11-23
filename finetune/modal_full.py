"""Diffusion LoRA FULL run — bg-removal fill training, Modal L4, profile modal-second.

One function, one container (no extra warm-ups — Zain's rule):
  1. Train a 2,000-step klein-base-4B LoRA with ai-toolkit (Design A, domain LoRA,
     1,000 triples from /data/full_data). EMA ON (decay 0.99). Loss guard: abort
     on NaN/inf loss at ANY step (wrapper parses the trainer's stdout).
     Checkpoints every 250 steps. Peak VRAM: nvidia-smi polling.
  2. Eval (plan §2.8, same container):
     a. The 05 handbag case with the FIXED DETAIL mask (test_case_full,
        bag+strap+handles) — base vs LoRA-2000 vs LoRA-1000 fills, eye check.
     b. 10 held-out eye cases (eval_eye) — base vs LoRA-2000 fills, compares.
     c. 50 held-out synthetic-mask cases (eval_synth) — base vs LoRA-2000
        fills, LPIPS + PSNR vs the original (ground truth).
  3. Save the final adapter + all eval outputs + full_summary.json to the
     Modal volume; return a summary.

Adapted from modal_smoke.py (which passed all 4 smoke checks 22 Nov).
Deviations from the smoke (documented in config_full.yaml): EMA ON,
2,000 steps, 1,000 images, checkpoints every 250, loss guard on all steps.

Run from ~/workspace/bg-removal-agentic/finetune:
  modal run modal_full.py --profile modal-second
"""

import json
import modal

AI_TOOLKIT_PIN = "73c84b091dd0f5647fc6a4b59122a2efc1c8147b"
VOLUME_NAME = "bgremoval-diffusion"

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
    # NOTE: add_local_file MUST be last — Modal forbids build steps after it.
    .add_local_file("config_full.yaml", "/root/ai-toolkit/config_full.yaml")
)

app = modal.App("bgremoval-diffusion-full", image=image, volumes={"/data": volume})

# The 05 handbag prompt from the verified Colab notebook (flux_fill_bag_demo.ipynb
# cell 7) — describes the WHOLE scene, not the edit. Same prompt as the smoke
# run, so the full-run fills are directly comparable to the smoke's.
FILL_PROMPT_05 = (
    "Photorealistic street photo of a blonde businesswoman seen from behind, "
    "walking away down a shopping street in York past dark shopfronts. She wears "
    "a navy blue suit. Her left arm is bent naturally at her side, hand relaxed "
    "and empty at hip height, the navy jacket sleeve falling smoothly to the "
    "wrist. Natural daylight, matching the original photo's lighting, colours and grain."
)


@app.function(gpu="L4", timeout=10800, volumes={"/data": volume})
def run_full():
    import codecs
    import gc
    import glob
    import math
    import os
    import re
    import sqlite3
    import subprocess
    import threading
    import time

    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageFilter

    summary = {
        "ai_toolkit_pin": AI_TOOLKIT_PIN,
        "design": "A (domain LoRA, image+caption)",
        "status": "started",
        "run": "bgfill_klein4b_full_v1",
    }
    out_dir = "/data/output"
    run_name = "bgfill_klein4b_full_v1"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "full_run.log")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as lf:
            lf.write(line + "\n")

    # ---------- Peak VRAM poller (nvidia-smi, every 5 s) ----------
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
                v = int(r.stdout.strip().split()[0])
                peak_vram_mb["v"] = max(peak_vram_mb["v"], v)
            except Exception:
                pass
            stop_poll.wait(5)

    # ---------- Phase 1: train (subprocess + loss guard on ALL steps) ----------
    log("Phase 1: ai-toolkit training, 2000 steps, klein-base-4B, 1000 images")
    loss_re = re.compile(r"loss:\s*([-+0-9.eE]+|nan|inf)", re.IGNORECASE)
    step_re = re.compile(r"(\d+)/2000\b")
    losses = []  # (timestamp, step_or_None, value)
    guard_tripped = None

    poller = threading.Thread(target=poll_vram, daemon=True)
    poller.start()
    t_train0 = time.time()
    proc = subprocess.Popen(
        ["python", "run.py", "config_full.yaml"],
        cwd="/root/ai-toolkit",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    with open(log_path, "ab") as lf:
        while True:
            chunk = proc.stdout.read1(65536)
            if not chunk:
                break
            lf.write(chunk)
            lf.flush()
            buf += decoder.decode(chunk)
            # tqdm uses \r; split on both \r and \n, keep the tail
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for line in parts:
                m = loss_re.search(line)
                if m:
                    try:
                        val = float(m.group(1))
                    except ValueError:
                        val = float("nan")
                    sm = step_re.search(line)
                    step = int(sm.group(1)) if sm else None
                    # one entry per step (tqdm redraws the same step)
                    if not losses or losses[-1][1] != step or step is None:
                        losses.append((time.time(), step, val))
                    if math.isnan(val) or math.isinf(val):
                        guard_tripped = (
                            f"loss {val} at step {step} "
                            f"(loss-line {len(losses)})"
                        )
                        proc.terminate()
                        break
                low = line.lower()
                if "loss is nan" in low or "prior loss is nan" in low:
                    guard_tripped = line.strip()
                    proc.terminate()
                    break
            if guard_tripped:
                break
    try:
        rc = proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()
    t_train1 = time.time()
    stop_poll.set()
    poller.join(timeout=10)

    summary["train_returncode"] = rc
    summary["train_wall_s"] = round(t_train1 - t_train0, 1)
    summary["peak_vram_mb_train"] = peak_vram_mb["v"]
    summary["peak_vram_gb_train"] = round(peak_vram_mb["v"] / 1024, 2)
    summary["loss_guard_tripped"] = guard_tripped
    summary["loss_lines_parsed"] = len(losses)
    if losses:
        vals = [v for _, _, v in losses]
        summary["loss_first"] = vals[0]
        summary["loss_last"] = vals[-1]
        summary["loss_min"] = min(vals)
        summary["loss_max"] = max(vals)
        # EMA-smoothed trend (alpha 0.9) for judging the trend, raw = audit trail
        ema = []
        e = vals[0]
        for v in vals:
            e = 0.9 * e + 0.1 * v
            ema.append(round(e, 4))
        summary["loss_ema_first"] = ema[0]
        summary["loss_ema_last"] = ema[-1]
        summary["loss_history"] = [
            {"t": round(t - t_train0, 1), "step": s, "loss": v}
            for t, s, v in losses
        ]
        if len(losses) >= 2:
            dt = losses[-1][0] - losses[0][0]
            summary["sec_per_step"] = round(dt / (len(losses) - 1), 3)
    log(
        f"training done rc={rc} wall={summary['train_wall_s']}s "
        f"peak_vram={summary['peak_vram_gb_train']}GB "
        f"loss_lines={len(losses)} guard={guard_tripped}"
    )
    if summary.get("sec_per_step"):
        log(f"s/step (loss-line deltas): {summary['sec_per_step']}")

    # Loss history from ai-toolkit's SQLite log (authoritative if present).
    db_path = os.path.join(out_dir, run_name, "loss_log.db")
    if os.path.exists(db_path):
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            rows = con.execute(
                "SELECT step, value_real FROM metrics "
                "WHERE key='loss/loss' ORDER BY step"
            ).fetchall()
            con.close()
            if rows:
                summary["db_loss_steps"] = len(rows)
                summary["db_loss_first"] = rows[0][1]
                summary["db_loss_last"] = rows[-1][1]
                summary["db_loss_values"] = [r[1] for r in rows]
                log(f"loss_log.db: {len(rows)} steps, "
                    f"{rows[0][1]:.4f} -> {rows[-1][1]:.4f}")
        except Exception as e:
            log(f"loss_log.db read failed: {e}")

    # Adapter discovery: step checkpoints + final adapter.
    adapters = sorted(
        glob.glob(os.path.join(out_dir, run_name, "*.safetensors")),
        key=os.path.getmtime,
    )
    summary["adapters_found"] = [os.path.basename(a) for a in adapters]
    adapter_path = adapters[-1] if adapters else None
    mid_adapter = None
    for a in adapters:
        if "_1000" in os.path.basename(a):
            mid_adapter = a
    if adapter_path:
        summary["adapter_path"] = adapter_path
        summary["adapter_bytes"] = os.path.getsize(adapter_path)
        log(f"adapter: {adapter_path} "
            f"({summary['adapter_bytes'] / 1e6:.1f} MB)")
    if mid_adapter:
        summary["mid_adapter_path"] = mid_adapter
        log(f"mid (step-1000) adapter: {mid_adapter}")
    else:
        log("note: no step-1000 adapter found (mid-training compare skipped)")

    volume.commit()
    log("volume committed after training")

    if guard_tripped or rc != 0 or not adapter_path:
        summary["status"] = "train_failed"
        with open(os.path.join(out_dir, "full_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        volume.commit()
        return summary

    # ---------- Phase 2: eval ----------
    log("Phase 2: eval — 05 deciding case + 10 eye + 50 synthetic LPIPS/PSNR")
    from diffusers import Flux2KleinInpaintPipeline

    with open("/data/eval_manifest.json") as f:
        eval_manifest = json.load(f)

    eval_dir = os.path.join(out_dir, "full_eval")
    os.makedirs(eval_dir, exist_ok=True)

    MARGIN, WORK_LONG_SIDE = 96, 512

    def working_crop(image, hole):
        """Hole bbox + margin crop, resized to 512 long side. Returns
        (crop_img, crop_hole_soft_mask, bbox, crop_size)."""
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

    # Load the distilled inpaint pipeline. Try full-GPU first (fast fills);
    # fall back to sequential CPU offload on OOM (the smoke's proven path).
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
    offload = "none (full GPU)"
    try:
        pipe.to("cuda")
        # probe: one tiny fill to prove the full-GPU path fits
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
    t_load = time.time() - t0
    log(f"distilled inpaint pipeline loaded in {t_load:.1f}s ({offload})")

    eval_results = {"offload": offload, "pipeline_load_s": round(t_load, 1)}

    # --- 2a. The 05 deciding case (FIXED DETAIL mask) ---
    log("eval 2a: 05 handbag case (FIXED DETAIL mask)")
    img05, hole05 = load_case("/data/test_case_full/image.jpg",
                              "/data/test_case_full/mask_detail.png")
    log(f"05 image {img05.shape[1]}x{img05.shape[0]}, "
        f"hole {int(hole05.sum())} px ({hole05.mean() * 100:.2f}%)")
    filled05_base, t_b = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                  "05_base")
    t0 = time.time()
    pipe.load_lora_weights(adapter_path)
    t_lora_load = time.time() - t0
    log(f"adapter loaded onto distilled inpaint pipeline "
        f"in {t_lora_load:.1f}s")
    filled05_lora, t_l = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                  "05_lora2000")
    filled05_mid = None
    if mid_adapter:
        pipe.unload_lora_weights()
        pipe.load_lora_weights(mid_adapter)
        filled05_mid, t_m = run_fill(pipe, img05, hole05, FILL_PROMPT_05,
                                     "05_lora1000")
        pipe.unload_lora_weights()
        pipe.load_lora_weights(adapter_path)
    comp05 = [img05, filled05_base, filled05_lora]
    if filled05_mid is not None:
        comp05.append(filled05_mid)
    Image.fromarray(np.concatenate(comp05, axis=1)).save(
        os.path.join(eval_dir, "05_compare.png"))
    # zoomed crop around the hole
    hys, hxs = np.where(hole05)
    x0, y0 = max(int(hxs.min()) - 40, 0), max(int(hys.min()) - 40, 0)
    x1, y1 = min(int(hxs.max()) + 41, img05.shape[1]), min(
        int(hys.max()) + 41, img05.shape[0])
    Image.fromarray(np.concatenate(
        [c[y0:y1, x0:x1] for c in comp05], axis=1)).save(
        os.path.join(eval_dir, "05_compare_crop.png"))
    eval_results["case_05"] = {
        "hole_px": int(hole05.sum()),
        "fill_base_s": round(t_b, 1),
        "fill_lora2000_s": round(t_l, 1),
        "adapter_load_s": round(t_lora_load, 1),
    }
    log("saved 05_compare.png + 05_compare_crop.png")

    # --- 2b. 10 held-out eye cases ---
    log("eval 2b: 10 held-out eye cases")
    eye_rows = []
    for case in eval_manifest["eval_eye"]:
        name = case["name"]
        image, hole = load_case(f"/data/eval_eye/{name}.jpg",
                                f"/data/eval_eye/{name}_mask.png")
        # base fill: temporarily unload the adapter
        pipe.unload_lora_weights()
        filled_base, t_b = run_fill(pipe, image, hole, case["prompt"],
                                    f"{name}_base")
        pipe.load_lora_weights(adapter_path)
        filled_lora, t_l = run_fill(pipe, image, hole, case["prompt"],
                                    f"{name}_lora")
        Image.fromarray(np.concatenate(
            [image, filled_base, filled_lora], axis=1)).save(
            os.path.join(eval_dir, f"{name}_compare.png"))
        eye_rows.append({"name": name, "mask_frac": case["mask_frac"],
                         "fill_base_s": round(t_b, 1),
                         "fill_lora_s": round(t_l, 1)})
    eval_results["eye"] = eye_rows
    log("saved 10 eye-case compares")

    # --- 2c. 50 synthetic cases: LPIPS + PSNR ---
    log("eval 2c: 50 synthetic cases (LPIPS + PSNR)")
    import lpips
    loss_fn = lpips.LPIPS(net="alex").cuda().eval()
    for p in loss_fn.parameters():
        p.requires_grad = False

    def to_lpips_tensor(arr):
        t = torch.from_numpy(arr.astype(np.float32) / 127.5 - 1.0)
        return t.permute(2, 0, 1).unsqueeze(0).cuda()

    def psnr(a, b):
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)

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
        row = {"name": name, "mask_type": case["mask_type"],
               "mask_frac": case["mask_frac"],
               "lpips_base": round(lp_base, 4),
               "lpips_lora": round(lp_lora, 4),
               "psnr_base": round(psnr(filled_base, image), 2),
               "psnr_lora": round(psnr(filled_lora, image), 2)}
        synth_rows.append(row)
        if len(synth_rows) % 10 == 0:
            log(f"synth {len(synth_rows)}/50 done")
    eval_results["synth"] = synth_rows
    n = len(synth_rows)
    eval_results["synth_mean"] = {
        "lpips_base": round(sum(r["lpips_base"] for r in synth_rows) / n, 4),
        "lpips_lora": round(sum(r["lpips_lora"] for r in synth_rows) / n, 4),
        "psnr_base": round(sum(r["psnr_base"] for r in synth_rows) / n, 2),
        "psnr_lora": round(sum(r["psnr_lora"] for r in synth_rows) / n, 2),
    }
    log(f"synth means: LPIPS base "
        f"{eval_results['synth_mean']['lpips_base']} vs LoRA "
        f"{eval_results['synth_mean']['lpips_lora']}; PSNR base "
        f"{eval_results['synth_mean']['psnr_base']} vs LoRA "
        f"{eval_results['synth_mean']['psnr_lora']}")
    peak_fill_gb = torch.cuda.max_memory_allocated(0) / 1e9
    eval_results["peak_vram_gb_eval"] = round(peak_fill_gb, 2)

    summary["eval"] = eval_results
    summary["status"] = "ok"
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "full_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(eval_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)
    volume.commit()
    log("volume committed; full run complete")
    return summary


@app.local_entrypoint()
def main():
    result = run_full.remote()
    print(json.dumps(result, indent=2))
