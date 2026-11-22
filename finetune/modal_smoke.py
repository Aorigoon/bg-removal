"""Diffusion LoRA SMOKE test — bg-removal fill training, Modal L4, profile modal-second.

One function, one container (no extra warm-ups — Zain's rule):
  1. Train a 50-step klein-base-4B LoRA with ai-toolkit (Design A, domain LoRA).
     Loss guard: abort on NaN/inf loss in the first 10 steps (wrapper parses
     the trainer's stdout; ai-toolkit itself has no NaN abort for diffusion).
     Peak VRAM: nvidia-smi polling thread during training.
  2. Load the adapter onto the DISTILLED klein-4B inpaint pipeline and produce
     a test fill on the 05 handbag case (DETAIL mask, bag+strap), plus a
     base-model fill for comparison (same seed, same prompt).
  3. Save adapter + fills + logs to the Modal volume; return a summary.

Design A vs B (decided 22 Nov, read the repo, not assumed): ai-toolkit's
flux2/klein training path has NO mask-conditioned inpainting support — the
only mask handling is the `control_lora` adapter type, which produces a
different adapter that does NOT load onto Flux2KleinInpaintPipeline. So
Design A (image+caption domain LoRA) is the smoke; Design B needs a custom
diffusers+PEFT loop (~1 day), not a turnkey path.

Run from ~/workspace/bg-removal-agentic/finetune:
  modal run modal_smoke.py --profile modal-second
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
    .add_local_file("config_smoke.yaml", "/root/ai-toolkit/config_smoke.yaml")
)

app = modal.App("bgremoval-diffusion-smoke", image=image, volumes={"/data": volume})

# The 05 handbag prompt from the verified Colab notebook (flux_fill_bag_demo.ipynb
# cell 7) — describes the WHOLE scene, not the edit.
FILL_PROMPT = (
    "Photorealistic street photo of a blonde businesswoman seen from behind, "
    "walking away down a shopping street in York past dark shopfronts. She wears "
    "a navy blue suit. Her left arm is bent naturally at her side, hand relaxed "
    "and empty at hip height, the navy jacket sleeve falling smoothly to the "
    "wrist. Natural daylight, matching the original photo's lighting, colours and grain."
)


@app.function(gpu="L4", timeout=3600, volumes={"/data": volume})
def run_smoke():
    import codecs
    import glob
    import math
    import os
    import re
    import sqlite3
    import subprocess
    import threading
    import time

    import numpy as np
    from PIL import Image, ImageFilter

    summary = {
        "ai_toolkit_pin": AI_TOOLKIT_PIN,
        "design": "A (domain LoRA, image+caption)",
        "status": "started",
    }
    out_dir = "/data/output"
    run_name = "bgfill_klein4b_smoke_v1"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "smoke_run.log")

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

    # ---------- Phase 1: train (subprocess + loss guard) ----------
    log("Phase 1: ai-toolkit training, 50 steps, klein-base-4B")
    loss_re = re.compile(r"loss:\s*([-+0-9.eE]+|nan|inf)", re.IGNORECASE)
    step_re = re.compile(r"(\d+)/50\b")
    losses = []  # (timestamp, step_or_None, value)
    guard_tripped = None

    poller = threading.Thread(target=poll_vram, daemon=True)
    poller.start()
    t_train0 = time.time()
    proc = subprocess.Popen(
        ["python", "run.py", "config_smoke.yaml"],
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
                    if len(losses) <= 10 and (
                        math.isnan(val) or math.isinf(val)
                    ):
                        guard_tripped = (
                            f"loss {val} at loss-line {len(losses)}"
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

    # Adapter discovery.
    adapters = sorted(
        glob.glob(os.path.join(out_dir, run_name, "*.safetensors")),
        key=os.path.getmtime,
    )
    summary["adapters_found"] = [os.path.basename(a) for a in adapters]
    adapter_path = adapters[-1] if adapters else None
    if adapter_path:
        summary["adapter_path"] = adapter_path
        summary["adapter_bytes"] = os.path.getsize(adapter_path)
        log(f"adapter: {adapter_path} "
            f"({summary['adapter_bytes'] / 1e6:.1f} MB)")
    else:
        log("NO adapter .safetensors found in output dir")

    volume.commit()
    log("volume committed after training")

    if guard_tripped or rc != 0 or not adapter_path:
        summary["status"] = "train_failed"
        with open(os.path.join(out_dir, "smoke_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        volume.commit()
        return summary

    # ---------- Phase 2: adapter transfer + test fill ----------
    log("Phase 2: load adapter onto distilled klein-4B inpaint pipeline")
    import gc

    import cv2
    import torch
    from diffusers import Flux2KleinInpaintPipeline

    fill_dir = os.path.join(out_dir, "smoke_fill")
    os.makedirs(fill_dir, exist_ok=True)

    image = np.array(
        Image.open("/data/test_case/image.jpg").convert("RGB"))
    hole = np.array(
        Image.open("/data/test_case/mask_detail.png").convert("L")) > 127
    H, W = hole.shape
    log(f"test image {W}x{H}, hole {int(hole.sum())} px "
        f"({hole.mean() * 100:.2f}%)")

    # Working crop: hole bbox + 96 px margin, resized to 512 long side
    # (same approach as the verified Colab notebook).
    MARGIN, WORK_LONG_SIDE = 96, 512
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
    log(f"working crop x[{cx0},{cx1}] y[{cy0},{cy1}] ({cw}x{ch}) -> {ww}x{hh}")

    def composite(result_img):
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

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
    try:
        pipe.enable_sequential_cpu_offload()
        offload = "sequential"
    except Exception as e:
        log(f"sequential offload unavailable ({e}) — model offload")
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

    def run_fill(tag):
        t0 = time.time()
        result = pipe(
            prompt=FILL_PROMPT, image=crop_img, mask_image=mask_soft,
            num_inference_steps=4, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(0),
        ).images[0]
        dt = time.time() - t0
        filled = composite(result)
        Image.fromarray(filled).save(
            os.path.join(fill_dir, f"filled_{tag}.png"))
        log(f"fill {tag}: {dt:.1f}s")
        return filled, dt

    # Base fill first (no adapter), then the LoRA fill — same seed/prompt.
    filled_base, t_base = run_fill("base")
    t0 = time.time()
    pipe.load_lora_weights(adapter_path)
    t_lora_load = time.time() - t0
    log(f"adapter loaded onto distilled inpaint pipeline "
        f"in {t_lora_load:.1f}s")
    filled_lora, t_lora = run_fill("lora")
    peak_fill_gb = torch.cuda.max_memory_allocated(0) / 1e9

    # 3-way compare (original | base | lora) + zoomed crop compare.
    comp = np.concatenate([image, filled_base, filled_lora], axis=1)
    Image.fromarray(comp).save(os.path.join(fill_dir, "compare_3way.png"))
    crop_box = (max(cx0 - 40, 0), max(cy0 - 40, 0),
                min(cx1 + 40, W), min(cy1 + 40, H))
    x0, y0, x1, y1 = crop_box
    comp_crop = np.concatenate(
        [image[y0:y1, x0:x1], filled_base[y0:y1, x0:x1],
         filled_lora[y0:y1, x0:x1]], axis=1)
    Image.fromarray(comp_crop).save(
        os.path.join(fill_dir, "compare_crop.png"))
    log("saved compare_3way.png + compare_crop.png")

    summary["fill"] = {
        "pipeline_load_s": round(t_load, 1),
        "offload": offload,
        "adapter_load_s": round(t_lora_load, 1),
        "fill_base_s": round(t_base, 1),
        "fill_lora_s": round(t_lora, 1),
        "peak_vram_gb_fill": round(peak_fill_gb, 2),
        "adapter_transfer_ok": True,
    }
    summary["status"] = "ok"
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    with open(os.path.join(out_dir, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(fill_dir, "fill_log.json"), "w") as f:
        json.dump(summary["fill"], f, indent=2)
    volume.commit()
    log("volume committed; smoke complete")
    return summary


@app.local_entrypoint()
def main():
    result = run_smoke.remote()
    print(json.dumps(result, indent=2))
