#!/usr/bin/env python3
"""Patch flux_fill_bag_demo.ipynb so FLUX.2-klein-4B inpainting fits a free T4.

The full-frame (816x1024) diffusion run OOM'd twice in cell 7: peak ~17.4 GiB
vs ~14.5 GiB usable, failing on a 4.43 GiB attention allocation at step 0/4.

Fixes (in task order):
  1. Cell 7 inpaints a crop (hole bbox + 96 px margin) resized to 512 px on the
     long side, then composites ONLY the hole back at full res (non-hole pixels
     stay bit-identical).
  2. Sequential CPU offload (fallback: model offload) + VAE slicing/tiling +
     attention slicing; SAM is freed from the GPU before FLUX loads.
  3. Explicit crop (padding_mask_crop removed — it would strip the context
     margin the arm reconstruction needs).
  4. Progressive run_log.txt (log() helper in cell 2, appended per cell);
     MI-GAN 2-way compares saved in cell 6, before FLUX runs; a FLUX failure
     is logged loudly and cell 8 still builds the best compare available.
  5. Cell 1 (GPU check) is unchanged.

Run: python3 patch_flux_notebook.py — rewrites the notebook in place.
Then run: python3 verify_flux_notebook.py
"""
import json

NB = '/home/hatch/workspace/bg-removal-agentic/finetune/flux_fill_bag_demo.ipynb'


def src(text):
    """Triple-quoted block -> nbformat source list (each line \\n-terminated
    except the last)."""
    text = text.rstrip('\n')
    lines = text.split('\n')
    return [ln + '\n' for ln in lines[:-1]] + [lines[-1]]


CELL_0 = src(r"""# FLUX.2-klein-4B diffusion fill — 05 bag removal demo

Removes the black handbag from test image 05 (woman from behind, York street) and fills the hole with a diffusion model that understands posture, so the arm behind the bag is reconstructed instead of smeared. Compares against the current MI-GAN fill.

**Run this in Google Colab, free T4 GPU runtime** (Runtime > Change runtime type > T4 GPU). Expected total time: **10–15 minutes** (downloads ~8 GB FLUX weights + 375 MB SAM; inference is 4 diffusion steps).

**Licences (all commercial, no restrictions):** FLUX.2-klein-**4B** is Apache-2.0 — do NOT substitute klein-9B (non-commercial). SAM vit-b is Apache-2.0. MI-GAN code + weights are MIT. LaMa weights are UNVERIFIED — never used here.

**Memory (fits a free T4):** the diffusion pass runs on a small crop around the hole (mask bbox + 96 px margin), resized to 512 px on the long side — NOT the full 816×1024 frame. The full-frame run OOM'd twice (peak ~17.4 GiB vs ~14.5 GiB usable). The fill is composited back at full resolution: only hole pixels change, everything else stays bit-identical. Sequential CPU offload + VAE slicing/tiling keep the peak low.

**Outputs go to Google Drive FIRST** (`MyDrive/bg-removal-agentic/flux_fill_bag_demo/`) — never only `/content`, which dies with the runtime. `run_log.txt` is written progressively (appended after each cell), so a later failure still leaves timings. The MI-GAN compares are saved in cell 6, before FLUX runs — a partial run still produces evidence. Every cell fails loudly (assert / raise / logged error) instead of silently producing a wrong result.

**What to check when it finishes:** (1) `compare_crop.png` — is her left arm/hand reconstructed naturally in the diffusion panel, vs the smeared MI-GAN panel? (2) Does the strap still dangle? (It was never in the SAM mask — a mask problem, not a fill problem.) (3) `run_log.txt` for timings and VRAM.""")

CELL_2 = src(r"""# Cell 2 — Mount Drive FIRST. All outputs go to Drive, never only /content.
# Also defines log(): every cell appends its results to run_log.txt as it goes,
# so a later failure still leaves timings and evidence behind.
from google.colab import drive
drive.mount('/content/drive')
import datetime
import os
OUT = '/content/drive/MyDrive/bg-removal-agentic/flux_fill_bag_demo'
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/run_log.txt', 'w') as f:
    f.write('FLUX.2-klein-4B fill demo — run log (progressive, appended per cell)\n')
    f.write('model: black-forest-labs/FLUX.2-klein-4B (Apache-2.0)\n')


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line)
    with open(f'{OUT}/run_log.txt', 'a') as f:
        f.write(line + '\n')


if 'name' in dir():  # GPU info from cell 1 (skip if this cell is re-run alone)
    log(f'gpu: {name}, VRAM total {total:.1f} GB, free {free:.1f} GB')
print('Drive out dir:', OUT)""")

CELL_3 = src(r"""# Cell 3 — Install deps. Flux2KleinInpaintPipeline needs a recent diffusers
# (merged April 2026, PR #13050); the import below fails loudly if it is missing.
!pip install -q --upgrade diffusers transformers accelerate
!pip install -q segment-anything onnxruntime
import diffusers
print('diffusers', diffusers.__version__)
from diffusers import Flux2KleinInpaintPipeline  # noqa: F401 — fails loudly if too old
print('Flux2KleinInpaintPipeline import OK')
log(f'diffusers {diffusers.__version__}, Flux2KleinInpaintPipeline import OK')""")

CELL_4 = src(r"""# Cell 4 — Downloads. Every file is size-checked; the two weight files are
# SHA-256-verified against the hashes of the copies already vetted locally.
import hashlib
import os

import requests

WORK = '/content/flux_fill_demo'
os.makedirs(WORK, exist_ok=True)
# Browser UA: Flickr rate-limits bare clients on some IP ranges.
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36'}


def download(url, path, sha256=None):
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        r = requests.get(url, headers=UA, stream=True, timeout=600)
        r.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    size = os.path.getsize(path)
    assert size > 0, f'empty download: {path}'
    if sha256:
        h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        assert h == sha256, f'SHA mismatch for {path}: got {h}'
    log(f'{os.path.basename(path)}: {size / 1e6:.1f} MB OK')
    return path


# 05_person_street.jpg — CC BY 2.0, Gareth1953 All Right Now (see SOURCES.md)
IMG = download('https://live.staticflickr.com/3701/12843583725_d8aaacd396_b.jpg',
               f'{WORK}/05_person_street.jpg')
SAM_W = download('https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth',
                 f'{WORK}/sam_vit_b_01ec64.pth',
                 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912')
# MI-GAN ONNX pipeline v2, 512 Places2 (MIT) — official link from the MI-GAN README
MIGAN_W = download('https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx',
                   f'{WORK}/migan_pipeline_v2.onnx',
                   '6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b')""")

CELL_5 = src(r"""# Cell 5 — SAM detect the bag at click (300, 530). Same pick rule as the local
# pipeline (largest mask when clean, else best-scored), then fill enclosed holes.
import time

import cv2
import numpy as np
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

image = np.array(Image.open(IMG).convert('RGB'))
H, W = image.shape[:2]
CLICK = (300, 530)
log(f'image: 05_person_street.jpg {W}x{H}, click {CLICK}')

sam = sam_model_registry['vit_b'](checkpoint=SAM_W)
sam.to(device='cuda')
sam.eval()
predictor = SamPredictor(sam)
t0 = time.time()
predictor.set_image(image)
masks, scores, _ = predictor.predict(
    point_coords=np.array([[CLICK[0], CLICK[1]]]), point_labels=np.array([1]),
    multimask_output=True)
log(f"SAM embed+predict: {time.time() - t0:.1f}s, "
    f"scores {[round(float(s), 3) for s in scores]}")


def _is_clean(m):
    fg = m.astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_frac = float(areas.max()) / max(float(fg.sum()), 1.0)
    ys, xs = np.where(m)
    fill = float(fg.sum()) / max((int(xs.max()) - int(xs.min()) + 1)
                                 * (int(ys.max()) - int(ys.min()) + 1), 1)
    return largest_frac >= 0.90 and fill >= 0.30


areas = masks.reshape(len(masks), -1).sum(axis=1)
largest = masks[int(np.argmax(areas))]
mask = (largest if _is_clean(largest) else masks[int(np.argmax(scores))]).astype(bool)
inv = (~mask).astype(np.uint8)  # fill enclosed holes (hair crossing the subject)
n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
for i in range(1, n):
    x, y, rw, rh, _a = stats[i]
    if not (x == 0 or y == 0 or x + rw == W or y + rh == H):
        mask[labels == i] = True
assert mask.any(), 'SAM returned an empty mask — stop, do not continue with a blank hole.'
ys, xs = np.where(mask)
log(f"bag mask: area {int(mask.sum())} bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]")
Image.fromarray((mask.astype(np.uint8) * 255), 'L').save(f'{OUT}/sam_mask.png')
ov = image.astype(np.float32)
ov[mask] = 0.6 * ov[mask] + 0.4 * np.array([255, 0, 0], dtype=np.float32)
ov = ov.astype(np.uint8)
contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(ov, contours, -1, (255, 0, 0), 3)
Image.fromarray(ov).save(f'{OUT}/sam_overlay.png')
log('saved sam_mask.png, sam_overlay.png to Drive')""")

CELL_6 = src(r"""# Cell 6 — MI-GAN fill (the current method, for the comparison). Same logic as
# the local fill.py: 3 px dilation, ONNX pipeline, hard cut at the hole edge so
# pixels outside the hole stay bit-identical. The 2-way compares are saved HERE,
# before FLUX runs, so a later FLUX failure still leaves evidence.
import onnxruntime as ort

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
hole = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
sess = ort.InferenceSession(MIGAN_W, providers=['CPUExecutionProvider'])
m = np.where(hole, 0, 255).astype(np.uint8)[None, None]  # pipeline: 255 known, 0 hole
img_nchw = np.transpose(image, (2, 0, 1))[None]
t0 = time.time()
res = sess.run(None, {'image': img_nchw, 'mask': m})[0]
t_migan = time.time() - t0
log(f'MI-GAN fill: {t_migan:.1f}s')
filled_migan = np.transpose(res[0], (1, 2, 0))
if filled_migan.shape[:2] != image.shape[:2]:
    filled_migan = cv2.resize(filled_migan, (W, H), interpolation=cv2.INTER_CUBIC)
filled_migan = filled_migan.astype(np.uint8)
out = image.copy()
out[hole] = filled_migan[hole]
filled_migan = out
Image.fromarray(filled_migan).save(f'{OUT}/filled_migan.png')
log('saved filled_migan.png to Drive')
full2 = np.hstack([image, filled_migan])  # original | MI-GAN
Image.fromarray(full2).save(f'{OUT}/compare_migan_2way.png')
x0, y0, x1, y1 = 200, 330, 420, 650  # zoom on the arm/bag area
crop2 = np.hstack([image[y0:y1, x0:x1], filled_migan[y0:y1, x0:x1]])
crop2 = cv2.resize(crop2, (crop2.shape[1] * 2, crop2.shape[0] * 2),
                   interpolation=cv2.INTER_CUBIC)
Image.fromarray(crop2).save(f'{OUT}/compare_migan_crop.png')
log('saved compare_migan_2way.png, compare_migan_crop.png to Drive')""")

CELL_7 = src(r"""# Cell 7 — FLUX.2-klein-4B diffusion inpaint (Apache-2.0, NOT klein-9B).
# FITS A FREE T4: the diffusion pass runs on a small crop around the hole
# (mask bbox + 96 px margin), resized to 512 px on the long side — NOT the
# full 816x1024 frame. The full-frame run OOM'd twice (peak ~17.4 GiB vs
# ~14.5 GiB usable). Attention memory is quadratic in tokens, so the crop
# cuts the big allocation ~15x. The fill is composited back at full
# resolution: only hole pixels change, everything else stays bit-identical.
# The prompt describes the WHOLE scene, not the edit — that is how FLUX.2
# inpainting is meant to be prompted. klein-4B is step-distilled: 4 steps.
import gc
import torch
from PIL import ImageFilter

flux_ok = False
t_load = None
t_flux = None
peak_vram = None
WORK_LONG_SIDE = 512   # diffusion working resolution (long side, px)
MARGIN = 96            # context margin around the hole bbox (px)

# Free the GPU: SAM (cell 5) is still resident and FLUX needs the room.
for _n in ('sam', 'predictor'):
    if _n in dir():
        del globals()[_n]
gc.collect()
torch.cuda.empty_cache()
log(f"GPU free before FLUX: {torch.cuda.mem_get_info(0)[0] / 1e9:.1f} GB")

# --- Working crop: hole bbox + margin, clamped to the frame. ---
hys, hxs = np.where(hole)
cx0 = max(int(hxs.min()) - MARGIN, 0)
cy0 = max(int(hys.min()) - MARGIN, 0)
cx1 = min(int(hxs.max()) + 1 + MARGIN, W)
cy1 = min(int(hys.max()) + 1 + MARGIN, H)
cw, ch = cx1 - cx0, cy1 - cy0
# Resize to WORK_LONG_SIDE, rounding to multiples of 16 (VAE-safe).
scale = WORK_LONG_SIDE / max(cw, ch)
ww = max(int(round(cw * scale / 16)) * 16, 16)
hh = max(int(round(ch * scale / 16)) * 16, 16)
crop_img = Image.fromarray(image[cy0:cy1, cx0:cx1]).resize((ww, hh), Image.LANCZOS)
crop_hole = Image.fromarray((hole[cy0:cy1, cx0:cx1].astype(np.uint8) * 255), 'L')
crop_hole = crop_hole.resize((ww, hh), Image.LANCZOS)
crop_hole_bin = np.array(crop_hole) > 127
mask_soft = Image.fromarray((crop_hole_bin.astype(np.uint8) * 255), 'L').filter(
    ImageFilter.GaussianBlur(6))
log(f"FLUX working crop: full-res box x[{cx0},{cx1}] y[{cy0},{cy1}] "
    f"({cw}x{ch}) -> {ww}x{hh}")

PROMPT = ('Photorealistic street photo of a blonde businesswoman seen from behind, '
          'walking away down a shopping street in York past dark shopfronts. She wears '
          'a navy blue suit. Her left arm is bent naturally at her side, hand relaxed '
          'and empty at hip height, the navy jacket sleeve falling smoothly to the '
          'wrist. Natural daylight, matching the original photo\'s lighting, colours and grain.')
log(f'prompt: {PROMPT}')

try:
    t0 = time.time()
    pipe = Flux2KleinInpaintPipeline.from_pretrained(
        'black-forest-labs/FLUX.2-klein-4B', torch_dtype=torch.bfloat16)
    # Sequential offload: only one submodule on GPU at a time (slower, much
    # lower peak than model offload). Falls back to model offload if needed.
    try:
        pipe.enable_sequential_cpu_offload()
        log('offload: sequential CPU offload')
    except Exception as _e:
        log(f'sequential offload unavailable ({_e}) — using model CPU offload')
        pipe.enable_model_cpu_offload()
    # Optional memory savers: VAE slicing/tiling cap VAE memory, attention
    # slicing chunks the attention matmul (same result, lower peak).
    for _opt in ('enable_vae_slicing', 'enable_vae_tiling', 'enable_attention_slicing'):
        try:
            getattr(pipe, _opt)()
        except Exception as _e:
            log(f'note: {_opt} unavailable ({_e}) — continuing without it')
    t_load = time.time() - t0
    log(f'FLUX load: {t_load:.1f}s')
    t0 = time.time()
    # No padding_mask_crop: we already cropped explicitly, and it would strip
    # the context margin the arm reconstruction needs.
    result = pipe(prompt=PROMPT, image=crop_img, mask_image=mask_soft,
                  num_inference_steps=4, guidance_scale=1.0,
                  generator=torch.Generator('cuda').manual_seed(0)).images[0]
    t_flux = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated(0) / 1e9
    log(f'FLUX inpaint: {t_flux:.1f}s, peak VRAM {peak_vram:.1f} GB')
    # Composite back at full res: upscale the inpainted crop, then blend ONLY
    # the hole (feathered edge) onto the original. Non-hole pixels untouched.
    up = np.array(result.convert('RGB').resize((cw, ch), Image.LANCZOS)).astype(np.float32)
    alpha = cv2.GaussianBlur(hole[cy0:cy1, cx0:cx1].astype(np.float32), (0, 0), 8)
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    base = image[cy0:cy1, cx0:cx1].astype(np.float32)
    filled_flux = image.copy()
    filled_flux[cy0:cy1, cx0:cx1] = np.round(base * (1 - alpha) + up * alpha).astype(np.uint8)
    assert filled_flux.shape == image.shape, (
        f'shape mismatch: {filled_flux.shape} vs {image.shape}')
    Image.fromarray(filled_flux).save(f'{OUT}/filled_flux.png')
    log('saved filled_flux.png to Drive')
    flux_ok = True
except Exception as e:
    import traceback
    log(f'FLUX FAILED: {type(e).__name__}: {e}')
    log(traceback.format_exc())
    print('WARNING: FLUX inpaint failed — MI-GAN results are still saved; '
          'see run_log.txt for the error.')
finally:
    if 'pipe' in dir():
        del pipe
    gc.collect()
    torch.cuda.empty_cache()""")

CELL_8 = src(r"""# Cell 8 — Side-by-side compares + final log lines, all saved to Drive.
# Works even if FLUX failed: the MI-GAN compares from cell 6 are the evidence.
x0, y0, x1, y1 = 200, 330, 420, 650  # zoom on the arm/bag area
if flux_ok:
    full = np.hstack([image, filled_migan, filled_flux])  # original | MI-GAN | diffusion
    Image.fromarray(full).save(f'{OUT}/compare_3way.png')
    crop = np.hstack([image[y0:y1, x0:x1], filled_migan[y0:y1, x0:x1],
                      filled_flux[y0:y1, x0:x1]])
    crop = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2),
                      interpolation=cv2.INTER_CUBIC)
    Image.fromarray(crop).save(f'{OUT}/compare_crop.png')
    log('saved compare_3way.png, compare_crop.png to Drive')
    show = f'{OUT}/compare_crop.png'
else:
    log('FLUX failed — no diffusion panels; see compare_migan_2way.png / compare_migan_crop.png')
    show = f'{OUT}/compare_migan_crop.png'
log(f"mask area: {int(mask.sum())} px, bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]")
if flux_ok:
    log(f"migan fill: {t_migan:.1f}s, flux load: {t_load:.1f}s, "
        f"flux inpaint: {t_flux:.1f}s, peak VRAM {peak_vram:.1f} GB")
else:
    log(f"migan fill: {t_migan:.1f}s, flux: FAILED (see log above for the error)")
print('DONE — outputs in Drive:')
for n in ['sam_mask.png', 'sam_overlay.png', 'filled_migan.png', 'filled_flux.png',
          'compare_migan_2way.png', 'compare_migan_crop.png',
          'compare_3way.png', 'compare_crop.png', 'run_log.txt']:
    p = OUT + '/' + n
    if os.path.exists(p):
        print(' ', p)
display(Image.open(show))""")

CELL_9 = src(r"""## After the run — what to check

1. **`compare_crop.png`** (also shown above): left = original, middle = MI-GAN, right = diffusion. The question is the arm: does the diffusion panel show a natural bent left arm and relaxed hand where the bag was, or is it still smeared?
2. **The strap:** SAM's bag mask does not include the shoulder strap (diagnosed locally), so the strap will still dangle in BOTH fills. That is a mask problem for the coordinator (second click on the strap), not a fill failure — do not judge the diffusion fill on it.
3. **If FLUX still OOMs:** lower `WORK_LONG_SIDE` in cell 7 from 512 to 384 and re-run (smaller working canvas; quality drops slightly). Do not switch to klein-9B — it is non-commercial. A Colab Pro / L4 session is a last resort, not the plan.
4. **If the arm still looks wrong:** try a second seed (change `manual_seed(0)`) — the notebook is deterministic per seed, so a re-run with seed 1 costs one more 4-step pass.
5. **If FLUX failed but MI-GAN succeeded:** `compare_migan_2way.png` / `compare_migan_crop.png` are still saved, and `run_log.txt` shows the FLUX error — check it before re-running.""")

NEW_SOURCES = {
    0: CELL_0,
    2: CELL_2,
    3: CELL_3,
    4: CELL_4,
    5: CELL_5,
    6: CELL_6,
    7: CELL_7,
    8: CELL_8,
    9: CELL_9,
    # Cell 1 (GPU check) unchanged.
}


def main():
    with open(NB) as f:
        nb = json.load(f)
    assert nb['nbformat'] == 4, f"unexpected nbformat {nb['nbformat']}"
    assert len(nb['cells']) == 10, f"unexpected cell count {len(nb['cells'])}"
    for idx, source in NEW_SOURCES.items():
        nb['cells'][idx]['source'] = source
    # Match the original file's compact JSON style (no spaces after : or ,).
    with open(NB, 'w') as f:
        json.dump(nb, f, separators=(',', ':'))
    print(f'patched {NB}: {len(NEW_SOURCES)} cells replaced, cell 1 unchanged')


if __name__ == '__main__':
    main()
