"""Generate the PLAIN SAM mask for the 05 handbag (eval retest, 23 Nov).

Reproduces the 22 Nov Colab plain-mask case: predict_point on the bag body
only (click 300,530), NO detect_with_details pass — so the strap and loop
handles are NOT in the mask. Expected area ~12,285 px (Colab cell 5).

Uses the chunked-attention patch (probe_handles.patch_sam_attention) so the
embed does not OOM-kill on this VM. Saves:
  finetune/diffusion-full/eval-retest/mask_05_plain.png
and prints area + bbox for verification.
"""
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTIC = os.path.join(HERE, "..", "agentic")
sys.path.insert(0, AGENTIC)

from probe_handles import patch_sam_attention  # noqa: E402
patch_sam_attention()

from sam_detect import load_sam, predict_point  # noqa: E402

ROOT = os.path.join(HERE, "..")
WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_b_01ec64.pth")
IMG = os.path.join(ROOT, "test-images", "05_person_street.jpg")
OUT_DIR = os.path.join(HERE, "diffusion-full", "eval-retest")
os.makedirs(OUT_DIR, exist_ok=True)

t0 = time.time()
predictor = load_sam(WEIGHTS, device="cpu")
print(f"SAM loaded in {time.time() - t0:.1f}s", flush=True)

image = np.array(Image.open(IMG).convert("RGB"))
print("image:", image.shape, flush=True)

t0 = time.time()
predictor.set_image(image)
print(f"embed in {time.time() - t0:.1f}s", flush=True)

mask = predict_point(predictor, 300, 530)
area = int(mask.sum())
ys, xs = np.where(mask)
bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
print(f"PLAIN mask area: {area} px ({area / mask.size * 100:.2f}%), "
      f"bbox x[{bbox[0]},{bbox[2]}] y[{bbox[1]},{bbox[3]}]", flush=True)

Image.fromarray((mask.astype(np.uint8) * 255), "L").save(
    os.path.join(OUT_DIR, "mask_05_plain.png"))
print("saved mask_05_plain.png", flush=True)

# Also save a highlight overlay for the eye check.
from sam_detect import highlight  # noqa: E402
Image.fromarray(highlight(image, mask)).save(
    os.path.join(OUT_DIR, "mask_05_plain_highlight.png"))
print("saved mask_05_plain_highlight.png", flush=True)
