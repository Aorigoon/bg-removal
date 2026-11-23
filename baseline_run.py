#!/usr/bin/env python3
"""Baseline BiRefNet inference (NO agentic loop) on the test images.

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  STATUS: WRITTEN BUT NOT YET RUN — DO NOT RUN UNTIL THE USER APPROVES.     !!
!!  The cloned BiRefNet repo (./birefnet/) failed an execution-risk check,    !!
!!  so no BiRefNet code may be imported, loaded, or executed until the user   !!
!!  explicitly approves. This script is ready to run once that approval       !!
!!  exists and a matching checkpoint is present (see --ckpt).                 !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

What it does (once approved):
  * Loads a base BiRefNet checkpoint and runs plain single-pass inference
    (no agentic loop, no refinement) on every image in ./test-images/.
  * For each input image NAME.ext it writes to --output (default
    ./baseline_outputs/):
      - NAME_cutout.png   : RGBA cutout (original RGB + soft mask as alpha)
      - NAME_mask.png     : grayscale alpha mask (0-255)
      - NAME_compare.jpg  : side-by-side original | cutout on checkerboard

API notes (from reading, not running, birefnet/inference.py, dataset.py,
config.py and utils.py):
  * Model:  models.birefnet.BiRefNet(bb_pretrained=False)
  * Weights: torch.load(ckpt, map_location='cpu', weights_only=True), then
    utils.check_state_dict() (strips 'module.' / '_orig_mod.' prefixes),
    then model.load_state_dict().
  * Preprocessing (dataset.MyData, is_train=False): resize so W and H are
    multiples of 32 (round down), ToTensor, Normalize with ImageNet
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].
  * Forward: model(inputs)[-1].sigmoid() -> (1, 1, H, W) float mask;
    upsampled back to the original size with bilinear interpolation
    (align_corners=True), exactly as inference.py does.
  * Config in this clone: task DIS5K, backbone swin_v1_l, default input
    size (1024, 1024). The checkpoint MUST match this config's backbone
    (swin_v1_l) or load_state_dict will fail on shape mismatch.

Usage (after approval):
  python baseline_run.py --ckpt ./weights/birefnet-general.pth
  python baseline_run.py --ckpt ./weights/birefnet-general.pth --device cpu
  python baseline_run.py --ckpt ./weights/birefnet-general.pth --resolution 1024x1024
"""

import argparse
import os
import sys

# BiRefNet repo lives next to this script; its modules import each other
# as top-level modules (e.g. `from config import Config`), so the repo dir
# must be on sys.path.
HERE = os.path.dirname(os.path.abspath(__file__))
BIREFNET_DIR = os.path.join(HERE, "birefnet")
sys.path.insert(0, BIREFNET_DIR)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from models.birefnet import BiRefNet  # noqa: E402  (BiRefNet code - do not run unapproved)
from utils import check_state_dict  # noqa: E402


# ImageNet normalization used by dataset.py (MyData.transform_image).
_PREPROC = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_VALID_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def load_model(ckpt_path, device):
    """Build BiRefNet and load a checkpoint, mirroring inference.py main().

    Accepts both .pth (torch.load) and .safetensors (safetensors.torch)
    checkpoints; our downloaded weights are .safetensors.
    """
    model = BiRefNet(bb_pretrained=False)
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(ckpt_path, device="cpu")
    else:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = check_state_dict(state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_mask(model, image_rgb, device, resolution=None):
    """Run one image through the model; return a float mask (H, W) in [0, 1].

    image_rgb: PIL RGB image at original size.
    resolution: optional (W, H) to resize to before inference; None means
        keep the original size rounded down to multiples of 32, as
        dataset.py does for validation images.
    """
    orig_w, orig_h = image_rgb.size
    if resolution is not None:
        infer_w, infer_h = resolution
    else:
        infer_w, infer_h = (orig_w // 32) * 32, (orig_h // 32) * 32
    resized = image_rgb.resize((infer_w, infer_h), Image.BILINEAR)
    tensor = _PREPROC(resized).unsqueeze(0).to(device)
    with torch.no_grad():
        # model() returns a list of multi-scale predictions; the last one
        # is the final mask (inference.py: model(inputs)[-1].sigmoid()).
        pred = model(tensor)[-1].sigmoid().to(torch.float32)
    mask = torch.nn.functional.interpolate(
        pred, size=(orig_h, orig_w), mode="bilinear", align_corners=True
    )
    return mask[0, 0].cpu().numpy().astype(np.float32)


def make_checkerboard(w, h, cell=16):
    """Light-grey/white checkerboard, the standard transparency backdrop."""
    yy, xx = np.mgrid[0:h, 0:w]
    board = ((xx // cell) + (yy // cell)) % 2
    light, dark = 255, 204
    grey = np.where(board == 0, light, dark).astype(np.uint8)
    return np.stack([grey, grey, grey], axis=-1)


def save_outputs(image_rgb, mask, out_prefix):
    """Write cutout (RGBA), mask (grey PNG) and side-by-side comparison."""
    rgb = np.asarray(image_rgb)  # (H, W, 3), uint8
    alpha = np.clip(mask * 255.0, 0, 255).astype(np.uint8)  # (H, W)

    # 1) Cutout: original RGB + soft mask as alpha channel.
    rgba = np.dstack([rgb, alpha])
    Image.fromarray(rgba, mode="RGBA").save(out_prefix + "_cutout.png")

    # 2) Mask as a grayscale PNG.
    Image.fromarray(alpha, mode="L").save(out_prefix + "_mask.png")

    # 3) Side-by-side: original | cutout composited on a checkerboard.
    h, w = alpha.shape
    checker = make_checkerboard(w, h)
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    composited = (rgb.astype(np.float32) * a + checker.astype(np.float32) * (1 - a))
    composited = composited.astype(np.uint8)
    gap = np.full((h, 8, 3), 255, dtype=np.uint8)  # white divider
    side_by_side = np.concatenate([rgb, gap, composited], axis=1)
    Image.fromarray(side_by_side, mode="RGB").save(
        out_prefix + "_compare.jpg", quality=92
    )


def find_default_ckpt():
    """Return the single checkpoint in ./weights/ if there is exactly one."""
    weights_dir = os.path.join(HERE, "weights")
    if not os.path.isdir(weights_dir):
        return None
    ckpts = sorted(
        f for f in os.listdir(weights_dir)
        if f.endswith(".pth") or f.endswith(".safetensors")
    )
    if len(ckpts) == 1:
        return os.path.join(weights_dir, ckpts[0])
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Baseline BiRefNet inference on ./test-images/ (no agentic loop)."
    )
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Path to a BiRefNet .pth checkpoint (must match this clone's "
             "config: swin_v1_l backbone). If omitted, uses ./weights/*.pth "
             "when it contains exactly one checkpoint.",
    )
    parser.add_argument(
        "--input", type=str, default=os.path.join(HERE, "test-images"),
        help="Folder of input images (default: ./test-images).",
    )
    parser.add_argument(
        "--output", type=str, default=os.path.join(HERE, "baseline_outputs"),
        help="Folder for cutout / mask / comparison outputs.",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Torch device, e.g. cuda:0 or cpu. Default: cuda if available, else cpu.",
    )
    parser.add_argument(
        "--resolution", type=str, default=None,
        help="Inference resolution as WxH, e.g. 1024x1024. Default: original "
             "size rounded down to multiples of 32 (as dataset.py does).",
    )
    args = parser.parse_args()

    ckpt = args.ckpt or find_default_ckpt()
    if not ckpt or not os.path.isfile(ckpt):
        parser.error(
            "No checkpoint found. Pass --ckpt <path-to-.pth> (a BiRefNet "
            "checkpoint matching this clone's swin_v1_l config), or place "
            "exactly one .pth file in ./weights/."
        )
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolution = None
    if args.resolution:
        try:
            w, h = args.resolution.lower().split("x")
            resolution = (int(w), int(h))
        except ValueError:
            parser.error("--resolution must look like 1024x1024")

    image_paths = sorted(
        os.path.join(args.input, f)
        for f in os.listdir(args.input)
        if f.endswith(_VALID_EXTS)
    )
    if not image_paths:
        parser.error(f"No images found in {args.input}")

    os.makedirs(args.output, exist_ok=True)
    print(f"Checkpoint: {ckpt}")
    print(f"Device: {device} | {len(image_paths)} image(s) | outputs -> {args.output}")

    model = load_model(ckpt, device)
    for path in image_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        image = Image.open(path).convert("RGB")
        mask = predict_mask(model, image, device, resolution)
        save_outputs(image, mask, os.path.join(args.output, name))
        print(f"  {name}: {image.size[0]}x{image.size[1]} -> cutout/mask/compare saved")
    print("Done.")


if __name__ == "__main__":
    main()
