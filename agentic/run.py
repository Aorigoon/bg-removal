"""Thin CLI for the agentic background-removal wrapper v1.

Usage:
  python run.py --image photo.jpg --out out/
  python run.py --image photo.jpg --out out/ --clicks 120,340;500,200 --names hat;sign
  python run.py --image photo.jpg --mask mask.png --out out/   # skip BiRefNet
  python run.py --image photo.jpg --out out/ --object-remove \
      --clicks 300,530 --names handbag --device cpu   # SAM detect + fill

--mask runs the whole pipeline on a ready-made mask (no BiRefNet call).
--object-remove skips BiRefNet entirely: each click is SAM-detected
(highlight saved), removed, and the hole filled (MI-GAN, Telea fallback).
The Detail agent adds thin attached parts (straps, handles) to the
detection unless --no-details is given. --fill-method picks the fill:
"verified" (Fill Checker + retry, default), "plain" (no checker), or
"diffusion" (FLUX.2-klein-4B inpaint — needs a CUDA GPU).
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_bg
from agentic_bg import TaskList, cut, process, remove_and_fill

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPO = os.path.join(HERE, "..", "birefnet")
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "weights", "BiRefNet-general.safetensors")
DEFAULT_SAM_WEIGHTS = os.path.join(HERE, "..", "weights", "sam_vit_b_01ec64.pth")


def parse_clicks(text):
    return [tuple(int(v) for v in pair.split(",")) for pair in text.split(";") if pair]


def main():
    ap = argparse.ArgumentParser(description="Agentic background removal v1")
    ap.add_argument("--image", required=True, help="input image")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mask", help="ready-made mask PNG (0-255); skips BiRefNet")
    ap.add_argument("--clicks", default="", help='"x,y;x,y" points of objects to remove')
    ap.add_argument("--names", default="", help='"name;name" for the clicks (optional)')
    ap.add_argument("--task-list", help="task_list.json path (default: <out>/task_list.json)")
    ap.add_argument("--object-remove", action="store_true",
                    help="SAM detect + remove + fill each click (skips BiRefNet)")
    ap.add_argument("--sam-weights", default=DEFAULT_SAM_WEIGHTS)
    ap.add_argument("--fill-weights", default=None,
                    help="MI-GAN ONNX file (default: ../weights/migan_pipeline_v2.onnx)")
    ap.add_argument("--no-details", dest="details", action="store_false",
                    help="skip the Detail agent (thin attached parts)")
    ap.add_argument("--fill-method", default="verified",
                    choices=["verified", "plain", "diffusion"],
                    help="fill: verified (checker + retry), plain, diffusion (GPU)")
    ap.add_argument("--diffusion-prompt", default=None,
                    help="prompt for --fill-method diffusion (default: posture-aware)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    image = np.array(Image.open(args.image).convert("RGB"))
    task_list = TaskList(args.task_list or os.path.join(args.out, "task_list.json"))
    clicks = parse_clicks(args.clicks)
    names = [n for n in args.names.split(";") if n]

    if args.object_remove:
        from sam_detect import load_sam
        predictor = load_sam(args.sam_weights, device=args.device)
        filled, report = remove_and_fill(
            image, task_list, predictor, clicks, names=names,
            fill_weights=args.fill_weights, out_dir=args.out,
            use_details=args.details, fill_method=args.fill_method,
            diffusion_prompt=args.diffusion_prompt)
        Image.fromarray(filled, "RGB").save(
            os.path.join(args.out, "removed_filled.png"))
    else:
        if args.mask:
            mask = np.array(Image.open(args.mask).convert("L")).astype(np.float32) / 255.0
        else:
            mask = cut(image, args.weights, args.repo, device=args.device)
        mask, report = process(image, mask, task_list, clicks=clicks, names=names)
        rgba = np.dstack([image, (mask * 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(os.path.join(args.out, "cutout.png"))
        Image.fromarray((mask * 255).astype(np.uint8), "L").save(
            os.path.join(args.out, "mask.png"))

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if not report["all_verified"]:
        pending = [e["name"] for e in task_list.pending()]
        print(f"NOT FINISHED — still pending: {pending}")
        return 1
    print("Done — every listed object verified removed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
