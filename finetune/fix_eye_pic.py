"""Fix-up: re-pick the eye_pic_00 / eye_pic_02 masks with manual clicks.

WHY: the grid pick (largest in-range SAM mask) chose BACKGROUND regions —
eye_pic_00 got the sky (25.6%), eye_pic_03 the floor (37%). The two
fixable cases get a click on the real object instead:
  eye_pic_00 — woman in the canoe (click on her life jacket)
  eye_pic_02 — centre vintage camera (click on its lens)
The other three picsum eye cases (mountain, planks, road/tunnel) have no
clear removable object; they stay as scene-region fill tests.

Run AFTER prep_full.py finishes (it overwrites eval_manifest.json at the
end, so this script updates the manifest entries afterwards).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

PROJECT = os.path.expanduser("~/workspace/bg-removal-agentic")
STAGE = os.path.join(PROJECT, "finetune", "staging_full")
sys.path.insert(0, os.path.join(PROJECT, "agentic"))

FIXES = {
    # name: (click_x, click_y) in the 512x512 image
    "eye_pic_00": (220, 300),  # woman's life jacket
    "eye_pic_02": (310, 240),  # centre camera lens
}


def log(msg):
    print(f"[fix] {msg}", flush=True)


def main():
    from sam_detect import (
        load_sam, detect_with_details, highlight,
    )
    try:
        from probe_handles import patch_sam_attention
        patch_sam_attention()
        log("SAM chunked-attention patch applied")
    except Exception as e:
        log(f"note: SAM attention patch unavailable ({e})")
    predictor = load_sam(os.path.join(PROJECT, "weights",
                                      "sam_vit_b_01ec64.pth"))
    log("SAM vit-b loaded")

    eye_dir = os.path.join(STAGE, "eval_eye")
    mpath = os.path.join(STAGE, "eval_manifest.json")
    with open(mpath) as f:
        manifest = json.load(f)

    for name, (cx, cy) in FIXES.items():
        path = os.path.join(eye_dir, name + ".jpg")
        img = np.array(Image.open(path).convert("RGB"))
        predictor.set_image(img)
        m = detect_with_details(predictor, img, cx, cy)
        frac = float(m.mean())
        Image.fromarray((m.astype(np.uint8)) * 255, "L").save(
            os.path.join(eye_dir, name + "_mask.png"))
        hl = highlight(img, m)
        Image.fromarray(hl).save(os.path.join(eye_dir, name + "_highlight.png"))
        log(f"{name}: click ({cx},{cy}) -> mask {int(m.sum())} px "
            f"({frac * 100:.1f}%)")
        for e in manifest["eval_eye"]:
            if e["name"] == name:
                e["mask_px"] = int(m.sum())
                e["mask_frac"] = round(frac, 4)
                e["mask_type"] = "sam_detail_manual_click"
                break

    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    log("manifest updated")


if __name__ == "__main__":
    main()
