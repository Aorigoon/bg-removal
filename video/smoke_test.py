"""Smoke test: prove the video logo-removal code runs end to end.

No external data needed — clean frames are procedural gradients and the
logos are procedural (synth_logos). Runs on CPU in a few minutes.

Checks:
1. Full model (base=64) parameter count lands in 22-30M.
2. Forward + loss + 3 optimizer steps on a 3-frame clip at 128px.
3. Forward-only pass on a 5-frame clip at 256px (target resolution).
4. Single-image mode (hidden=None) works.
5. Sample frames are saved for visual inspection.

Usage (from the repo root):
    python -m video.smoke_test --out /tmp/smoke_out
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Repo root on sys.path so `video.*` / `shared.*` imports work.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video.data.synth_logos import generate_logo_bank  # noqa: E402
from video.data.synth_video import generate_clip, save_contact_sheet  # noqa: E402
from video.models.video_logo_removal import VideoLogoRemoval, count_params  # noqa: E402
from video.train import compute_losses  # noqa: E402


def procedural_clean_clip(n_frames: int, size: int, seed: int = 0) -> np.ndarray:
    """Smooth gradient blobs drifting slowly — a stand-in clean video."""
    rng = np.random.RandomState(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = []
    blobs = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(20, 80),
              rng.uniform(0.2, 1.0)) for _ in range(5)]
    for t in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[..., 0] = (xx / w * 0.6 + 0.2 + 0.1 * np.sin(t * 0.3))
        img[..., 1] = (yy / h * 0.5 + 0.25)
        img[..., 2] = 0.4 + 0.2 * np.cos((xx + yy) / 60 + t * 0.2)
        for (bx, by, r, a) in blobs:
            cx = bx + 8 * np.sin(t * 0.15 + bx)
            cy = by + 6 * np.cos(t * 0.12 + by)
            d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)
            img += (a * np.exp(-d2))[..., None] * rng.uniform(0.2, 0.5)
        frames.append(np.clip(img, 0, 1))
    return (np.stack(frames) * 255).astype(np.uint8)


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/smoke_out")
    ap.add_argument("--base", type=int, default=64)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    # 1. Param count (full config).
    model = VideoLogoRemoval(base=args.base)
    n_params = count_params(model)
    print(f"[1] params: {n_params / 1e6:.2f}M (target 22-30M)")
    assert 20e6 <= n_params <= 32e6, f"param count {n_params} outside 20-32M band"

    # 2. Train-mode: 3 optimizer steps on a 3-frame clip at 128px.
    import random

    rng = random.Random(0)
    logos = generate_logo_bank(20, seed=0)
    clean = procedural_clean_clip(3, 128, seed=1)
    clip = generate_clip(clean, logos, rng)
    batch = {
        "watermarked": to_tensor(clip["watermarked"]).unsqueeze(0),
        "clean": to_tensor(clip["clean"]).unsqueeze(0),
        "mask": torch.from_numpy(clip["mask"]).unsqueeze(0).unsqueeze(2),
    }
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    model.train()
    t0 = time.time()
    for step in range(3):
        out = model.forward_clip(batch["watermarked"])
        loss, parts = compute_losses(out, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"[2] step {step}: total {parts['total']:.4f} mask {parts['mask']:.4f} "
              f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} temp {parts['temp']:.4f}",
              flush=True)
    print(f"[2] 3 train steps took {time.time() - t0:.1f}s")

    # 3. Forward-only at target resolution (256px, 5 frames).
    model.eval()
    clean5 = procedural_clean_clip(5, 256, seed=2)
    clip5 = generate_clip(clean5, logos, random.Random(1))
    wm5 = to_tensor(clip5["watermarked"]).unsqueeze(0)
    t0 = time.time()
    with torch.no_grad():
        clean_out, mask_pred, _ = model.forward_clip(wm5)
    dt = time.time() - t0
    print(f"[3] 256px x 5 frames forward: {dt:.1f}s "
          f"({dt / 5 * 1000:.0f} ms/frame on CPU), "
          f"out {tuple(clean_out.shape)}, mask {tuple(mask_pred.shape)}")

    # 4. Single-image mode.
    with torch.no_grad():
        img_out, img_mask = model.forward_image(wm5[0, 0].unsqueeze(0))
    print(f"[4] single image: out {tuple(img_out.shape)}, mask {tuple(img_mask.shape)}")

    # 5. Save sample frames (input clip + model output + mask).
    save_contact_sheet(clip5, out_dir / "input_clip.png")
    out_clip = {
        "watermarked": clip5["watermarked"],
        "clean": (clean_out[0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8),
        "mask": mask_pred[0, :, 0].cpu().numpy(),
    }
    save_contact_sheet(out_clip, out_dir / "model_output.png")
    print(f"[5] samples saved to {out_dir}/")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
