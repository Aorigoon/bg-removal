"""Training loop for the video logo-removal model.

Losses (all computed on [0, 1] tensors):
- mask: BCE + Dice on the predicted logo mask.
- recon: L1 on the whole frame + extra weight on the hole (masked region),
  so the model spends capacity where it matters.
- temporal: L1 between the output's frame-to-frame change and the clean
  clip's frame-to-frame change — penalises flicker directly.

Data is generated on the fly (see video/data/dataset.py): every sample is
a fresh random logo placement/motion/opacity over a random clean clip.

Usage (from the repo root):
    python -m video.train --davis-root /kaggle/input/davis2017 \
        --logo-bank /kaggle/working/logo_bank --epochs 5 --out runs/v1
"""

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from video.data.clean_videos import (
    frames_from_image,
    list_davis_videos,
    load_frame_sequence,
)
from video.data.dataset import SyntheticVideoLogoDataset
from video.data.logodet3k import load_logo_bank
from video.data.paths import resolve_dataset_arg
from video.data.synth_logos import generate_logo_bank
from video.data.synth_video import save_contact_sheet
from video.models.video_logo_removal import VideoLogoRemoval, count_params


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.reshape(pred.size(0), -1)
    target = target.reshape(target.size(0), -1)
    inter = (pred * target).sum(1)
    return 1 - (2 * inter + eps) / (pred.sum(1) + target.sum(1) + eps)


def temporal_loss(out: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Penalise frame-to-frame changes that the clean clip does not have."""
    if out.size(1) < 2:
        return out.sum() * 0.0
    return F.l1_loss(out[:, 1:] - out[:, :-1], clean[:, 1:] - clean[:, :-1])


def compute_losses(model_out, batch, w_mask=1.0, w_rec=1.0, w_hole=2.0, w_temp=0.5,
                   pos_weight: float = 20.0):
    """Losses for one clip batch.

    pos_weight: logos cover ~1% of pixels. Plain BCE lets the detection
    head converge to the lazy optimum "predict 0 everywhere" (BCE ~0.06,
    Dice 1.0, total ~1.06 — exactly the plateau seen in the 200-step v1
    run, mask IoU 0.0). A positive weight of ~20 makes missing a logo
    pixel expensive, so the head must find the logos.

    The hole loss is normalised by the mask area (mean over masked pixels
    only). Averaging it over the whole frame dilutes it ~100x and it
    provides almost no gradient.
    """
    clean_out, mask_pred, _ = model_out
    clean, mask = batch["clean"], batch["mask"]
    # Pos-weighted BCE on the sigmoid mask output (mask_pred is already a
    # probability, so plain binary_cross_entropy has no pos_weight knob).
    eps = 1e-6
    bce = -(
        pos_weight * mask * torch.log(mask_pred.clamp_min(eps))
        + (1 - mask) * torch.log((1 - mask_pred).clamp_min(eps))
    ).mean()
    dice = dice_loss(mask_pred, mask).mean()
    mask_loss = bce + dice
    l1 = F.l1_loss(clean_out, clean)
    hole = (F.l1_loss(clean_out, clean, reduction="none") * mask).sum() / mask.sum().clamp(min=1)
    rec_loss = l1 + w_hole * hole
    temp = temporal_loss(clean_out, clean)
    total = w_mask * mask_loss + w_rec * rec_loss + w_temp * temp
    return total, {
        "mask": mask_loss.item(), "bce": bce.item(), "dice": dice.item(),
        "l1": l1.item(), "hole": hole.item(), "temp": temp.item(),
        "total": total.item(),
        "mask_mean": mask_pred.mean().item(), "mask_max": mask_pred.max().item(),
    }


def build_clean_video_fns(davis_root, image_dir, clip_len, size):
    """Return a list of callables: rng -> (T, H, W, 3) uint8 clean clip."""
    fns = []
    if davis_root:
        videos = list_davis_videos(davis_root)
        for v in videos:
            def make_fn(folder=v):
                def fn(rng: random.Random):
                    files = sorted(folder.glob("*.jpg"))
                    start = rng.randint(0, max(0, len(files) - clip_len))
                    return load_frame_sequence(folder, start, clip_len, size)
                return fn
            fns.append(make_fn())
    if image_dir:
        imgs = sorted(Path(image_dir).glob("*.jpg")) + sorted(Path(image_dir).glob("*.png"))
        from PIL import Image
        for p in imgs:
            def make_fn(path=p):
                def fn(rng: random.Random):
                    with Image.open(path) as im:
                        return frames_from_image(im.convert("RGB"), clip_len, size, rng)
                return fn
            fns.append(make_fn())
    if not fns:
        raise ValueError("no clean video sources: pass --davis-root or --image-dir")
    return fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--davis-root", default=None)
    ap.add_argument("--image-dir", default=None)
    ap.add_argument("--logo-bank", default=None, help="dir of PNG logo crops")
    ap.add_argument("--synth-logos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--clip-len", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    size = (args.size, args.size)
    davis_root = resolve_dataset_arg(args.davis_root, "davis2017", "davis-2017")
    logo_bank = resolve_dataset_arg(args.logo_bank, "logo_bank")
    fns = build_clean_video_fns(davis_root, args.image_dir, args.clip_len, size)
    print(f"clean video sources: {len(fns)}")
    logos = generate_logo_bank(args.synth_logos, seed=args.seed)
    if logo_bank:
        logos += load_logo_bank(logo_bank)
    print(f"logo bank: {len(logos)} logos")

    ds = SyntheticVideoLogoDataset(
        fns, logos, clip_len=args.clip_len, size=size,
        length=args.steps_per_epoch * args.batch_size, seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, drop_last=True)

    model = VideoLogoRemoval(base=args.base).to(device)
    print(f"model params: {count_params(model) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    out_dir = Path(args.out)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model.forward_clip(batch["watermarked"])
            loss, parts = compute_losses(out, batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 10 == 0:
                el = time.time() - t0
                print(f"step {step}/{total_steps} ep {epoch} "
                      f"total {parts['total']:.4f} mask {parts['mask']:.4f} "
                      f"l1 {parts['l1']:.4f} hole {parts['hole']:.4f} "
                      f"temp {parts['temp']:.4f} ({el:.0f}s)", flush=True)
            if step % 50 == 0:
                save_sample(out, batch, out_dir / "samples" / f"step{step}.png")
        ckpt = out_dir / "checkpoints" / f"epoch{epoch}.pt"
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "opt": opt.state_dict()}, ckpt)
        print(f"saved {ckpt}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


def save_sample(out, batch, path):
    """Save a contact sheet of the first clip in the batch."""
    import numpy as np

    clean_out, mask_pred, _ = out
    clip = {
        "watermarked": (batch["watermarked"][0].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8),
        "clean": (clean_out[0].detach().permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8),
        "mask": mask_pred[0, :, 0].detach().cpu().numpy(),
    }
    # Contact sheet rows are clean/output/mask; reuse the helper by
    # putting the model output where "clean" goes and the watermarked
    # input where "watermarked" goes.
    sheet_clip = {"watermarked": clip["watermarked"], "clean": clip["clean"],
                  "mask": clip["mask"]}
    save_contact_sheet(sheet_clip, path)


if __name__ == "__main__":
    main()
