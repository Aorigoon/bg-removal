"""PyTorch dataset: synthetic video logo-removal pairs, generated on the fly.

Each __getitem__ picks a random clean video, a random start frame, and
1-2 random logos, and returns a clip triple. Generating on the fly (rather
than pre-rendering a fixed set) means every epoch sees fresh logo
placements, motions and opacities — effectively unlimited data from a
small pool of clean videos + logos.

Clean videos are given as a list of *callables* returning (T, H, W, 3)
uint8 arrays, so DAVIS folders, mp4 files and still images can be mixed
(see clean_videos.py for the loaders).
"""

import random
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from video.data.synth_video import generate_clip

CleanVideoFn = Callable[[random.Random], np.ndarray]


class SyntheticVideoLogoDataset(Dataset):
    def __init__(
        self,
        clean_video_fns: list[CleanVideoFn],
        logo_bank: list,
        clip_len: int = 16,
        size: tuple[int, int] = (256, 256),
        length: int = 1000,
        seed: int = 0,
        max_logos: int = 2,
    ):
        self.clean_video_fns = clean_video_fns
        self.logo_bank = logo_bank
        self.clip_len = clip_len
        self.size = size
        self.length = length
        self.seed = seed
        self.max_logos = max_logos

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        # Deterministic per-index RNG: reproducible epochs, fresh samples.
        rng = random.Random(self.seed + idx)
        fn = rng.choice(self.clean_video_fns)
        clean = fn(rng)
        clip = generate_clip(clean, self.logo_bank, rng, max_logos=self.max_logos)

        def to_tensor(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2)

        return {
            "watermarked": to_tensor(clip["watermarked"]),  # (T, 3, H, W)
            "clean": to_tensor(clip["clean"]),
            "mask": torch.from_numpy(clip["mask"]).unsqueeze(1),  # (T, 1, H, W)
        }
