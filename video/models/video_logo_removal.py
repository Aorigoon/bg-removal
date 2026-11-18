"""Video logo removal model (Phase 1 v1).

From-scratch architecture, no pretrained weights:

    frame -> encoder (4 stages, residual blocks, GroupNorm)
          -> 1x1 projection to temporal channels
          -> ConvGRU (temporal memory; zero state = single-image mode)
          -> 1x1 projection back
          -> logo detection head (FPN-lite, shared design with logo/)
          -> FFC inpainting decoder (LaMa-style Fourier blocks) with skip
             connections and the predicted mask as extra input
          -> clean frame + logo mask

Single images work too: forward_image() / forward(frame, hidden=None)
runs with a zero hidden state, so the model behaves like an image model.

Config (default): base=64 -> channels [64, 128, 256, 512], temporal
channels 256. Parameter count is printed by video/smoke_test.py and must
land in the 22-30M range; adjust `base` / `temp_channels` if it does not.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.ffc import FFCResBlock, ResBlock, _norm
from shared.logo_detection import LogoDetectionHead
from shared.temporal import ConvGRUCell


class _Downsample(nn.Module):
    """Stride-2 3x3 conv + norm + ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.norm = _norm(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _UpBlock(nn.Module):
    """Upsample x2, concat skip, reduce channels, residual processing."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_ffc: bool = False):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            _norm(out_ch),
            nn.ReLU(inplace=True),
        )
        self.block = FFCResBlock(out_ch) if use_ffc else ResBlock(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(self.reduce(x))


class VideoLogoRemoval(nn.Module):
    """Remove logos/watermarks from video frames with temporal consistency."""

    def __init__(self, base: int = 64, temp_channels: int = 256, blocks: int = 2):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.c1, self.c2, self.c3, self.c4 = c1, c2, c3, c4
        self.temp_channels = temp_channels

        # --- Encoder ---
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 7, stride=2, padding=3),
            _norm(c1),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(*[ResBlock(c1) for _ in range(blocks)])
        self.down2 = _Downsample(c1, c2)
        self.stage2 = nn.Sequential(*[ResBlock(c2) for _ in range(blocks)])
        self.down3 = _Downsample(c2, c3)
        self.stage3 = nn.Sequential(*[ResBlock(c3) for _ in range(blocks)])
        self.down4 = _Downsample(c3, c4)
        self.stage4 = nn.Sequential(*[ResBlock(c4) for _ in range(blocks)])

        # --- Temporal memory at the bottleneck ---
        self.proj_in = nn.Conv2d(c4, temp_channels, kernel_size=1)
        self.gru = ConvGRUCell(temp_channels, temp_channels)
        self.proj_out = nn.Conv2d(temp_channels, c4, kernel_size=1)

        # --- Logo detection (shared head design, see shared/logo_detection.py) ---
        self.detect = LogoDetectionHead([c4, c3, c2, c1], inner=96)

        # --- Inpainting decoder ---
        # The predicted mask is fed in at the bottleneck so the decoder
        # knows what to fill (same idea as LaMa's mask input).
        self.mask_in = nn.Conv2d(c4 + 1, c4, kernel_size=1)
        self.up1 = _UpBlock(c4, c3, c3, use_ffc=True)   # 1/16 -> 1/8
        self.up2 = _UpBlock(c3, c2, c2, use_ffc=True)   # 1/8  -> 1/4
        self.up3 = _UpBlock(c2, c1, c1, use_ffc=False)  # 1/4  -> 1/2
        self.out_conv = nn.Sequential(
            nn.Conv2d(c1, 32, 3, padding=1),
            _norm(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(
        self, frame: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One frame.

        Args:
            frame: (B, 3, H, W) float in [0, 1].
            hidden: ConvGRU state (B, temp_channels, H/16, W/16) or None
                (zeros — single-image mode).

        Returns:
            (clean_frame (B, 3, H, W) in [0, 1],
             logo_mask (B, 1, H, W) in [0, 1],
             new_hidden)
        """
        h, w = frame.shape[2:]
        f1 = self.stage1(self.stem(frame))          # H/2
        f2 = self.stage2(self.down2(f1))            # H/4
        f3 = self.stage3(self.down3(f2))            # H/8
        f4 = self.stage4(self.down4(f3))            # H/16

        temp = self.gru(self.proj_in(f4), hidden)
        f4t = self.proj_out(temp)

        mask_half = self.detect([f4t, f3, f2, f1])  # H/2
        mask = F.interpolate(mask_half, size=(h, w), mode="bilinear",
                             align_corners=False)

        # The decoder gets a THRESHOLDED + DETACHED mask. Why: in the v2
        # training run the raw predicted mask was noisy (mean 0.09 vs ~1%
        # true logo pixels) and feeding it straight into the decoder
        # corrupted the reconstruction — PSNR fell 22.07 -> 18.4 and the
        # output turned desaturated grey blur. Thresholding means the
        # decoder only trusts confident detections; detaching stops the
        # decoder's gradients from flowing back into the detection head
        # (the head learns from its own BCE+Dice loss only).
        mask_bottleneck = F.interpolate(mask, size=f4t.shape[2:], mode="bilinear",
                                        align_corners=False)
        mask_bottleneck = (mask_bottleneck > 0.5).float().detach()
        x = self.mask_in(torch.cat([f4t, mask_bottleneck], dim=1))
        x = self.up1(x, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        clean = torch.sigmoid(self.out_conv(x))
        return clean, mask, temp

    def forward_image(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single image (or first frame): zero hidden state."""
        clean, mask, _ = self.forward(frame, hidden=None)
        return clean, mask

    def forward_clip(
        self, clip: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A whole clip: (B, T, 3, H, W) -> (clean, mask, final hidden)."""
        outs, masks = [], []
        for t in range(clip.size(1)):
            clean, mask, hidden = self.forward(clip[:, t], hidden)
            outs.append(clean)
            masks.append(mask)
        return torch.stack(outs, dim=1), torch.stack(masks, dim=1), hidden


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = VideoLogoRemoval()
    print(f"VideoLogoRemoval params: {count_params(m) / 1e6:.2f}M")
    x = torch.randn(1, 3, 256, 256)
    clean, mask, h = m(x)
    print(f"frame {tuple(x.shape)} -> clean {tuple(clean.shape)}, "
          f"mask {tuple(mask.shape)}, hidden {tuple(h.shape)}")
    clip = torch.randn(1, 4, 3, 256, 256)
    c, mk, _ = m.forward_clip(clip)
    print(f"clip {tuple(clip.shape)} -> clean {tuple(c.shape)}, mask {tuple(mk.shape)}")
