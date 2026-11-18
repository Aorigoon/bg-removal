"""Fast Fourier Convolution (FFC) blocks, LaMa-style.

From-scratch implementation for the Aorigoon bg-removal project.
Reference: Suvorov et al., "Resolution-robust Large Mask Inpainting with
Fourier Convolutions" (WACV 2022) — LaMa.

Why Fourier convolutions for removal/inpainting: the Fourier branch gives
the network a global receptive field from the very first layer, so the
fill for a removed logo can use structure from anywhere in the frame, not
just the hole's neighbours. Plain convolutions only see a small local
window, which is why they smear on larger logos.

No pretrained weights are used anywhere here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierUnit(nn.Module):
    """Spectral transform: FFT -> 1x1 conv on [real, imag] -> inverse FFT.

    Input (B, C, H, W). Uses rfft2, so the frequency map is
    (B, C, H, W//2 + 1). The 1x1 conv mixes channels in the spectral
    domain; because each frequency bin is computed from the whole image,
    this is a global operation.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        fft = torch.fft.rfft2(x, norm="ortho")  # complex (B, C, H, W//2+1)
        stacked = torch.cat([fft.real, fft.imag], dim=1)
        out = self.conv(stacked)
        real, imag = torch.chunk(out, 2, dim=1)
        return torch.fft.irfft2(torch.complex(real, imag), s=(h, w), norm="ortho")


class FFC(nn.Module):
    """Fourier convolution: local branch + global (Fourier) branch.

    Input channels are split into a local part (plain 3x3 conv) and a
    global part (FourierUnit), with cross-connections in both directions.
    ratio_gin / ratio_gout: fraction of channels in the global branch.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        ratio_gin: float = 0.5,
        ratio_gout: float = 0.5,
    ):
        super().__init__()
        in_g = int(in_channels * ratio_gin)
        in_l = in_channels - in_g
        out_g = int(out_channels * ratio_gout)
        out_l = out_channels - out_g
        self.in_g, self.in_l = in_g, in_l
        padding = kernel_size // 2

        self.conv_l2l = (
            nn.Conv2d(in_l, out_l, kernel_size, padding=padding)
            if in_l and out_l
            else None
        )
        self.conv_l2g = (
            nn.Conv2d(in_l, out_g, kernel_size, padding=padding)
            if in_l and out_g
            else None
        )
        self.conv_g2l = (
            nn.Conv2d(in_g, out_l, kernel_size, padding=padding)
            if in_g and out_l
            else None
        )
        self.fu = FourierUnit(in_g, out_g) if in_g and out_g else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_l, x_g = x[:, : self.in_l], x[:, self.in_l :]
        out_l = 0
        out_g = 0
        if self.conv_l2l is not None:
            out_l = out_l + self.conv_l2l(x_l)
        if self.conv_g2l is not None:
            out_l = out_l + self.conv_g2l(x_g)
        if self.conv_l2g is not None:
            out_g = out_g + self.conv_l2g(x_l)
        if self.fu is not None:
            out_g = out_g + self.fu(x_g)
        return torch.cat([out_l, out_g], dim=1)


def _norm(channels: int) -> nn.Module:
    """GroupNorm (batch-size independent: video training uses tiny batches)."""
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class FFCResBlock(nn.Module):
    """Residual block with two FFC layers (LaMa's FFCResNet block)."""

    def __init__(self, channels: int, ratio_gin: float = 0.5, ratio_gout: float = 0.5):
        super().__init__()
        self.ffc1 = FFC(channels, channels, ratio_gin=ratio_gin, ratio_gout=ratio_gout)
        self.norm1 = _norm(channels)
        self.ffc2 = FFC(channels, channels, ratio_gin=ratio_gin, ratio_gout=ratio_gout)
        self.norm2 = _norm(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.ffc1(x)))
        out = self.norm2(self.ffc2(out))
        return self.act(x + out)


class ResBlock(nn.Module):
    """Plain residual block (3x3 convs + GroupNorm)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = _norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _norm(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(x + out)
