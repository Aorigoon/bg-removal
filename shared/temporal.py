"""Temporal memory for video models: ConvGRU.

A convolutional GRU keeps a hidden state (a feature map, not a vector)
across frames. This is what makes a video model different from an image
model applied frame by frame: the state carries what the previous frames
looked like, so the output stays stable instead of flickering.

Design follows RVM (Robust Video Matting, CVPR 2022), which uses the same
idea — recurrent state at the bottleneck — for real-time video matting.

Single images work too: call with hidden=None and the state starts as
zeros, so the model behaves like an image model.
"""

import torch
import torch.nn as nn


class ConvGRUCell(nn.Module):
    """One ConvGRU step: (input frame features, previous state) -> new state."""

    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        in_ch = input_channels + hidden_channels
        self.conv_z = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)
        self.conv_r = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)
        self.conv_h = nn.Conv2d(in_ch, hidden_channels, kernel_size, padding=padding)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
        if h is None:
            h = torch.zeros(
                x.size(0), self.hidden_channels, x.size(2), x.size(3),
                device=x.device, dtype=x.dtype,
            )
        combined = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.conv_z(combined))  # update gate
        r = torch.sigmoid(self.conv_r(combined))  # reset gate
        combined_r = torch.cat([x, r * h], dim=1)
        h_tilde = torch.tanh(self.conv_h(combined_r))
        return (1 - z) * h + z * h_tilde


def zero_state(batch: int, channels: int, height: int, width: int,
               device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Explicit zero hidden state (same as passing hidden=None)."""
    return torch.zeros(batch, channels, height, width, device=device, dtype=dtype)
