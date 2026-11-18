"""Logo detection head: predicts a per-pixel logo mask.

SHARED by the image logo-removal model (logo/) and the video model
(video/): both tasks need to find the logo before removing it, so the head
lives here in shared/ instead of being duplicated.

Design: lightweight FPN. Lateral 1x1 convs bring every encoder scale to a
common channel count, then a top-down path upsamples the deep (semantic)
features and adds the shallow (detailed) ones, so the mask is both
accurate about *where* the logo is and sharp at its edges.

Input: encoder feature maps, deepest first, e.g. [f16, f8, f4, f2].
Output: mask at the resolution of the shallowest feature map, values in
[0, 1]. Callers upsample to full frame size.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogoDetectionHead(nn.Module):
    def __init__(self, in_channels: list[int], inner: int = 96):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, inner, kernel_size=1) for c in in_channels]
        )
        self.smooth = nn.ModuleList(
            [nn.Conv2d(inner, inner, kernel_size=3, padding=1) for _ in in_channels]
        )
        self.out = nn.Sequential(
            nn.Conv2d(inner, inner // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, inner // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(inner // 2, 1, kernel_size=1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = self.smooth[0](self.lateral[0](feats[0]))
        for lat, sm, f in zip(self.lateral[1:], self.smooth[1:], feats[1:]):
            x = F.interpolate(x, size=f.shape[2:], mode="bilinear", align_corners=False)
            x = sm(x + lat(f))
        return torch.sigmoid(self.out(x))
