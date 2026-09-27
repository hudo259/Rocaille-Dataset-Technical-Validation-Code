"""
NOTE: This was originally based on lucidrain's code: https://github.com/lucidrains/denoising-diffusion-pytorch/tree/main
But has been heavily modified.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .film_backbone import FilmBackbone, TimeConditioning


def _groups(channels: int, maximum: int = 32) -> int:
    groups = min(maximum, channels)
    while channels % groups:
        groups //= 2
    return groups


class TimeResidualBlock(nn.Module):
    """Small diffusion residual block with additive timestep conditioning."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )
        # Stable diffusion-style residual initialization.
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(t_embed)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class DDPMDecoder(nn.Module):
    """Decode four hierarchical encoder features back to image resolution.

    This decoder exists only for the DDPM pretext task and is discarded after
    pre-training. The canonical encoder is the only component transferred to
    segmentation.
    """

    def __init__(
        self,
        feature_channels: Sequence[int],
        time_dim: int,
        out_channels: int = 3,
        widths: Sequence[int] = (256, 192, 128, 64, 32, 16),
    ):
        super().__init__()
        if len(feature_channels) != 4:
            raise ValueError("DDPMDecoder expects four encoder feature stages")
        if len(widths) != 6:
            raise ValueError("widths must contain six decoder widths")

        c0, c1, c2, c3 = feature_channels  # fine -> coarse
        w3, w2, w1, w0, wh, wf = widths

        self.deep = TimeResidualBlock(c3, w3, time_dim)
        self.fuse2 = TimeResidualBlock(w3 + c2, w2, time_dim)
        self.fuse1 = TimeResidualBlock(w2 + c1, w1, time_dim)
        self.fuse0 = TimeResidualBlock(w1 + c0, w0, time_dim)
        self.half_block = TimeResidualBlock(w0, wh, time_dim)
        self.full = TimeResidualBlock(wh, wf, time_dim)
        self.out_norm = nn.GroupNorm(_groups(wf), wf)
        self.out = nn.Conv2d(wf, out_channels, 3, padding=1)

    @staticmethod
    def _resize(x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)

    def forward(
        self,
        features: list[torch.Tensor],
        t_embed: torch.Tensor,
        output_hw: tuple[int, int],
    ) -> torch.Tensor:
        f0, f1, f2, f3 = features
        x = self.deep(f3, t_embed)

        x = self._resize(x, f2.shape[-2:])
        x = self.fuse2(torch.cat([x, f2], dim=1), t_embed)

        x = self._resize(x, f1.shape[-2:])
        x = self.fuse1(torch.cat([x, f1], dim=1), t_embed)

        x = self._resize(x, f0.shape[-2:])
        x = self.fuse0(torch.cat([x, f0], dim=1), t_embed)

        half_hw = (max(1, output_hw[0] // 2), max(1, output_hw[1] // 2))
        x = self._resize(x, half_hw)
        x = self.half_block(x, t_embed)

        x = self._resize(x, output_hw)
        x = self.full(x, t_embed)
        return self.out(F.silu(self.out_norm(x)))


class DDPMModel(nn.Module):
    """Random TIMM encoder + shared time embedding + FiLM + DDPM decoder."""

    def __init__(
        self,
        *,
        backbone_name: str,
        image_size: int,
        time_dim: int = 256,
        out_channels: int = 3,
    ):
        super().__init__()
        self.image_size = image_size
        self.time_conditioning = TimeConditioning(time_dim)
        self.backbone = FilmBackbone.for_ddpm(
            backbone_name,
            img_size=image_size,
            time_dim=time_dim,
        )
        self.decoder = DDPMDecoder(
            self.backbone.channels,
            time_dim=time_dim,
            out_channels=out_channels,
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x_t.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"DDPMModel was configured for {self.image_size}x{self.image_size}, "
                f"got {tuple(x_t.shape[-2:])}"
            )
        t_embed = self.time_conditioning(t)
        features = self.backbone(x_t, t_embed=t_embed)
        return self.decoder(features, t_embed, x_t.shape[-2:])

    def encoder_state_dict(self) -> dict:
        return self.backbone.encoder_state_dict()
