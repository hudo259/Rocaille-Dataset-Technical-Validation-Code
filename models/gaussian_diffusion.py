"""
NOTE: This is based on the implementation from lucidrains: https://github.com/lucidrains/denoising-diffusion-pytorch/tree/main
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract(a: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    out = a.gather(0, t)
    return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    scale = 1000 / timesteps
    return torch.linspace(scale * 1e-4, scale * 2e-2, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    a = torch.cos((t + s) / (1 + s) * math.pi * 0.5).square()
    a = a / a[0]
    betas = 1 - (a[1:] / a[:-1])
    return betas.clamp(0, 0.999)


def sigmoid_beta_schedule(
    timesteps: int,
    start: float = -3,
    end: float = 3,
    tau: float = 1,
) -> torch.Tensor:
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    a = (-((t * (end - start) + start) / tau).sigmoid() + v_end) / (v_end - v_start)
    a = a / a[0]
    betas = 1 - (a[1:] / a[:-1])
    return betas.clamp(0, 0.999)


class GaussianDiffusionLoss(nn.Module):
    """Sample a diffusion timestep and train the model on a MSE objective.

    Input images must already be float tensors(!) in the *same normalized input
    space used for downstream segmentation*. 

    NOTE: No [0,1] -> [-1,1] remapping is performed here. Keeping x0 in the shared
    downstream input space removes a preprocessing-distribution mismatch 
    (dataloader and augmentation pipeline) we observed that puts the DDPM-initialized encoder
    at an unnecessary disadvantage.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        timesteps: int = 1000,
        objective: Literal["pred_v", "pred_x0", "pred_noise"] = "pred_v",
        beta_schedule: Literal["sigmoid", "cosine", "linear"] = "sigmoid",
        min_snr_loss_weight: bool = False,
        min_snr_gamma: float = 5.0,
    ):
        super().__init__()
        if objective not in {"pred_v", "pred_x0", "pred_noise"}:
            raise ValueError(objective)
        self.model = model
        self.objective = objective
        self.num_timesteps = timesteps

        if beta_schedule == "sigmoid":
            betas = sigmoid_beta_schedule(timesteps)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        elif beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(beta_schedule)

        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        snr = ac / (1 - ac)
        maybe = snr.clone()
        if min_snr_loss_weight:
            maybe.clamp_(max=min_snr_gamma)

        if objective == "pred_noise":
            weight = maybe / snr
        elif objective == "pred_x0":
            weight = maybe
        else:
            weight = maybe / (snr + 1)

        self.register_buffer("sqrt_alphas_cumprod", ac.sqrt().float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - ac).sqrt().float())
        self.register_buffer("loss_weight", weight.float())

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def predict_v(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise
            - _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected (B,3,H,W), got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError(f"DDPM input must be floating point, got {images.dtype}")
        if not torch.isfinite(images).all():
            raise FloatingPointError("DDPM input contains NaN or Inf")
        b = images.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=images.device)

        # x0 is already in the exact normalized representation used by the
        # downstream segmentation models. Do not remap or clip it here.
        x0 = images
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = self.model(xt, t)

        if self.objective == "pred_noise":
            target = noise
        elif self.objective == "pred_x0":
            target = x0
        else:
            target = self.predict_v(x0, t, noise)

        per_pixel = F.mse_loss(pred, target, reduction="none")
        per_sample = per_pixel.flatten(1).mean(1)
        return (per_sample * _extract(self.loss_weight, t, per_sample.shape)).mean()
