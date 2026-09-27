from __future__ import annotations

import math

import torch


def build_update_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    total_updates: int,
    warmup_updates: int = 0,
    warmup_start_factor: float = 0.01,
    poly_power: float = 1.0,
):
    """Build an optimizer-update-based LR scheduler.

    The scheduler is stepped once immediately after every optimizer.step().
    LambdaLR applies factor(0) at construction, so the first optimizer
    update already uses the requested warm-up start factor.
    """

    if scheduler_name not in {"cosine", "poly", "none"}:
        raise ValueError(f"unknown scheduler: {scheduler_name}")
    if total_updates <= 0:
        raise ValueError("total_updates must be positive")
    if not 0 <= warmup_updates < total_updates:
        raise ValueError(
            f"warmup_updates must be in [0, total_updates); got {warmup_updates}/{total_updates}"
        )
    if not 0 < warmup_start_factor <= 1:
        raise ValueError("warmup_start_factor must be in (0,1]")
    if poly_power <= 0:
        raise ValueError("poly_power must be positive")

    decay_updates = max(1, total_updates - warmup_updates)

    def factor(update: int) -> float:
        # update=0 is the LR used for the first optimizer update.
        if warmup_updates > 0 and update < warmup_updates:
            progress = update / warmup_updates
            return warmup_start_factor + (1.0 - warmup_start_factor) * progress

        if scheduler_name == "none":
            return 1.0

        progress = (update - warmup_updates) / decay_updates
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_name == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return (1.0 - progress) ** poly_power

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)
