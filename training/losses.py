from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundDiceLoss(nn.Module):
    """Soft multiclass Dice averaged over classes 1..C-1 (background excluded)."""

    def __init__(self, num_classes: int = 3, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = logits.softmax(dim=1)
        onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        probs = probs[:, 1:]
        onehot = onehot[:, 1:]
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class CrossEntropyDiceLoss(nn.Module):
    """Transparent CE + lambda * foreground Dice segmentation loss."""

    def __init__(
        self,
        num_classes: int = 3,
        dice_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = ForegroundDiceLoss(num_classes=num_classes)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, target) + self.dice_weight * self.dice(logits, target)
