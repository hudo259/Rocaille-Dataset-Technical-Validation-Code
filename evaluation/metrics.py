from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class SegmentationMetrics:
    """
    The metrics used are all based on the values of the confusion matrix. Most of the logic in here is
    for building it.
    """
    confusion: torch.Tensor

    @property
    def num_classes(self) -> int:
        return int(self.confusion.shape[0])

    def as_dict(self) -> dict:
        c = self.confusion.double()
        tp = c.diag()
        fp = c.sum(0) - tp
        fn = c.sum(1) - tp
        tn = c.sum() - (tp + fp + fn)

        def div(num, den):
            # Handle dividing by 0
            out = torch.full_like(num, float("nan"), dtype=torch.double)
            valid = den > 0
            out[valid] = num[valid] / den[valid]
            return out

        iou = div(tp, tp + fp + fn)
        dice = div(2 * tp, 2 * tp + fp + fn)
        precision = div(tp, tp + fp)
        recall = div(tp, tp + fn)
        accuracy = div(tp + tn, torch.full_like(tp, c.sum()))

        fg_iou = iou[1:]
        fg_dice = dice[1:]
        return {
            "iou": [float(x) for x in iou],
            "dice": [float(x) for x in dice],
            "precision": [float(x) for x in precision],
            "recall": [float(x) for x in recall],
            "accuracy": [float(x) for x in accuracy],
            "foreground_miou": float(torch.nanmean(fg_iou)),
            "foreground_mdice": float(torch.nanmean(fg_dice)),
            "pixel_accuracy": float(tp.sum() / c.sum()) if c.sum() > 0 else float("nan"),
            "confusion": c.long().tolist(),
        }


class ConfusionMatrix:
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        pred = pred.detach().to("cpu", torch.int64).reshape(-1)
        target = target.detach().to("cpu", torch.int64).reshape(-1)

        valid = (target >= 0) & (target < self.num_classes)
        idx = target[valid] * self.num_classes + pred[valid]
        binc = torch.bincount(idx, minlength=self.num_classes ** 2)

        self.matrix += binc.reshape(self.num_classes, self.num_classes)

    def metrics(self) -> SegmentationMetrics:
        return SegmentationMetrics(self.matrix.clone())

    def reset(self) -> None:
        self.matrix.zero_()
