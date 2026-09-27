from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import torch

from augmentations.rocaille import build_eval_transform
from evaluation.evaluator import FullImageEvaluator, write_results
from models.factory import build_segmentation_model


def parse_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Full-sheet tiled Rocaille segmentation evaluation")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--masks-dir", type=str, required=True)
    p.add_argument("--split", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--mask-suffix", type=str, default="")
    p.add_argument("--patch-size", type=int, default=1024)
    p.add_argument("--fpn-channels", type=int, default=128)
    p.add_argument("--tile-overlap", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args()


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def binary_foreground_metrics(confusion) -> dict:
    """Collapse classes 1 (volute) and 2 (comb) into one foreground class.

    The input confusion matrix follows the evaluator convention:
    rows = ground-truth classes, columns = predicted classes.

    Inter-class volute<->comb confusions therefore count as true positives in
    this binary view because both classes are foreground.
    """
    cm = torch.as_tensor(confusion, dtype=torch.float64)
    if tuple(cm.shape) != (3, 3):
        raise ValueError(
            f"Expected a 3x3 confusion matrix for background/volute/comb, got {tuple(cm.shape)}"
        )

    tn = float(cm[0, 0].item())
    fp = float(cm[0, 1:].sum().item())
    fn = float(cm[1:, 0].sum().item())
    tp = float(cm[1:, 1:].sum().item())

    return {
        "binary_foreground_iou": _safe_div(tp, tp + fp + fn),
        "binary_foreground_dice": _safe_div(2.0 * tp, 2.0 * tp + fp + fn),
        "binary_foreground_precision": _safe_div(tp, tp + fp),
        "binary_foreground_recall": _safe_div(tp, tp + fn),
        "binary_foreground_specificity": _safe_div(tn, tn + fp),
        "binary_foreground_accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
        "binary_foreground_confusion": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def _add_binary_distribution(result: dict) -> None:
    """Add per-sheet distribution statistics for collapsed foreground IoU."""
    values = [
        float(sheet["binary_foreground_iou"])
        for sheet in result.get("per_sheet", [])
        if math.isfinite(float(sheet["binary_foreground_iou"]))
    ]
    if not values:
        return

    mean = sum(values) / len(values)
    # Match the usual descriptive population SD used for the existing
    # per-sheet distribution: describe these evaluated sheets, rather than
    # estimate a population parameter from them.
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / len(values))

    distribution = result.setdefault("distribution", {})
    distribution.update(
        {
            "mean_binary_foreground_iou": mean,
            "std_binary_foreground_iou": std,
            "median_binary_foreground_iou": statistics.median(values),
            "min_binary_foreground_iou": min(values),
            "max_binary_foreground_iou": max(values),
        }
    )


def add_binary_foreground_metrics(result: dict) -> None:
    """Augment evaluator output with a binary foreground-vs-background view."""
    global_metrics = result["global"]
    global_metrics.update(binary_foreground_metrics(global_metrics["confusion"]))

    for sheet in result.get("per_sheet", []):
        sheet.update(binary_foreground_metrics(sheet["confusion"]))

    _add_binary_distribution(result)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Full segmentation checkpoint contains all trained weights, so construct
    # random modules then strict-load the complete state.
    model = build_segmentation_model(
        backbone_name=args.backbone,
        init="random",
        image_size=args.patch_size,
        num_classes=3,
        fpn_channels=args.fpn_channels,
        auxiliary=True,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()

    evaluator = FullImageEvaluator(
        image_dir=args.images_dir,
        mask_dir=args.masks_dir,
        split=args.split,
        device=device,
        num_classes=3,
        tile_size=args.patch_size,
        overlap=args.tile_overlap,
        mask_suffix=args.mask_suffix,
        amp=args.amp,
        transform=build_eval_transform(),
        save_predictions_dir=args.output_dir if args.save_predictions else None,
    )
    result = evaluator.evaluate(model)

    # Secondary diagnostic: evaluate the same class predictions after
    # collapsing classes 1 and 2 into a single foreground class. This does not
    # rerun inference and does not replace the primary class foreground mIoU.
    add_binary_foreground_metrics(result)

    # Write only after adding the collapsed metrics so they are persisted in
    # metrics.json together with the original class results.
    write_results(result, args.output_dir)

    g = result["global"]
    print(f"IoU background={g['iou'][0]:.4f}")
    print(f"IoU volute={g['iou'][1]:.4f}")
    print(f"IoU comb={g['iou'][2]:.4f}")
    print(f"foreground mIoU={g['foreground_miou']:.4f}")
    print(f"foreground mDice={g['foreground_mdice']:.4f}")
    print(f"binary foreground IoU={g['binary_foreground_iou']:.4f}")
    print(f"binary foreground Dice={g['binary_foreground_dice']:.4f}")
    print(f"binary foreground precision={g['binary_foreground_precision']:.4f}")
    print(f"binary foreground recall={g['binary_foreground_recall']:.4f}")


if __name__ == "__main__":
    main()
