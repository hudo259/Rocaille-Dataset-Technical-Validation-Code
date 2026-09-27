from __future__ import annotations

import csv
import json
from pathlib import Path
from functools import lru_cache
from enum import Enum

import numpy as np
import torch
from torchvision.utils import save_image
from torchvision.io import write_png

from data.rocaille import load_full_sheet, pair_segmentation_paths
from .metrics import ConfusionMatrix
from .tiling import tiled_logits

class MaskColoring(Enum):
    ALL = 0
    VOLUTES = 1
    COMBS = 2

#so these tensors don't get reconstructed every call...
#(this is one of the very few instances where C++'s templates would've made life a bit easier)
@lru_cache(maxsize=None)
def _get_color_palette(coloring: MaskColoring) -> torch.Tensor:
    match coloring:
        case MaskColoring.ALL:
            colors = [
                [255, 255, 255], # bg
                [255, 107, 107], #volute
                [78, 205, 196] #comb
            ]
        case MaskColoring.VOLUTES:
            colors = [
                [255, 255, 255], # bg
                [255, 107, 107], #volute
                [255, 255, 255], # combs hidden
            ]
        case MaskColoring.COMBS:
            colors = [
                [255, 255, 255], # bg
                [255, 255, 255], # volutes hidden
                [78, 205, 196] #comb
            ]
        case _:
            raise ValueError("Unknown coloring parameter")

    return torch.tensor(colors, dtype=torch.uint8)

class FullImageEvaluator:
    def __init__(
        self,
        *,
        image_dir: str | Path,
        mask_dir: str | Path,
        split: str | Path,
        device: torch.device,
        num_classes: int = 3,
        tile_size: int = 1024,
        overlap: float = 0.5,
        mask_suffix: str = "",
        amp: bool = True,
        transform=None,
        save_predictions_dir: str | None):
        """
        Evaluate on the full image by decomposing it into tiles, evaluating the tiles and then recombining the
        prediction mask tiles into the full prediction mask. If there is overlap, overlapping prediction logits of the
        tiles are combined via spatial tent weighting and normalized by the accumulated weights.
        """

        self.pairs = pair_segmentation_paths(
            split, image_dir, mask_dir, mask_suffix=mask_suffix
        )
        self.device = device
        self.num_classes = num_classes
        self.tile_size = tile_size
        self.overlap = overlap
        self.amp = amp
        self.transform = transform
        self.save_predictions_dir = save_predictions_dir


    def _save_predictions(self, name: str, pred: torch.Tensor, target: torch.Tensor, image: torch.Tensor) -> None:
        """
        Save the input images (full images) and output prediction masks (full masks, after recombination of the tiles) and 
        ground truth (target) prediction masks.
        """
        output_dir = Path(self.save_predictions_dir) / name
        output_dir.mkdir(parents=True, exist_ok=True)

        pred_cpu = pred.detach().cpu()
        target_cpu = target.detach().cpu()

        def _colorize_mask(mask: torch.Tensor, coloring: MaskColoring) -> torch.Tensor:
            palette = _get_color_palette(coloring)

            # mask [H, W] -> [H, W, 3]
            rgb = palette[mask.long()]

            # torchvision write expects [C, H, W]
            return rgb.permute(2, 0, 1)

        # raw semantic prediction
        write_png(pred_cpu.to(torch.uint8).unsqueeze(0), str(output_dir / f"{name}_prediction_raw.png"))
        # colorized semantic prediction ([H, W] -> [3, H, W]
        colors_all = _get_color_palette(MaskColoring.ALL)
        colors_volutes = _get_color_palette(MaskColoring.VOLUTES)
        colors_combs = _get_color_palette(MaskColoring.COMBS)

        write_png(_colorize_mask(pred_cpu, MaskColoring.ALL),
                  str(output_dir / f"{name}_prediction_colorized_all.png")
                  )
        write_png(_colorize_mask(pred_cpu, MaskColoring.VOLUTES),
                  str(output_dir / f"{name}_prediction_colorized_volutes.png")
                  )
        write_png(_colorize_mask(pred_cpu, MaskColoring.COMBS),
                  str(output_dir / f"{name}_prediction_colorized_combs.png")
                  )

        # raw target labels
        write_png(target_cpu.to(torch.uint8).unsqueeze(0), str(output_dir / f"{name}_target_raw.png"))
        # colorized target labels
        write_png(_colorize_mask(target_cpu, MaskColoring.ALL), 
                  str(output_dir / f"{name}_target_colorized_all.png")
                  )
        write_png(_colorize_mask(target_cpu, MaskColoring.VOLUTES), 
                  str(output_dir / f"{name}_target_colorized_volutes.png")
                  )
        write_png(_colorize_mask(target_cpu, MaskColoring.COMBS), 
                  str(output_dir / f"{name}_target_colorized_combs.png")
                  )

        # visualization of input image
        # we need to de-normalize it first (we used imagenet values)
        mean = torch.tensor([0.485, 0.456, 0.406], device=image.device)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=image.device)[:, None, None]

        image_visualization = (image * std + mean).clamp(0, 1)
        save_image(image_visualization.cpu(), output_dir / f"{name}.png")


    def evaluate(self, model: torch.nn.Module) -> dict:
        global_cm = ConfusionMatrix(self.num_classes)
        per_sheet = []

        for image_path, mask_path, image_name in self.pairs:
            image, target = load_full_sheet(
                image_path, mask_path, transform=self.transform
            )
            logits = tiled_logits(
                model,
                image,
                device=self.device,
                num_classes=self.num_classes,
                tile_size=self.tile_size,
                overlap=self.overlap,
                amp=self.amp,
            )
            pred = logits.argmax(0)
            if pred.shape != target.shape:
                raise RuntimeError(
                    f"prediction/target shape mismatch for {image_path.name}: "
                    f"{tuple(pred.shape)} vs {tuple(target.shape)}"
                )

            sheet_cm = ConfusionMatrix(self.num_classes)
            sheet_cm.update(pred, target)
            metrics = sheet_cm.metrics().as_dict()
            metrics["sheet"] = image_path.stem
            per_sheet.append(metrics)
            global_cm.update(pred, target)

            if self.save_predictions_dir:
                self._save_predictions(image_name, pred, target, image)

        global_metrics = global_cm.metrics().as_dict()
        fg = np.array([m["foreground_miou"] for m in per_sheet], dtype=np.float64)
        finite = fg[np.isfinite(fg)]
        distribution = {
            "n_sheets": len(per_sheet),
            "mean_foreground_miou": float(finite.mean()) if finite.size else float("nan"),
            "std_foreground_miou": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
            "median_foreground_miou": float(np.median(finite)) if finite.size else float("nan"),
            "min_foreground_miou": float(finite.min()) if finite.size else float("nan"),
            "max_foreground_miou": float(finite.max()) if finite.size else float("nan"),
        }

        return {"global": global_metrics, "distribution": distribution, "per_sheet": per_sheet}


def write_results(result: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    with (output_dir / "per_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sheet",
            "iou_background",
            "iou_volute",
            "iou_comb",
            "foreground_miou",
            "dice_volute",
            "dice_comb",
            "foreground_mdice",
        ])
        for m in result["per_sheet"]:
            writer.writerow([
                m["sheet"],
                m["iou"][0], m["iou"][1], m["iou"][2], m["foreground_miou"],
                m["dice"][1], m["dice"][2], m["foreground_mdice"],
            ])
