from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TileSpec:
    y: int
    x: int
    valid_h: int
    valid_w: int


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]

    starts = list(range(0, length - tile + 1, stride))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)

    return starts


def tile_specs(height: int, width: int, tile_size: int, overlap: float) -> list[TileSpec]:
    if not (0 <= overlap < 1):
        raise ValueError("overlap must be in [0,1)")

    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    specs = []
    for y in _starts(height, tile_size, stride):
        for x in _starts(width, tile_size, stride):
            specs.append(
                TileSpec(
                    y=y,
                    x=x,
                    valid_h=min(tile_size, height - y),
                    valid_w=min(tile_size, width - x),
                )
            )

    return specs


def extract_tile(image_chw: torch.Tensor, spec: TileSpec, tile_size: int) -> torch.Tensor:
    tile = image_chw[:, spec.y : spec.y + spec.valid_h, spec.x : spec.x + spec.valid_w]
    pad_h = tile_size - tile.shape[-2]
    pad_w = tile_size - tile.shape[-1]

    if pad_h or pad_w:
        tile = F.pad(tile, (0, pad_w, 0, pad_h), mode="replicate")

    return tile


def pyramid_weight(tile_size: int, floor: float = 1e-3) -> torch.Tensor:
    """
    Positive separable tent weight: center receives highest confidence while
    borders remain non-zero, avoiding normalization singularities.

    This follows the general principle of window-weighted reconstruction for 
    overlapping segmentation patches, in which border predictions receive 
    lower weight to reduce tile-boundary artifacts:

    Pielawski, Nicolas, and Carolina Wählby. 
    "Introducing Hann windows for reducing edge-effects in patch-based image segmentation." 
    PloS one 15.3 (2020): e0229839.
    """
    coord = torch.linspace(-1.0, 1.0, tile_size)
    one = (1.0 - coord.abs()).clamp_min(floor)
    return torch.outer(one, one)

#the inference_mode decorator indeed seems to be faster than no_grad...
@torch.inference_mode()
def tiled_logits(
    model: torch.nn.Module,
    image_chw: torch.Tensor,
    *,
    device: torch.device,
    num_classes: int,
    tile_size: int = 1024,
    overlap: float = 0.5,
    amp: bool = True,
) -> torch.Tensor:
    """Run tiled inference and merge *logits* on CPU.

    Returns a CPU float32 tensor [C,H,W]. Argmax must be applied only after
    merging, *NEVER* tile-by-tile.
    """
    if image_chw.ndim != 3:
        raise ValueError(f"expected CHW image, got {tuple(image_chw.shape)}")

    _, h, w = image_chw.shape
    specs = tile_specs(h, w, tile_size, overlap)
    weight_full = pyramid_weight(tile_size)
    accum = torch.zeros((num_classes, h, w), dtype=torch.float32)
    norm = torch.zeros((h, w), dtype=torch.float32)

    model.eval()
    use_amp = amp and device.type == "cuda"
    for spec in specs:
        tile = extract_tile(image_chw, spec, tile_size).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(tile)

        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if logits.shape != (1, num_classes, tile_size, tile_size):
            raise RuntimeError(f"unexpected tile logits shape {tuple(logits.shape)}")

        logits = logits[0].float().cpu()
        vh, vw = spec.valid_h, spec.valid_w
        weight = weight_full[:vh, :vw]
        accum[:, spec.y : spec.y + vh, spec.x : spec.x + vw] += logits[:, :vh, :vw] * weight
        norm[spec.y : spec.y + vh, spec.x : spec.x + vw] += weight

    eps = torch.finfo(norm.dtype).eps
    return accum / norm.clamp_min(eps).unsqueeze(0)
