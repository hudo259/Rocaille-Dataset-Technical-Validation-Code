from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from .film_backbone import FilmBackbone, Init
from .upernet import UperNet


InitName = Literal["random", "imagenet", "ddpm"]


def _extract_encoder_state(checkpoint: object) -> dict:
    if not isinstance(checkpoint, dict):
        raise TypeError("DDPM checkpoint must be a dict containing 'encoder_state'.")
    if "encoder_state" not in checkpoint:
        raise KeyError(
            "DDPM checkpoint does not contain 'encoder_state'. "
            "Use checkpoints produced by train_ddpm.py."
        )

    state = checkpoint["encoder_state"]
    if not isinstance(state, dict):
        raise TypeError("checkpoint['encoder_state'] must be a state_dict.")

    return state


def build_segmentation_model(
    *,
    backbone_name: str,
    init: InitName,
    image_size: int,
    num_classes: int = 3,
    fpn_channels: int = 128,
    auxiliary: bool = True,
    aux_loss_weight: float = 0.4,
    ddpm_encoder_checkpoint: str | Path | None = None,
) -> UperNet:
    """Build one of the three controlled segmentation conditions.

    ImageNet weights are loaded only by TIMM (pretrained=True). DDPM weights
    are loaded only into the canonical encoder with strict=True.
    """

    if init not in {"random", "imagenet", "ddpm"}:
        raise ValueError(f"unknown initialization: {init}")

    timm_init = Init.IMAGENET if init == "imagenet" else Init.RANDOM
    backbone = FilmBackbone.for_segmentation(
        backbone_name,
        init=timm_init,
        img_size=image_size,
    )

    if init == "ddpm":
        if ddpm_encoder_checkpoint is None:
            raise ValueError("--ddpm-encoder-checkpoint is required for init=ddpm")

        ckpt = torch.load(ddpm_encoder_checkpoint, map_location="cpu", weights_only=False)
        backbone.load_encoder_state_dict(_extract_encoder_state(ckpt))  # strict=True

    return UperNet(
        backbone=backbone,
        feature_channels=None,
        num_classes=num_classes,
        fpn_channels=fpn_channels,
        auxiliary=auxiliary,
        aux_loss_weight=aux_loss_weight)
