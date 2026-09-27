"""
UPerNet-style segmentation model for four-stage hierarchical TIMM backbones.

UperNet paper:
Xiao, Tete, et al. "Unified perceptual parsing for scene understanding." 
European conference on computer vision. 
Cham: Springer International Publishing, 2018.

TL;DR:
    backbone stages [1/4, 1/8, 1/16, 1/32]
        * PSP on coarsest stage
        * top-down FPN fusion
        * concatenate all pyramid levels at 1/4 resolution
        * fusion
        * main segmentation head
        * bilinear upsample to input resolution

During training an optional auxiliary FCN-style head can supervise the stride-16
(stage-3) backbone feature, following the common UPerNet training recipe. The
recommended total segmentation loss is:

    L = L_main + 0.4 * L_aux

where the same per-pixel loss definition is used for main and auxiliary logits.
(The auxiliary head is not used at inference time!)

Adaptations made for this project:
    * GroupNorm instead of BatchNorm because fine-tuning uses very small batches.
    * The global 1x1 PSP branch uses GroupNorm(1, C), avoiding very small groups
      with only a handful of values at spatial size 1x1.
    * Default FPN width is 128 rather than 256 to reduce decoder capacity,
      activation memory, and compute on 1024x1024 patches.
    * Raw logits are returned for CrossEntropyLoss.
    * Runtime checks enforce the four NCHW feature maps at reductions [4,8,16,32].
"""

from __future__ import annotations

from itertools import chain
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


MAX_NORM_GROUPS = 32
HEAD_DROPOUT = 0.1
EXPECTED_NUM_STAGES = 4
EXPECTED_REDUCTIONS = (4, 8, 16, 32)
DEFAULT_FPN_CHANNELS = 128
DEFAULT_AUX_LOSS_WEIGHT = 0.4


def _norm(channels: int) -> nn.Module:
    """GroupNorm with the largest <=32 group count that divides channels."""

    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


def _global_pool_norm(channels: int) -> nn.Module:
    """Stable normalization for a 1x1 pooled feature at batch size ~1."""

    return nn.GroupNorm(1, channels)


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        padding: int = 0,
        bias: bool = False,
        norm_layer=None):
        """Conv2d -> Norm -> ReLU"""
        norm = _norm(out_channels) if norm_layer is None else norm_layer(out_channels)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=bias,
            ),
            norm,
            nn.ReLU(inplace=True),
        )


class PSPModule(nn.Module):
    """Pyramid Pooling Module operating on the coarsest backbone stage."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_sizes: Sequence[int] = (1, 2, 3, 6),
    ):
        super().__init__()

        stages = []
        for size in pool_sizes:
            # At 1x1 spatial resolution with batch size 1, ordinary 32-group
            # GN would estimate each group from very few values. GN(1,C) uses
            # all channels for that global pooled branch and remains invariant to
            # batch-size.
            norm_layer = _global_pool_norm if size == 1 else None
            stages.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(size),
                    ConvNormAct(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        norm_layer=norm_layer,
                    ),
                )
            )
        self.stages = nn.ModuleList(stages)

        concat_channels = in_channels + out_channels * len(pool_sizes)
        self.bottleneck = ConvNormAct(
            concat_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"PSP expects NCHW input, got shape {tuple(x.shape)}")

        h, w = x.shape[-2:]
        pooled = [
            F.interpolate(
                stage(x),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            for stage in self.stages
        ]

        return self.bottleneck(torch.cat([x, *pooled], dim=1))


class FPNNeck(nn.Module):
    """Top-down feature pyramid and multi-scale fusion.

    Input order must be fine -> coarse. The final input is expected to be the
    PSP output and therefore already have `fpn_channels` channels.
    """

    def __init__(self, feature_channels: List[int], fpn_channels: int):
        super().__init__()
        if len(feature_channels) != EXPECTED_NUM_STAGES:
            raise ValueError(
                f"expected {EXPECTED_NUM_STAGES} feature stages, got {len(feature_channels)}"
            )

        # Lateral projections for the first three backbone stages. The fourth
        # stage has already been converted to fpn_channels by PSPModule.
        self.lateral = nn.ModuleList(
            [ConvNormAct(c, fpn_channels, kernel_size=1) for c in feature_channels[:-1]]
        )

        # One post-fusion 3x3 block for each of the first three pyramid levels.
        self.fpn_conv = nn.ModuleList(
            [
                ConvNormAct(fpn_channels, fpn_channels, kernel_size=3, padding=1)
                for _ in feature_channels[:-1]
            ]
        )

        self.fusion = ConvNormAct(
            len(feature_channels) * fpn_channels,
            fpn_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        if len(features) != EXPECTED_NUM_STAGES:
            raise ValueError(
                f"expected {EXPECTED_NUM_STAGES} feature tensors, got {len(features)}"
            )

        laterals = [proj(f) for proj, f in zip(self.lateral, features[:-1])]
        laterals.append(features[-1])  # PSP output, already fpn_channels

        # Top-down path: coarse -> fine.
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        pyramid = [conv(laterals[i]) for i, conv in enumerate(self.fpn_conv)]
        pyramid.append(laterals[-1])

        target_size = pyramid[0].shape[-2:]
        pyramid = [
            p
            if p.shape[-2:] == target_size
            else F.interpolate(p, size=target_size, mode="bilinear", align_corners=False)
            for p in pyramid
        ]

        return self.fusion(torch.cat(pyramid, dim=1))


class AuxiliaryFCNHead(nn.Module):
    """Small FCN-style auxiliary classifier for the stride-16 backbone feature."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        dropout: float = HEAD_DROPOUT,
    ):
        super().__init__()
        self.block = ConvNormAct(
            in_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
        )
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.block(x)))


class UperNet(nn.Module):
    """UPerNet-style segmentation model.

    The backbone must return four NCHW feature maps ordered fine -> coarse at
    strides [4, 8, 16, 32]. A FilmBackbone satisfies this interface.

    By default forward(x) returns only the main logits, preserving a simple
    inference API. During training call forward(x, return_aux=True) to obtain
    (main_logits, aux_logits) and optimize, e.g.:

        loss = main_loss(main_logits, target) + 0.4 * aux_loss(aux_logits, target)
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_channels: List[int] | None,
        num_classes: int,
        fpn_channels: int = DEFAULT_FPN_CHANNELS,
        *,
        auxiliary: bool = True,
        aux_loss_weight: float = DEFAULT_AUX_LOSS_WEIGHT,
        aux_channels: int | None = None,
    ):
        super().__init__()
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >=2, got {num_classes}")
        if fpn_channels <= 0:
            raise ValueError(f"fpn_channels must be positive, got {fpn_channels}")
        if aux_loss_weight < 0:
            raise ValueError(f"aux_loss_weight must be non-negative, got {aux_loss_weight}")

        self.backbone = backbone

        if feature_channels is None:
            if not hasattr(backbone, "channels"):
                raise ValueError("feature_channels=None requires backbone.channels")
            feature_channels = list(backbone.channels)
        else:
            feature_channels = list(feature_channels)

        if len(feature_channels) != EXPECTED_NUM_STAGES:
            raise ValueError(f"expected {EXPECTED_NUM_STAGES} feature channel values, got {feature_channels}")

        if hasattr(backbone, "channels") and list(backbone.channels) != feature_channels:
            raise ValueError(
                f"feature_channels={feature_channels} does not match "
                f"backbone.channels={list(backbone.channels)}")

        if hasattr(backbone, "reductions") and tuple(backbone.reductions) != EXPECTED_REDUCTIONS:
            raise ValueError(
                f"UPerNet expects reductions {EXPECTED_REDUCTIONS}, "
                f"got {tuple(backbone.reductions)}")

        self.feature_channels = feature_channels
        self.fpn_channels = fpn_channels
        self.num_classes = num_classes
        self.auxiliary = auxiliary
        self.aux_loss_weight = aux_loss_weight

        self.psp = PSPModule(feature_channels[-1], fpn_channels)
        self.fpn = FPNNeck(feature_channels, fpn_channels)
        self.head = nn.Sequential(
            nn.Dropout2d(HEAD_DROPOUT),
            nn.Conv2d(fpn_channels, num_classes, kernel_size=1)
        )

        if auxiliary:
            if aux_channels is None:
                aux_channels = fpn_channels
            self.aux_head = AuxiliaryFCNHead(
                in_channels=feature_channels[-2],  # stride-16 feature
                hidden_channels=aux_channels,
                num_classes=num_classes)
        else:
            self.aux_head = None

        self._init_decoder_weights()

    def _init_decoder_weights(self) -> None:
        # Only decoder/auxiliary modules are initialized here; pretrained
        # backbone weights are never touched.
        modules = [self.psp, self.fpn, self.head]
        if self.aux_head is not None:
            modules.append(self.aux_head)

        for module in modules:
            module.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.GroupNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def get_backbone_params(self):
        """Return only the canonical encoder parameters for segmentation."""
        if hasattr(self.backbone, "encoder_parameters"):
            return self.backbone.encoder_parameters()

        return self.backbone.parameters()

    def get_decoder_params(self):
        groups = [self.psp.parameters(), self.fpn.parameters(), self.head.parameters()]
        if self.aux_head is not None:
            groups.append(self.aux_head.parameters())

        return chain(*groups)

    def _validate_features(self, features: List[torch.Tensor], input_hw: tuple[int, int]) -> None:
        if len(features) != EXPECTED_NUM_STAGES:
            raise RuntimeError(f"backbone returned {len(features)} stages, expected {EXPECTED_NUM_STAGES}")

        for idx, (f, expected_channels, reduction) in enumerate(
            zip(features, self.feature_channels, EXPECTED_REDUCTIONS)):

            expected_hw = (input_hw[0] // reduction, input_hw[1] // reduction)
            if (
                f.ndim != 4
                or f.shape[1] != expected_channels
                or tuple(f.shape[-2:]) != expected_hw):

                raise RuntimeError(
                    f"stage {idx} must be NCHW with C={expected_channels}, "
                    f"HW={expected_hw}; got {tuple(f.shape)}"
                )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ):
        input_size = x.shape[-2:]
        features = list(self.backbone(x))
        self._validate_features(features, input_size)

        aux_logits = None
        if return_aux:
            if self.aux_head is None:
                raise RuntimeError("return_aux=True but auxiliary head is disabled")
            aux_logits = self.aux_head(features[-2])
            aux_logits = F.interpolate(
                aux_logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

        main_features = list(features)
        main_features[-1] = self.psp(main_features[-1])
        out = self.fpn(main_features)
        logits = self.head(out)
        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        if return_aux:
            return logits, aux_logits
        return logits


# Conventional spelling for new code while preserving the previous class name.
UPerNet = UperNet
