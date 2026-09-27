"""
FiLM-conditioned timm backbone for ConvNeXtV2 / SwinV2.

FiLM paper:
    Perez, Ethan, et al. "Film: Visual reasoning with a general conditioning layer." 
    Proceedings of the AAAI conference on artificial intelligence. Vol. 32. No. 1. 2018.

We deliberately keep TIMM's encoder module structurally untouched so official ImageNet
weights are loaded by TIMM itself (pretrained=True).

Some implementation notes:
    Diffusion-time conditioning is being done in a parallel tree of zero-initialized FiLM gates.
    The encoder state-dict compatibility is kept exact between DDPM pre-training and
    segmentation so transfer uses `strict=True`.
    Feature layout is made explicit by architecture family. Never infer NCHW/NHWC
    from ambiguous tensor dimensions.
    Weight initialization (random/ImageNet) is being kept separate from task mode (segmentation/DDPM).

Recommended construction (mostly because I keep forgetting it):
    * Segmentation from scratch::

        backbone = FilmBackbone.for_segmentation(
            model_name, init=Init.RANDOM, img_size=1024
        )

    * Segmentation from ImageNet::

        backbone = FilmBackbone.for_segmentation(
            model_name, init=Init.IMAGENET, img_size=1024
        )

    * DDPM pre-training::

        time_cond = TimeConditioning()
        backbone = FilmBackbone.for_ddpm(model_name, img_size=1024,
                                         time_dim=time_cond.dim)
        t_embed = time_cond(t)
        features = backbone(x_t, t_embed=t_embed)

    * DDPM pre-training -> segmentation fine-tuning transfer::

        ddpm_state = ddpm_backbone.encoder_state_dict()
        seg_backbone = FilmBackbone.for_segmentation(
            model_name, init=Init.RANDOM, img_size=1024
        )
        seg_backbone.load_encoder_state_dict(ddpm_state)  # strict=True

IMPORTANT: TimeConditioning is intentionally *NOT* owned by FilmBackbone. The
DDPM top-level model should own one shared TimeConditioning module and pass its
embedding to both encoder FiLM gates and DDPM decoder gates. This prevents
shared time-conditioning parameters from appearing twice in manually assembled
optimizer parameter groups.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable, List, Sequence

import copy
import math

import timm
import torch
import torch.nn as nn


NUM_STAGES = 4
EXPECTED_REDUCTIONS = (4, 8, 16, 32)
TIME_EMBED_DIM = 256
EQUIV_ATOL = 1e-5
MAX_SINUSOID_PERIOD = 10000


class Init(Enum):
    """Encoder weight initialization only."""

    RANDOM = "random"
    IMAGENET = "imagenet"


class TimeMode(Enum):
    """Whether stage-level FiLM gates are active."""

    DISABLED = "disabled"
    ENABLED = "enabled"


class FeatureLayout(Enum):
    NCHW = "nchw"
    NHWC = "nhwc"


class TimeConditioning(nn.Module):
    """Sinusoidal diffusion-step embedding followed by a small MLP.

    A top-level DDPM model should own this module once and share the produced
    embedding with all FiLM gates in encoder and decoder.
    """

    def __init__(self, dim: int = TIME_EMBED_DIM):
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(
                f"time embedding dimension must be a positive even integer, got {dim}"
            )

        self.dim = dim
        self._mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"expected timesteps with shape (B,), got {tuple(t.shape)}")

        half = self.dim // 2
        freqs = torch.exp(
            -math.log(MAX_SINUSOID_PERIOD)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self._mlp(emb)


class FilmGate(nn.Module):
    """Per-stage FiLM modulation: x * (1 + gamma) + beta.

    The projection is zero-initialized, so the gate is an exact identity map
    at construction for every timestep embedding.
    """

    def __init__(self, time_dim: int, channels: int):
        super().__init__()
        self.time_dim = time_dim
        self.channels = channels

        self._proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, channels * 2),
        )
        nn.init.zeros_(self._proj[-1].weight)
        nn.init.zeros_(self._proj[-1].bias)

    def forward(self, x: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"FiLM expects NCHW features, got shape {tuple(x.shape)}")
        if t_embed.ndim != 2 or t_embed.shape[0] != x.shape[0]:
            raise ValueError(
                "time embedding must have shape (B, D) with the same batch size as x; "
                f"got x={tuple(x.shape)}, t_embed={tuple(t_embed.shape)}"
            )
        if t_embed.shape[1] != self.time_dim:
            raise ValueError(
                f"expected time embedding width {self.time_dim}, got {t_embed.shape[1]}"
            )

        gamma, beta = self._proj(t_embed).chunk(2, dim=-1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x * (1.0 + gamma) + beta


def _model_family(model_name: str) -> tuple[str, FeatureLayout]:
    """Return supported family and its timm feature layout.

    The two model families are deliberately explicit. This avoids ambiguous
    shape-based layout inference (e.g. an NHWC Swin tensor where H == C).
    """

    if model_name.startswith("swinv2_"):
        # Standard timm SwinV2 feature stages are NHWC.
        return "swinv2", FeatureLayout.NHWC
    if model_name.startswith("convnextv2_"):
        return "convnextv2", FeatureLayout.NCHW

    raise ValueError(
        "FilmBackbone is intentionally restricted to timm SwinV2 and ConvNeXtV2 "
        f"for this experiment. Got model_name={model_name!r}"
    )


def _create_encoder(model_name: str, pretrained: bool, img_size: int) -> nn.Module:
    """Create one of the two supported timm hierarchical encoders."""

    family, _ = _model_family(model_name)
    common = dict(
        pretrained=pretrained,
        features_only=True,
        out_indices=(0, 1, 2, 3),
        in_chans=3,
    )

    if family == "swinv2":
        # Configure the model for the actual fixed patch size used by this
        # experiment. Window size remains the one encoded by the model name.
        return timm.create_model(model_name, img_size=img_size, **common)

    # ConvNeXtV2 is fully convolutional and does not need img_size.
    return timm.create_model(model_name, **common)


def _convert_feature_layout(
    feature: torch.Tensor,
    *,
    layout: FeatureLayout,
    channels: int,
    reduction: int,
    input_hw: tuple[int, int],
) -> torch.Tensor:
    """Convert one known timm feature layout to NCHW and validate its shape."""

    if feature.ndim != 4:
        raise ValueError(f"expected a 4D feature tensor, got shape {tuple(feature.shape)}")

    if layout is FeatureLayout.NHWC:
        feature = feature.permute(0, 3, 1, 2).contiguous()
    else:
        feature = feature.contiguous()

    expected_h = input_hw[0] // reduction
    expected_w = input_hw[1] // reduction
    expected = (channels, expected_h, expected_w)
    actual = (feature.shape[1], feature.shape[2], feature.shape[3])

    if actual != expected:
        raise RuntimeError(
            "unexpected backbone feature shape after layout conversion: "
            f"expected (C,H,W)={expected} for reduction={reduction}, got {actual}"
        )

    return feature


def assert_unique_parameters(*parameter_groups: Iterable[nn.Parameter]) -> None:
    """Fail if manually assembled optimizer parameter groups contain duplicates."""

    params = [p for group in parameter_groups for p in group]
    ids = [id(p) for p in params]
    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "duplicate Parameter objects detected across optimizer parameter groups"
        )


class FilmBackbone(nn.Module):
    """Canonical timm encoder plus parallel, zero-initialized FiLM gates.

    Initialization and task mode are intentionally independent. There is no
    Init.DDPM: DDPM pre-training uses RANDOM weights + ENABLED FiLM.
    DDPM-initialized segmentation uses RANDOM weights + DISABLED FiLM followed
    by strict loading of a DDPM-pretrained encoder state dict.
    """

    def __init__(
        self,
        model_name: str,
        init: Init,
        img_size: int,
        *,
        time_dim: int = TIME_EMBED_DIM,
        default_mode: TimeMode,
    ):
        super().__init__()
        if img_size <= 0:
            raise ValueError(f"img_size must be positive, got {img_size}")
        if time_dim <= 0:
            raise ValueError(f"time_dim must be positive, got {time_dim}")

        self.model_name = model_name
        self.img_size = img_size
        self.time_dim = time_dim
        self._family, self._layout = _model_family(model_name)
        self._encoder = _create_encoder(model_name, init is Init.IMAGENET, img_size)

        channels = tuple(self._encoder.feature_info.channels())
        reductions = tuple(self._encoder.feature_info.reduction())

        if len(channels) != NUM_STAGES:
            raise RuntimeError(f"expected {NUM_STAGES} stages, got {len(channels)}")
        if reductions != EXPECTED_REDUCTIONS:
            raise RuntimeError(
                f"UPerNet/DDPM code expects stage reductions {EXPECTED_REDUCTIONS}, "
                f"got {reductions}"
            )

        self._gates = nn.ModuleList([FilmGate(time_dim, c) for c in channels])
        self._default_mode = default_mode

    @classmethod
    def for_segmentation(
        cls,
        model_name: str,
        *,
        init: Init,
        img_size: int,
        time_dim: int = TIME_EMBED_DIM,
    ) -> "FilmBackbone":
        """Construct a backbone for segmentation (FiLM disabled)."""

        return cls(
            model_name,
            init,
            img_size,
            time_dim=time_dim,
            default_mode=TimeMode.DISABLED,
        )

    @classmethod
    def for_ddpm(
        cls,
        model_name: str,
        *,
        img_size: int,
        time_dim: int = TIME_EMBED_DIM,
    ) -> "FilmBackbone":
        """Construct a randomly initialized backbone for DDPM pre-training."""

        return cls(
            model_name,
            Init.RANDOM,
            img_size,
            time_dim=time_dim,
            default_mode=TimeMode.ENABLED,
        )

    @property
    def channels(self) -> List[int]:
        return list(self._encoder.feature_info.channels())

    @property
    def reductions(self) -> List[int]:
        return list(self._encoder.feature_info.reduction())

    @property
    def default_mode(self) -> TimeMode:
        return self._default_mode

    def set_default_mode(self, mode: TimeMode) -> None:
        self._default_mode = mode

    def encoder_parameters(self):
        """Parameters of the canonical timm encoder only."""
        return self._encoder.parameters()

    def film_gate_parameters(self):
        """FiLM gate parameters only; no shared TimeConditioning parameters."""
        return self._gates.parameters()

    def encoder_state_dict(self) -> dict:
        """State dict intended for DDPM -> segmentation transfer."""
        return self._encoder.state_dict()

    def load_encoder_state_dict(self, state: dict) -> None:
        """Strictly load an encoder state dict produced by the same TIMM model."""
        self._encoder.load_state_dict(state, strict=True)

    def encoder_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return canonical encoder features, normalized to NCHW, without FiLM."""

        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"expected input shape (B,3,H,W), got {tuple(x.shape)}")

        input_hw = (x.shape[-2], x.shape[-1])
        raw = self._encoder(x)
        if len(raw) != NUM_STAGES:
            raise RuntimeError(f"expected {NUM_STAGES} features, got {len(raw)}")

        return [
            _convert_feature_layout(
                f,
                layout=self._layout,
                channels=c,
                reduction=r,
                input_hw=input_hw,
            )
            for f, c, r in zip(raw, self.channels, self.reductions)
        ]

    def forward(
        self,
        x: torch.Tensor,
        *,
        t_embed: torch.Tensor | None = None,
        mode: TimeMode | None = None,
    ) -> List[torch.Tensor]:
        features = self.encoder_features(x)

        active_mode = mode if mode is not None else self._default_mode
        if active_mode is TimeMode.DISABLED:
            return features

        if t_embed is None:
            raise ValueError(
                "t_embed must be provided when FiLM time conditioning is enabled"
            )
        if t_embed.ndim != 2 or t_embed.shape != (x.shape[0], self.time_dim):
            raise ValueError(
                f"expected t_embed shape {(x.shape[0], self.time_dim)}, "
                f"got {tuple(t_embed.shape)}"
            )

        return [gate(f, t_embed) for gate, f in zip(self._gates, features)]


@torch.no_grad()
def check_equiv(model_name: str, img_size: int, device: str | torch.device = "cpu") -> float:
    """Verify that zero-initialized FiLM leaves an ImageNet encoder unchanged."""

    device = torch.device(device)
    bare = _create_encoder(model_name, pretrained=True, img_size=img_size).to(device).eval()
    wrapped = FilmBackbone.for_segmentation(
        model_name, init=Init.IMAGENET, img_size=img_size
    ).to(device).eval()

    x = torch.randn(1, 3, img_size, img_size, device=device)
    input_hw = (img_size, img_size)
    _, layout = _model_family(model_name)
    ref = [
        _convert_feature_layout(
            f,
            layout=layout,
            channels=c,
            reduction=r,
            input_hw=input_hw,
        )
        for f, c, r in zip(bare(x), wrapped.channels, wrapped.reductions)
    ]

    got_disabled = wrapped(x, mode=TimeMode.DISABLED)
    random_embed = torch.randn(1, wrapped.time_dim, device=device)
    got_enabled = wrapped(x, t_embed=random_embed, mode=TimeMode.ENABLED)

    worst_disabled = max((a - b).abs().max().item() for a, b in zip(ref, got_disabled))
    worst_enabled = max((a - b).abs().max().item() for a, b in zip(ref, got_enabled))
    worst = max(worst_disabled, worst_enabled)

    assert worst < EQUIV_ATOL, f"wrapper is not identity at init: max abs diff={worst}"
    return worst


def check_encoder_transfer_after_updates(
    model_name: str,
    img_size: int,
    *,
    steps: int = 10,
    lr: float = 1e-5,
    device: str | torch.device = "cuda",
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> float:
    """Exercise the strict DDPM -> segmentation encoder transfer path.

    This is a sanity check to check the integration for serialization/transfer issues.
    It deliberately updates the source encoder for a few synthetic steps,
    strict-loads its state into a fresh segmentation backbone, and verifies that
    both encoders then produce identical features on the same input.
    """

    if steps < 1:
        raise ValueError("steps must be >= 1")

    device = torch.device(device)
    source = FilmBackbone.for_ddpm(model_name, img_size=img_size).to(device)
    source.train()
    opt = torch.optim.AdamW(source.encoder_parameters(), lr=lr)

    # Synthetic update path. Use a smaller batch of one because the real
    # experiment also operates at very small batch sizes.
    for _ in range(steps):
        x = torch.randn(1, 3, img_size, img_size, device=device)
        features = source.encoder_features(x)
        # Non-constant differentiable scalar touching every returned stage.
        loss = sum((f.square().mean() + 0.01 * f.mean()) for f in features)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    state = copy.deepcopy(source.encoder_state_dict())

    target = FilmBackbone.for_segmentation(
        model_name, init=Init.RANDOM, img_size=img_size
    ).to(device)
    target.load_encoder_state_dict(state)  # strict=True

    source.eval()
    target.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        ref = source.encoder_features(x)
        got = target.encoder_features(x)

    worst = max((a - b).abs().max().item() for a, b in zip(ref, got))
    for a, b in zip(ref, got):
        if not torch.allclose(a, b, atol=atol, rtol=rtol):
            raise AssertionError(
                f"strictly transferred encoder changed outputs; max abs diff={worst}"
            )
    return worst


if __name__ == "__main__":
    # Keep this deliberately light. The 1024x1024 pre-flight checks should be
    # run in the actual CUDA training environment before launching experiments.
    models = (
        "convnextv2_tiny.fcmae_ft_in1k",
        "swinv2_tiny_window8_256.ms_in1k",
    )
    for name in models:
        print(f"{name}: construct with img_size=256 for quick smoke testing")
        print(f"  FiLM identity max abs diff: {check_equiv(name, 256):.2e}")
