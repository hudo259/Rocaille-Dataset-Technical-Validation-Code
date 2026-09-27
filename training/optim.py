from __future__ import annotations

from collections.abc import Iterable

import torch


def _declared_no_decay_parameter_ids(encoder: torch.nn.Module) -> set[int]:
    """Resolve TIMM-style no-weight-decay declarations to Parameter identities.

    features_only=True may wrap the original timm model.  To remain robust
    across timm versions, inspect the encoder and all nested modules for
    no_weight_decay() / no_weight_decay_keywords() declarations and
    resolve names relative to the module that declared them.
    """

    encoder_named = dict(encoder.named_parameters())
    ids: set[int] = set()

    for module_prefix, module in encoder.named_modules():
        exact: set[str] = set()
        keywords: set[str] = set()

        fn = getattr(module, "no_weight_decay", None)
        if callable(fn):
            value = fn()
            if value is not None:
                exact.update(str(x) for x in value)

        fn = getattr(module, "no_weight_decay_keywords", None)
        if callable(fn):
            value = fn()
            if value is not None:
                keywords.update(str(x) for x in value)

        for local_name in exact:
            full_name = f"{module_prefix}.{local_name}" if module_prefix else local_name
            param = encoder_named.get(full_name)
            if param is not None:
                ids.add(id(param))

        if keywords:
            prefix = f"{module_prefix}." if module_prefix else ""
            for full_name, param in encoder_named.items():
                if prefix and not full_name.startswith(prefix):
                    continue
                relative_name = full_name[len(prefix):] if prefix else full_name
                if any(keyword in relative_name for keyword in keywords):
                    ids.add(id(param))

    return ids


def _is_no_decay(
    name: str,
    parameter: torch.nn.Parameter,
    *,
    declared_no_decay_ids: set[int],
) -> bool:
    # This matches the common ConvNeXt/Swin optimizer convention: biases and
    # 1-D scale/normalization parameters are not weight-decayed.  Explicit
    # TIMM model declarations are honored as well (e.g. position-bias terms).
    return (
        parameter.ndim <= 1
        or name.endswith(".bias")
        or id(parameter) in declared_no_decay_ids
    )


def build_segmentation_adamw(
    model: torch.nn.Module,
    *,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
) -> tuple[torch.optim.AdamW, list[dict]]:
    """Build AdamW with separate backbone/decoder and decay/no-decay groups.

    Only the canonical encoder and segmentation decoder are optimized.  The
    disabled FiLM gates stored in FilmBackbone are intentionally excluded.

    Returns the optimizer and a JSON-serializable summary of its parameter
    groups for run_config.json and diagnostics.
    """

    if lr <= 0:
        raise ValueError("lr must be positive")
    if backbone_lr_scale <= 0:
        raise ValueError("backbone_lr_scale must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")

    backbone_params = list(model.get_backbone_params())
    decoder_params = list(model.get_decoder_params())
    backbone_ids = {id(p) for p in backbone_params}
    decoder_ids = {id(p) for p in decoder_params}

    overlap = backbone_ids & decoder_ids
    if overlap:
        raise RuntimeError("optimizer backbone/decoder parameter groups overlap")

    encoder = getattr(getattr(model, "backbone", None), "_encoder", None)
    declared_no_decay_ids = (
        _declared_no_decay_parameter_ids(encoder) if encoder is not None else set()
    )

    buckets: dict[str, list[torch.nn.Parameter]] = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "decoder_decay": [],
        "decoder_no_decay": [],
    }

    seen: set[int] = set()
    for name, param in model.named_parameters():
        pid = id(param)
        if not param.requires_grad:
            continue
        if pid in backbone_ids:
            prefix = "backbone"
        elif pid in decoder_ids:
            prefix = "decoder"
        else:
            # E.g. disabled FiLM gates: not part of the segmentation optimizer.
            continue

        if pid in seen:
            raise RuntimeError(f"duplicate trainable parameter encountered: {name}")
        seen.add(pid)

        suffix = "no_decay" if _is_no_decay(
            name, param, declared_no_decay_ids=declared_no_decay_ids
        ) else "decay"
        buckets[f"{prefix}_{suffix}"].append(param)

    expected = backbone_ids | decoder_ids
    missing = expected - seen
    if missing:
        raise RuntimeError(
            f"{len(missing)} expected segmentation parameters were not assigned to an optimizer group"
        )

    groups = []
    summary = []
    for group_name in (
        "backbone_decay",
        "backbone_no_decay",
        "decoder_decay",
        "decoder_no_decay",
    ):
        params = buckets[group_name]
        if not params:
            continue
        is_backbone = group_name.startswith("backbone")
        lr_scale = backbone_lr_scale if is_backbone else 1.0
        group_wd = 0.0 if group_name.endswith("no_decay") else weight_decay
        groups.append(
            {
                "params": params,
                "lr": lr * lr_scale,
                "lr_scale": lr_scale,
                "weight_decay": group_wd,
                "group_name": group_name,
            }
        )
        summary.append(
            {
                "name": group_name,
                "num_tensors": len(params),
                "num_parameters": int(sum(p.numel() for p in params)),
                "lr_scale": float(lr_scale),
                "weight_decay": float(group_wd),
            }
        )

    if not groups:
        raise RuntimeError("no parameters assigned to segmentation optimizer")

    optimizer = torch.optim.AdamW(groups, lr=lr, betas=betas, weight_decay=0.0)

    return optimizer, summary


def set_optimizer_base_lr(optimizer: torch.optim.Optimizer, base_lr: float) -> None:
    """Set the decoder/base LR while preserving each group's ``lr_scale``."""

    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    for group in optimizer.param_groups:
        scale = float(group.get("lr_scale", 1.0))
        group["lr"] = base_lr * scale
