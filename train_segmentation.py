from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from augmentations.rocaille import (
    SEGMENTATION_AUGMENTATION_DEFAULTS,
    build_eval_transform,
    build_segmentation_train_transform,
)
from data.rocaille import RocailleSegmentationDataset
from evaluation.evaluator import FullImageEvaluator
from models.factory import build_segmentation_model
from training.losses import CrossEntropyDiceLoss
from training.optim import build_segmentation_adamw
from training.schedulers import build_update_scheduler
from training.segmentation_trainer import SegmentationTrainer
from utils.reproducibility import seed_everything, seed_worker


def parse_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rocaille segmentation training")

    p.add_argument("--backbone", required=True)
    p.add_argument("--init", choices=["random", "imagenet", "ddpm"], required=True)
    p.add_argument("--ddpm-encoder-checkpoint")
    p.add_argument("--images-dir", required=True)
    p.add_argument("--masks-dir", required=True)
    p.add_argument("--train-split", required=True)
    p.add_argument("--val-split", required=True)
    p.add_argument("--mask-suffix", default="")
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--resume")
    p.add_argument("--patch-size", type=int, default=1024)
    p.add_argument("--fpn-channels", type=int, default=128)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr-scale", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument("--aux-weight", type=float, default=0.4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--tile-overlap", type=float, default=0.0,
                   help="validation overlap; keep 0 for cheap model selection")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--scheduler", choices=["cosine", "poly", "none"], default="poly")
    p.add_argument("--poly-power", type=float, default=1.0)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--warmup-start-factor", type=float, default=0.01)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Prepare the model
    model = build_segmentation_model(
        backbone_name=args.backbone,
        init=args.init,
        image_size=args.patch_size,
        num_classes=3,
        fpn_channels=args.fpn_channels,
        auxiliary=True,
        aux_loss_weight=args.aux_weight,
        ddpm_encoder_checkpoint=args.ddpm_encoder_checkpoint,
    )

    # Prepare the data
    train_transform = build_segmentation_train_transform(
        patch_size=args.patch_size,
        **SEGMENTATION_AUGMENTATION_DEFAULTS,
    )
    eval_transform = build_eval_transform()

    train_ds = RocailleSegmentationDataset(
        image_dir=args.images_dir,
        mask_dir=args.masks_dir,
        split=args.train_split,
        mask_suffix=args.mask_suffix,
        transform=train_transform,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )

    # Prepare the optimizer
    optimizer, optimizer_group_summary = build_segmentation_adamw(
        model,
        lr=args.lr,
        backbone_lr_scale=args.backbone_lr_scale,
        weight_decay=args.weight_decay,
    )

    # LR scheduler and training parameters
    updates_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_updates = args.epochs * updates_per_epoch
    warmup_updates = args.warmup_epochs * updates_per_epoch
    scheduler = build_update_scheduler(
        optimizer,
        scheduler_name=args.scheduler,
        total_updates=total_updates,
        warmup_updates=warmup_updates,
        warmup_start_factor=args.warmup_start_factor,
        poly_power=args.poly_power,
    )

    # Loss
    criterion = CrossEntropyDiceLoss(num_classes=3, dice_weight=args.dice_weight)

    # Validation is done on the full images. They are processed in tiles.
    # Tiles can have a defined overlap. If they overlap, prediction logits are 
    # combined via spatial tent weighting and normalized by the accumulated weights
    val_eval = FullImageEvaluator(
        image_dir=args.images_dir,
        mask_dir=args.masks_dir,
        split=args.val_split,
        device=device,
        num_classes=3,
        tile_size=args.patch_size,
        overlap=args.tile_overlap,
        mask_suffix=args.mask_suffix,
        amp=args.amp,
        transform=eval_transform,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "preprocessing": "grayscale->3ch replication->float[0,1]->ImageNet mean/std",
        "augmentation": {
            **SEGMENTATION_AUGMENTATION_DEFAULTS,
            "patch_size": args.patch_size,
        },
        "optimizer": {
            "name": "AdamW",
            "betas": [0.9, 0.999],
            "weight_decay_policy": "weight decay only on decay-eligible weights; biases, 1-D/norm parameters, and timm-declared exclusions use weight_decay=0",
            "parameter_groups": optimizer_group_summary,
        },
        "loss": {
            "main": "CrossEntropy + dice_weight * foreground_soft_Dice(classes 1,2)",
            "aux": "same criterion on stride-16 auxiliary head",
            "total": "main + aux_weight * aux",
        },
        "scheduler_resolved": {
            "unit": "optimizer_update",
            "updates_per_epoch": updates_per_epoch,
            "total_updates": total_updates,
            "warmup_updates": warmup_updates,
            "name": args.scheduler,
            "poly_power": args.poly_power if args.scheduler == "poly" else None,
        },
    }
    (ckpt_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    # Let's go
    trainer = SegmentationTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_evaluator=val_eval,
        device=device,
        checkpoint_dir=ckpt_dir,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        amp=args.amp,
        grad_clip=args.grad_clip,
        val_every=args.val_every,
        aux_weight=args.aux_weight,
    )
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
