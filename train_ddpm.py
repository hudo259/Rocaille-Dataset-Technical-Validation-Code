from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from augmentations.rocaille import DDPM_AUGMENTATION_DEFAULTS, build_ddpm_train_transform
from data.rocaille import RocailleDDPMDataset
from models.ddpm_model import DDPMModel
from models.gaussian_diffusion import GaussianDiffusionLoss
from training.ddpm_trainer import DDPMTrainer
from utils.reproducibility import seed_everything, seed_worker


def parse_args() -> argparse.ArgumentParser :
    p = argparse.ArgumentParser(description="Rocaille DDPM encoder pre-training")
    p.add_argument("--backbone", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--resume")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--objective", choices=["pred_v", "pred_noise", "pred_x0"], default="pred_v")
    p.add_argument("--beta-schedule", choices=["sigmoid", "cosine", "linear"], default="sigmoid")
    p.add_argument("--train-steps", type=int, default=100000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Prepare the data
    train_transform = build_ddpm_train_transform(
        patch_size=args.image_size,
        **DDPM_AUGMENTATION_DEFAULTS,
    )
    dataset = RocailleDDPMDataset(
        image_dir=args.images_dir,
        split=args.split,
        transform=train_transform,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )

    # Prepare the model
    ddpm_model = DDPMModel(backbone_name=args.backbone, image_size=args.image_size)
    diffusion = GaussianDiffusionLoss(
        ddpm_model,
        timesteps=args.timesteps,
        objective=args.objective,
        beta_schedule=args.beta_schedule,
    )
    optimizer = torch.optim.AdamW(
        diffusion.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "preprocessing": "grayscale->3ch replication->float[0,1]->ImageNet mean/std",
        "augmentation": {
            **DDPM_AUGMENTATION_DEFAULTS,
            "patch_size": args.image_size,
        },
        "diffusion_x0_space": "shared ImageNet-normalized segmentation input space",
    }
    (ckpt_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    # Let's go
    trainer = DDPMTrainer(
        diffusion=diffusion,
        optimizer=optimizer,
        loader=loader,
        device=device,
        checkpoint_dir=ckpt_dir,
        train_steps=args.train_steps,
        grad_accum=args.grad_accum,
        amp=args.amp,
        grad_clip=args.grad_clip,
        save_every=args.save_every,
        log_every=args.log_every,
    )
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
