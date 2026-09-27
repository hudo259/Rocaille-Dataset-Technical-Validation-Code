from __future__ import annotations

from pathlib import Path

import torch
import csv
from torch.nn.utils import clip_grad_norm_

from utils.reproducibility import capture_rng_state, restore_rng_state


class DDPMTrainer:
    """Fixed-step DDPM pre-training. NO sample-quality/model-selection logic."""

    def __init__(
        self,
        *,
        diffusion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loader,
        device: torch.device,
        checkpoint_dir: str | Path,
        train_steps: int = 100_000,
        grad_accum: int = 1,
        amp: bool = True,
        grad_clip: float = 1.0,
        save_every: int = 10_000,
        log_every: int = 100,
    ):
        self.diffusion = diffusion.to(device)
        self.optimizer = optimizer
        self.loader = loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.train_steps = train_steps
        self.grad_accum = grad_accum
        self.amp = amp and device.type == "cuda"
        self.grad_clip = grad_clip
        self.save_every = save_every
        self.log_every = log_every
        self.scaler = torch.GradScaler(device=device.type, enabled=self.amp)
        self.step = 0

    @property
    def ddpm_model(self):
        return self.diffusion.model


    def resume(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.diffusion.load_state_dict(ckpt["model_state"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.step = int(ckpt["step"])
        restore_rng_state(ckpt.get("rng_state"))

    def _state(self) -> dict:
        return {
            "step": self.step,
            "model_state": self.diffusion.state_dict(),
            # This is the only state transferred to segmentation.
            "encoder_state": self.ddpm_model.encoder_state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "rng_state": capture_rng_state(),
        }

    def _lrs(self) -> list[float]:
        return sorted({group["lr"] for group in self.optimizer.param_groups})

    def fit(self) -> None:
        def infinite_batches():
            # DO NOT USE itertools.cycle(DataLoader): cycle caches every yielded
            # batch and would both grow RAM use and freeze augmentation after
            # the first pass. Recreate the DataLoader iterator each epoch.
            while True:
                yield from self.loader

        iterator = infinite_batches()
        self.diffusion.train()

        #CSV log file stuff
        file_path = Path(self.checkpoint_dir) / "training.csv"
        write_header = not file_path.is_file()
        with open(file_path, 'a', newline="") as csvfile:
            csvwriter = csv.writer(csvfile)

            if write_header:
                csvwriter.writerow(["step", "loss", "lr"])

            while self.step < self.train_steps:
                self.optimizer.zero_grad(set_to_none=True)
                running = 0.0

                for _ in range(self.grad_accum):
                    images, _ = next(iterator)
                    images = images.to(self.device, non_blocking=True)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=self.amp,
                    ):
                        loss = self.diffusion(images)
                        scaled_loss = loss / self.grad_accum
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite DDPM loss at step {self.step}")
                    self.scaler.scale(scaled_loss).backward()
                    running += float(loss.detach())

                self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0:
                    clip_grad_norm_(self.diffusion.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.step += 1

                if self.step % self.log_every == 0 or self.step == 1:
                    mean_loss = running / self.grad_accum
                    lr = self._lrs()[0]

                    print(f"[step {self.step}/{self.train_steps}] loss={mean_loss:.6f} lr={lr:.6e}")
                    csvwriter.writerow([self.step, f"{mean_loss:.6f}", f"{lr:.6e}"])
                    csvfile.flush()

                if self.step % self.save_every == 0 or self.step == self.train_steps:
                    path = self.checkpoint_dir / f"step_{self.step:06d}.pt"
                    state = self._state()
                    torch.save(state, path)
                    torch.save(state, self.checkpoint_dir / "last.pt")
                    print(f"  saved {path}")
