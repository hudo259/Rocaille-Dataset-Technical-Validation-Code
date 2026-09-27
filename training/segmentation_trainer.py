from __future__ import annotations

from pathlib import Path

import torch
import csv
from torch.nn.utils import clip_grad_norm_

from evaluation.evaluator import FullImageEvaluator
from utils.reproducibility import capture_rng_state, restore_rng_state


class SegmentationTrainer:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion,
        train_loader,
        val_evaluator: FullImageEvaluator,
        device: torch.device,
        checkpoint_dir: str | Path,
        epochs: int,
        grad_accum: int = 1,
        amp: bool = True,
        grad_clip: float = 5.0,
        val_every: int = 10,
        aux_weight: float = 0.4,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion.to(device)
        self.train_loader = train_loader
        self.val_evaluator = val_evaluator
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.grad_accum = grad_accum
        self.amp = amp and device.type == "cuda"
        self.grad_clip = grad_clip
        self.val_every = val_every
        self.aux_weight = aux_weight
        self.scaler = torch.GradScaler(device=device.type, enabled=self.amp)
        self.start_epoch = 0
        self.global_step = 0
        self.best_metric = float("-inf")

    def resume(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state"])

        if self.scheduler is not None and ckpt.get("scheduler_state") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if ckpt.get("scaler_state") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state"])

        self.start_epoch = int(ckpt["epoch"]) + 1
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_metric = float(ckpt.get("best_metric", float("-inf")))

        restore_rng_state(ckpt.get("rng_state"))

    def _state(self, epoch: int) -> dict:
        return {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state": self.scaler.state_dict(),
            "rng_state": capture_rng_state(),
        }

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        n_batches = len(self.train_loader)
        group_size = None

        for batch_idx, (images, targets, _) in enumerate(self.train_loader):
            if batch_idx % self.grad_accum == 0:
                group_size = min(self.grad_accum, n_batches - batch_idx)

            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.amp):

                main_logits, aux_logits = self.model(images, return_aux=True)
                main_loss = self.criterion(main_logits, targets)
                aux_loss = self.criterion(aux_logits, targets)
                loss = main_loss + self.aux_weight * aux_loss
                scaled_loss = loss / group_size

            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")

            self.scaler.scale(scaled_loss).backward()
            total += float(loss.detach())

            end_group = ((batch_idx + 1) % self.grad_accum == 0) or (batch_idx + 1 == n_batches)
            if end_group:
                self.scaler.unscale_(self.optimizer)

                if self.grad_clip > 0:
                    clip_grad_norm_(self.model.parameters(), self.grad_clip)

                scale_before = self.scaler.get_scale()

                self.scaler.step(self.optimizer)
                self.scaler.update()

                scale_after = self.scaler.get_scale()

                #If AMP encountered inf/NaN gradients, GradScaler skips optimizer.step()
                #and reduces the scale. Do not advance the update counter or LR scheduler
                optimizer_step_ok = scale_after >= scale_before

                self.optimizer.zero_grad(set_to_none=True)

                if optimizer_step_ok:
                    self.global_step += 1

                    if self.scheduler is not None:
                        self.scheduler.step()

        return total / max(1, n_batches)

    def fit(self) -> None:
        #CSV log file stuff
        file_path = Path(self.checkpoint_dir) / "training.csv"
        write_header = not file_path.is_file()
        with open(file_path, 'a', newline="") as csvfile:
            csvwriter = csv.writer(csvfile)

            if write_header:
                csvwriter.writerow(["global step", "epoch", "loss", "min lr", "max lr"])

            for epoch in range(self.start_epoch, self.epochs):
                train_loss = self._train_epoch(epoch)
                lrs = [float(group["lr"]) for group in self.optimizer.param_groups]
                min_lr = min(lrs)
                max_lr = max(lrs)

                print(
                    f"[epoch {epoch+1}/{self.epochs}] train_loss={train_loss:.6f} "
                    f"updates={self.global_step} lr=[{min_lr:.6e},{max_lr:.6e}]"
                )
                csvwriter.writerow([self.global_step, epoch+1, f"{train_loss:.6f}", f"{min_lr:.6e}", f"{max_lr:.6e}"])
                csvfile.flush()

                do_val = ((epoch + 1) % self.val_every == 0) or (epoch + 1 == self.epochs)
                if do_val:
                    result = self.val_evaluator.evaluate(self.model)
                    metric = float(result["global"]["foreground_miou"])
                    print(f"  val_global_foreground_mIoU={metric:.6f}")
                    if metric > self.best_metric:
                        self.best_metric = metric
                        torch.save(self._state(epoch), self.checkpoint_dir / "best.pt")
                        print("  saved best.pt")

                # Save after validation so a resumed last.pt contains the current
                # historical best metric rather than the value from the previous
                # validation event.
                torch.save(self._state(epoch), self.checkpoint_dir / "last.pt")
