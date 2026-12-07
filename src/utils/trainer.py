"""Minimal PyTorch training loop for SR models.

Replaces the earlier Hugging Face Trainer subclass: same behaviour (L1 loss,
cosine LR with warmup, periodic PSNR/SSIM evaluation, keep-best), but with no
dependency on `transformers`, which keeps the environment small and portable.
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

from utils.metrics import compute_sr_metrics


def pick_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def match_output_size(outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if outputs.shape[-2:] == labels.shape[-2:]:
        return outputs
    height, width = labels.shape[-2:]
    return TF.center_crop(outputs, [height, width])


@dataclass
class TrainConfig:
    max_steps: int = 10000
    batch_size: int = 16
    learning_rate: float = 2e-4
    warmup_steps: int = 0
    eval_steps: int = 1000
    logging_steps: int = 100
    num_workers: int = 4
    seed: int = 42
    device: str = "auto"
    grad_clip: float = 1.0

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        known = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.learning_rate = float(cfg.learning_rate)
        return cfg


class SRTrainer:
    def __init__(self, model: nn.Module, cfg: TrainConfig, train_dataset: Dataset, eval_dataset: Dataset,
                 collate_fn, output_dir: str | Path):
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.collate_fn = collate_fn
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.99))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda)
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.best_psnr = -math.inf
        self.best_state: dict | None = None
        self.log_path = self.output_dir / "train_log.jsonl"

    def _lr_lambda(self, step: int) -> float:
        if step < self.cfg.warmup_steps:
            return (step + 1) / max(1, self.cfg.warmup_steps)
        progress = (step - self.cfg.warmup_steps) / max(1, self.cfg.max_steps - self.cfg.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    def _log(self, record: dict) -> None:
        print(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()), flush=True)
        with self.log_path.open("a") as file:
            file.write(json.dumps(record) + "\n")

    def _batches(self):
        loader = DataLoader(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.cfg.num_workers,
            persistent_workers=self.cfg.num_workers > 0,
            pin_memory=self.device.type == "cuda",
            collate_fn=self.collate_fn,
        )
        while True:
            yield from loader

    def train(self) -> dict:
        self.model.train()
        step, running_loss, start = 0, 0.0, time.time()
        batches = self._batches()

        while step < self.cfg.max_steps:
            batch = next(batches)
            lr_images = batch["pixel_values"].to(self.device, non_blocking=self.device.type == "cuda")
            hr_images = batch["labels"].to(self.device, non_blocking=self.device.type == "cuda")

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
                outputs = match_output_size(self.model(lr_images), hr_images)
                loss = F.l1_loss(outputs.float(), hr_images)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            step += 1
            running_loss += loss.item()

            if step % self.cfg.logging_steps == 0:
                self._log({"step": step, "loss": running_loss / self.cfg.logging_steps,
                           "lr": self.scheduler.get_last_lr()[0], "elapsed_s": round(time.time() - start, 1)})
                running_loss = 0.0

            if step % self.cfg.eval_steps == 0 or step == self.cfg.max_steps:
                metrics = self.evaluate()
                self._log({"step": step, **metrics})
                if metrics["eval_psnr"] > self.best_psnr:
                    self.best_psnr = metrics["eval_psnr"]
                    self.best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    torch.save(self.best_state, self.output_dir / "best_state_dict.pt")

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return self.evaluate()

    @torch.no_grad()
    def evaluate(self, eval_dataset: Dataset | None = None) -> dict:
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=self.collate_fn)
        shave = int(getattr(self.model, "scale", 0))

        was_training = self.model.training
        self.model.eval()
        losses, psnr_scores, ssim_scores = [], [], []
        for batch in loader:
            lr_images = batch["pixel_values"].to(self.device)
            hr_images = batch["labels"].to(self.device)
            outputs = match_output_size(self.model(lr_images), hr_images).clamp(0, 1)

            losses.append(F.l1_loss(outputs, hr_images).item())
            # images: (1, 3, H, W) -> one frame; video clips: (1, T, 3, H, W) -> T frames
            predictions = outputs[0].cpu().numpy()
            targets = hr_images[0].cpu().numpy()
            if predictions.ndim == 3:
                predictions, targets = predictions[None], targets[None]
            for prediction, target in zip(predictions, targets):
                psnr, ssim = compute_sr_metrics(prediction, target, shave=shave)
                psnr_scores.append(psnr)
                ssim_scores.append(ssim)

        if was_training:
            self.model.train()
        return {
            "eval_loss": float(np.mean(losses)),
            "eval_psnr": float(np.mean(psnr_scores)),
            "eval_ssim": float(np.mean(ssim_scores)),
        }
