"""Training loop for BioBERT-family token classification models.

Wires together: seeding, data loaders, optimizer, LR schedule, loss
function, per-epoch evaluation, early stopping, and checkpoint saving.
Every run's configuration is logged (reproducibility requirement) before
training starts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.training.callbacks import CheckpointManager, EarlyStopping
from src.training.losses import build_loss_fn
from src.utils.config import TrainingConfig, resolve_path
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    eval_metrics: Dict[str, Any]
    is_best: bool


@dataclass
class TrainingRun:
    """Full record of one training run, for reproducibility / experiment logging."""

    config: Dict[str, Any]
    model_key: str
    epoch_results: List[EpochResult] = field(default_factory=list)
    best_epoch: Optional[int] = None
    best_metric_value: Optional[float] = None
    stopped_early: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "model_key": self.model_key,
            "epoch_results": [
                {
                    "epoch": r.epoch,
                    "train_loss": r.train_loss,
                    "eval_overall": r.eval_metrics.get("overall"),
                    "eval_per_entity": r.eval_metrics.get("per_entity"),
                    "is_best": r.is_best,
                }
                for r in self.epoch_results
            ],
            "best_epoch": self.best_epoch,
            "best_metric_value": self.best_metric_value,
            "stopped_early": self.stopped_early,
        }


class Trainer:
    """Runs the full fine-tuning loop for a token classification model."""

    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        eval_dataset,
        id_to_label: Dict[int, str],
        label_to_id: Dict[str, int],
        model_key: str,
        training_config: Optional[TrainingConfig] = None,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.id_to_label = id_to_label
        self.label_to_id = label_to_id
        self.model_key = model_key
        self.config = training_config or TrainingConfig()

        import torch

        if device is None:
            raw_device = self.config.raw.get("device", "auto")
            if raw_device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = raw_device
        self.device = torch.device(device)

    def _build_dataloaders(self):
        from torch.utils.data import DataLoader

        train_loader = DataLoader(
            self.train_dataset, batch_size=self.config.train_batch_size, shuffle=True
        )
        eval_loader = DataLoader(
            self.eval_dataset, batch_size=self.config.eval_batch_size, shuffle=False
        )
        return train_loader, eval_loader

    def _build_optimizer_and_scheduler(self, num_training_steps: int):
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup

        opt_cfg = self.config.raw["optimizer"]
        optimizer = AdamW(
            self.model.parameters(),
            lr=opt_cfg["learning_rate"],
            weight_decay=opt_cfg.get("weight_decay", 0.0),
        )

        warmup_ratio = self.config.raw["scheduler"].get("warmup_ratio", 0.1)
        num_warmup_steps = int(num_training_steps * warmup_ratio)

        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )
        return optimizer, scheduler

    def _run_train_epoch(self, train_loader, optimizer, scheduler, loss_fn) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # Flatten (batch, seq_len, num_labels) -> (batch*seq_len, num_labels)
            # and (batch, seq_len) -> (batch*seq_len,) so every loss variant
            # (baseline / class_weighted / focal) receives the same 2D/1D
            # shape convention.
            logits_flat = outputs.logits.view(-1, outputs.logits.size(-1))
            labels_flat = labels.view(-1)
            loss = loss_fn(logits_flat, labels_flat)

            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def train(self, output_dir: Optional[Path] = None) -> TrainingRun:
        """Run the full training loop and return a TrainingRun record."""
        from src.evaluation.evaluator import evaluate_model

        set_seed(self.config.seed)
        self.model.to(self.device)

        train_loader, eval_loader = self._build_dataloaders()
        num_training_steps = len(train_loader) * self.config.epochs
        optimizer, scheduler = self._build_optimizer_and_scheduler(num_training_steps)

        loss_cfg = self.config.raw["loss"]
        loss_fn = build_loss_fn(loss_type=loss_cfg.get("type", "baseline"), focal_gamma=loss_cfg.get("focal_gamma", 2.0))
        if hasattr(loss_fn, "to"):
            loss_fn = loss_fn.to(self.device)

        es_cfg = self.config.raw["early_stopping"]
        early_stopping = EarlyStopping(
            patience=es_cfg.get("patience", 2),
            mode=es_cfg.get("mode", "max"),
        ) if es_cfg.get("enabled", True) else None

        ckpt_cfg = self.config.raw["checkpoint"]
        checkpoint_dir = output_dir or resolve_path(ckpt_cfg["save_dir"])
        checkpoint_manager = CheckpointManager(
            save_dir=checkpoint_dir, save_best_only=ckpt_cfg.get("save_best_only", True)
        )

        run = TrainingRun(config=self.config.raw, model_key=self.model_key)
        monitor_key = ckpt_cfg.get("metric", "eval_f1")

        logger.info("Starting training: %s", json.dumps(self.config.raw, default=str))

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_train_epoch(train_loader, optimizer, scheduler, loss_fn)
            eval_metrics = evaluate_model(self.model, eval_loader, self.device, self.id_to_label)

            metric_value = eval_metrics["overall"]["f1"]
            is_best = early_stopping.step(metric_value) if early_stopping else True

            checkpoint_manager.save(self.model, self.tokenizer, epoch, is_best, metric_value)

            result = EpochResult(epoch=epoch, train_loss=train_loss, eval_metrics=eval_metrics, is_best=is_best)
            run.epoch_results.append(result)

            logger.info(
                "Epoch %d/%d: train_loss=%.4f eval_f1=%.4f%s",
                epoch, self.config.epochs, train_loss, metric_value, " (best)" if is_best else "",
            )

            if is_best:
                run.best_epoch = epoch
                run.best_metric_value = metric_value

            if early_stopping and early_stopping.should_stop:
                run.stopped_early = True
                logger.info("Stopping early at epoch %d.", epoch)
                break

        return run
