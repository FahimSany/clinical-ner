"""Training callbacks: early stopping and checkpoint saving."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EarlyStopping:
    """Stops training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement after which
            training stops.
        mode: "max" if higher metric values are better (e.g. F1), "min"
            if lower is better (e.g. loss).
        min_delta: Minimum change to qualify as an improvement.
    """

    patience: int = 2
    mode: str = "max"
    min_delta: float = 0.0

    def __post_init__(self):
        if self.mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got '{self.mode}'")
        self.best_score: Optional[float] = None
        self.epochs_without_improvement: int = 0
        self.should_stop: bool = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta

    def step(self, score: float) -> bool:
        """Update state with the latest epoch's score.

        Returns True if this score is a new best (caller should save a
        checkpoint), False otherwise.
        """
        is_best = self._is_improvement(score)
        if is_best:
            self.best_score = score
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                self.should_stop = True
                logger.info(
                    "Early stopping triggered: no improvement in %d epochs (best=%.4f).",
                    self.patience,
                    self.best_score,
                )
        return is_best


class CheckpointManager:
    """Saves model checkpoints, optionally keeping only the best one."""

    def __init__(self, save_dir: Path, save_best_only: bool = True):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.best_path: Optional[Path] = None

    def save(self, model, tokenizer, epoch: int, is_best: bool, metric_value: float) -> Optional[Path]:
        """Save a checkpoint. Returns the path saved to, or None if skipped
        (when save_best_only=True and this isn't the best checkpoint).
        """
        if self.save_best_only and not is_best:
            return None

        target_dir = self.save_dir / ("best" if self.save_best_only else f"epoch-{epoch}")
        target_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(target_dir)
        tokenizer.save_pretrained(target_dir)

        meta_path = target_dir / "checkpoint_meta.txt"
        meta_path.write_text(f"epoch={epoch}\nmetric_value={metric_value}\nis_best={is_best}\n")

        if is_best:
            self.best_path = target_dir

        logger.info("Saved checkpoint to %s (epoch=%d, metric=%.4f, is_best=%s)", target_dir, epoch, metric_value, is_best)
        return target_dir
