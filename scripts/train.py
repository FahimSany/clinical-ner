"""Training entry point.

Usage:
    python scripts/train.py [--model biobert] [--loss baseline]

Runs preprocessing (if needed), builds the configured model + tokenizer via
src.models.model_factory, splits the processed dataset, and runs
src.training.trainer.Trainer.

Requires network access to huggingface.co the first time a given
--model is used (to download pretrained weights), unless you've already
cached it locally (then pass --local-files-only).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from anywhere without requiring
# PYTHONPATH to be set manually — mirrors conftest.py's approach for tests.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import NERDataset, build_label_maps
from src.data.preprocessing import load_processed_dataset, run_preprocessing
from src.models.model_factory import build_model
from src.training.trainer import Trainer
from src.utils.config import DatasetConfig, ModelConfig, TrainingConfig, resolve_path
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def split_records(records: list, train_frac: float, val_frac: float, seed: int):
    """Simple random train/val/test split. For very small datasets this
    can produce an empty split — callers should check before training.
    """
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description="Train the Clinical NER model.")
    parser.add_argument("--model", default=None, help="Model key from configs/model.yaml (default: active_model)")
    parser.add_argument("--loss", default=None, help="Loss type override: baseline | class_weighted | focal")
    parser.add_argument("--epochs", type=int, default=None, help="Override configs/training.yaml epochs")
    parser.add_argument("--local-files-only", action="store_true", help="Don't attempt to download the model")
    parser.add_argument("--skip-preprocessing", action="store_true", help="Reuse existing data/processed/ output")
    args = parser.parse_args()

    dataset_config = DatasetConfig()
    model_config = ModelConfig()
    training_config = TrainingConfig()

    if args.loss:
        training_config.raw["loss"]["type"] = args.loss
    if args.epochs:
        training_config.raw["epochs"] = args.epochs

    set_seed(training_config.seed)

    # 1. Preprocessing (Phases 1-3): raw -> validated -> BIO-tagged JSONL.
    processed_path = dataset_config.processed_dir / "bio_dataset.jsonl"
    if not args.skip_preprocessing or not processed_path.exists():
        logger.info("Running preprocessing...")
        run_preprocessing(dataset_config)
    records = load_processed_dataset(dataset_config)

    if len(records) < 3:
        raise RuntimeError(
            f"Only {len(records)} processed records available. Training needs a real "
            f"annotated dataset (data/raw/Corona2.json) with enough examples for a "
            f"meaningful train/val/test split — the bundled sample is for pipeline "
            f"testing only, not for producing real metrics."
        )

    # 2. Load model + tokenizer (Phase 5).
    loaded = build_model(model_key=args.model, config=model_config, local_files_only=args.local_files_only)
    logger.info("Loaded model %s (%s)", loaded.model_key, loaded.pretrained_name)

    # 3. Split + build datasets with subword alignment.
    split_cfg = dataset_config.raw["split"]
    train_records, val_records, test_records = split_records(
        records, split_cfg["train"], split_cfg["validation"], split_cfg["seed"]
    )
    logger.info("Split: %d train / %d val / %d test", len(train_records), len(val_records), len(test_records))

    label_to_id, id_to_label = build_label_maps(dataset_config.labels)
    max_length = model_config.max_seq_length

    train_ds = NERDataset(train_records, loaded.tokenizer, label_to_id, max_length=max_length)
    val_ds = NERDataset(val_records or train_records[:1], loaded.tokenizer, label_to_id, max_length=max_length)

    # 4. Train (Phase 5).
    trainer = Trainer(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        id_to_label=id_to_label,
        label_to_id=label_to_id,
        model_key=loaded.model_key,
        training_config=training_config,
    )
    run = trainer.train()

    # 5. Persist the run summary for reproducibility (Phase 20).
    results_dir = resolve_path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    run_summary_path = results_dir / f"training_run_{loaded.model_key}.json"
    with open(run_summary_path, "w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2, default=str)

    logger.info("Training complete. Run summary written to %s", run_summary_path)
    logger.info("Best epoch: %s, best F1: %s", run.best_epoch, run.best_metric_value)


if __name__ == "__main__":
    main()
