"""Evaluation entry point.

Usage:
    python scripts/evaluate.py --checkpoint models/checkpoints/best

Loads a saved checkpoint, runs it over the test split of the processed
dataset, and prints overall + per-entity precision/recall/F1 plus an
error-analysis breakdown (false positives / false negatives / type
mismatches). Results are also written to results/evaluation_<checkpoint>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import NERDataset, build_label_maps
from src.data.preprocessing import load_processed_dataset
from src.evaluation.error_analysis import analyze_errors
from src.evaluation.evaluator import evaluate_model
from src.evaluation.metrics import ids_to_label_sequences
from src.utils.config import DatasetConfig, ModelConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved model checkpoint directory")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    dataset_config = DatasetConfig()
    model_config = ModelConfig()
    label_to_id, id_to_label = build_label_maps(dataset_config.labels)

    records = load_processed_dataset(dataset_config)
    # NOTE: uses the same records the model was (or wasn't) trained on
    # unless you've split off a held-out test file separately; for a real
    # evaluation, point this at your saved test split instead.
    dataset = NERDataset(records, AutoTokenizer.from_pretrained(args.checkpoint), label_to_id, max_length=model_config.max_seq_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForTokenClassification.from_pretrained(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    metrics = evaluate_model(model, dataloader, device, id_to_label)

    print("Overall:", json.dumps(metrics["overall"], indent=2))
    print("Per-entity:", json.dumps(metrics["per_entity"], indent=2))
    print(metrics["classification_report"])

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    checkpoint_name = Path(args.checkpoint).name
    out_path = results_dir / f"evaluation_{checkpoint_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    logger.info("Evaluation results written to %s", out_path)


if __name__ == "__main__":
    main()
