"""Inference entry point.

Usage:
    python scripts/predict.py --checkpoint models/checkpoints/best --text "Napa 500mg twice daily"
    python scripts/predict.py --checkpoint models/checkpoints/best --file prescriptions.txt

Loads a saved checkpoint (produced by scripts/train.py) and the drug
knowledge base, then runs Predictor.predict() and prints the structured
JSON result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import build_label_maps
from src.inference.predictor import Predictor
from src.knowledge_base.validator import DrugKnowledgeBase
from src.utils.config import DatasetConfig, ModelConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_predictor(checkpoint_path: str, dataset_config: DatasetConfig, model_config: ModelConfig) -> Predictor:
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    label_to_id, id_to_label = build_label_maps(dataset_config.labels)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint_path)

    knowledge_base = DrugKnowledgeBase.from_config(dataset_config)

    return Predictor(
        model=model,
        tokenizer=tokenizer,
        id_to_label=id_to_label,
        knowledge_base=knowledge_base,
        max_length=model_config.max_seq_length,
    )


def main():
    parser = argparse.ArgumentParser(description="Run inference on prescription text.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved model checkpoint directory")
    parser.add_argument("--text", help="A single piece of prescription text to analyze")
    parser.add_argument("--file", help="Path to a text file, one prescription per line")
    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("Provide either --text or --file.")

    dataset_config = DatasetConfig()
    model_config = ModelConfig()
    predictor = load_predictor(args.checkpoint, dataset_config, model_config)

    texts = [args.text] if args.text else [
        line.strip() for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    results = predictor.predict_batch(texts)
    for result in results:
        print(json.dumps(result.structured_output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
