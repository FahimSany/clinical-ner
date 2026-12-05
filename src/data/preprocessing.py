"""End-to-end preprocessing pipeline.

RAW DATA -> Validation -> BIO conversion -> saved to data/processed/.

This module is the orchestrator called by scripts/train.py (and by tests).
It does not do subword tokenization — that is a separate stage
(src/data/dataset.py) run just before training, since it depends on which
model's tokenizer is active.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from src.data.bio_converter import BIORecord, convert_dataset_to_bio
from src.data.loader import DatasetManager
from src.data.validator import AnnotationValidator, ValidationReport
from src.utils.config import DatasetConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def bio_record_to_dict(record: BIORecord) -> Dict[str, Any]:
    """Serialize a BIORecord to a JSONL-friendly dict."""
    return {
        "text": record.text,
        "tokens": record.tokens,
        "tags": record.tags,
        "token_spans": record.token_spans,
        "num_dropped_entities": len(record.dropped_entities),
    }


def run_preprocessing(config: DatasetConfig | None = None) -> Dict[str, Any]:
    """Run the full preprocessing pipeline and write outputs to data/processed/.

    Returns a summary dict (also written to data/processed/preprocessing_log.json)
    so the pipeline's behavior is inspectable without re-running it.
    """
    config = config or DatasetConfig()
    manager = DatasetManager(config)

    # 1. Load raw annotated data.
    raw_records = manager.load_annotated_dataset()

    # 2. Validate structure + boundaries, drop corrupted records.
    ann_cfg = config.raw["annotated_dataset"]
    validator = AnnotationValidator(
        text_field=ann_cfg["text_field"],
        entities_field=ann_cfg["entities_field"],
        start_field=ann_cfg["start_field"],
        end_field=ann_cfg["end_field"],
        label_field=ann_cfg["label_field"],
        valid_labels=list(ann_cfg["label_mapping"].keys()),
    )
    validation_report: ValidationReport = validator.validate_dataset(raw_records)

    # 3. Convert character-span annotations to word-level BIO tags.
    bio_records: List[BIORecord] = convert_dataset_to_bio(
        records=validation_report.valid_records,
        label_mapping=ann_cfg["label_mapping"],
        text_field=ann_cfg["text_field"],
        entities_field=ann_cfg["entities_field"],
        start_field=ann_cfg["start_field"],
        end_field=ann_cfg["end_field"],
        label_field=ann_cfg["label_field"],
    )

    # 4. Persist processed output as JSONL.
    processed_dir = config.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "bio_dataset.jsonl"

    with open(output_path, "w", encoding="utf-8") as f:
        for record in bio_records:
            f.write(json.dumps(bio_record_to_dict(record), ensure_ascii=False) + "\n")

    total_entities_dropped = sum(len(r.dropped_entities) for r in bio_records)
    total_tags = sum(len(r.tags) for r in bio_records)
    tag_distribution: Dict[str, int] = {}
    for r in bio_records:
        for tag in r.tags:
            tag_distribution[tag] = tag_distribution.get(tag, 0) + 1

    summary = {
        "raw_record_count": len(raw_records),
        "valid_record_count": validation_report.num_valid,
        "invalid_record_count": validation_report.num_invalid,
        "invalid_record_errors": [errs for _, errs in validation_report.invalid_records],
        "bio_record_count": len(bio_records),
        "total_entities_dropped_in_bio_conversion": total_entities_dropped,
        "total_tokens": total_tags,
        "tag_distribution": tag_distribution,
        "output_path": str(output_path),
    }

    log_path = processed_dir / "preprocessing_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Preprocessing complete. Summary: %s", summary)
    logger.info("Processed dataset written to %s", output_path)
    logger.info("Preprocessing log written to %s", log_path)

    return summary


def load_processed_dataset(config: DatasetConfig | None = None) -> List[Dict[str, Any]]:
    """Load the JSONL file produced by run_preprocessing()."""
    config = config or DatasetConfig()
    path = config.processed_dir / "bio_dataset.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run src.data.preprocessing.run_preprocessing() first."
        )
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


if __name__ == "__main__":
    run_preprocessing()
