"""Dataset loading.

`DatasetManager` auto-detects which reference datasets are present on disk
and loads what's available, raising only for datasets marked `required` in
configs/dataset.yaml. This lets the pipeline run with just the annotated
corpus + the three required reference CSVs, and pick up drug_class.csv /
indication.csv / manufacturer.csv automatically if present.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.config import DatasetConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedDatasets:
    """Container for everything DatasetManager loads."""

    annotated_records: List[Dict[str, Any]]
    reference_tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    missing_optional: List[str] = field(default_factory=list)


class DatasetManager:
    """Detects available dataset files and loads them.

    Required datasets that are missing raise FileNotFoundError immediately
    with a clear message (per config.yaml `required: true`). Optional
    datasets that are missing are skipped with a warning, not an error.
    """

    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or DatasetConfig()

    def detect_available_files(self) -> Dict[str, bool]:
        """Report which configured files actually exist on disk."""
        availability: Dict[str, bool] = {}

        annotated_path = self.config.annotated_dataset_path
        availability[self.config.raw["annotated_dataset"]["filename"]] = annotated_path.exists()

        for key, entry in self.config.raw["reference_datasets"].items():
            path = self.config.raw_dir / entry["filename"]
            availability[entry["filename"]] = path.exists()

        return availability

    def load_annotated_dataset(self) -> List[Dict[str, Any]]:
        """Load and minimally structure-check the primary annotated JSON dataset."""
        path = self.config.annotated_dataset_path
        cfg = self.config.raw["annotated_dataset"]

        if not path.exists():
            if cfg.get("required", True):
                raise FileNotFoundError(
                    f"Required annotated dataset not found: {path}. "
                    f"Expected at configs/dataset.yaml -> annotated_dataset.filename."
                )
            logger.warning("Optional annotated dataset missing: %s", path)
            return []

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if not isinstance(raw, list):
            raise ValueError(
                f"{path.name} must contain a JSON array of records at the top level; "
                f"got {type(raw).__name__}."
            )

        logger.info("Loaded %d raw records from %s", len(raw), path.name)
        return raw

    def load_reference_datasets(self) -> tuple[Dict[str, pd.DataFrame], List[str]]:
        """Load all configured reference CSVs, skipping missing optional ones."""
        tables: Dict[str, pd.DataFrame] = {}
        missing_optional: List[str] = []

        for key, entry in self.config.raw["reference_datasets"].items():
            path = self.config.raw_dir / entry["filename"]
            required = entry.get("required", False)

            if not path.exists():
                if required:
                    raise FileNotFoundError(
                        f"Required reference dataset '{key}' not found: {path}"
                    )
                logger.warning("Optional reference dataset '%s' not found, skipping: %s", key, path)
                missing_optional.append(key)
                continue

            df = pd.read_csv(path)
            tables[key] = df
            logger.info("Loaded reference dataset '%s': %d rows, %d columns", key, len(df), len(df.columns))

        return tables, missing_optional

    def load_all(self) -> LoadedDatasets:
        """Load the annotated corpus and every available reference dataset."""
        annotated = self.load_annotated_dataset()
        tables, missing_optional = self.load_reference_datasets()
        return LoadedDatasets(
            annotated_records=annotated,
            reference_tables=tables,
            missing_optional=missing_optional,
        )

    def schema_report(self) -> Dict[str, Any]:
        """Produce a human-readable schema report for all detected files.

        Useful for the Phase-1 "inspect dataset, report schema" step without
        needing to load full data into memory for large files.
        """
        report: Dict[str, Any] = {"annotated_dataset": {}, "reference_datasets": {}}

        annotated_path = self.config.annotated_dataset_path
        if annotated_path.exists():
            with open(annotated_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            n = len(raw)
            n_entities = sum(len(r.get(self.config.raw["annotated_dataset"]["entities_field"], [])) for r in raw)
            labels_seen = set()
            for r in raw:
                for e in r.get(self.config.raw["annotated_dataset"]["entities_field"], []):
                    labels_seen.add(e.get(self.config.raw["annotated_dataset"]["label_field"]))
            report["annotated_dataset"] = {
                "path": str(annotated_path),
                "num_records": n,
                "num_entities": n_entities,
                "labels_seen": sorted(str(l) for l in labels_seen),
            }
        else:
            report["annotated_dataset"] = {"path": str(annotated_path), "exists": False}

        for key, entry in self.config.raw["reference_datasets"].items():
            path = self.config.raw_dir / entry["filename"]
            if path.exists():
                df = pd.read_csv(path)
                report["reference_datasets"][key] = {
                    "path": str(path),
                    "num_rows": len(df),
                    "columns": list(df.columns),
                }
            else:
                report["reference_datasets"][key] = {"path": str(path), "exists": False}

        return report
