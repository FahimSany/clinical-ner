"""Dataset validation.

Validates the raw annotated dataset structure and character-span
annotations before they reach BIO conversion. Corrupted records are
dropped (not silently fixed) and reported, so the preprocessing log always
reflects the true, inspectable state of the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Outcome of validating one raw record."""

    is_valid: bool
    record: Dict[str, Any]
    errors: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Aggregate validation outcome for a full dataset."""

    total_records: int
    valid_records: List[Dict[str, Any]]
    invalid_records: List[Tuple[Dict[str, Any], List[str]]]

    @property
    def num_valid(self) -> int:
        return len(self.valid_records)

    @property
    def num_invalid(self) -> int:
        return len(self.invalid_records)

    def summary(self) -> str:
        return (
            f"Validation: {self.num_valid}/{self.total_records} records valid "
            f"({self.num_invalid} dropped)."
        )


class AnnotationValidator:
    """Validates raw annotated records against the expected schema.

    A record is expected to look like:
        {
            "text": "...",
            "entities": [
                {"start": int, "end": int, "label": str},
                ...
            ]
        }
    Field names are configurable via configs/dataset.yaml.
    """

    def __init__(
        self,
        text_field: str = "text",
        entities_field: str = "entities",
        start_field: str = "start",
        end_field: str = "end",
        label_field: str = "label",
        valid_labels: List[str] | None = None,
    ):
        self.text_field = text_field
        self.entities_field = entities_field
        self.start_field = start_field
        self.end_field = end_field
        self.label_field = label_field
        # None means "accept any label" (caller maps labels downstream).
        self.valid_labels = set(valid_labels) if valid_labels else None

    def validate_record(self, record: Any) -> ValidationResult:
        """Validate a single record. Never raises; collects errors instead."""
        errors: List[str] = []

        if not isinstance(record, dict):
            return ValidationResult(False, record, [f"Record is not a JSON object: {type(record).__name__}"])

        text = record.get(self.text_field)
        if not isinstance(text, str) or len(text) == 0:
            errors.append(f"Missing or empty '{self.text_field}' field.")
            # Can't validate entity spans without text.
            return ValidationResult(False, record, errors)

        entities = record.get(self.entities_field)
        if entities is None:
            errors.append(f"Missing '{self.entities_field}' field.")
            entities = []
        if not isinstance(entities, list):
            errors.append(f"'{self.entities_field}' must be a list, got {type(entities).__name__}.")
            entities = []

        text_len = len(text)
        seen_spans: List[Tuple[int, int]] = []

        for i, ent in enumerate(entities):
            if not isinstance(ent, dict):
                errors.append(f"Entity[{i}] is not an object: {ent!r}")
                continue

            start = ent.get(self.start_field)
            end = ent.get(self.end_field)
            label = ent.get(self.label_field)

            if not isinstance(start, int) or not isinstance(end, int):
                errors.append(f"Entity[{i}] start/end must be integers, got start={start!r} end={end!r}")
                continue

            if start < 0 or end > text_len or start >= end:
                errors.append(
                    f"Entity[{i}] has invalid boundary: start={start}, end={end}, text_len={text_len}"
                )
                continue

            if label is None or not isinstance(label, str) or not label.strip():
                errors.append(f"Entity[{i}] missing or invalid label: {label!r}")
                continue

            if self.valid_labels is not None and label not in self.valid_labels:
                # Not necessarily fatal — could be a label we don't map — but
                # flag it so it's visible in the preprocessing log.
                errors.append(f"Entity[{i}] has unmapped label '{label}' (not fatal, will be filtered).")

            seen_spans.append((start, end))

        # Detect overlapping entity spans (handled downstream, but flagged here).
        seen_spans.sort()
        for j in range(1, len(seen_spans)):
            prev_start, prev_end = seen_spans[j - 1]
            cur_start, cur_end = seen_spans[j]
            if cur_start < prev_end:
                errors.append(
                    f"Overlapping entity spans detected: ({prev_start},{prev_end}) and ({cur_start},{cur_end})."
                )

        # A record is fatally invalid only if the text is missing/empty, or an
        # entity has a genuinely malformed shape/boundary. Unmapped-label and
        # overlap notices are warnings, kept for visibility but not fatal.
        fatal = any(
            "Missing or empty" in e
            or "is not an object" in e
            or "must be integers" in e
            or "invalid boundary" in e
            or "missing or invalid label" in e
            for e in errors
        )

        return ValidationResult(is_valid=not fatal, record=record, errors=errors)

    def validate_dataset(self, records: List[Any]) -> ValidationReport:
        """Validate every record in a dataset, dropping fatally invalid ones."""
        valid_records: List[Dict[str, Any]] = []
        invalid_records: List[Tuple[Dict[str, Any], List[str]]] = []

        for record in records:
            result = self.validate_record(record)
            if result.is_valid:
                valid_records.append(result.record)
                if result.errors:
                    logger.warning("Record kept with warnings: %s", result.errors)
            else:
                invalid_records.append((record, result.errors))
                logger.warning("Record dropped: %s", result.errors)

        report = ValidationReport(
            total_records=len(records),
            valid_records=valid_records,
            invalid_records=invalid_records,
        )
        logger.info(report.summary())
        return report
