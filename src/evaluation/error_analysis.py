"""Entity-level error analysis: false positives, false negatives, and
boundary/type mismatches, for inspecting where a trained model fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.data.dataset import IGNORE_INDEX


@dataclass
class EntitySpan:
    start_token: int
    end_token: int  # exclusive
    label: str  # "DRUG" | "DOSAGE"


def extract_entity_spans(tags: List[str]) -> List[EntitySpan]:
    """Extract entity spans from a BIO tag sequence (token indices, not
    character offsets — these operate on the aligned token sequence).
    """
    spans: List[EntitySpan] = []
    current_label = None
    current_start = None

    for i, tag in enumerate(tags + ["O"]):  # sentinel to flush trailing span
        if tag.startswith("B-"):
            if current_label is not None:
                spans.append(EntitySpan(current_start, i, current_label))
            current_label = tag[2:]
            current_start = i
        elif tag.startswith("I-") and current_label == tag[2:]:
            continue  # extend current span
        else:
            if current_label is not None:
                spans.append(EntitySpan(current_start, i, current_label))
            current_label = None
            current_start = None

    return spans


def analyze_errors(
    true_tag_sequences: List[List[str]],
    pred_tag_sequences: List[List[str]],
) -> Dict[str, object]:
    """Compare true vs. predicted BIO sequences and classify entity-level errors.

    Returns counts and examples for:
        - false_positives: predicted entities with no matching true entity
        - false_negatives: true entities with no matching predicted entity
        - type_mismatches: same span, wrong entity type
    """
    false_positives = []
    false_negatives = []
    type_mismatches = []

    for example_idx, (true_tags, pred_tags) in enumerate(zip(true_tag_sequences, pred_tag_sequences)):
        true_spans = {(s.start_token, s.end_token): s.label for s in extract_entity_spans(true_tags)}
        pred_spans = {(s.start_token, s.end_token): s.label for s in extract_entity_spans(pred_tags)}

        for span, label in pred_spans.items():
            if span not in true_spans:
                false_positives.append({"example": example_idx, "span": span, "predicted_label": label})
            elif true_spans[span] != label:
                type_mismatches.append(
                    {"example": example_idx, "span": span, "true_label": true_spans[span], "predicted_label": label}
                )

        for span, label in true_spans.items():
            if span not in pred_spans:
                false_negatives.append({"example": example_idx, "span": span, "true_label": label})

    return {
        "num_false_positives": len(false_positives),
        "num_false_negatives": len(false_negatives),
        "num_type_mismatches": len(type_mismatches),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "type_mismatches": type_mismatches,
    }
