"""NER evaluation metrics using seqeval.

seqeval evaluates at the entity span level (not token level), which is the
standard for NER: a partially-correct span counts as wrong, matching how
these predictions will actually be used (a half-extracted drug name isn't
useful). Requires string BIO label sequences, so predictions/labels are
converted from ids back to tag strings before scoring.
"""

from __future__ import annotations

from typing import Dict, List

from src.data.dataset import IGNORE_INDEX


def ids_to_label_sequences(
    pred_ids: List[List[int]],
    label_ids: List[List[int]],
    id_to_label: Dict[int, str],
) -> tuple[List[List[str]], List[List[str]]]:
    """Convert padded/aligned id sequences into seqeval-ready label
    sequences, dropping positions where the true label is IGNORE_INDEX
    (special tokens / padding / non-first-subword positions).

    Args:
        pred_ids: Per-example list of predicted label ids (one per token
            position, same shape as label_ids).
        label_ids: Per-example list of true label ids, with IGNORE_INDEX
            at positions that should not be scored.
        id_to_label: Mapping from label id to tag string.

    Returns:
        (true_sequences, pred_sequences) as lists of lists of tag strings,
        ready for seqeval.metrics functions.
    """
    true_sequences: List[List[str]] = []
    pred_sequences: List[List[str]] = []

    for preds, labels in zip(pred_ids, label_ids):
        true_seq: List[str] = []
        pred_seq: List[str] = []
        for p, l in zip(preds, labels):
            if l == IGNORE_INDEX:
                continue
            true_seq.append(id_to_label[l])
            pred_seq.append(id_to_label[p])
        true_sequences.append(true_seq)
        pred_sequences.append(pred_seq)

    return true_sequences, pred_sequences


def compute_metrics(
    pred_ids: List[List[int]],
    label_ids: List[List[int]],
    id_to_label: Dict[int, str],
) -> Dict[str, object]:
    """Compute overall and per-entity precision/recall/F1 with seqeval.

    Returns a dict with:
        - "overall": {"precision", "recall", "f1"}
        - "per_entity": {"DRUG": {...}, "DOSAGE": {...}}
        - "classification_report": seqeval's full text report
    """
    from seqeval.metrics import (
        classification_report,
        precision_score,
        recall_score,
        f1_score,
    )

    true_seqs, pred_seqs = ids_to_label_sequences(pred_ids, label_ids, id_to_label)

    overall = {
        "precision": precision_score(true_seqs, pred_seqs),
        "recall": recall_score(true_seqs, pred_seqs),
        "f1": f1_score(true_seqs, pred_seqs),
    }

    report_dict = classification_report(true_seqs, pred_seqs, output_dict=True, zero_division=0)
    per_entity = {
        entity: {
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1-score"],
            "support": scores["support"],
        }
        for entity, scores in report_dict.items()
        if entity not in ("micro avg", "macro avg", "weighted avg")
    }

    report_text = classification_report(true_seqs, pred_seqs, zero_division=0)

    return {
        "overall": overall,
        "per_entity": per_entity,
        "classification_report": report_text,
    }
