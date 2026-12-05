"""Model evaluation: runs inference over a dataset and computes metrics."""

from __future__ import annotations

from typing import Dict, List

from src.evaluation.metrics import compute_metrics
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_model(model, dataloader, device, id_to_label: Dict[int, str]) -> Dict[str, object]:
    """Run `model` over every batch in `dataloader` and compute NER metrics.

    Args:
        model: A Hugging Face token classification model.
        dataloader: Yields dicts with "input_ids", "attention_mask", "labels".
        device: torch device to run inference on.
        id_to_label: label id -> tag string mapping.

    Returns:
        The dict produced by src.evaluation.metrics.compute_metrics.
    """
    import torch

    model.eval()
    all_pred_ids: List[List[int]] = []
    all_label_ids: List[List[int]] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu()

            all_pred_ids.extend(preds.tolist())
            all_label_ids.extend(labels.tolist())

    metrics = compute_metrics(all_pred_ids, all_label_ids, id_to_label)
    logger.info(
        "Eval: precision=%.4f recall=%.4f f1=%.4f",
        metrics["overall"]["precision"],
        metrics["overall"]["recall"],
        metrics["overall"]["f1"],
    )
    return metrics
