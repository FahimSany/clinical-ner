"""Loss functions for token classification, with class-imbalance strategies.

All losses ignore positions labeled IGNORE_INDEX (-100) — special tokens
and padding — matching the alignment done in src/data/dataset.py.
"""

from __future__ import annotations

from typing import Optional

from src.data.dataset import IGNORE_INDEX


def build_loss_fn(loss_type: str = "baseline", class_weights=None, focal_gamma: float = 2.0):
    """Factory returning a configured loss module.

    Args:
        loss_type: "baseline" | "class_weighted" | "focal"
        class_weights: 1D tensor of per-class weights, required for
            "class_weighted" (and optionally used to weight "focal" too).
        focal_gamma: Focusing parameter for focal loss.

    Returns:
        A callable loss module: loss_fn(logits, labels) -> scalar tensor.
    """
    import torch.nn as nn

    if loss_type == "baseline":
        return nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    if loss_type == "class_weighted":
        if class_weights is None:
            raise ValueError("class_weighted loss requires class_weights.")
        return nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, weight=class_weights)

    if loss_type == "focal":
        return FocalLoss(gamma=focal_gamma, weight=class_weights, ignore_index=IGNORE_INDEX)

    raise ValueError(f"Unknown loss_type '{loss_type}'. Expected baseline | class_weighted | focal.")


class FocalLoss:
    """Focal loss for token classification (Lin et al., 2017), adapted for
    per-token classification with an ignore_index for special/padding tokens.

    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    Down-weights well-classified (high-confidence, correct) tokens so rare
    entity classes contribute proportionally more to the gradient than the
    dominant "O" class.
    """

    def __init__(self, gamma: float = 2.0, weight=None, ignore_index: int = IGNORE_INDEX):
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index

    def __call__(self, logits, labels):
        import torch
        import torch.nn.functional as F

        # Expects already-flattened shapes: logits (N, num_labels), labels (N,)
        # — matching nn.CrossEntropyLoss's convention so trainer.py can call
        # every loss variant identically.
        valid_mask = labels != self.ignore_index
        if valid_mask.sum() == 0:
            return logits.sum() * 0.0  # zero, but keeps grad graph valid

        logits_valid = logits[valid_mask]
        labels_valid = labels[valid_mask]

        log_probs = F.log_softmax(logits_valid, dim=-1)
        probs = log_probs.exp()

        log_pt = log_probs.gather(1, labels_valid.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, labels_valid.unsqueeze(1)).squeeze(1)

        focal_term = (1.0 - pt).pow(self.gamma)
        loss = -focal_term * log_pt

        if self.weight is not None:
            weight = self.weight.to(logits.device)
            alpha = weight[labels_valid]
            loss = loss * alpha

        return loss.mean()

    def to(self, device):
        # Mirror nn.Module.to() so trainer code can call loss_fn.to(device)
        # uniformly regardless of which loss type is active.
        if self.weight is not None:
            self.weight = self.weight.to(device)
        return self


def compute_class_weights(label_counts: dict, label_to_id: dict):
    """Compute inverse-frequency class weights from a {label: count} dict.

    Returns a torch tensor of shape (num_labels,), ordered by label id.
    Labels with zero count get a weight of 0 to avoid inf.
    """
    import torch

    num_labels = len(label_to_id)
    weights = [0.0] * num_labels
    total = sum(label_counts.values()) or 1

    for label, idx in label_to_id.items():
        count = label_counts.get(label, 0)
        weights[idx] = (total / (num_labels * count)) if count > 0 else 0.0

    return torch.tensor(weights, dtype=torch.float)
