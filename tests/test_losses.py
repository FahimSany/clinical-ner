"""Unit tests for src/training/losses.py."""

import pytest

from src.data.dataset import IGNORE_INDEX
from src.training.losses import build_loss_fn, compute_class_weights


def test_build_baseline_loss():
    import torch

    loss_fn = build_loss_fn("baseline")
    logits = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 2, IGNORE_INDEX])
    loss = loss_fn(logits, labels)
    assert loss.item() >= 0
    assert not torch.isnan(loss)


def test_build_class_weighted_loss_requires_weights():
    with pytest.raises(ValueError):
        build_loss_fn("class_weighted", class_weights=None)


def test_build_class_weighted_loss_runs():
    import torch

    weights = torch.tensor([1.0, 2.0, 2.0, 3.0, 3.0])
    loss_fn = build_loss_fn("class_weighted", class_weights=weights)
    logits = torch.randn(4, 5)
    labels = torch.tensor([0, 1, 2, 3])
    loss = loss_fn(logits, labels)
    assert loss.item() >= 0


def test_focal_loss_runs_and_ignores_ignore_index():
    import torch

    loss_fn = build_loss_fn("focal", focal_gamma=2.0)
    logits = torch.randn(4, 5)
    labels = torch.tensor([0, 1, IGNORE_INDEX, IGNORE_INDEX])
    loss = loss_fn(logits, labels)
    assert loss.item() >= 0
    assert not torch.isnan(loss)


def test_focal_loss_all_ignored_returns_zero():
    import torch

    loss_fn = build_loss_fn("focal")
    logits = torch.randn(3, 5, requires_grad=True)
    labels = torch.full((3,), IGNORE_INDEX)
    loss = loss_fn(logits, labels)
    assert loss.item() == 0.0


def test_unknown_loss_type_raises():
    with pytest.raises(ValueError):
        build_loss_fn("not_a_real_loss")


def test_compute_class_weights_inverse_frequency():
    label_to_id = {"O": 0, "B-DRUG": 1, "B-DOSAGE": 2}
    counts = {"O": 100, "B-DRUG": 10, "B-DOSAGE": 5}
    weights = compute_class_weights(counts, label_to_id)
    # Rarer classes should get higher weight.
    assert weights[2] > weights[1] > weights[0]


def test_compute_class_weights_zero_count_gets_zero_weight():
    label_to_id = {"O": 0, "B-DRUG": 1}
    counts = {"O": 100}  # B-DRUG never seen
    weights = compute_class_weights(counts, label_to_id)
    assert weights[1] == 0.0
