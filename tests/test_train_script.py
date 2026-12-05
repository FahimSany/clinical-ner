"""Unit test for the train/val/test splitting logic in scripts/train.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from train import split_records  # noqa: E402


def test_split_records_produces_correct_sizes():
    records = [{"id": i} for i in range(100)]
    train, val, test = split_records(records, train_frac=0.8, val_frac=0.1, seed=42)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10


def test_split_records_covers_every_record_exactly_once():
    records = [{"id": i} for i in range(20)]
    train, val, test = split_records(records, train_frac=0.7, val_frac=0.15, seed=1)
    all_ids = sorted(r["id"] for r in train + val + test)
    assert all_ids == list(range(20))


def test_split_records_is_deterministic_given_same_seed():
    records = [{"id": i} for i in range(20)]
    split_a = split_records(records, 0.7, 0.15, seed=7)
    split_b = split_records(records, 0.7, 0.15, seed=7)
    assert [r["id"] for r in split_a[0]] == [r["id"] for r in split_b[0]]


def test_split_records_different_seeds_can_differ():
    records = [{"id": i} for i in range(20)]
    split_a = split_records(records, 0.7, 0.15, seed=1)
    split_b = split_records(records, 0.7, 0.15, seed=2)
    # Not guaranteed to differ in principle, but astronomically likely for n=20.
    assert [r["id"] for r in split_a[0]] != [r["id"] for r in split_b[0]]
