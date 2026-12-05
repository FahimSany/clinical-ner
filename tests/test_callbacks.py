"""Unit tests for src/training/callbacks.py."""

from src.training.callbacks import EarlyStopping


def test_early_stopping_max_mode_improves():
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.5) is True  # first score always "best"
    assert es.step(0.6) is True  # improved
    assert es.should_stop is False


def test_early_stopping_max_mode_triggers_after_patience():
    es = EarlyStopping(patience=2, mode="max")
    es.step(0.8)  # best
    assert es.step(0.7) is False  # no improvement, 1/2
    assert es.should_stop is False
    assert es.step(0.75) is False  # no improvement, 2/2
    assert es.should_stop is True


def test_early_stopping_min_mode():
    es = EarlyStopping(patience=1, mode="min")
    assert es.step(1.0) is True  # best (first)
    assert es.step(0.5) is True  # lower is better -> improved
    assert es.step(0.6) is False  # worse
    assert es.should_stop is True


def test_early_stopping_min_delta_requires_meaningful_improvement():
    es = EarlyStopping(patience=1, mode="max", min_delta=0.05)
    es.step(0.80)
    # 0.81 is technically higher but below min_delta threshold
    is_best = es.step(0.81)
    assert is_best is False
    assert es.should_stop is True


def test_early_stopping_invalid_mode_raises():
    import pytest
    with pytest.raises(ValueError):
        EarlyStopping(mode="sideways")
