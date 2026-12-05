"""Random seed control for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if installed).

    Args:
        seed: The seed value to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Prefer determinism over raw speed for reproducibility.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        # PyTorch not installed yet in this environment; seeding the parts
        # that are available is still useful (e.g. for pure data prep steps).
        pass
