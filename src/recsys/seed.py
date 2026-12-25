"""Deterministic random seed helper across stdlib, NumPy, and optional PyTorch."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, *, deterministic_torch: bool = False) -> np.random.Generator:
    """Seed Python, NumPy, PYTHONHASHSEED, and PyTorch (if installed).

    Returns a seeded ``np.random.Generator`` for explicit local sampling.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
    except ImportError:
        pass

    return np.random.default_rng(seed)
