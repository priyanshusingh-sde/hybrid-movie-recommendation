"""Abstract contract shared by Stage 2 candidate rankers and fusion models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Stage2Ranker(ABC):
    """Uniform prediction contract for Stage 2 meta-models (linear, RRF, LogReg, GBDT, MLP).

    Saved ``.joblib`` and ``.pt`` artifacts remain directly loadable through their
    original module paths; this class documents the shared ``predict(df)`` interface.
    """

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Score a candidate meta-feature table and return a 1-D ``float32`` array.

        Args:
            df: Candidate rows aligned with ``(user_idx, item_idx)`` and train-only features.

        Returns:
            Predicted relevance/ranking score per row.
        """
