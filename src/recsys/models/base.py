"""Abstract interface shared by all Stage 1 base scorers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np

from recsys.data.schema import SplitBundle


class BaseScorer(ABC):
    """Uniform scoring interface for collaborative, content, and baseline models."""

    name: str = "base"

    @abstractmethod
    def fit(self, split: SplitBundle) -> BaseScorer:
        """Fit strictly on ``split.train`` (and ``split.train_tags`` if used)."""

    @abstractmethod
    def score_all(self, user_idx: int) -> np.ndarray:
        """Return a float32 array of shape ``(n_items,)`` over the full catalogue."""

    def score_candidates(self, user_idx: int, item_idxs: np.ndarray) -> np.ndarray:
        """Return scores for a subset of ``item_idxs``."""
        scores = self.score_all(user_idx)
        return scores[np.asarray(item_idxs, dtype=np.int64)]

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        """Return a float32 array of shape ``(len(user_idxs), n_items)``."""
        return np.vstack([np.asarray(self.score_all(int(u)), dtype=np.float32) for u in user_idxs])

    def recommend(
        self,
        user_idx: int,
        k: int = 10,
        exclude_items: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(top_item_idxs, top_scores)`` of length ``<= k`` with seen items masked."""
        scores = np.array(self.score_all(user_idx), dtype=np.float32, copy=True)
        if exclude_items is not None:
            exc = np.fromiter(exclude_items, dtype=np.int64)
            if exc.size > 0:
                scores[exc] = -np.inf

        k_eff = min(k, int(np.isfinite(scores).sum()))
        if k_eff <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
        # Deterministic tie-break: score desc, item_idx asc
        order = np.lexsort((top_idx, -scores[top_idx]))
        top_idx = top_idx[order].astype(np.int32)
        return top_idx, scores[top_idx]
