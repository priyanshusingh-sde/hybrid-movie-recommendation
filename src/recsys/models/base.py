"""Abstract base interface shared by all Stage 1 recommender/scorer models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

import joblib
import numpy as np

from recsys.data.schema import SplitBundle

T = TypeVar("T", bound="BaseRecommender")


class BaseRecommender(ABC):
    """Uniform interface for every Stage 1 recommender: ``fit``, ``score``, ``save``, ``load``.

    Subclasses implement :meth:`fit` (strictly on ``split.train`` — Rule 1) and
    :meth:`score_all` (full-catalogue float32 vector for one user). Batch scoring,
    aligned pair scoring, top-k masking, and joblib persistence are shared here so
    scorers cannot accidentally drift in tie-breaking or unseen-item handling.
    """

    name: str = "base"

    @abstractmethod
    def fit(self, split: SplitBundle) -> BaseRecommender:
        """Fit strictly on ``split.train`` (and ``split.train_tags`` if used).

        Args:
            split: Active dataset split; validation and test rows must never be read.

        Returns:
            ``self`` after fitting.
        """

    @abstractmethod
    def score_all(self, user_idx: int) -> np.ndarray:
        """Return a float32 score vector of shape ``(n_items,)`` over the full catalogue.

        Args:
            user_idx: Contiguous integer user index.

        Returns:
            1-D ``float32`` numpy array aligned with item indices ``0..n_items-1``.
        """

    def score(
        self,
        user_idxs: Iterable[int] | np.ndarray,
        item_idxs: Iterable[int] | np.ndarray,
    ) -> np.ndarray:
        """Score aligned ``(user_idx, item_idx)`` pairs.

        Args:
            user_idxs: Sequence of contiguous user indices.
            item_idxs: Sequence of contiguous item indices of identical shape.

        Returns:
            1-D ``float32`` array of predicted scores for each pair.
        """
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        i_arr = np.asarray(item_idxs, dtype=np.int32)
        if u_arr.shape != i_arr.shape:
            raise ValueError(f"user_idxs and item_idxs must match shape, got {u_arr.shape} vs {i_arr.shape}.")
        if u_arr.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(u_arr.size, dtype=np.float32)
        for u in np.unique(u_arr):
            mask = u_arr == u
            s = self.score_all(int(u))
            out[mask] = s[i_arr[mask]]
        return out

    def score_candidates(self, user_idx: int, item_idxs: np.ndarray) -> np.ndarray:
        """Return scores for a candidate subset ``item_idxs`` of one user.

        Args:
            user_idx: Contiguous integer user index.
            item_idxs: Candidate item indices to extract.

        Returns:
            1-D ``float32`` array aligned with ``item_idxs``.
        """
        scores = self.score_all(user_idx)
        return scores[np.asarray(item_idxs, dtype=np.int64)]

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        """Return a dense score matrix of shape ``(len(user_idxs), n_items)``.

        Args:
            user_idxs: Array of contiguous user indices to score.

        Returns:
            2-D ``float32`` array stacked row-wise per user.
        """
        return np.vstack([np.asarray(self.score_all(int(u)), dtype=np.float32) for u in user_idxs])

    def recommend(
        self,
        user_idx: int,
        k: int = 10,
        exclude_items: Iterable[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(top_item_idxs, top_scores)`` of length ``<= k`` with seen items masked.

        Tie-breaking is deterministic by ascending ``item_idx`` via ``np.lexsort`` so
        repeated evaluations produce identical rankings regardless of platform.
        """
        scores = np.array(self.score_all(user_idx), dtype=np.float32, copy=True)
        if exclude_items is not None:
            exc = np.fromiter(exclude_items, dtype=np.int64)
            if exc.size > 0:
                scores[exc] = -np.inf

        k_eff = min(k, int(np.isfinite(scores).sum()))
        if k_eff <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
        order = np.lexsort((top_idx, -scores[top_idx]))
        top_idx = top_idx[order].astype(np.int32)
        return top_idx, scores[top_idx]

    def save(self, path: str | Path) -> Path:
        """Persist the fitted recommender to disk via ``joblib``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls: type[T], path: str | Path) -> T:
        """Load a persisted recommender from disk and verify its runtime type."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, loaded {type(obj).__name__}.")
        return obj


# Backwards-compatible alias so existing imports and saved joblib artifacts load cleanly.
BaseScorer = BaseRecommender
