"""Train-only E1 non-personalized baselines: global/recent popularity, shrunk mean, user+item bias."""

from __future__ import annotations

import numpy as np

from recsys.data.schema import SplitBundle
from recsys.models.base import BaseRecommender


def compute_item_counts(
    items: np.ndarray,
    n_items: int,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Count training interactions per item, optionally filtered by a boolean mask.

    Args:
        items: Contiguous item index array from ``split.train``.
        n_items: Total catalogue size.
        mask: Optional boolean mask (e.g. ``rating >= relevant_threshold`` or recency window).

    Returns:
        1-D ``float32`` count vector of shape ``(n_items,)``.
    """
    selected = items if mask is None else items[mask]
    return np.bincount(selected, minlength=n_items).astype(np.float32)


def compute_bayesian_item_mean(
    items: np.ndarray,
    ratings: np.ndarray,
    n_items: int,
    prior_strength: float,
) -> tuple[float, np.ndarray]:
    """Compute Bayesian-shrunk item mean ratings strictly from observed training ratings.

    Formula: ``(sum_i + m * mu) / (count_i + m)``. Missing ratings are never filled (Rule 4).

    Returns:
        Tuple ``(global_mean, shrunk_scores_float32)``.
    """
    global_mean = float(ratings.mean(dtype=np.float64)) if ratings.size else 0.0
    counts = np.bincount(items, minlength=n_items).astype(np.float64)
    sums = np.bincount(items, weights=ratings.astype(np.float64), minlength=n_items)
    scores = ((sums + prior_strength * global_mean) / np.maximum(counts + prior_strength, 1e-12)).astype(np.float32)
    return global_mean, scores


class _ItemVectorRecommender(BaseRecommender):
    """Shared scoring helpers for user-independent ``(n_items,)`` score vectors."""

    scores_: np.ndarray | None = None

    def _require_scores(self) -> np.ndarray:
        if self.scores_ is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before scoring.")
        return self.scores_

    def score_all(self, user_idx: int) -> np.ndarray:
        """Return a copy of the precomputed item vector (identical across users)."""
        del user_idx
        return self._require_scores().copy()

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        """Broadcast the item score vector across ``len(user_idxs)`` rows."""
        vec = self._require_scores()
        return np.broadcast_to(vec, (len(user_idxs), vec.size)).copy()

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        """Look up precomputed item scores for ``item_idxs``."""
        del user_idxs
        return self._require_scores()[np.asarray(item_idxs, dtype=np.int32)]


class GlobalPopularityScorer(_ItemVectorRecommender):
    """Global item popularity fitted strictly on ``split.train`` (Rule 1)."""

    name = "global_popularity"

    def __init__(self, mode: str = "positive_count") -> None:
        if mode not in {"positive_count", "interaction_count"}:
            raise ValueError(f"Unsupported mode '{mode}'. Use 'positive_count' or 'interaction_count'.")
        self.mode = mode
        self.scores_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> GlobalPopularityScorer:
        """Count positive (or all) training interactions per item."""
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        if self.mode == "positive_count":
            mask = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
        else:
            mask = None
        self.scores_ = compute_item_counts(items, split.n_items, mask=mask)
        return self


class RecentPopularityScorer(_ItemVectorRecommender):
    """Recency-windowed item popularity relative to ``max(train.timestamp)`` (Rule 1).

    The window cutoff ``train_max_ts - window_days * 86400`` uses training timestamps
    only (never validation or test). ``window_days`` is tuned on validation NDCG@10.
    """

    name = "recent_popularity"

    def __init__(self, window_days: int = 365, mode: str = "positive_count") -> None:
        if window_days <= 0:
            raise ValueError(f"window_days must be positive, got {window_days}")
        if mode not in {"positive_count", "interaction_count"}:
            raise ValueError(f"Unsupported mode '{mode}'.")
        self.window_days = int(window_days)
        self.mode = mode
        self.cutoff_ts_: int = 0
        self.scores_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> RecentPopularityScorer:
        """Count interactions inside the trailing ``window_days`` of ``split.train``."""
        ts = split.train["timestamp"].to_numpy(dtype=np.int64)
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        if ts.size == 0:
            self.scores_ = np.zeros(split.n_items, dtype=np.float32)
            return self
        self.cutoff_ts_ = int(ts.max()) - self.window_days * 86_400
        mask = ts >= self.cutoff_ts_
        if self.mode == "positive_count":
            mask = mask & (split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold)
        self.scores_ = compute_item_counts(items, split.n_items, mask=mask)
        return self


class ShrunkMeanRatingScorer(_ItemVectorRecommender):
    """Bayesian-smoothed item mean rating fitted strictly on ``split.train`` (Rule 1)."""

    name = "shrunk_mean"

    def __init__(self, prior_strength: float = 25.0) -> None:
        if prior_strength < 0:
            raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
        self.prior_strength = float(prior_strength)
        self.global_mean_: float = 0.0
        self.scores_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> ShrunkMeanRatingScorer:
        """Estimate global mean and shrunk per-item means on ``split.train``."""
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        ratings = split.train["rating"].to_numpy(dtype=np.float32)
        self.global_mean_, self.scores_ = compute_bayesian_item_mean(
            items, ratings, split.n_items, self.prior_strength
        )
        return self


class UserItemBiasScorer(BaseRecommender):
    """Regularized baseline predictor ``r_hat(u, i) = mu + b_u + b_i`` (train only, Rule 1).

    Uses alternating closed-form ridge updates over observed training ratings only
    (never fills missing ratings — Rule 4). Within a single user, ``b_u`` is constant
    across items so ranking follows ``b_i``, while :meth:`score` returns the full
    personalized prediction (usable for RMSE/MAE diagnostic checks on rating models).
    """

    name = "user_item_bias"

    def __init__(self, reg_item: float = 25.0, reg_user: float = 10.0, n_iters: int = 10) -> None:
        self.reg_item = float(reg_item)
        self.reg_user = float(reg_user)
        self.n_iters = max(1, int(n_iters))
        self.global_mean_: float = 0.0
        self.user_bias_: np.ndarray | None = None
        self.item_bias_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> UserItemBiasScorer:
        """Fit ``mu``, ``b_u``, and ``b_i`` by alternating ridge updates on ``split.train``."""
        u = split.train["user_idx"].to_numpy(dtype=np.int32)
        i = split.train["item_idx"].to_numpy(dtype=np.int32)
        r = split.train["rating"].to_numpy(dtype=np.float64)

        mu = float(r.mean()) if r.size else 0.0
        self.global_mean_ = mu
        b_u = np.zeros(split.n_users, dtype=np.float64)
        b_i = np.zeros(split.n_items, dtype=np.float64)

        u_cnt = np.bincount(u, minlength=split.n_users).astype(np.float64)
        i_cnt = np.bincount(i, minlength=split.n_items).astype(np.float64)

        for _ in range(self.n_iters):
            res_i = r - mu - b_u[u]
            i_sum = np.bincount(i, weights=res_i, minlength=split.n_items)
            b_i = i_sum / np.maximum(i_cnt + self.reg_item, 1e-12)

            res_u = r - mu - b_i[i]
            u_sum = np.bincount(u, weights=res_u, minlength=split.n_users)
            b_u = u_sum / np.maximum(u_cnt + self.reg_user, 1e-12)

        self.user_bias_ = b_u.astype(np.float32)
        self.item_bias_ = b_i.astype(np.float32)
        return self

    def _require_biases(self) -> tuple[np.ndarray, np.ndarray]:
        if self.user_bias_ is None or self.item_bias_ is None:
            raise RuntimeError("UserItemBiasScorer must be fitted before scoring.")
        return self.user_bias_, self.item_bias_

    def score_all(self, user_idx: int) -> np.ndarray:
        """Return ``mu + b_u + b_i`` across all items for one user."""
        ub, ib = self._require_biases()
        bu = float(ub[int(user_idx)]) if 0 <= int(user_idx) < ub.size else 0.0
        return (self.global_mean_ + bu + ib).astype(np.float32)

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        """Vectorized batch scoring returning shape ``(len(user_idxs), n_items)``."""
        ub, ib = self._require_biases()
        bu = ub[np.asarray(user_idxs, dtype=np.int32)][:, None]
        return (self.global_mean_ + bu + ib[None, :]).astype(np.float32)

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        """Score aligned ``(user_idx, item_idx)`` pairs with ``mu + b_u + b_i``."""
        ub, ib = self._require_biases()
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        i_arr = np.asarray(item_idxs, dtype=np.int32)
        if u_arr.shape != i_arr.shape:
            raise ValueError(f"Shape mismatch: {u_arr.shape} vs {i_arr.shape}")
        return (self.global_mean_ + ub[u_arr] + ib[i_arr]).astype(np.float32)
