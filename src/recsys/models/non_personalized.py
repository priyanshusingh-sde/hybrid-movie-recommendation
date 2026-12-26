"""Train-only E1 baseline scorers: global popularity, recent popularity, shrunk mean, user+item bias."""

from __future__ import annotations

import numpy as np

from recsys.data.schema import SplitBundle
from recsys.models.base import BaseScorer


class GlobalPopularityScorer(BaseScorer):
    """Global item popularity fitted strictly on ``split.train`` (Rule 1)."""

    name = "global_popularity"

    def __init__(self, mode: str = "positive_count") -> None:
        if mode not in {"positive_count", "interaction_count"}:
            raise ValueError(f"Unsupported mode '{mode}'. Use 'positive_count' or 'interaction_count'.")
        self.mode = mode
        self.scores_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> GlobalPopularityScorer:
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        if self.mode == "positive_count":
            pos = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
            self.scores_ = np.bincount(items[pos], minlength=split.n_items).astype(np.float32)
        else:
            self.scores_ = np.bincount(items, minlength=split.n_items).astype(np.float32)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        del user_idx
        if self.scores_ is None:
            raise RuntimeError("GlobalPopularityScorer must be fitted first.")
        return self.scores_.copy()

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.scores_ is None:
            raise RuntimeError("GlobalPopularityScorer must be fitted first.")
        return np.broadcast_to(self.scores_, (len(user_idxs), self.scores_.size)).copy()

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        del user_idxs
        if self.scores_ is None:
            raise RuntimeError("GlobalPopularityScorer must be fitted first.")
        return self.scores_[np.asarray(item_idxs, dtype=np.int32)]


class RecentPopularityScorer(BaseScorer):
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
        ts = split.train["timestamp"].to_numpy(dtype=np.int64)
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        if ts.size == 0:
            self.scores_ = np.zeros(split.n_items, dtype=np.float32)
            return self
        max_train_ts = int(ts.max())
        self.cutoff_ts_ = max_train_ts - self.window_days * 86_400
        in_window = ts >= self.cutoff_ts_
        if self.mode == "positive_count":
            pos = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
            mask = in_window & pos
        else:
            mask = in_window
        self.scores_ = np.bincount(items[mask], minlength=split.n_items).astype(np.float32)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        del user_idx
        if self.scores_ is None:
            raise RuntimeError("RecentPopularityScorer must be fitted first.")
        return self.scores_.copy()

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.scores_ is None:
            raise RuntimeError("RecentPopularityScorer must be fitted first.")
        return np.broadcast_to(self.scores_, (len(user_idxs), self.scores_.size)).copy()

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        del user_idxs
        if self.scores_ is None:
            raise RuntimeError("RecentPopularityScorer must be fitted first.")
        return self.scores_[np.asarray(item_idxs, dtype=np.int32)]


class ShrunkMeanRatingScorer(BaseScorer):
    """Bayesian-smoothed item mean rating fitted strictly on ``split.train`` (Rule 1)."""

    name = "shrunk_mean"

    def __init__(self, prior_strength: float = 25.0) -> None:
        if prior_strength < 0:
            raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
        self.prior_strength = float(prior_strength)
        self.global_mean_: float = 0.0
        self.scores_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> ShrunkMeanRatingScorer:
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        ratings = split.train["rating"].to_numpy(dtype=np.float32)
        self.global_mean_ = float(ratings.mean(dtype=np.float64)) if ratings.size else 0.0
        counts = np.bincount(items, minlength=split.n_items).astype(np.float64)
        sums = np.bincount(items, weights=ratings.astype(np.float64), minlength=split.n_items)
        self.scores_ = (
            (sums + self.prior_strength * self.global_mean_)
            / np.maximum(counts + self.prior_strength, 1e-12)
        ).astype(np.float32)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        del user_idx
        if self.scores_ is None:
            raise RuntimeError("ShrunkMeanRatingScorer must be fitted first.")
        return self.scores_.copy()

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.scores_ is None:
            raise RuntimeError("ShrunkMeanRatingScorer must be fitted first.")
        return np.broadcast_to(self.scores_, (len(user_idxs), self.scores_.size)).copy()

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        del user_idxs
        if self.scores_ is None:
            raise RuntimeError("ShrunkMeanRatingScorer must be fitted first.")
        return self.scores_[np.asarray(item_idxs, dtype=np.int32)]


class UserItemBiasScorer(BaseScorer):
    """Regularized baseline predictor r_hat(u, i) = mu + b_u + b_i (train only, Rule 1).

    Uses fast alternating closed-form ridge updates over observed training ratings
    only (never fills missing ratings — Rule 4). Note: for full-catalogue ranking
    within a single user, ``b_u`` is constant across items so ordering follows ``b_i``,
    while ``score(users, items)`` returns the full personalized ``mu + b_u + b_i``
    prediction (also usable for RMSE/MAE diagnostic checks on rating models).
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

    def score_all(self, user_idx: int) -> np.ndarray:
        if self.user_bias_ is None or self.item_bias_ is None:
            raise RuntimeError("UserItemBiasScorer must be fitted first.")
        bu = float(self.user_bias_[int(user_idx)]) if 0 <= int(user_idx) < self.user_bias_.size else 0.0
        return (self.global_mean_ + bu + self.item_bias_).astype(np.float32)

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.user_bias_ is None or self.item_bias_ is None:
            raise RuntimeError("UserItemBiasScorer must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        bu = self.user_bias_[u_arr][:, None]
        return (self.global_mean_ + bu + self.item_bias_[None, :]).astype(np.float32)

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        if self.user_bias_ is None or self.item_bias_ is None:
            raise RuntimeError("UserItemBiasScorer must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        i_arr = np.asarray(item_idxs, dtype=np.int32)
        if u_arr.shape != i_arr.shape:
            raise ValueError(f"Shape mismatch: {u_arr.shape} vs {i_arr.shape}")
        return (self.global_mean_ + self.user_bias_[u_arr] + self.item_bias_[i_arr]).astype(np.float32)
