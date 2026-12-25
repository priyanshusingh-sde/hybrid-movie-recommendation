"""Binary-relevance ranking metrics and rating-only error metrics (Rule 3)."""

from __future__ import annotations

from collections.abc import Sequence, Set

import numpy as np


def _hits(recommended: Sequence[int], relevant: Set[int], k: int) -> np.ndarray:
    top = recommended[:k]
    return np.fromiter(
        (1.0 if int(i) in relevant else 0.0 for i in top),
        dtype=np.float64,
        count=len(top),
    )


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K (binary relevance, headline metric)."""
    if k <= 0 or not relevant:
        return 0.0
    hits = _hits(recommended, relevant, k)
    if hits.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, hits.size + 2, dtype=np.float64))
    dcg = float(np.sum(hits * discounts))
    ideal_len = min(len(relevant), k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2, dtype=np.float64))))
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Recall @ K."""
    if k <= 0 or not relevant:
        return 0.0
    return float(_hits(recommended, relevant, k).sum() / len(relevant))


def precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Precision @ K."""
    if k <= 0:
        return 0.0
    return float(_hits(recommended, relevant, k).sum() / k)


def f1_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """F1 @ K: harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    denom = p + r
    return (2.0 * p * r / denom) if denom > 0.0 else 0.0


def hit_rate_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """HR @ K: 1.0 if at least one relevant item appears in top-K, else 0.0."""
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if _hits(recommended, relevant, k).sum() > 0 else 0.0


def mrr_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """MRR @ K: reciprocal rank of the FIRST relevant item in top-K."""
    if k <= 0 or not relevant:
        return 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if int(item) in relevant:
            return 1.0 / rank
    return 0.0


def arhr_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """ARHR @ K: sum of reciprocal ranks across ALL hits in top-K."""
    if k <= 0 or not relevant:
        return 0.0
    total = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if int(item) in relevant:
            total += 1.0 / rank
    return total


def map_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Average Precision @ K (single user)."""
    if k <= 0 or not relevant:
        return 0.0
    hits = _hits(recommended, relevant, k)
    if hits.size == 0 or hits.sum() == 0:
        return 0.0
    cum_hits = np.cumsum(hits)
    ranks = np.arange(1, hits.size + 1, dtype=np.float64)
    precisions = cum_hits / ranks
    denom = min(len(relevant), k)
    return float(np.sum(precisions * hits) / denom)


def evaluate_rating_predictions(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute RMSE and MAE for explicit rating-prediction models ONLY.

    Rule 3: NEVER use RMSE/MAE for ranking model or blend weight selection.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with matching shape.")
    err = yp - yt
    return {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
    }
