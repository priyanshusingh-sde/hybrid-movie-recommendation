"""Binary-relevance ranking metrics for full-catalogue Top-K evaluation."""

from __future__ import annotations

from collections.abc import Sequence, Set

import numpy as np


def _hits(recommended: Sequence[int], relevant: Set[int], k: int) -> np.ndarray:
    top = recommended[:k]
    return np.fromiter((1.0 if int(i) in relevant else 0.0 for i in top), dtype=np.float64, count=len(top))


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ K (binary relevance)."""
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


def hit_rate_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if _hits(recommended, relevant, k).sum() > 0 else 0.0


def mrr_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Mean Reciprocal Rank @ K."""
    if k <= 0 or not relevant:
        return 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if int(item) in relevant:
            return 1.0 / rank
    return 0.0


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
