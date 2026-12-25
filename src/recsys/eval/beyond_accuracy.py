"""RQ5 beyond-accuracy metrics: coverage, diversity, novelty, Gini, popularity bias."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy import sparse

from recsys.features.content import ContentFeatures


def catalog_coverage(recommendations: Sequence[Sequence[int]], n_items: int) -> float:
    """Fraction of catalogue items recommended to at least one user."""
    if n_items <= 0 or not recommendations:
        return 0.0
    unique_items = {int(i) for recs in recommendations for i in recs}
    return len(unique_items) / float(n_items)


def gini_index(recommendations: Sequence[Sequence[int]], n_items: int) -> float:
    """Gini inequality index over recommendation counts (0=uniform, 1=concentrated)."""
    if n_items <= 0 or not recommendations:
        return 0.0
    counts = np.zeros(n_items, dtype=np.float64)
    counter = Counter(int(i) for recs in recommendations for i in recs)
    for item_idx, c in counter.items():
        if 0 <= item_idx < n_items:
            counts[item_idx] = float(c)
    total = counts.sum()
    if total == 0.0:
        return 0.0
    sorted_c = np.sort(counts)
    n = sorted_c.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((np.sum((2.0 * index - n - 1.0) * sorted_c)) / (n * total))


def mean_novelty(
    recommendations: Sequence[Sequence[int]],
    train_item_counts: np.ndarray,
    n_train_interactions: int,
) -> float:
    """Mean self-information novelty -log2(p_train(i)) across all recommendations."""
    if not recommendations or n_train_interactions <= 0:
        return 0.0
    vals: list[float] = []
    for recs in recommendations:
        for i in recs:
            # Smooth unseen train items slightly to avoid log2(0)
            p = max(float(train_item_counts[int(i)]), 0.5) / (float(n_train_interactions) + 1.0)
            vals.append(-float(np.log2(p)))
    return float(np.mean(vals)) if vals else 0.0


def mean_popularity(
    recommendations: Sequence[Sequence[int]],
    train_item_counts: np.ndarray,
) -> float:
    """Mean training interaction count of recommended items."""
    vals = [float(train_item_counts[int(i)]) for recs in recommendations for i in recs]
    return float(np.mean(vals)) if vals else 0.0


def long_tail_share(
    recommendations: Sequence[Sequence[int]],
    train_item_counts: np.ndarray,
    *,
    head_fraction: float = 0.20,
) -> float:
    """Fraction of recommended items outside the top ``head_fraction`` popular train items."""
    n_items = len(train_item_counts)
    if n_items == 0 or not recommendations:
        return 0.0
    head_k = max(1, int(round(n_items * head_fraction)))
    head_items = set(np.argsort(train_item_counts)[::-1][:head_k].tolist())
    flat = [int(i) for recs in recommendations for i in recs]
    if not flat:
        return 0.0
    tail_hits = sum(1 for i in flat if i not in head_items)
    return tail_hits / float(len(flat))


def intra_list_diversity(
    recommended: Sequence[int],
    features: ContentFeatures,
) -> float:
    """Mean pairwise cosine distance (1 - cos_sim) within a user's top-K list."""
    k = len(recommended)
    if k < 2:
        return 0.0
    idx = np.asarray(recommended, dtype=np.int64)
    mat = features.matrix
    if sparse.issparse(mat):
        sub = mat[idx].toarray().astype(np.float64)
    else:
        sub = np.asarray(mat[idx], dtype=np.float64)

    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    sub = sub / norms
    sim = sub @ sub.T
    tri = sim[np.triu_indices(k, k=1)]
    return float(np.mean(1.0 - np.clip(tri, -1.0, 1.0)))
