"""Leak-free Stage 1 baseline and content/CF scorers (no external C++ deps)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures
from recsys.models.base import BaseScorer


class RandomScorer(BaseScorer):
    """Deterministic seeded random scorer (sanity floor)."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._n_items = 0

    def fit(self, split: SplitBundle) -> RandomScorer:
        self._n_items = split.n_items
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + int(user_idx))
        return rng.random(self._n_items, dtype=np.float32)


class PopularityScorer(BaseScorer):
    """Train-only popularity scorer (positive interaction count or Bayesian mean)."""

    name = "popularity"

    def __init__(self, mode: str = "positive_count", prior_strength: float = 20.0) -> None:
        if mode not in {"positive_count", "bayesian_mean", "interaction_count"}:
            raise ValueError(f"Unsupported popularity mode: {mode}")
        self.mode = mode
        self.prior_strength = prior_strength
        self.scores_: np.ndarray | None = None
        self.train_counts_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> PopularityScorer:
        items = split.train["item_idx"].to_numpy(dtype=np.int32)
        ratings = split.train["rating"].to_numpy(dtype=np.float32)
        counts = np.bincount(items, minlength=split.n_items).astype(np.float32)
        self.train_counts_ = counts

        if self.mode == "interaction_count":
            self.scores_ = counts
        elif self.mode == "positive_count":
            pos = ratings >= split.relevant_threshold
            self.scores_ = np.bincount(items[pos], minlength=split.n_items).astype(np.float32)
        else:
            global_mean = float(ratings.mean()) if len(ratings) else 0.0
            sums = np.bincount(items, weights=ratings, minlength=split.n_items).astype(np.float32)
            self.scores_ = (
                sums + self.prior_strength * global_mean
            ) / (counts + self.prior_strength)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        del user_idx
        if self.scores_ is None:
            raise RuntimeError("PopularityScorer must be fitted before scoring.")
        return self.scores_.copy()


class ContentCosineScorer(BaseScorer):
    """User positive-history centroid cosine scorer over any RQ1 ContentFeatures."""

    def __init__(self, features: ContentFeatures, *, name: str | None = None) -> None:
        self.features = features
        self.name = name or f"content_{features.kind}"
        self._user_pos_mat: sparse.csr_matrix | None = None
        self._n_items = features.n_items
        self._is_sparse = sparse.issparse(features.matrix)

    def fit(self, split: SplitBundle) -> ContentCosineScorer:
        if split.n_items != self.features.n_items:
            raise ValueError("ContentFeatures row count does not match split.n_items.")
        self._user_pos_mat = split.to_sparse_matrix(part="train", binary_relevant=True)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        if self._user_pos_mat is None:
            raise RuntimeError("ContentCosineScorer must be fitted before scoring.")
        row = self._user_pos_mat.getrow(user_idx)
        if row.nnz == 0:
            return np.zeros(self._n_items, dtype=np.float32)

        pos_items = row.indices
        if self._is_sparse:
            mat = self.features.matrix
            assert sparse.issparse(mat)
            profile = np.asarray(mat[pos_items].mean(axis=0), dtype=np.float32).ravel()
            norm = float(np.linalg.norm(profile))
            if norm > 1e-12:
                profile /= norm
            return np.asarray(mat @ profile, dtype=np.float32).ravel()

        dense = np.asarray(self.features.matrix, dtype=np.float32)
        profile = dense[pos_items].mean(axis=0)
        norm = float(np.linalg.norm(profile))
        if norm > 1e-12:
            profile /= norm
        return (dense @ profile).astype(np.float32)


class ItemKNNBaseline(BaseScorer):
    """Sparse shrunk cosine Item-Item CF fitted strictly on train positives."""

    name = "item_knn"

    def __init__(self, k_neighbors: int = 100, shrinkage: float = 20.0) -> None:
        self.k_neighbors = k_neighbors
        self.shrinkage = shrinkage
        self._user_pos_mat: sparse.csr_matrix | None = None
        self._sim_mat: sparse.csr_matrix | None = None
        self._n_items = 0

    def fit(self, split: SplitBundle) -> ItemKNNBaseline:
        self._n_items = split.n_items
        r = split.to_sparse_matrix(part="train", binary_relevant=True, dtype=np.float32)
        self._user_pos_mat = r

        # Item-item co-occurrence from train positives only (Rule 1)
        cooc = (r.T @ r).tocsr()
        norms = np.sqrt(np.asarray(cooc.diagonal(), dtype=np.float32))

        # Apply cosine normalization + shrinkage, zero self-similarity
        cooc_coo = cooc.tocoo()
        keep = cooc_coo.row != cooc_coo.col
        rows = cooc_coo.row[keep]
        cols = cooc_coo.col[keep]
        vals = cooc_coo.data[keep]
        denom = (norms[rows] * norms[cols]) + self.shrinkage
        sim_vals = np.where(denom > 0, vals / denom, 0.0).astype(np.float32)

        # Retain top-k neighbors per item row
        full = sparse.csr_matrix((sim_vals, (rows, cols)), shape=(self._n_items, self._n_items), dtype=np.float32)
        tr_rows: list[np.ndarray] = []
        tr_cols: list[np.ndarray] = []
        tr_vals: list[np.ndarray] = []
        indptr = full.indptr
        for i in range(self._n_items):
            s, e = indptr[i], indptr[i + 1]
            if e <= s:
                continue
            row_cols = full.indices[s:e]
            row_vals = full.data[s:e]
            if row_vals.size > self.k_neighbors:
                top = np.argpartition(row_vals, -self.k_neighbors)[-self.k_neighbors:]
                row_cols = row_cols[top]
                row_vals = row_vals[top]
            tr_rows.append(np.full(row_vals.size, i, dtype=np.int32))
            tr_cols.append(row_cols.astype(np.int32))
            tr_vals.append(row_vals.astype(np.float32))

        if tr_rows:
            self._sim_mat = sparse.csr_matrix(
                (np.concatenate(tr_vals), (np.concatenate(tr_rows), np.concatenate(tr_cols))),
                shape=(self._n_items, self._n_items),
                dtype=np.float32,
            )
        else:
            self._sim_mat = sparse.csr_matrix((self._n_items, self._n_items), dtype=np.float32)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        if self._user_pos_mat is None or self._sim_mat is None:
            raise RuntimeError("ItemKNNBaseline must be fitted before scoring.")
        row = self._user_pos_mat.getrow(user_idx)
        if row.nnz == 0:
            return np.zeros(self._n_items, dtype=np.float32)
        return (row @ self._sim_mat).toarray().ravel().astype(np.float32)
