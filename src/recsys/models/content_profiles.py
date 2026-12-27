"""E5 user profile scorers over any L2-normalized ContentFeatures matrix (Rule 1).

Profiles:
  - (a) ProfileMeanCenteredScorer: mean-centred rating-weighted mean
        (handles users whose centred weights are ALL ZERO cleanly!).
  - (b) ProfileRecencyScorer: recency-weighted profile with tuned exponential decay.
  - (c) ProfileMultiInterestKMeansScorer: k-means (k <= 3) over positive items, max similarity.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures
from recsys.models.base import BaseScorer


def _l2_row(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-12 else np.zeros_like(vec, dtype=np.float32)


def _get_item_rows(features: ContentFeatures, idxs: np.ndarray) -> np.ndarray:
    if sparse.issparse(features.matrix):
        return features.matrix[idxs].toarray().astype(np.float32)
    return np.asarray(features.matrix[idxs], dtype=np.float32)


def _dot_all_items(features: ContentFeatures, profile: np.ndarray) -> np.ndarray:
    if sparse.issparse(features.matrix):
        return np.asarray(features.matrix @ profile, dtype=np.float32).ravel()
    return (np.asarray(features.matrix, dtype=np.float32) @ profile).astype(np.float32)


def _dot_all_items_batch(features: ContentFeatures, profiles: np.ndarray) -> np.ndarray:
    if sparse.issparse(features.matrix):
        return np.asarray((features.matrix @ profiles.T).T, dtype=np.float32)
    return (profiles @ np.asarray(features.matrix, dtype=np.float32).T).astype(np.float32)


class _BaseProfileScorer(BaseScorer):
    def __init__(self, features: ContentFeatures, *, name: str) -> None:
        self.features = features
        self.name = name
        self._n_items = features.n_items
        self._n_users = 0
        self._user_items: list[np.ndarray] = []
        self._user_ratings: list[np.ndarray] = []
        self._user_ts: list[np.ndarray] = []
        self._relevant_threshold = 4.0

    def _index_train_histories(self, split: SplitBundle) -> None:
        self._n_users = split.n_users
        self._relevant_threshold = split.relevant_threshold
        tr = split.train.sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort")
        u_arr = tr["user_idx"].to_numpy(dtype=np.int32)
        i_arr = tr["item_idx"].to_numpy(dtype=np.int32)
        r_arr = tr["rating"].to_numpy(dtype=np.float32)
        t_arr = tr["timestamp"].to_numpy(dtype=np.int64)

        self._user_items = [np.empty(0, dtype=np.int32) for _ in range(split.n_users)]
        self._user_ratings = [np.empty(0, dtype=np.float32) for _ in range(split.n_users)]
        self._user_ts = [np.empty(0, dtype=np.int64) for _ in range(split.n_users)]
        if u_arr.size == 0:
            return
        change = np.flatnonzero(u_arr[1:] != u_arr[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [u_arr.size]))
        for s, e in zip(starts, ends, strict=True):
            u = int(u_arr[s])
            self._user_items[u] = i_arr[s:e]
            self._user_ratings[u] = r_arr[s:e]
            self._user_ts[u] = t_arr[s:e]


class ProfileMeanCenteredScorer(_BaseProfileScorer):
    """E5a: Mean-centred rating-weighted mean profile (handles zero-variance users)."""

    def __init__(self, features: ContentFeatures, *, name: str | None = None) -> None:
        super().__init__(features, name=name or f"{features.kind}_e5a_centered")
        self.n_zero_centered_fallback_users_: int = 0
        self._profiles: np.ndarray | None = None

    def _build_profile(self, u: int) -> np.ndarray:
        items = self._user_items[u]
        ratings = self._user_ratings[u]
        if items.size == 0:
            return np.zeros(self.features.n_features, dtype=np.float32)

        centered = ratings - float(ratings.mean())
        if float(np.sum(np.abs(centered))) < 1e-8:
            # Explicit handling: user rated all train movies identically (zero centred weights!)
            pos = ratings >= self._relevant_threshold
            use_items = items[pos] if np.any(pos) else items
            vecs = _get_item_rows(self.features, use_items)
            return _l2_row(vecs.mean(axis=0))

        vecs = _get_item_rows(self.features, items)
        weighted = (centered[:, None] * vecs).sum(axis=0)
        return _l2_row(weighted)

    def fit(self, split: SplitBundle) -> ProfileMeanCenteredScorer:
        self._index_train_histories(split)
        self.n_zero_centered_fallback_users_ = sum(
            1
            for u in range(split.n_users)
            if self._user_ratings[u].size > 0
            and float(np.sum(np.abs(self._user_ratings[u] - float(self._user_ratings[u].mean())))) < 1e-8
        )
        # For sparse/huge vocabularies build lazily inside score_batch to save RAM!
        if not sparse.issparse(self.features.matrix) and split.n_users * self.features.n_features <= 80_000_000:
            self._profiles = np.vstack([self._build_profile(u) for u in range(split.n_users)]).astype(np.float32)
        else:
            self._profiles = None
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        if self._profiles is not None:
            return _dot_all_items_batch(self.features, self._profiles[u_arr])
        profs = np.vstack([self._build_profile(int(u)) for u in u_arr]).astype(np.float32)
        return _dot_all_items_batch(self.features, profs)

    def score_all(self, user_idx: int) -> np.ndarray:
        prof = self._profiles[int(user_idx)] if self._profiles is not None else self._build_profile(int(user_idx))
        return _dot_all_items(self.features, prof)


class ProfileRecencyScorer(_BaseProfileScorer):
    """E5b: Recency-weighted profile with exponential half-life decay (train timestamps only)."""

    def __init__(
        self,
        features: ContentFeatures,
        *,
        half_life_days: float = 365.0,
        name: str | None = None,
    ) -> None:
        super().__init__(features, name=name or f"{features.kind}_e5b_recency")
        self.half_life_days = float(half_life_days)
        self._decay = float(np.log(2.0) / max(1.0, self.half_life_days))

    def _build_profile(self, u: int) -> np.ndarray:
        items = self._user_items[u]
        ratings = self._user_ratings[u]
        ts = self._user_ts[u]
        if items.size == 0:
            return np.zeros(self.features.n_features, dtype=np.float32)

        age_days = (int(ts.max()) - ts).astype(np.float64) / 86_400.0
        rec_w = np.exp(-self._decay * age_days).astype(np.float32)
        pos = ratings >= self._relevant_threshold
        if np.any(pos):
            items_u, w_u = items[pos], rec_w[pos]
        else:
            # Fallback to all interactions weighted by recency if user has no >=4.0 in train
            items_u, w_u = items, rec_w

        vecs = _get_item_rows(self.features, items_u)
        prof = (w_u[:, None] * vecs).sum(axis=0)
        return _l2_row(prof)

    def fit(self, split: SplitBundle) -> ProfileRecencyScorer:
        self._index_train_histories(split)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        profs = np.vstack([self._build_profile(int(u)) for u in user_idxs]).astype(np.float32)
        return _dot_all_items_batch(self.features, profs)

    def score_all(self, user_idx: int) -> np.ndarray:
        return _dot_all_items(self.features, self._build_profile(int(user_idx)))


class ProfileMultiInterestKMeansScorer(_BaseProfileScorer):
    """E5c: Multi-interest k-means (k <= 3) over positive train items; max cosine similarity."""

    def __init__(
        self,
        features: ContentFeatures,
        *,
        k_clusters: int = 3,
        n_iters: int = 8,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(features, name=name or f"{features.kind}_e5c_kmeans{k_clusters}")
        self.k_clusters = max(1, min(3, int(k_clusters)))
        self.n_iters = max(1, int(n_iters))
        self.seed = int(seed)

    def _fast_spherical_kmeans(self, x: np.ndarray, k: int, u_seed: int) -> np.ndarray:
        n = x.shape[0]
        if n <= k:
            return x.copy()
        rng = np.random.default_rng(self.seed + u_seed)
        init_idx = rng.choice(n, size=k, replace=False)
        centers = x[init_idx].copy()
        for _ in range(self.n_iters):
            sims = x @ centers.T
            labels = np.argmax(sims, axis=1)
            new_centers = np.empty_like(centers)
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    new_centers[c] = _l2_row(x[mask].mean(axis=0))
                else:
                    new_centers[c] = centers[c]
            centers = new_centers
        return centers

    def fit(self, split: SplitBundle) -> ProfileMultiInterestKMeansScorer:
        self._index_train_histories(split)
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        u = int(user_idx)
        items = self._user_items[u]
        ratings = self._user_ratings[u]
        if items.size == 0:
            return np.zeros(self._n_items, dtype=np.float32)

        pos = ratings >= self._relevant_threshold
        use_items = items[pos] if np.any(pos) else items
        vecs = _get_item_rows(self.features, use_items)
        # Filter zero vectors
        norms = np.linalg.norm(vecs, axis=1)
        vecs = vecs[norms > 1e-8]
        if vecs.shape[0] == 0:
            return np.zeros(self._n_items, dtype=np.float32)

        k_eff = min(self.k_clusters, vecs.shape[0])
        centers = self._fast_spherical_kmeans(vecs, k_eff, u)
        sims = _dot_all_items_batch(self.features, centers)  # (k_eff, n_items)
        return sims.max(axis=0).astype(np.float32)

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        n_b = len(u_arr)
        out = np.zeros((n_b, self._n_items), dtype=np.float32)
        all_centers: list[np.ndarray] = []
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for row_i, u_raw in enumerate(u_arr.tolist()):
            u = int(u_raw)
            items = self._user_items[u]
            ratings = self._user_ratings[u]
            if items.size == 0:
                continue
            pos = ratings >= self._relevant_threshold
            use_items = items[pos] if np.any(pos) else items
            vecs = _get_item_rows(self.features, use_items)
            norms = np.linalg.norm(vecs, axis=1)
            vecs = vecs[norms > 1e-8]
            if vecs.shape[0] == 0:
                continue
            k_eff = min(self.k_clusters, vecs.shape[0])
            centers = self._fast_spherical_kmeans(vecs, k_eff, u)
            all_centers.append(centers)
            spans.append((row_i, offset, offset + k_eff))
            offset += k_eff
        if not all_centers:
            return out
        c_mat = np.vstack(all_centers).astype(np.float32)
        sims = _dot_all_items_batch(self.features, c_mat)  # (sum_k, n_items)
        for row_i, s, e in spans:
            out[row_i] = sims[s:e].max(axis=0)
        return out
