"""Cold-start strategies (HMM-paper-inspired, Chiasseup Keudjeu et al. 2025) & confidence-gated fusion.

Honesty note (Rule 6):
The HMM-inspired strategies adapt the core cold-start mechanisms described by
Chiasseup Keudjeu et al. (2025) — recommending cold items via nearest warm content
neighbors' recent viewers, and scoring cold users via recency-weighted likes of
nearest neighbor warm users — WITHOUT running full Baum-Welch/EM HMM sequence training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures
from recsys.models.base import BaseScorer


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. HMM-paper-inspired cold-start strategies (Chiasseup Keudjeu et al. 2025)
# ---------------------------------------------------------------------------
class HMMColdUserRecentNeighborScorer(BaseScorer):
    """Cold-user strategy inspired by Chiasseup Keudjeu et al. (2025).

    Uses a user's exposed K interactions to match nearest-neighbor warm training users
    (cosine similarity weighted by recency of the neighbor's likes), aggregating those
    neighbors' recent positive items. Strictly train-only (Rule 1).
    """

    name = "hmm_cold_user_recent_neighbor"

    def __init__(
        self,
        *,
        k_neighbors: int = 40,
        half_life_days: float = 365.0,
        max_ref_users: int = 4000,
        seed: int = 42,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.half_life_days = float(half_life_days)
        self.max_ref_users = int(max_ref_users)
        self.seed = int(seed)
        self._user_bin: sparse.csr_matrix | None = None
        self._ref_users: np.ndarray = np.empty(0, dtype=np.int32)
        self._ref_bin_t: sparse.csr_matrix | None = None
        self._ref_recent_pos: sparse.csr_matrix | None = None
        self._n_items = 0

    def fit(self, split: SplitBundle) -> HMMColdUserRecentNeighborScorer:
        self._n_items = split.n_items
        tr = split.train
        u = tr["user_idx"].to_numpy(dtype=np.int32)
        i = tr["item_idx"].to_numpy(dtype=np.int32)
        r = tr["rating"].to_numpy(dtype=np.float32)
        t = tr["timestamp"].to_numpy(dtype=np.int64)

        obs = sparse.csr_matrix(
            (np.ones(len(u), dtype=np.float32), (u, i)),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        obs.sum_duplicates()
        obs.data[:] = 1.0
        self._user_bin = normalize(obs, norm="l2", axis=1).astype(np.float32)

        # Select warm reference users (most active up to max_ref_users for 8 GB RAM safety)
        u_counts = np.asarray(obs.sum(axis=1)).ravel()
        warm = np.flatnonzero(u_counts >= 5).astype(np.int32)
        if warm.size == 0:
            warm = np.flatnonzero(u_counts > 0).astype(np.int32)
        if warm.size > self.max_ref_users:
            rng = np.random.default_rng(self.seed)
            warm = np.sort(rng.choice(warm, size=self.max_ref_users, replace=False)).astype(np.int32)
        self._ref_users = warm
        self._ref_bin_t = self._user_bin[warm].T.tocsr()

        # Recency-weighted positive matrix for reference users (relative to train max timestamp)
        ref_ts = int(t.max()) if t.size else 0
        decay = float(np.log(2.0) / max(1.0, self.half_life_days))
        age_days = np.maximum(0.0, (ref_ts - t).astype(np.float64) / 86_400.0)
        pos_mask = r >= split.relevant_threshold
        rec_w = np.exp(-decay * age_days[pos_mask]).astype(np.float32)
        pos_mat = sparse.csr_matrix(
            (rec_w, (u[pos_mask], i[pos_mask])),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        pos_mat.sum_duplicates()
        self._ref_recent_pos = pos_mat[warm].tocsr()
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._user_bin is not None and self._ref_bin_t is not None and self._ref_recent_pos is not None
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        if self._ref_users.size == 0:
            return np.zeros((len(u_arr), self._n_items), dtype=np.float32)
        sims = (self._user_bin[u_arr] @ self._ref_bin_t).toarray().astype(np.float32)
        k = min(self.k_neighbors, sims.shape[1])
        top_w = np.zeros_like(sims)
        for ri, u in enumerate(u_arr.tolist()):
            row = sims[ri].copy()
            # Exclude self if inside reference pool
            self_pos = np.searchsorted(self._ref_users, int(u))
            if self_pos < self._ref_users.size and int(self._ref_users[self_pos]) == int(u):
                row[self_pos] = -1.0
            if sims.shape[1] > k:
                idx = np.argpartition(row, -k)[-k:]
            else:
                idx = np.arange(sims.shape[1])
            vals = np.maximum(0.0, row[idx])
            denom = float(vals.sum())
            if denom > 1e-8:
                top_w[ri, idx] = vals / np.float32(denom)
        return (sparse.csr_matrix(top_w) @ self._ref_recent_pos).toarray().astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


class HMMColdItemNeighborScorer(BaseScorer):
    """Cold-item strategy inspired by Chiasseup Keudjeu et al. (2025).

    For EVERY item (especially COLD items with zero train ratings!), maps the item to
    its top-K nearest WARM training neighbors in content space, and scores a user by
    how recently/strongly they liked those neighboring warm items. Strictly train-only.
    """

    name = "hmm_cold_item_neighbor_recent"

    def __init__(
        self,
        features: ContentFeatures,
        *,
        k_neighbors: int = 10,
        half_life_days: float = 365.0,
        max_warm_items: int = 5000,
    ) -> None:
        self.features = features
        self.k_neighbors = int(k_neighbors)
        self.half_life_days = float(half_life_days)
        self.max_warm_items = int(max_warm_items)
        self._item_to_warm: sparse.csr_matrix | None = None  # (n_items, n_items)
        self._user_recent_pos: sparse.csr_matrix | None = None
        self._n_items = features.n_items

    def fit(self, split: SplitBundle) -> HMMColdItemNeighborScorer:
        self._n_items = split.n_items
        tr = split.train
        u = tr["user_idx"].to_numpy(dtype=np.int32)
        i = tr["item_idx"].to_numpy(dtype=np.int32)
        r = tr["rating"].to_numpy(dtype=np.float32)
        t = tr["timestamp"].to_numpy(dtype=np.int64)

        item_cnt = np.bincount(i, minlength=split.n_items)
        warm_items = np.flatnonzero(item_cnt > 0).astype(np.int32)
        if warm_items.size > self.max_warm_items:
            ord_w = np.argsort(-item_cnt[warm_items])[: self.max_warm_items]
            warm_items = np.sort(warm_items[ord_w])

        # Build L2-normalized dense/sparse content rows
        mat = self.features.matrix
        if sparse.issparse(mat):
            f_all = normalize(mat.tocsr(), norm="l2", axis=1).astype(np.float32)
            f_warm_t = f_all[warm_items].T.tocsr()
            is_sp = True
        else:
            arr = np.asarray(mat, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            f_all = np.where(norms > 1e-12, arr / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
            f_warm_t = f_all[warm_items].T
            is_sp = False

        # Chunked item -> top-k warm content neighbor mapping
        rows_l, cols_l, vals_l = [], [], []
        k = min(self.k_neighbors, max(1, warm_items.size))
        chunk = 1024
        for s in range(0, split.n_items, chunk):
            e = min(split.n_items, s + chunk)
            if warm_items.size == 0:
                break
            sim_b = (f_all[s:e] @ f_warm_t).toarray().astype(np.float32) if is_sp else (f_all[s:e] @ f_warm_t).astype(np.float32)
            for loc in range(e - s):
                gi = s + loc
                row = sim_b[loc]
                # Exclude self if item is warm
                pos_self = np.searchsorted(warm_items, gi)
                if pos_self < warm_items.size and int(warm_items[pos_self]) == gi:
                    row[pos_self] = -1.0
                if warm_items.size > k:
                    idx = np.argpartition(row, -k)[-k:]
                else:
                    idx = np.arange(warm_items.size)
                vals = np.maximum(0.0, row[idx])
                denom = float(vals.sum())
                if denom > 1e-8:
                    rows_l.append(np.full(idx.size, gi, dtype=np.int32))
                    cols_l.append(warm_items[idx].astype(np.int32))
                    vals_l.append((vals / np.float32(denom)).astype(np.float32))

        if rows_l:
            self._item_to_warm = sparse.csr_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(split.n_items, split.n_items),
                dtype=np.float32,
            )
        else:
            self._item_to_warm = sparse.csr_matrix((split.n_items, split.n_items), dtype=np.float32)

        # User's recency-weighted positive train interactions
        ref_ts = int(t.max()) if t.size else 0
        decay = float(np.log(2.0) / max(1.0, self.half_life_days))
        age_days = np.maximum(0.0, (ref_ts - t).astype(np.float64) / 86_400.0)
        pos_mask = r >= split.relevant_threshold
        rec_w = np.exp(-decay * age_days[pos_mask]).astype(np.float32)
        u_pos = sparse.csr_matrix(
            (rec_w, (u[pos_mask], i[pos_mask])),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        u_pos.sum_duplicates()
        self._user_recent_pos = u_pos
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._item_to_warm is not None and self._user_recent_pos is not None
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        return (self._user_recent_pos[u_arr] @ self._item_to_warm.T).toarray().astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


# ---------------------------------------------------------------------------
# 2. Confidence features (scorer disagreement, neighbour count, history overlap)
# ---------------------------------------------------------------------------
def add_confidence_features(
    df: pd.DataFrame,
    *,
    scorer_names: tuple[str, ...],
    train_user_genre_counts: np.ndarray | None = None,
    item_genre_multihot: np.ndarray | None = None,
) -> pd.DataFrame:
    """Append leak-free confidence features per ``(user_idx, item_idx)`` row.

    Adds:
    - ``conf_scorer_disagreement``: std across available normalized base scores
    - ``conf_scorer_coverage``: fraction of base scorers with valid (non-missing) scores
    - ``conf_neighbor_count``: log1p of item's training rating count (collaborative density)
    - ``conf_history_overlap``: fraction of user's train movies sharing >=1 genre with item
    """
    out = df.copy()
    norm_cols = [f"norm_score_{s}" for s in scorer_names if f"norm_score_{s}" in out.columns]
    miss_cols = [f"missing_{s}" for s in scorer_names if f"missing_{s}" in out.columns]

    if norm_cols:
        mat = out[norm_cols].to_numpy(dtype=np.float32)
        valid = np.isfinite(mat)
        cnt = valid.sum(axis=1).astype(np.float32)
        clean = np.where(valid, mat, 0.0)
        mean = np.where(cnt > 0.0, clean.sum(axis=1) / np.maximum(cnt, 1.0), 0.0)
        var = np.where(
            cnt > 1.0,
            np.where(valid, (clean - mean[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt, 1.0),
            0.0,
        )
        out["conf_scorer_disagreement"] = np.sqrt(np.maximum(0.0, var)).astype(np.float32)
    else:
        out["conf_scorer_disagreement"] = np.zeros(len(out), dtype=np.float32)

    if miss_cols:
        miss_mat = out[miss_cols].to_numpy(dtype=np.float32)
        out["conf_scorer_coverage"] = (1.0 - miss_mat.mean(axis=1)).astype(np.float32)
    else:
        out["conf_scorer_coverage"] = np.ones(len(out), dtype=np.float32)

    if "i_train_pop" in out.columns:
        out["conf_neighbor_count"] = np.log1p(np.maximum(0.0, out["i_train_pop"].to_numpy(dtype=np.float32))).astype(np.float32)
    else:
        out["conf_neighbor_count"] = np.zeros(len(out), dtype=np.float32)

    if train_user_genre_counts is not None and item_genre_multihot is not None:
        u_idx = out["user_idx"].to_numpy(dtype=np.int32)
        i_idx = out["item_idx"].to_numpy(dtype=np.int32)
        ug = train_user_genre_counts[u_idx]
        ig = item_genre_multihot[i_idx].astype(np.float32)
        shared = (ug * ig).sum(axis=1)
        u_hist = np.maximum(1.0, out["u_history_len"].to_numpy(dtype=np.float32)) if "u_history_len" in out.columns else np.maximum(1.0, ug.sum(axis=1))
        out["conf_history_overlap"] = (np.log1p(np.maximum(0.0, shared)) / np.log1p(u_hist)).astype(np.float32)
    elif "x_genre_overlap" in out.columns:
        out["conf_history_overlap"] = out["x_genre_overlap"].to_numpy(dtype=np.float32)
    else:
        out["conf_history_overlap"] = np.zeros(len(out), dtype=np.float32)

    return out


class ConfidenceGatedFusion:
    """Sigmoid confidence gate blending primary ranker (E9/CF) with safe fallback (content/pop).

    gate(u, i) = sigmoid(b + w_cov*coverage + w_nb*neighbor_count + w_ov*history_overlap - w_dis*disagreement)
    final      = gate * primary_z + (1 - gate) * fallback_z
    """

    def __init__(
        self,
        *,
        bias: float = 0.5,
        w_cov: float = 1.0,
        w_nb: float = 0.3,
        w_ov: float = 0.5,
        w_dis: float = 0.5,
    ) -> None:
        self.bias = float(bias)
        self.w_cov = float(w_cov)
        self.w_nb = float(w_nb)
        self.w_ov = float(w_ov)
        self.w_dis = float(w_dis)

    def gate_values(self, df: pd.DataFrame) -> np.ndarray:
        cov = df["conf_scorer_coverage"].to_numpy(dtype=np.float32)
        nb = df["conf_neighbor_count"].to_numpy(dtype=np.float32)
        ov = df["conf_history_overlap"].to_numpy(dtype=np.float32)
        dis = df["conf_scorer_disagreement"].to_numpy(dtype=np.float32)
        logit = self.bias + self.w_cov * cov + self.w_nb * nb + self.w_ov * ov - self.w_dis * dis
        return _sigmoid(logit)

    def predict(self, df: pd.DataFrame, primary_scores: np.ndarray, fallback_scores: np.ndarray) -> np.ndarray:
        def _z(arr: np.ndarray) -> np.ndarray:
            v = np.asarray(arr, dtype=np.float32)
            fin = np.isfinite(v)
            if not np.any(fin):
                return np.zeros_like(v)
            mu = float(v[fin].mean())
            sd = float(v[fin].std())
            return np.where(fin, (v - mu) / max(sd, 1e-6), 0.0).astype(np.float32)

        g = self.gate_values(df)
        return (g * _z(primary_scores) + (1.0 - g) * _z(fallback_scores)).astype(np.float32)
