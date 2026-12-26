"""Collaborative filtering models for E2, E3, and extra EASE baseline (8 GB RAM safe).

All models fit strictly on ``split.train`` (Rule 1), never fill missing ratings (Rule 4),
and share the unified BaseScorer interface: fit(split), score(u, i), score_all(u),
score_batch(users), save(path), load(path).

Positive signal conventions (explicitly reported in E2/E3 reports):
  - ItemKNNAdjustedCosine: explicit train ratings centered per user (r_ui - mean_u).
  - UserKNNPearson:        explicit train ratings centered per user (r_ui - mean_u),
                           using a documented SVD/reference-user sample on large catalogs
                           (never allocates a dense 138k x 138k user-user matrix).
  - BiasedMFSGD:           explicit observed train ratings (rating in [0.5, 5.0]).
  - BPRMFScorer:           implicit positive train interactions (rating >= threshold).
  - ImplicitALSScorer:     implicit confidence-weighted positives (c_ui = 1 + alpha * pos).
  - EASEScorer:            implicit binary positive interactions on top-N most-rated train items.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.data.schema import SplitBundle
from recsys.models.base import BaseScorer


def _user_centered_sparse(split: SplitBundle) -> tuple[sparse.csr_matrix, np.ndarray, float]:
    """Build (n_users, n_items) user-centered explicit rating CSR matrix from train only."""
    u = split.train["user_idx"].to_numpy(dtype=np.int32)
    i = split.train["item_idx"].to_numpy(dtype=np.int32)
    r = split.train["rating"].to_numpy(dtype=np.float32)

    global_mean = float(r.mean(dtype=np.float64)) if r.size else 0.0
    u_cnt = np.bincount(u, minlength=split.n_users).astype(np.float64)
    u_sum = np.bincount(u, weights=r.astype(np.float64), minlength=split.n_users)
    u_mean = np.where(u_cnt > 0, u_sum / np.maximum(u_cnt, 1.0), global_mean).astype(np.float32)

    centered = r - u_mean[u]
    mat = sparse.csr_matrix((centered, (u, i)), shape=(split.n_users, split.n_items), dtype=np.float32)
    mat.sum_duplicates()
    return mat, u_mean, global_mean


class ItemKNNAdjustedCosine(BaseScorer):
    """Sparse adjusted-cosine Item-Item kNN with shrinkage & minimum-overlap filter."""

    name = "item_knn_adj_cosine"
    positive_signal = "explicit ratings centered per user (r_ui - mean_u), train only"

    def __init__(
        self,
        k_neighbors: int = 40,
        shrinkage: float = 20.0,
        min_overlap: int = 2,
        item_chunk: int = 512,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.shrinkage = float(shrinkage)
        self.min_overlap = int(min_overlap)
        self.item_chunk = max(64, int(item_chunk))
        self._user_centered: sparse.csr_matrix | None = None
        self._user_mean: np.ndarray | None = None
        self._sim_mat: sparse.csr_matrix | None = None
        self._n_items = 0

    def fit(self, split: SplitBundle) -> ItemKNNAdjustedCosine:
        self._n_items = split.n_items
        xc, u_mean, _ = _user_centered_sparse(split)
        self._user_centered = xc
        self._user_mean = u_mean

        # Binary co-occurrence indicator (for min_overlap filtering) computed in chunks
        u = split.train["user_idx"].to_numpy(dtype=np.int32)
        i = split.train["item_idx"].to_numpy(dtype=np.int32)
        xb = sparse.csr_matrix(
            (np.ones(u.size, dtype=np.float32), (u, i)),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        xb.sum_duplicates()
        xb.data[:] = 1.0

        xc_t = xc.T.tocsr()
        xb_t = xb.T.tocsr()
        item_norms = np.sqrt(np.asarray(xc.power(2).sum(axis=0)).ravel()).astype(np.float32)

        tr_rows: list[np.ndarray] = []
        tr_cols: list[np.ndarray] = []
        tr_vals: list[np.ndarray] = []

        # Chunked sparse matmul avoids ever allocating a dense (n_items x n_items) matrix!
        for start in range(0, self._n_items, self.item_chunk):
            end = min(self._n_items, start + self.item_chunk)
            dots = (xc_t[start:end] @ xc).tocsr()
            dots.sort_indices()
            if self.min_overlap > 1:
                ov = (xb_t[start:end] @ xb).tocsr()
                ov.sort_indices()
            else:
                ov = None

            for loc in range(end - start):
                gi = start + loc
                s, e = dots.indptr[loc], dots.indptr[loc + 1]
                if e <= s:
                    continue
                cols = dots.indices[s:e]
                vals = dots.data[s:e]

                # Exclude self
                keep = cols != gi
                cols = cols[keep]
                vals = vals[keep]
                if cols.size == 0:
                    continue

                if ov is not None:
                    # Extract exact overlap counts for matching cols via CSR lookup
                    os_, oe = ov.indptr[loc], ov.indptr[loc + 1]
                    ov_cols = ov.indices[os_:oe]
                    ov_cnts = ov.data[os_:oe]
                    pos = np.searchsorted(ov_cols, cols)
                    valid_ov = (pos < ov_cols.size) & (ov_cols[np.minimum(pos, max(0, ov_cols.size - 1))] == cols)
                    ov_vals = np.where(valid_ov, ov_cnts[np.minimum(pos, max(0, ov_cols.size - 1))], 0.0)
                    mask_ov = ov_vals >= self.min_overlap
                    cols = cols[mask_ov]
                    vals = vals[mask_ov]
                    if cols.size == 0:
                        continue

                denom = item_norms[gi] * item_norms[cols] + self.shrinkage
                sims = np.where(denom > 0, vals / denom, 0.0).astype(np.float32)
                # Keep only positive-similarity top-k neighbors
                pos_m = sims > 0
                cols = cols[pos_m]
                sims = sims[pos_m]
                if sims.size == 0:
                    continue
                if sims.size > self.k_neighbors:
                    top = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors:]
                    cols = cols[top]
                    sims = sims[top]

                tr_rows.append(np.full(sims.size, gi, dtype=np.int32))
                tr_cols.append(cols.astype(np.int32))
                tr_vals.append(sims.astype(np.float32))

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
        if self._user_centered is None or self._sim_mat is None or self._user_mean is None:
            raise RuntimeError("ItemKNNAdjustedCosine must be fitted first.")
        row = self._user_centered.getrow(int(user_idx))
        if row.nnz == 0:
            return np.zeros(self._n_items, dtype=np.float32)
        pred = (row @ self._sim_mat).toarray().ravel().astype(np.float32)
        return pred

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self._user_centered is None or self._sim_mat is None:
            raise RuntimeError("ItemKNNAdjustedCosine must be fitted first.")
        sub = self._user_centered[np.asarray(user_idxs, dtype=np.int32)]
        return (sub @ self._sim_mat).toarray().astype(np.float32)


class UserKNNPearson(BaseScorer):
    """Pearson User-User kNN using a bounded reference-user sample (never dense 138k x 138k).

    For catalogs with ``n_users > max_ref_users``, computes exact Pearson correlation
    (with shrinkage & min_overlap) against a deterministic seeded sample of
    ``max_ref_users`` active training users so memory stays bounded (< 50 MB).
    """

    name = "user_knn_pearson"
    positive_signal = "explicit ratings centered per user (Pearson), reference-user pool"

    def __init__(
        self,
        k_neighbors: int = 40,
        shrinkage: float = 20.0,
        min_overlap: int = 2,
        max_ref_users: int = 5000,
        seed: int = 42,
    ) -> None:
        self.k_neighbors = int(k_neighbors)
        self.shrinkage = float(shrinkage)
        self.min_overlap = int(min_overlap)
        self.max_ref_users = int(max_ref_users)
        self.seed = int(seed)
        self._user_centered: sparse.csr_matrix | None = None
        self._ref_centered: sparse.csr_matrix | None = None
        self._ref_binary: sparse.csr_matrix | None = None
        self._ref_norms: np.ndarray | None = None
        self._ref_users_used: int = 0
        self._n_items = 0

    def fit(self, split: SplitBundle) -> UserKNNPearson:
        self._n_items = split.n_items
        xc, _, _ = _user_centered_sparse(split)
        self._user_centered = xc

        active_users = np.flatnonzero(np.diff(xc.indptr) > 0)
        if active_users.size > self.max_ref_users:
            rng = np.random.default_rng(self.seed)
            ref_idx = np.sort(rng.choice(active_users, size=self.max_ref_users, replace=False))
        else:
            ref_idx = active_users

        self._ref_users_used = int(ref_idx.size)
        ref_c = xc[ref_idx].tocsr()
        ref_b = ref_c.copy()
        ref_b.data[:] = 1.0
        self._ref_centered = ref_c
        self._ref_binary = ref_b
        self._ref_norms = np.sqrt(np.asarray(ref_c.power(2).sum(axis=1)).ravel()).astype(np.float32)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if (
            self._user_centered is None
            or self._ref_centered is None
            or self._ref_binary is None
            or self._ref_norms is None
        ):
            raise RuntimeError("UserKNNPearson must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        uc = self._user_centered[u_arr]
        ub = uc.copy()
        ub.data[:] = 1.0
        u_norms = np.sqrt(np.asarray(uc.power(2).sum(axis=1)).ravel()).astype(np.float32)

        # (batch, max_ref_users) — tiny! e.g. 256 x 5000 = 5 MB
        dots = (uc @ self._ref_centered.T).toarray().astype(np.float32)
        ov = (ub @ self._ref_binary.T).toarray().astype(np.float32)

        denom = (u_norms[:, None] * self._ref_norms[None, :]) + self.shrinkage
        sims = np.where((denom > 0) & (ov >= self.min_overlap) & (dots > 0), dots / denom, 0.0)

        # Keep top-k reference neighbors per user row
        n_b, n_r = sims.shape
        k_eff = min(self.k_neighbors, n_r)
        if k_eff < n_r and k_eff > 0:
            part = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
            masked = np.zeros_like(sims)
            row_idx = np.arange(n_b)[:, None]
            masked[row_idx, part] = sims[row_idx, part]
            sims = masked

        w_sum = np.maximum(np.sum(np.abs(sims), axis=1, keepdims=True), 1e-6)
        sims_norm = (sims / w_sum).astype(np.float32)
        preds = sims_norm @ self._ref_centered
        return np.asarray(preds, dtype=np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


class BiasedMFSGD(BaseScorer):
    """Vectorized mini-batch SGD biased matrix factorization on observed train ratings only."""

    name = "biased_mf_sgd"
    positive_signal = "explicit observed train ratings (no filling of missing entries)"

    def __init__(
        self,
        factors: int = 50,
        lr: float = 0.005,
        reg: float = 0.05,
        epochs: int = 20,
        batch_size: int = 65_536,
        seed: int = 42,
    ) -> None:
        self.factors = int(factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.global_mean_: float = 0.0
        self.b_u_: np.ndarray | None = None
        self.b_i_: np.ndarray | None = None
        self.P_: np.ndarray | None = None
        self.Q_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> BiasedMFSGD:
        rng = np.random.default_rng(self.seed)
        u = split.train["user_idx"].to_numpy(dtype=np.int32)
        i = split.train["item_idx"].to_numpy(dtype=np.int32)
        r = split.train["rating"].to_numpy(dtype=np.float32)
        n = r.size

        mu = float(r.mean(dtype=np.float64)) if n else 0.0
        self.global_mean_ = mu
        b_u = np.zeros(split.n_users, dtype=np.float32)
        b_i = np.zeros(split.n_items, dtype=np.float32)
        scale = 0.05 / np.sqrt(self.factors)
        P = rng.normal(0.0, scale, size=(split.n_users, self.factors)).astype(np.float32)
        Q = rng.normal(0.0, scale, size=(split.n_items, self.factors)).astype(np.float32)

        lr = np.float32(self.lr)
        reg = np.float32(self.reg)

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u[idx]
                ib = i[idx]
                rb = r[idx]

                pu = P[ub]
                qi = Q[ib]
                pred = np.float32(mu) + b_u[ub] + b_i[ib] + np.sum(pu * qi, axis=1)
                err = np.clip(rb - pred, -5.0, 5.0)

                # Mini-batch SGD updates with L2 regularization
                np.add.at(b_u, ub, lr * (err - reg * b_u[ub]))
                np.add.at(b_i, ib, lr * (err - reg * b_i[ib]))
                grad_p = err[:, None] * qi - reg * pu
                grad_q = err[:, None] * pu - reg * qi
                np.add.at(P, ub, lr * grad_p)
                np.add.at(Q, ib, lr * grad_q)

        self.b_u_ = b_u
        self.b_i_ = b_i
        self.P_ = P
        self.Q_ = Q
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.P_ is None or self.Q_ is None or self.b_u_ is None or self.b_i_ is None:
            raise RuntimeError("BiasedMFSGD must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        return (
            np.float32(self.global_mean_)
            + self.b_u_[u_arr][:, None]
            + self.b_i_[None, :]
            + (self.P_[u_arr] @ self.Q_.T)
        ).astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]

    def score(self, user_idxs: np.ndarray, item_idxs: np.ndarray) -> np.ndarray:
        if self.P_ is None or self.Q_ is None or self.b_u_ is None or self.b_i_ is None:
            raise RuntimeError("BiasedMFSGD must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        i_arr = np.asarray(item_idxs, dtype=np.int32)
        dot = np.sum(self.P_[u_arr] * self.Q_[i_arr], axis=1)
        return (np.float32(self.global_mean_) + self.b_u_[u_arr] + self.b_i_[i_arr] + dot).astype(np.float32)


class BPRMFScorer(BaseScorer):
    """Vectorized mini-batch BPR-MF on implicit positive train interactions (rating >= threshold)."""

    name = "bpr_mf"
    positive_signal = "implicit binary positives (rating >= relevant_threshold), train only"

    def __init__(
        self,
        factors: int = 64,
        lr: float = 0.005,
        reg: float = 0.01,
        epochs: int = 15,
        batch_size: int = 32_768,
        seed: int = 42,
    ) -> None:
        self.factors = int(factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.P_: np.ndarray | None = None
        self.Q_: np.ndarray | None = None
        self.b_i_: np.ndarray | None = None

    def fit(self, split: SplitBundle) -> BPRMFScorer:
        rng = np.random.default_rng(self.seed)
        pos_mask = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
        u = split.train["user_idx"].to_numpy(dtype=np.int32)[pos_mask]
        i = split.train["item_idx"].to_numpy(dtype=np.int32)[pos_mask]
        n = u.size

        scale = 0.05 / np.sqrt(self.factors)
        P = rng.normal(0.0, scale, size=(split.n_users, self.factors)).astype(np.float32)
        Q = rng.normal(0.0, scale, size=(split.n_items, self.factors)).astype(np.float32)
        b_i = np.zeros(split.n_items, dtype=np.float32)

        lr = np.float32(self.lr)
        reg = np.float32(self.reg)

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u[idx]
                ib = i[idx]
                # Uniform negative sampling (fast, standard BPR for large catalogues)
                jb = rng.integers(0, split.n_items, size=idx.size, dtype=np.int32)

                pu = P[ub]
                qi = Q[ib]
                qj = Q[jb]
                x_uij = np.sum(pu * (qi - qj), axis=1) + (b_i[ib] - b_i[jb])
                # sigmoid(-x_uij) clipped for numerical stability
                sig = 1.0 / (1.0 + np.exp(np.clip(x_uij, -20.0, 20.0)))
                sig = sig.astype(np.float32)

                np.add.at(P, ub, lr * (sig[:, None] * (qi - qj) - reg * pu))
                np.add.at(Q, ib, lr * (sig[:, None] * pu - reg * qi))
                np.add.at(Q, jb, lr * (-sig[:, None] * pu - reg * qj))
                np.add.at(b_i, ib, lr * (sig - reg * b_i[ib]))
                np.add.at(b_i, jb, lr * (-sig - reg * b_i[jb]))

        self.P_ = P
        self.Q_ = Q
        self.b_i_ = b_i
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.P_ is None or self.Q_ is None or self.b_i_ is None:
            raise RuntimeError("BPRMFScorer must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        return ((self.P_[u_arr] @ self.Q_.T) + self.b_i_[None, :]).astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


class ImplicitALSScorer(BaseScorer):
    """Exact Hu-Koren-Volinsky implicit ALS using pure NumPy/SciPy ridge solves."""

    name = "implicit_als"
    positive_signal = "implicit confidence c_ui = 1 + alpha * I(rating >= threshold), train only"

    def __init__(
        self,
        factors: int = 32,
        alpha: float = 15.0,
        reg: float = 10.0,
        iterations: int = 10,
        seed: int = 42,
    ) -> None:
        self.factors = int(factors)
        self.alpha = float(alpha)
        self.reg = float(reg)
        self.iterations = int(iterations)
        self.seed = int(seed)
        self.X_: np.ndarray | None = None
        self.Y_: np.ndarray | None = None

    @staticmethod
    def _als_step(
        mat: sparse.csr_matrix,
        fixed: np.ndarray,
        alpha: float,
        reg: float,
    ) -> np.ndarray:
        n_rows, k = mat.shape[0], fixed.shape[1]
        out = np.zeros((n_rows, k), dtype=np.float32)
        gram = (fixed.T @ fixed).astype(np.float64) + reg * np.eye(k, dtype=np.float64)
        indptr = mat.indptr
        indices = mat.indices
        for row in range(n_rows):
            s, e = indptr[row], indptr[row + 1]
            if e <= s:
                continue
            cols = indices[s:e]
            y_u = fixed[cols].astype(np.float64)
            # c_ui - 1 = alpha for all positive entries in binary CSR
            a = gram + alpha * (y_u.T @ y_u)
            b = (1.0 + alpha) * y_u.sum(axis=0)
            out[row] = np.linalg.solve(a, b).astype(np.float32)
        return out

    def fit(self, split: SplitBundle) -> ImplicitALSScorer:
        rng = np.random.default_rng(self.seed)
        r_ui = split.to_sparse_matrix(part="train", binary_relevant=True, dtype=np.float32)
        r_iu = r_ui.T.tocsr()

        scale = 0.05 / np.sqrt(self.factors)
        X = rng.normal(0.0, scale, size=(split.n_users, self.factors)).astype(np.float32)
        Y = rng.normal(0.0, scale, size=(split.n_items, self.factors)).astype(np.float32)

        for _ in range(self.iterations):
            X = self._als_step(r_ui, Y, self.alpha, self.reg)
            Y = self._als_step(r_iu, X, self.alpha, self.reg)

        self.X_ = X
        self.Y_ = Y
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self.X_ is None or self.Y_ is None:
            raise RuntimeError("ImplicitALSScorer must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        return (self.X_[u_arr] @ self.Y_.T).astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


class EASEScorer(BaseScorer):
    """Embarrassingly Shallow Autoencoder (Steck 2019) on top-N most-rated training items."""

    name = "ease"
    positive_signal = "implicit binary positives (rating >= threshold) on top-N train items"

    def __init__(self, l2_reg: float = 500.0, max_items: int = 3000) -> None:
        self.l2_reg = float(l2_reg)
        self.max_items = int(max_items)
        self._user_pos_top: sparse.csr_matrix | None = None
        self._top_items: np.ndarray | None = None
        self._B: np.ndarray | None = None
        self._n_items = 0

    def fit(self, split: SplitBundle) -> EASEScorer:
        self._n_items = split.n_items
        r = split.to_sparse_matrix(part="train", binary_relevant=True, dtype=np.float32)
        item_pop = np.asarray(r.sum(axis=0)).ravel()
        m = min(self.max_items, int(np.sum(item_pop > 0)))
        if m == 0:
            self._top_items = np.empty(0, dtype=np.int32)
            self._B = np.empty((0, 0), dtype=np.float32)
            self._user_pos_top = sparse.csr_matrix((split.n_users, 0), dtype=np.float32)
            return self

        top_items = np.argsort(item_pop)[::-1][:m].astype(np.int32)
        x_top = r[:, top_items].tocsr()
        self._top_items = top_items
        self._user_pos_top = x_top

        # G = X^T X + lambda I  (dense m x m; e.g. 3000x3000 float32 = 36 MB)
        g = (x_top.T @ x_top).toarray().astype(np.float32)
        diag_idx = np.diag_indices(m)
        g[diag_idx] += np.float32(self.l2_reg)

        p = np.linalg.inv(g).astype(np.float32)
        diag_p = np.diag(p)
        b = -p / np.where(np.abs(diag_p) > 1e-12, diag_p, 1.0)[None, :]
        b[diag_idx] = 0.0
        self._B = b.astype(np.float32)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        if self._user_pos_top is None or self._B is None or self._top_items is None:
            raise RuntimeError("EASEScorer must be fitted first.")
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        out = np.zeros((u_arr.size, self._n_items), dtype=np.float32)
        if self._top_items.size == 0:
            return out
        preds_top = np.asarray(self._user_pos_top[u_arr] @ self._B, dtype=np.float32)
        out[:, self._top_items] = preds_top
        return out

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]
