"""RQ5 post-processing re-rankers: Maximal Marginal Relevance (MMR) & Genre Calibration.

Both re-rankers operate strictly on top-M base candidates per user using train-only
genre profiles (Rule 1) and never touch validation/test ratings.
"""

from __future__ import annotations

import numpy as np


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize candidate relevance scores into [0, 1] within one user's pool."""
    v = np.asarray(scores, dtype=np.float32)
    mn = float(v.min())
    mx = float(v.max())
    span = mx - mn
    if span <= 1e-8:
        return np.ones_like(v, dtype=np.float32)
    return ((v - mn) / span).astype(np.float32)


def mmr_rerank_single(
    item_idxs: np.ndarray,
    scores: np.ndarray,
    item_vectors: np.ndarray,
    *,
    k: int = 10,
    lam: float = 0.7,
    pool_m: int = 100,
) -> list[int]:
    """Greedy Maximal Marginal Relevance (Carbonell & Goldstein 1998).

    Maximizes: ``lam * rel_norm(i) - (1 - lam) * max_{j in S} cos(v_i, v_j)``.
    When ``lam == 1.0`` returns exact pure-relevance top-K (tie-broken by item_idx).
    """
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    m = min(int(pool_m), n)
    if n > m:
        top_idx = np.argpartition(scores, -m)[-m:]
        loc = np.lexsort((item_idxs[top_idx], -scores[top_idx]))
        cand_pos = top_idx[loc]
    else:
        cand_pos = np.lexsort((item_idxs, -scores))

    c_items = item_idxs[cand_pos]
    c_rel = _normalize_scores(scores[cand_pos])
    k_eff = min(int(k), len(c_items))
    if lam >= 1.0 - 1e-9 or k_eff == 1:
        return c_items[:k_eff].astype(np.int32).tolist()

    vecs = item_vectors[c_items].astype(np.float32, copy=False)
    # Precompute pairwise cosine similarity within top-M candidate pool (fast: m <= 100!)
    sim_mat = np.clip(vecs @ vecs.T, -1.0, 1.0)

    selected_local: list[int] = [0]
    chosen = np.zeros(len(c_items), dtype=bool)
    chosen[0] = True
    max_sim = sim_mat[:, 0].copy()

    w_rel = np.float32(lam)
    w_div = np.float32(1.0 - lam)

    for _ in range(1, k_eff):
        mmr = w_rel * c_rel - w_div * max_sim
        mmr[chosen] = -np.inf
        best = int(np.argmax(mmr))
        selected_local.append(best)
        chosen[best] = True
        np.maximum(max_sim, sim_mat[:, best], out=max_sim)

    return [int(c_items[i]) for i in selected_local]


def build_user_train_genre_dist(
    user_idxs: np.ndarray,
    item_idxs: np.ndarray,
    ratings: np.ndarray,
    item_genre_multihot: np.ndarray,
    *,
    n_users: int,
    relevant_threshold: float = 4.0,
) -> np.ndarray:
    """Normalized per-user liked-genre probability distribution p(g | u), train-only (Rule 1)."""
    n_g = item_genre_multihot.shape[1]
    out = np.zeros((n_users, n_g), dtype=np.float32)
    pos = ratings >= relevant_threshold
    u_use = user_idxs[pos] if np.any(pos) else user_idxs
    i_use = item_idxs[pos] if np.any(pos) else item_idxs
    np.add.at(out, u_use, item_genre_multihot[i_use].astype(np.float32))
    # Fallback to all train ratings for users with zero positive genres
    empty = out.sum(axis=1) <= 0.0
    if np.any(empty):
        all_cnt = np.zeros((n_users, n_g), dtype=np.float32)
        np.add.at(all_cnt, user_idxs, item_genre_multihot[item_idxs].astype(np.float32))
        out[empty] = all_cnt[empty]
    tot = out.sum(axis=1, keepdims=True)
    return np.where(tot > 0.0, out / np.maximum(tot, 1e-8), 0.0).astype(np.float32)


def calibrated_rerank_single(
    item_idxs: np.ndarray,
    scores: np.ndarray,
    item_genre_multihot: np.ndarray,
    target_genre_dist: np.ndarray,
    *,
    k: int = 10,
    beta: float = 0.3,
    kl_alpha: float = 0.01,
    pool_m: int = 100,
) -> list[int]:
    """Steck (2018) greedy genre-calibrated re-ranking minimizing KL(p(g|u) || q_tilde(g|S)).

    Objective: ``(1 - beta) * rel_norm(i) - beta * D_KL(p || q_tilde(S U {i}))``.
    When ``beta == 0.0`` or user has empty target genre distribution, returns pure relevance top-K.
    """
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    m = min(int(pool_m), n)
    if n > m:
        top_idx = np.argpartition(scores, -m)[-m:]
        loc = np.lexsort((item_idxs[top_idx], -scores[top_idx]))
        cand_pos = top_idx[loc]
    else:
        cand_pos = np.lexsort((item_idxs, -scores))

    c_items = item_idxs[cand_pos]
    c_rel = _normalize_scores(scores[cand_pos])
    k_eff = min(int(k), len(c_items))
    p = np.asarray(target_genre_dist, dtype=np.float64)
    p_sum = float(p.sum())
    if beta <= 1e-9 or p_sum <= 1e-8:
        return c_items[:k_eff].astype(np.int32).tolist()
    p = p / p_sum

    # Row-normalize each candidate's genre weights (multi-genre items split weight equally)
    g_raw = item_genre_multihot[c_items].astype(np.float64)
    g_deg = g_raw.sum(axis=1, keepdims=True)
    g_w = np.where(g_deg > 0.0, g_raw / np.maximum(g_deg, 1e-12), 0.0)

    nz_p = p > 0.0
    p_nz = p[nz_p]
    g_w_nz = g_w[:, nz_p]  # (m, |supp(p)|)
    acc_g = np.zeros(int(nz_p.sum()), dtype=np.float64)

    selected_local: list[int] = []
    chosen = np.zeros(len(c_items), dtype=bool)
    w_rel = 1.0 - float(beta)
    w_kl = float(beta)
    a = float(kl_alpha)
    one_minus_a = 1.0 - a

    for step in range(1, k_eff + 1):
        # Compute candidate q_tilde = (1 - a) * (acc_g + g_w_nz) / step + a * p_nz vectorized!
        q_mat = one_minus_a * ((acc_g[None, :] + g_w_nz) / float(step)) + a * p_nz[None, :]
        kl = (p_nz[None, :] * np.log(p_nz[None, :] / np.maximum(q_mat, 1e-12))).sum(axis=1)
        obj = w_rel * c_rel.astype(np.float64) - w_kl * kl
        obj[chosen] = -np.inf
        best = int(np.argmax(obj))
        selected_local.append(best)
        chosen[best] = True
        acc_g += g_w_nz[best]

    return [int(c_items[i]) for i in selected_local]


def mean_genre_kl_divergence(
    recommendations: list[list[int]],
    user_idxs: list[int],
    item_genre_multihot: np.ndarray,
    user_genre_dists: np.ndarray,
    *,
    kl_alpha: float = 0.01,
) -> float:
    """Mean calibration KL(p(g|u) || q_tilde(g|R_u)) across evaluated users (lower = better calibrated)."""
    kls: list[float] = []
    for recs, u in zip(recommendations, user_idxs, strict=True):
        if not recs:
            continue
        p = user_genre_dists[int(u)].astype(np.float64)
        ps = float(p.sum())
        if ps <= 1e-8:
            continue
        p = p / ps
        g_raw = item_genre_multihot[np.asarray(recs, dtype=np.int32)].astype(np.float64)
        g_deg = g_raw.sum(axis=1, keepdims=True)
        g_w = np.where(g_deg > 0.0, g_raw / np.maximum(g_deg, 1e-12), 0.0)
        q = g_w.mean(axis=0)
        q_tilde = (1.0 - kl_alpha) * q + kl_alpha * p
        nz = p > 0.0
        kls.append(float((p[nz] * np.log(p[nz] / np.maximum(q_tilde[nz], 1e-12))).sum()))
    return float(np.mean(kls)) if kls else 0.0
