"""Stage 2 tabular feature engineering (BASE, USER, ITEM, CROSS), labels, negative sampling, and normalization.

Strict Rules enforced:
- Rule 1: ALL user stats, item stats, popularity, shrunk means, genre entropy, reference
  timestamps, ``max_cos_to_liked``, and ``ScoreNormalizer`` parameters are fitted strictly
  on ``split.train`` (and meta-train without ``test`` data!).
- Rule 4: Missing base scores stay ``NaN`` (never filled with ``0.0``).
- Demographics (``age``, ``gender``) are included ONLY for ML-100K/ML-1M when provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from recsys.data.schema import SplitBundle
from recsys.models.extra_signals import demographics_supported

NegStrategy = Literal["uniform", "popularity"]

STANDARD_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)


def graded_label_from_rating(rating: float | np.ndarray) -> int | np.ndarray:
    """Graded relevance for half-star ratings: ``max(0, int(2*rating) - 2)`` (unrated = 0)."""
    if np.isscalar(rating):
        val = float(rating)
        if not math.isfinite(val):
            return 0
        return max(0, int(2.0 * val) - 2)
    arr = np.asarray(rating, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.int8)
    valid = np.isfinite(arr)
    out[valid] = np.maximum(0, (2.0 * arr[valid]).astype(np.int32) - 2).astype(np.int8)
    return out


def _genre_slug(g: str) -> str:
    return g.lower().replace("-", "_").replace(" ", "_")


def _parse_genre_list(g_str: str) -> list[str]:
    if not g_str:
        return []
    return [
        t.strip()
        for t in str(g_str).split("|")
        if t.strip() and t.strip() not in {"(no genres listed)", "unknown"}
    ]


@dataclass
class TrainStats:
    """All train-only USER and ITEM feature lookup arrays (zero val/test data)."""

    n_users: int
    n_items: int
    global_mean_rating: float
    ref_train_ts: int
    pred_year: int
    genre_vocab: tuple[str, ...]
    # USER arrays (shape n_users)
    u_history_len: np.ndarray
    u_rating_mean: np.ndarray
    u_rating_std: np.ndarray
    u_time_since_last_days: np.ndarray
    u_genre_entropy: np.ndarray
    u_usual_pop: np.ndarray
    u_usual_log_pop: np.ndarray
    u_liked_genres: np.ndarray  # (n_users, n_genres) float32 binary
    u_liked_genre_deg: np.ndarray  # (n_users,) float32
    u_age: np.ndarray | None = None
    u_gender_m: np.ndarray | None = None
    # ITEM arrays (shape n_items)
    i_train_pop: np.ndarray = None  # type: ignore[assignment]
    i_log_train_pop: np.ndarray = None  # type: ignore[assignment]
    i_shrunk_mean: np.ndarray = None  # type: ignore[assignment]
    i_release_year: np.ndarray = None  # type: ignore[assignment]
    i_age_at_pred: np.ndarray = None  # type: ignore[assignment]
    i_genre_count: np.ndarray = None  # type: ignore[assignment]
    i_genre_multihot: np.ndarray = None  # type: ignore[assignment]  # (n_items, n_genres) int8
    i_has_overview: np.ndarray = None  # type: ignore[assignment]  # (n_items,) int8
    # Train-only liked items per user for fast max_cos_to_liked
    u_liked_items: list[np.ndarray] = None  # type: ignore[assignment]


def build_train_stats(
    split: SplitBundle,
    *,
    overviews_df: pd.DataFrame | None = None,
    user_demographics: pd.DataFrame | None = None,
    dataset_name: str = "ml-20m",
    shrunk_m: float = 20.0,
    genre_vocab: tuple[str, ...] = STANDARD_GENRES,
) -> TrainStats:
    """Compute every USER and ITEM feature strictly from ``split.train`` and static metadata."""
    n_u = split.n_users
    n_i = split.n_items
    tr = split.train
    u_arr = tr["user_idx"].to_numpy(dtype=np.int32)
    i_arr = tr["item_idx"].to_numpy(dtype=np.int32)
    r_arr = tr["rating"].to_numpy(dtype=np.float32)
    t_arr = tr["timestamp"].to_numpy(dtype=np.int64)

    global_mean = float(r_arr.mean(dtype=np.float64)) if r_arr.size else 0.0
    ref_ts = int(t_arr.max()) if t_arr.size else 0
    pred_year = datetime.fromtimestamp(ref_ts, tz=UTC).year if ref_ts > 0 else 2000

    # --- ITEM features from split.train + static catalog ---
    i_pop = np.bincount(i_arr, minlength=n_i).astype(np.float32)
    i_log_pop = np.log1p(i_pop).astype(np.float32)
    i_r_sum = np.bincount(i_arr, weights=r_arr.astype(np.float64), minlength=n_i)
    i_shrunk = ((i_r_sum + shrunk_m * global_mean) / (i_pop.astype(np.float64) + shrunk_m)).astype(np.float32)

    items_sorted = split.items.sort_values("item_idx").reset_index(drop=True)
    i_year = np.full(n_i, np.nan, dtype=np.float32)
    if "year" in items_sorted.columns:
        yr_raw = pd.to_numeric(items_sorted["year"], errors="coerce").to_numpy(dtype=np.float32)
        idx_col = items_sorted["item_idx"].to_numpy(dtype=np.int32)
        valid_yr = (idx_col >= 0) & (idx_col < n_i)
        i_year[idx_col[valid_yr]] = yr_raw[valid_yr]
    i_age = np.where(np.isfinite(i_year), np.float32(pred_year) - i_year, np.nan).astype(np.float32)

    g_to_col = {g: idx for idx, g in enumerate(genre_vocab)}
    n_g = len(genre_vocab)
    i_g_mat = np.zeros((n_i, n_g), dtype=np.int8)
    for r in items_sorted.itertuples(index=False):
        it = int(r.item_idx)
        if 0 <= it < n_i:
            for tok in _parse_genre_list(getattr(r, "genres", "")):
                col = g_to_col.get(tok)
                if col is not None:
                    i_g_mat[it, col] = 1
    i_g_cnt = i_g_mat.sum(axis=1).astype(np.int8)

    i_has_ov = np.zeros(n_i, dtype=np.int8)
    if overviews_df is not None and not overviews_df.empty:
        idx_name = "movie_idx" if "movie_idx" in overviews_df.columns else "item_idx"
        for r in overviews_df.itertuples(index=False):
            it = int(getattr(r, idx_name))
            if 0 <= it < n_i and bool(getattr(r, "has_overview", False)):
                i_has_ov[it] = 1

    # --- USER features strictly from split.train ---
    u_cnt = np.bincount(u_arr, minlength=n_u).astype(np.float32)
    u_r_sum = np.bincount(u_arr, weights=r_arr.astype(np.float64), minlength=n_u)
    u_r_sq = np.bincount(u_arr, weights=(r_arr.astype(np.float64) ** 2), minlength=n_u)
    u_mean = np.where(u_cnt > 0, u_r_sum / np.maximum(u_cnt, 1.0), np.nan).astype(np.float32)
    u_var = np.where(u_cnt > 0, np.maximum(0.0, u_r_sq / np.maximum(u_cnt, 1.0) - u_mean.astype(np.float64) ** 2), 0.0)
    u_std = np.where(u_cnt > 0, np.sqrt(u_var), np.nan).astype(np.float32)

    u_last_ts = np.full(n_u, -1, dtype=np.int64)
    np.maximum.at(u_last_ts, u_arr, t_arr)
    u_ts_since = np.where(u_last_ts >= 0, (ref_ts - u_last_ts).astype(np.float64) / 86_400.0, np.nan).astype(np.float32)

    # User usual popularity (mean train popularity of movies user rated in train)
    u_pop_sum = np.bincount(u_arr, weights=i_pop[i_arr].astype(np.float64), minlength=n_u)
    u_lpop_sum = np.bincount(u_arr, weights=i_log_pop[i_arr].astype(np.float64), minlength=n_u)
    u_usual_pop = np.where(u_cnt > 0, u_pop_sum / np.maximum(u_cnt, 1.0), np.nan).astype(np.float32)
    u_usual_lpop = np.where(u_cnt > 0, u_lpop_sum / np.maximum(u_cnt, 1.0), np.nan).astype(np.float32)

    # User genre distribution -> Shannon entropy (all train interactions)
    g_sp = sparse.csr_matrix(i_g_mat.astype(np.float32))
    u_all_sp = sparse.csr_matrix(
        (np.ones(len(u_arr), dtype=np.float32), (u_arr, i_arr)),
        shape=(n_u, n_i),
        dtype=np.float32,
    )
    u_g_cnt = (u_all_sp @ g_sp).toarray().astype(np.float64)
    u_g_tot = u_g_cnt.sum(axis=1, keepdims=True)
    probs = np.where(u_g_tot > 0.0, u_g_cnt / np.maximum(u_g_tot, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0.0, np.log(probs), 0.0)
    u_entropy = -(probs * log_p).sum(axis=1).astype(np.float32)

    # User liked-genre binary matrix (for CROSS Jaccard genre overlap)
    pos_mask = r_arr >= split.relevant_threshold
    u_pos_sp = sparse.csr_matrix(
        (np.ones(int(pos_mask.sum()), dtype=np.float32), (u_arr[pos_mask], i_arr[pos_mask])),
        shape=(n_u, n_i),
        dtype=np.float32,
    )
    u_liked_g = ((u_pos_sp @ g_sp).toarray() > 0.0).astype(np.float32)
    empty_lg = np.flatnonzero(u_liked_g.sum(axis=1) == 0.0)
    if empty_lg.size > 0:
        u_liked_g[empty_lg] = (u_g_cnt[empty_lg] > 0.0).astype(np.float32)
    u_liked_g_deg = u_liked_g.sum(axis=1).astype(np.float32)

    # Liked train items list per user (for max_cos_to_liked)
    u_liked_items: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_u)]
    pos_u = u_arr[pos_mask]
    pos_i = i_arr[pos_mask]
    if pos_u.size > 0:
        order = np.argsort(pos_u, kind="mergesort")
        pu_s, pi_s = pos_u[order], pos_i[order]
        chg = np.flatnonzero(pu_s[1:] != pu_s[:-1]) + 1
        starts = np.concatenate(([0], chg))
        ends = np.concatenate((chg, [pu_s.size]))
        for s, e in zip(starts, ends, strict=True):
            u_liked_items[int(pu_s[s])] = pi_s[s:e]
    # Fallback to all train items for users with zero positive ratings
    all_order = np.argsort(u_arr, kind="mergesort")
    au_s, ai_s = u_arr[all_order], i_arr[all_order]
    if au_s.size > 0:
        chg = np.flatnonzero(au_s[1:] != au_s[:-1]) + 1
        starts = np.concatenate(([0], chg))
        ends = np.concatenate((chg, [au_s.size]))
        for s, e in zip(starts, ends, strict=True):
            u = int(au_s[s])
            if u_liked_items[u].size == 0:
                u_liked_items[u] = ai_s[s:e]

    # Demographics ONLY for ML-100K/ML-1M when provided
    u_age: np.ndarray | None = None
    u_gender_m: np.ndarray | None = None
    if user_demographics is not None and demographics_supported(dataset_name):
        u_age = np.full(n_u, np.nan, dtype=np.float32)
        u_gender_m = np.full(n_u, -1, dtype=np.int8)
        g_map = {"M": 1, "m": 1, "F": 0, "f": 0}
        for r in user_demographics.itertuples(index=False):
            u = int(r.user_idx)
            if 0 <= u < n_u:
                if not pd.isna(r.age):
                    u_age[u] = float(r.age)
                u_gender_m[u] = g_map.get(str(r.gender).strip(), -1)

    return TrainStats(
        n_users=n_u,
        n_items=n_i,
        global_mean_rating=global_mean,
        ref_train_ts=ref_ts,
        pred_year=pred_year,
        genre_vocab=genre_vocab,
        u_history_len=u_cnt,
        u_rating_mean=u_mean,
        u_rating_std=u_std,
        u_time_since_last_days=u_ts_since,
        u_genre_entropy=u_entropy,
        u_usual_pop=u_usual_pop,
        u_usual_log_pop=u_usual_lpop,
        u_liked_genres=u_liked_g,
        u_liked_genre_deg=u_liked_g_deg,
        u_age=u_age,
        u_gender_m=u_gender_m,
        i_train_pop=i_pop,
        i_log_train_pop=i_log_pop,
        i_shrunk_mean=i_shrunk,
        i_release_year=i_year,
        i_age_at_pred=i_age,
        i_genre_count=i_g_cnt,
        i_genre_multihot=i_g_mat,
        i_has_overview=i_has_ov,
        u_liked_items=u_liked_items,
    )


def compute_max_cos_to_liked(
    user_idxs: np.ndarray,
    item_idxs: np.ndarray,
    emb_matrix: np.ndarray,
    u_liked_items: list[np.ndarray],
) -> np.ndarray:
    """For each ``(user_idx, item_idx)`` row, compute ``max_{j in liked_train(u)} cos(emb_i, emb_j)``.

    Expects L2-normalized float32 embeddings. Emits ``NaN`` if user has no liked train
    items or embedding vector is zero (Rule 4).
    """
    n_rows = len(user_idxs)
    out = np.full(n_rows, np.nan, dtype=np.float32)
    if n_rows == 0:
        return out

    norms = np.linalg.norm(emb_matrix, axis=1)
    valid_item = norms > 1e-8

    # Group contiguous/sorted rows per user for ultra-fast matrix multiply!
    order = np.argsort(user_idxs, kind="mergesort")
    u_s = user_idxs[order]
    i_s = item_idxs[order]
    chg = np.flatnonzero(u_s[1:] != u_s[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n_rows]))

    for s, e in zip(starts, ends, strict=True):
        u = int(u_s[s])
        liked = u_liked_items[u]
        if liked.size == 0:
            continue
        liked = liked[valid_item[liked]]
        if liked.size == 0:
            continue
        cand_items = i_s[s:e]
        c_valid = valid_item[cand_items]
        if not np.any(c_valid):
            continue
        # (n_cand_valid, d) @ (d, n_liked) -> max along liked axis
        l_mat = emb_matrix[liked]
        c_mat = emb_matrix[cand_items[c_valid]]
        max_vals = (c_mat @ l_mat.T).max(axis=1).astype(np.float32)
        target_pos = order[s:e][c_valid]
        out[target_pos] = max_vals
    return out


def enrich_candidates_with_features(
    cand_df: pd.DataFrame,
    stats: TrainStats,
    *,
    emb_matrix: np.ndarray | None = None,
    val_ratings_lookup: dict[tuple[int, int], float] | None = None,
    relevant_threshold: float = 4.0,
) -> pd.DataFrame:
    """Attach BASE (``max_cos_to_liked``), USER, ITEM, CROSS, and optional val labels."""
    if cand_df.empty:
        return cand_df.copy()

    out = cand_df.copy()
    u = out["user_idx"].to_numpy(dtype=np.int32)
    i = out["item_idx"].to_numpy(dtype=np.int32)

    # BASE: embedding cosine alias + max cosine to any liked training movie
    if "score_minilm_full" in out.columns and "emb_cos_minilm" not in out.columns:
        out["emb_cos_minilm"] = out["score_minilm_full"].astype(np.float32)
    if emb_matrix is not None:
        out["max_cos_to_liked"] = compute_max_cos_to_liked(u, i, emb_matrix, stats.u_liked_items)

    # USER (train-only)
    out["u_history_len"] = stats.u_history_len[u]
    out["u_rating_mean"] = stats.u_rating_mean[u]
    out["u_rating_std"] = stats.u_rating_std[u]
    out["u_time_since_last_days"] = stats.u_time_since_last_days[u]
    out["u_genre_entropy"] = stats.u_genre_entropy[u]
    out["u_usual_pop"] = stats.u_usual_pop[u]
    if stats.u_age is not None and stats.u_gender_m is not None:
        out["u_age"] = stats.u_age[u]
        out["u_gender_m"] = stats.u_gender_m[u]

    # ITEM (train-only + static catalog)
    out["i_train_pop"] = stats.i_train_pop[i]
    out["i_log_train_pop"] = stats.i_log_train_pop[i]
    out["i_shrunk_mean"] = stats.i_shrunk_mean[i]
    out["i_release_year"] = stats.i_release_year[i]
    out["i_age_at_pred"] = stats.i_age_at_pred[i]
    out["i_genre_count"] = stats.i_genre_count[i]
    out["i_has_overview"] = stats.i_has_overview[i]

    i_g = stats.i_genre_multihot[i]
    for gi, gname in enumerate(stats.genre_vocab):
        out[f"i_g_{_genre_slug(gname)}"] = i_g[:, gi]

    # CROSS: genre overlap (Jaccard of liked train genres & item genres) + pop diff
    ug = stats.u_liked_genres[u]
    inter = (ug * i_g.astype(np.float32)).sum(axis=1)
    union = stats.u_liked_genre_deg[u] + stats.i_genre_count[i].astype(np.float32) - inter
    out["x_genre_overlap"] = np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)
    out["x_pop_minus_user_usual"] = (stats.i_train_pop[i] - stats.u_usual_pop[u]).astype(np.float32)
    out["x_log_pop_minus_user_usual"] = (stats.i_log_train_pop[i] - stats.u_usual_log_pop[u]).astype(np.float32)

    # Optional validation labels (binary >= 4.0 and graded half-star variant)
    if val_ratings_lookup is not None:
        ratings = np.array(
            [val_ratings_lookup.get((int(uu), int(ii)), np.nan) for uu, ii in zip(u.tolist(), i.tolist(), strict=True)],
            dtype=np.float32,
        )
        out["label_bin"] = np.where(np.isfinite(ratings) & (ratings >= relevant_threshold), 1, 0).astype(np.int8)
        out["label_graded"] = graded_label_from_rating(ratings).astype(np.int8)

    return out


def sample_meta_negatives(
    df: pd.DataFrame,
    *,
    neg_per_pos: int = 50,
    strategy: NegStrategy = "uniform",
    label_col: str = "label_bin",
    pop_col: str = "i_train_pop",
    seed: int = 42,
) -> pd.DataFrame:
    """Keep all positives per user and sample ``neg_per_pos`` negatives per positive.

    Users with zero positives are skipped during meta-training sampling (Ranker needs
    at least one positive per query group).
    """
    if neg_per_pos <= 0:
        raise ValueError("neg_per_pos must be positive.")
    if strategy not in {"uniform", "popularity"}:
        raise ValueError(f"Unsupported negative sampling strategy '{strategy}'.")
    if df.empty:
        return df.copy()

    rng = np.random.default_rng(seed)
    keep_indices: list[np.ndarray] = []

    u_arr = df["user_idx"].to_numpy(dtype=np.int32)
    y_arr = df[label_col].to_numpy(dtype=np.int8)
    pop_arr = df[pop_col].to_numpy(dtype=np.float64) if pop_col in df.columns else np.ones(len(df), dtype=np.float64)

    order = np.argsort(u_arr, kind="mergesort")
    u_s = u_arr[order]
    chg = np.flatnonzero(u_s[1:] != u_s[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(u_s)]))

    for s, e in zip(starts, ends, strict=True):
        idx_block = order[s:e]
        y_block = y_arr[idx_block]
        pos_idx = idx_block[y_block > 0]
        if pos_idx.size == 0:
            continue
        neg_idx = idx_block[y_block == 0]
        n_want = min(neg_idx.size, pos_idx.size * neg_per_pos)
        if n_want <= 0:
            keep_indices.append(pos_idx)
            continue
        if n_want >= neg_idx.size:
            chosen_neg = neg_idx
        elif strategy == "uniform":
            chosen_neg = rng.choice(neg_idx, size=n_want, replace=False)
        else:
            w = np.maximum(pop_arr[neg_idx], 0.0) + 1.0
            p = w / w.sum()
            chosen_neg = rng.choice(neg_idx, size=n_want, replace=False, p=p)
        keep_indices.append(np.concatenate([pos_idx, chosen_neg]))

    if not keep_indices:
        return df.iloc[0:0].copy()
    sel = np.sort(np.concatenate(keep_indices))
    return df.iloc[sel].reset_index(drop=True)


class ScoreNormalizer:
    """Fit z-score normalization on non-test data only; preserve NaN missingness (Rule 4)."""

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns: list[str] = list(columns or [])
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.fitted_on_part_: str = ""

    def fit(self, df: pd.DataFrame, *, part_label: str = "val_meta_train") -> ScoreNormalizer:
        if "test" in part_label.lower():
            raise ValueError("Rule violation: ScoreNormalizer MUST NOT be fitted on test data!")
        self.fitted_on_part_ = part_label
        if not self.columns:
            self.columns = [c for c in df.columns if c.startswith("score_") or c in {"max_cos_to_liked", "emb_cos_minilm"}]
        for col in self.columns:
            vals = df[col].to_numpy(dtype=np.float64)
            fin = vals[np.isfinite(vals)]
            if fin.size == 0:
                self.means_[col] = 0.0
                self.stds_[col] = 1.0
            else:
                self.means_[col] = float(fin.mean())
                sd = float(fin.std())
                self.stds_[col] = sd if sd > 1e-8 else 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_on_part_:
            raise RuntimeError("ScoreNormalizer must be fitted before transform().")
        out = df.copy()
        for col in self.columns:
            if col not in out.columns:
                continue
            vals = out[col].to_numpy(dtype=np.float32)
            mu = np.float32(self.means_[col])
            sd = np.float32(self.stds_[col])
            # Preserves NaN where missing (Rule 4)!
            out[f"norm_{col}"] = np.where(np.isfinite(vals), (vals - mu) / sd, np.nan).astype(np.float32)
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> ScoreNormalizer:
        return joblib.load(Path(path))
