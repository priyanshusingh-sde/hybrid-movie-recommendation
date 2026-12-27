"""Stateless online recommender for brand-new users with zero retraining (<1s target).

Online pipeline for ``recommend(user_ratings, filters, n)``:
1. Empty ``user_ratings`` -> popular movies filtered by chosen genre(s)/year/hidden.
2. Non-empty ``user_ratings`` ->
   - Online mean-centered content profiles (``tfidf_title_plot``, ``minilm_full``, ``train_tags_tfidf``)
   - Online adjusted-cosine ``item_knn``, Pearson ``user_knn``, ``ease``, ``graph_L30_h1``
   - Exact closed-form ridge fold-in for ``implicit_als``
   - Deterministic regularized fold-in for ``bpr_mf`` (item factors frozen)
   - Candidate union + exact offline-parity ``BASE`` / ``USER`` / ``ITEM`` / ``CROSS`` features + ``ScoreNormalizer``
   - LambdaMART ranking + exact fast C++ TreeSHAP (``pred_contrib=True``)
   - Filters + strict exclusion of rated and hidden movies
   - Optional MMR / genre calibration re-ranking
   - Up to 3 truthful reasons per item: closest liked movie, shared genres/tags, SHAP signal
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.fusion.features import _genre_slug
from recsys.fusion.rerank import calibrated_rerank_single, mmr_rerank_single
from recsys.models.candidates import _top_k_unseen_from_row, _unseen_ranks_for_candidates
from recsys.serve.bundle import ServingBundle

_FEATURE_LABELS: dict[str, str] = {
    "score_ease": "Strong collaborative match (EASE)",
    "norm_score_ease": "Strong collaborative match (EASE)",
    "rank_ease": "Top-ranked by EASE collaborative filtering",
    "score_implicit_als": "Strong latent-factor match (ALS)",
    "norm_score_implicit_als": "Strong latent-factor match (ALS)",
    "rank_implicit_als": "Top-ranked by ALS latent factors",
    "score_item_knn": "Similar to movies you rated (Item-kNN)",
    "norm_score_item_knn": "Similar to movies you rated (Item-kNN)",
    "rank_item_knn": "Top-ranked by Item-kNN neighbors",
    "score_user_knn": "Liked by similar viewers (User-kNN)",
    "norm_score_user_knn": "Liked by similar viewers (User-kNN)",
    "rank_user_knn": "Top-ranked by similar viewers (User-kNN)",
    "score_bpr_mf": "Matches your implicit taste (BPR-MF)",
    "norm_score_bpr_mf": "Matches your implicit taste (BPR-MF)",
    "rank_bpr_mf": "Top-ranked by BPR ranking factors",
    "score_graph_L30_h1": "Connected via co-rating graph",
    "norm_score_graph_L30_h1": "Connected via co-rating graph",
    "rank_graph_L30_h1": "Top-ranked on co-rating graph",
    "score_tfidf_title_plot": "Similar plot & title vocabulary (TF-IDF)",
    "norm_score_tfidf_title_plot": "Similar plot & title vocabulary (TF-IDF)",
    "score_minilm_full": "Strong semantic match (MiniLM embeddings)",
    "norm_score_minilm_full": "Strong semantic match (MiniLM embeddings)",
    "emb_cos_minilm": "High semantic similarity to your profile",
    "norm_emb_cos_minilm": "High semantic similarity to your profile",
    "max_cos_to_liked": "Very close semantically to a movie you liked",
    "norm_max_cos_to_liked": "Very close semantically to a movie you liked",
    "score_train_tags_tfidf": "Matches community tags you like",
    "norm_score_train_tags_tfidf": "Matches community tags you like",
    "score_global_pop": "Widely watched favorite",
    "norm_score_global_pop": "Widely watched favorite",
    "rrf_score": "Strongly endorsed across multiple models",
    "rrf_rank": "High consensus rank across models",
    "i_shrunk_mean": "High audience rating (shrunk mean)",
    "i_train_pop": "Broad viewer popularity",
    "i_log_train_pop": "Broad viewer popularity",
    "i_release_year": "Matches your preferred movie era",
    "i_age_at_pred": "Matches your preferred movie era",
    "x_genre_overlap": "Strong genre overlap with your favorites",
    "x_pop_minus_user_usual": "Matches your usual popularity range",
    "x_log_pop_minus_user_usual": "Matches your usual popularity range",
    "u_history_len": "Tailored to your rating history depth",
    "u_time_since_last_days": "Era-recency alignment signal",
}


@dataclass
class RecommendationFilters:
    """Optional filters & post-ranking controls passed to ``recommend()``."""

    genres: Sequence[str] | None = None
    min_year: int | None = None
    max_year: int | None = None
    hidden_movie_ids: Sequence[int] | None = None
    has_overview_only: bool = False
    diversity_lambda: float | None = None  # MMR λ in (0, 1]; None disables MMR
    calibration_beta: float | None = None  # Genre calibration β in [0, 1]; None disables


@dataclass(frozen=True)
class RecommendationReason:
    kind: str  # "closest_liked_movie" | "shared_genres" | "shared_tags" | "shap_signal" | "popular_fallback"
    text: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecommendedItem:
    rank: int
    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    score: float
    has_overview: bool
    train_pop: float
    shrunk_mean: float
    reasons: list[RecommendationReason]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "movie_id": self.movie_id,
            "title": self.title,
            "year": self.year,
            "genres": self.genres,
            "score": self.score,
            "has_overview": self.has_overview,
            "train_pop": self.train_pop,
            "shrunk_mean": self.shrunk_mean,
            "reasons": [r.to_dict() for r in self.reasons],
        }


def _l2_normalize_1d(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-12 else np.zeros_like(vec, dtype=np.float32)


def _coerce_filters(filters: RecommendationFilters | Mapping[str, Any] | None) -> RecommendationFilters:
    if filters is None:
        return RecommendationFilters()
    if isinstance(filters, RecommendationFilters):
        return filters
    return RecommendationFilters(
        genres=filters.get("genres"),
        min_year=filters.get("min_year"),
        max_year=filters.get("max_year"),
        hidden_movie_ids=filters.get("hidden_movie_ids"),
        has_overview_only=bool(filters.get("has_overview_only", False)),
        diversity_lambda=filters.get("diversity_lambda"),
        calibration_beta=filters.get("calibration_beta"),
    )


def _parse_user_ratings(
    user_ratings: Mapping[int, float] | Sequence[tuple[int, float]] | Sequence[Mapping[str, Any]] | None,
    movie_id_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, set[int]]:
    """Parse flexible ``user_ratings`` into ``(item_idxs, ratings, timestamps_or_None, raw_rated_movie_ids)``."""
    if not user_ratings:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            None,
            set(),
        )

    entries: list[tuple[int, float, int | None]] = []
    if isinstance(user_ratings, Mapping):
        for mid, r in user_ratings.items():
            entries.append((int(mid), float(r), None))
    else:
        for row in user_ratings:
            if isinstance(row, Mapping):
                mid = int(row["movie_id"])
                r = float(row["rating"])
                ts = int(row["timestamp"]) if row.get("timestamp") is not None else None
                entries.append((mid, r, ts))
            else:
                if len(row) == 2:
                    entries.append((int(row[0]), float(row[1]), None))
                else:
                    entries.append((int(row[0]), float(row[1]), int(row[2])))

    raw_ids: set[int] = set()
    by_idx: dict[int, tuple[float, int | None]] = {}
    has_any_ts = False
    for mid, r, ts in entries:
        raw_ids.add(mid)
        if not math.isfinite(r):
            continue
        r_clip = float(np.clip(r, 0.5, 5.0))
        if ts is not None:
            has_any_ts = True
        ix = movie_id_to_idx.get(mid)
        if ix is not None:
            # Keep latest timestamp if duplicate movie_id supplied
            prev = by_idx.get(ix)
            if prev is None or (ts is not None and (prev[1] is None or ts >= prev[1])):
                by_idx[ix] = (r_clip, ts)

    if not by_idx:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            None,
            raw_ids,
        )

    sorted_ix = sorted(by_idx.keys())
    item_idxs = np.asarray(sorted_ix, dtype=np.int32)
    ratings = np.asarray([by_idx[i][0] for i in sorted_ix], dtype=np.float32)
    ts_arr = (
        np.asarray([by_idx[i][1] if by_idx[i][1] is not None else 0 for i in sorted_ix], dtype=np.int64)
        if has_any_ts
        else None
    )
    return item_idxs, ratings, ts_arr, raw_ids


class OnlineRecommender:
    """Stateless online hybrid recommender backed by a versioned ``ServingBundle``."""

    def __init__(self, bundle: ServingBundle, *, bpr_fold_in_steps: int = 30) -> None:
        self.bundle = bundle
        self.bpr_fold_in_steps = int(bpr_fold_in_steps)
        self.last_latency_ms_: float = 0.0
        self.last_timings_ms_: dict[str, float] = {}

        # Precompute normalized dense genre matrix once if MMR is ever requested
        norms = np.linalg.norm(bundle.i_genre_multihot.astype(np.float32), axis=1, keepdims=True)
        self._genre_dense_norm = np.where(
            norms > 1e-8,
            bundle.i_genre_multihot.astype(np.float32) / np.maximum(norms, 1e-8),
            0.0,
        ).astype(np.float32)

        # Precompute fixed deterministic negative sample indices for BPR fold-in
        rng = np.random.default_rng(42)
        pop_w = np.maximum(bundle.i_train_pop.astype(np.float64), 0.0) + 1.0
        pop_p = pop_w / pop_w.sum()
        self._bpr_neg_pool = rng.choice(bundle.n_items, size=min(128, bundle.n_items), replace=False, p=pop_p).astype(np.int32)

        # Pre-index EASE top_items lookup for O(nnz) fold-in
        self._ease_inv: dict[int, int] = {}
        if bundle.ease_top_items is not None:
            self._ease_inv = {int(it): pos for pos, it in enumerate(bundle.ease_top_items.tolist())}

    # ------------------------------------------------------------------
    # Online fold-in & base scorers (exact offline parity!)
    # ------------------------------------------------------------------
    def fold_in_als(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        """Exact closed-form Hu-Koren-Volinsky ridge fold-in using frozen item factors ``Y``."""
        b = self.bundle
        if b.als_Y is None or b.als_YtY_reg is None:
            return np.full(b.n_items, np.nan, dtype=np.float32)
        pos_mask = ratings >= b.relevant_threshold
        pos_items = item_idxs[pos_mask]
        if pos_items.size == 0:
            return np.zeros(b.n_items, dtype=np.float32)
        y_u = b.als_Y[pos_items].astype(np.float64)
        a = b.als_YtY_reg + float(b.als_alpha) * (y_u.T @ y_u)
        rhs = (1.0 + float(b.als_alpha)) * y_u.sum(axis=0)
        x_u = np.linalg.solve(a, rhs).astype(np.float32)
        return (x_u @ b.als_Y.T).astype(np.float32)

    def fold_in_bpr(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        """Fast deterministic gradient fold-in for user factor ``p_u`` (frozen ``Q``, ``b_i``)."""
        b = self.bundle
        if b.bpr_Q is None or b.bpr_b_i is None:
            return np.full(b.n_items, np.nan, dtype=np.float32)
        pos_items = item_idxs[ratings >= b.relevant_threshold]
        if pos_items.size == 0:
            return b.bpr_b_i.astype(np.float32).copy()

        q_pos = b.bpr_Q[pos_items]
        bi_pos = b.bpr_b_i[pos_items]
        # Exclude user's rated items from negative pool
        rated_set = set(item_idxs.tolist())
        negs = np.asarray([j for j in self._bpr_neg_pool.tolist() if j not in rated_set], dtype=np.int32)
        if negs.size == 0:
            return b.bpr_b_i.astype(np.float32).copy()
        q_neg = b.bpr_Q[negs]
        bi_neg = b.bpr_b_i[negs]

        # Initialize p_u from mean positive item factor direction (deterministic, zero noise)
        p_u = np.zeros(b.bpr_Q.shape[1], dtype=np.float32)
        reg = np.float32(max(b.bpr_reg, 1e-3))
        lr = np.float32(0.15)
        n_pos = pos_items.size
        n_neg = negs.size
        inv_p = np.float32(1.0 / max(1, n_pos))

        # Vectorized pairwise gradient ascent over (pos x neg) mean (sub-millisecond!)
        diff_q = (q_pos.mean(axis=0) - q_neg.mean(axis=0)).astype(np.float32)
        for _ in range(self.bpr_fold_in_steps):
            s_pos = q_pos @ p_u + bi_pos  # (n_pos,)
            s_neg = q_neg @ p_u + bi_neg  # (n_neg,)
            # Average sigmoid(-x_uij) across negatives for each positive pair
            x_mat = np.clip(s_pos[:, None] - s_neg[None, :], -20.0, 20.0)
            sig = (1.0 / (1.0 + np.exp(x_mat))).astype(np.float32)  # (n_pos, n_neg)
            g_pos = (sig.mean(axis=1)[:, None] * q_pos).sum(axis=0) * inv_p
            g_neg = (sig.mean(axis=0)[:, None] * q_neg).sum(axis=0) / np.float32(n_neg)
            grad = g_pos - g_neg - reg * p_u
            p_u = p_u + lr * grad
            # Fallback stability if tiny norms
            if not np.all(np.isfinite(p_u)):
                p_u = diff_q * np.float32(0.05)
                break

        return ((p_u @ b.bpr_Q.T) + b.bpr_b_i).astype(np.float32)

    def _score_ease_online(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        b = self.bundle
        out = np.zeros(b.n_items, dtype=np.float32)
        if b.ease_top_items is None or b.ease_B is None:
            return np.full(b.n_items, np.nan, dtype=np.float32)
        pos_items = item_idxs[ratings >= b.relevant_threshold]
        cols = [self._ease_inv[int(it)] for it in pos_items.tolist() if int(it) in self._ease_inv]
        if not cols:
            return out
        preds_top = b.ease_B[cols].sum(axis=0).astype(np.float32)
        out[b.ease_top_items] = preds_top
        return out

    def _score_item_knn_online(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        b = self.bundle
        if b.item_knn_sim is None:
            return np.full(b.n_items, np.nan, dtype=np.float32)
        if item_idxs.size == 0:
            return np.zeros(b.n_items, dtype=np.float32)
        u_mean = np.float32(ratings.mean())
        centered = (ratings - u_mean).astype(np.float32)
        row = sparse.csr_matrix((centered, (np.zeros(item_idxs.size, dtype=np.int32), item_idxs)), shape=(1, b.n_items), dtype=np.float32)
        return (row @ b.item_knn_sim).toarray().ravel().astype(np.float32)

    def _score_user_knn_online(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        b = self.bundle
        if (
            b.user_knn_ref_centered is None
            or b.user_knn_ref_binary is None
            or b.user_knn_ref_norms is None
        ):
            return np.full(b.n_items, np.nan, dtype=np.float32)
        if item_idxs.size == 0:
            return np.zeros(b.n_items, dtype=np.float32)
        u_mean = np.float32(ratings.mean())
        centered = (ratings - u_mean).astype(np.float32)
        uc = sparse.csr_matrix((centered, (np.zeros(item_idxs.size, dtype=np.int32), item_idxs)), shape=(1, b.n_items), dtype=np.float32)
        ub = sparse.csr_matrix((np.ones(item_idxs.size, dtype=np.float32), (np.zeros(item_idxs.size, dtype=np.int32), item_idxs)), shape=(1, b.n_items), dtype=np.float32)
        u_norm = np.float32(np.linalg.norm(centered))

        dots = (uc @ b.user_knn_ref_centered.T).toarray().ravel().astype(np.float32)
        ov = (ub @ b.user_knn_ref_binary.T).toarray().ravel().astype(np.float32)
        denom = (u_norm * b.user_knn_ref_norms) + np.float32(b.user_knn_shrinkage)
        sims = np.where((denom > 0) & (ov >= b.user_knn_min_overlap) & (dots > 0), dots / denom, 0.0).astype(np.float32)

        n_r = sims.size
        k_eff = min(b.user_knn_k, n_r)
        if 0 < k_eff < n_r:
            part = np.argpartition(sims, -k_eff)[-k_eff:]
            masked = np.zeros_like(sims)
            masked[part] = sims[part]
            sims = masked
        w_sum = max(float(np.sum(np.abs(sims))), 1e-6)
        sims_norm = (sims / np.float32(w_sum)).astype(np.float32)
        return np.asarray(sims_norm @ b.user_knn_ref_centered, dtype=np.float32).ravel()

    def _score_graph_online(self, item_idxs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
        b = self.bundle
        if b.graph_transition is None or b.graph_hop_weights is None:
            return np.full(b.n_items, np.nan, dtype=np.float32)
        pos_items = item_idxs[ratings >= b.relevant_threshold]
        seed_items = pos_items if pos_items.size > 0 else item_idxs
        if seed_items.size == 0:
            return np.zeros(b.n_items, dtype=np.float32)
        w = np.full(seed_items.size, 1.0 / seed_items.size, dtype=np.float32)
        cur = sparse.csr_matrix((w, (np.zeros(seed_items.size, dtype=np.int32), seed_items)), shape=(1, b.n_items), dtype=np.float32)
        acc = sparse.csr_matrix((1, b.n_items), dtype=np.float32)
        for h in range(b.graph_max_hops):
            cur = cur @ b.graph_transition
            acc = acc + cur.multiply(np.float32(b.graph_hop_weights[h]))
        return acc.toarray().ravel().astype(np.float32)

    def _score_profile_online(
        self,
        matrix: sparse.csr_matrix | np.ndarray | None,
        item_idxs: np.ndarray,
        ratings: np.ndarray,
    ) -> np.ndarray:
        """Exact parity with ``ProfileMeanCenteredScorer`` (handles zero-variance users!)."""
        n_i = self.bundle.n_items
        if matrix is None:
            return np.full(n_i, np.nan, dtype=np.float32)
        if item_idxs.size == 0:
            return np.zeros(n_i, dtype=np.float32)

        centered = ratings - float(ratings.mean())
        is_sp = sparse.issparse(matrix)
        if float(np.sum(np.abs(centered))) < 1e-8:
            pos = ratings >= self.bundle.relevant_threshold
            use_items = item_idxs[pos] if np.any(pos) else item_idxs
            vecs = matrix[use_items].toarray().astype(np.float32) if is_sp else np.asarray(matrix[use_items], dtype=np.float32)
            prof = _l2_normalize_1d(vecs.mean(axis=0))
        else:
            vecs = matrix[item_idxs].toarray().astype(np.float32) if is_sp else np.asarray(matrix[item_idxs], dtype=np.float32)
            prof = _l2_normalize_1d((centered[:, None] * vecs).sum(axis=0))

        if is_sp:
            return np.asarray(matrix @ prof, dtype=np.float32).ravel()
        return (np.asarray(matrix, dtype=np.float32) @ prof).astype(np.float32)

    def score_all_stage1(self, item_idxs: np.ndarray, ratings: np.ndarray) -> dict[str, np.ndarray]:
        """Compute all Stage 1 base score vectors for a brand-new user (no retraining)."""
        b = self.bundle
        return {
            "ease": self._score_ease_online(item_idxs, ratings),
            "item_knn": self._score_item_knn_online(item_idxs, ratings),
            "user_knn": self._score_user_knn_online(item_idxs, ratings),
            "implicit_als": self.fold_in_als(item_idxs, ratings),
            "bpr_mf": self.fold_in_bpr(item_idxs, ratings),
            "graph_L30_h1": self._score_graph_online(item_idxs, ratings),
            "tfidf_title_plot": self._score_profile_online(b.tfidf_matrix, item_idxs, ratings),
            "minilm_full": self._score_profile_online(b.minilm_embeddings, item_idxs, ratings),
            "train_tags_tfidf": self._score_profile_online(b.tags_matrix, item_idxs, ratings),
            "global_pop": (b.i_global_pop_scores if b.i_global_pop_scores is not None else b.i_train_pop).astype(np.float32),
        }

    # ------------------------------------------------------------------
    # Filtering & empty-rating fallback
    # ------------------------------------------------------------------
    def _allowed_mask(self, filters: RecommendationFilters, exclude_idxs: set[int]) -> np.ndarray:
        b = self.bundle
        mask = np.ones(b.n_items, dtype=bool)
        if exclude_idxs:
            arr = np.fromiter(exclude_idxs, dtype=np.int32, count=len(exclude_idxs))
            mask[arr[(arr >= 0) & (arr < b.n_items)]] = False
        if filters.hidden_movie_ids:
            for mid in filters.hidden_movie_ids:
                ix = b.movie_id_to_idx.get(int(mid))
                if ix is not None:
                    mask[ix] = False
        if filters.genres:
            want = {str(g).strip().lower() for g in filters.genres if str(g).strip()}
            if want:
                g_match = np.zeros(b.n_items, dtype=bool)
                for gi, gname in enumerate(b.genre_vocab):
                    if gname.lower() in want or _genre_slug(gname) in want:
                        g_match |= (b.i_genre_multihot[:, gi] > 0)
                mask &= g_match
        if filters.min_year is not None:
            mask &= np.isfinite(b.movie_years) & (b.movie_years >= float(filters.min_year))
        if filters.max_year is not None:
            mask &= np.isfinite(b.movie_years) & (b.movie_years <= float(filters.max_year))
        if filters.has_overview_only:
            mask &= (b.movie_has_overview > 0)
        return mask

    def _recommend_popular_fallback(
        self,
        filters: RecommendationFilters,
        exclude_idxs: set[int],
        n: int,
    ) -> list[RecommendedItem]:
        b = self.bundle
        allowed = self._allowed_mask(filters, exclude_idxs)
        cand_idxs = np.flatnonzero(allowed)
        if cand_idxs.size == 0:
            return []
        pop = b.i_train_pop[cand_idxs]
        sh = b.i_shrunk_mean[cand_idxs]
        order = np.lexsort((cand_idxs, -sh, -pop))
        chosen = cand_idxs[order[:n]]

        genre_label = ", ".join(filters.genres) if filters.genres else None
        out: list[RecommendedItem] = []
        for rk, ix_raw in enumerate(chosen.tolist(), start=1):
            ix = int(ix_raw)
            reasons: list[RecommendationReason] = []
            pop_cnt = int(round(float(b.i_train_pop[ix])))
            mean_v = float(b.i_shrunk_mean[ix])
            if genre_label:
                matching = sorted(g for g in b.movie_genre_sets[ix] if g.lower() in {x.lower() for x in (filters.genres or ())})
                if matching:
                    reasons.append(RecommendationReason(
                        kind="shared_genres",
                        text=f"Matches your chosen genre: {', '.join(matching)}",
                        detail={"genres": matching},
                    ))
            reasons.append(RecommendationReason(
                kind="popular_fallback",
                text=f"Popular choice ({pop_cnt:,} ratings, {mean_v:.2f} avg)",
                detail={"train_pop": pop_cnt, "shrunk_mean": round(mean_v, 3)},
            ))
            yr = int(b.movie_years[ix]) if np.isfinite(b.movie_years[ix]) else None
            out.append(RecommendedItem(
                rank=rk,
                movie_id=int(b.idx_to_movie_id[ix]),
                title=b.movie_titles[ix],
                year=yr,
                genres=sorted(b.movie_genre_sets[ix]),
                score=round(float(b.i_train_pop[ix]), 4),
                has_overview=bool(b.movie_has_overview[ix]),
                train_pop=float(b.i_train_pop[ix]),
                shrunk_mean=round(mean_v, 4),
                reasons=reasons[:3],
            ))
        return out

    # ------------------------------------------------------------------
    # Online feature vectorization (exact offline parity!)
    # ------------------------------------------------------------------
    def _build_online_feature_frame(
        self,
        item_idxs: np.ndarray,
        ratings: np.ndarray,
        ts_arr: np.ndarray | None,
        cand_arr: np.ndarray,
        slot_scores: dict[str, np.ndarray],
        rrf_scores: dict[int, float],
        pop_cand_set: set[int],
        exc_arr: np.ndarray,
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Build exact offline-parity DataFrame for one user's candidates.

        Returns ``(feature_df, closest_liked_item_idx, closest_liked_cos)``.
        """
        b = self.bundle
        n_c = cand_arr.size
        data: dict[str, np.ndarray] = {
            "rrf_score": np.asarray([rrf_scores[int(x)] for x in cand_arr.tolist()], dtype=np.float32),
            "rrf_rank": np.arange(1, n_c + 1, dtype=np.int32),
            "from_popular": np.asarray([1 if int(x) in pop_cand_set else 0 for x in cand_arr.tolist()], dtype=np.int8),
        }

        active_slots = b.slot_names or tuple(slot_scores.keys())
        for name in active_slots:
            if name not in slot_scores:
                data[f"score_{name}"] = np.full(n_c, np.nan, dtype=np.float32)
                data[f"rank_{name}"] = np.full(n_c, -1, dtype=np.int32)
                data[f"missing_{name}"] = np.ones(n_c, dtype=np.int8)
                continue
            s_row = slot_scores[name]
            mask = b.scorable_masks.get(name, np.ones(b.n_items, dtype=bool))
            raw_sc = s_row[cand_arr].astype(np.float32, copy=True)
            miss = (~mask[cand_arr]) | (~np.isfinite(raw_sc))
            raw_sc[miss] = np.nan
            ranks = _unseen_ranks_for_candidates(s_row, mask, exc_arr, cand_arr)
            ranks[miss] = -1
            data[f"score_{name}"] = raw_sc
            data[f"rank_{name}"] = ranks
            data[f"missing_{name}"] = miss.astype(np.int8)

        # BASE: emb_cos_minilm + max_cos_to_liked (and argmax liked movie for truthful explanation!)
        if "score_minilm_full" in data:
            data["emb_cos_minilm"] = data["score_minilm_full"].astype(np.float32)

        pos_mask = ratings >= b.relevant_threshold
        liked_items = item_idxs[pos_mask] if np.any(pos_mask) else item_idxs
        max_cos = np.full(n_c, np.nan, dtype=np.float32)
        best_liked = np.full(n_c, -1, dtype=np.int32)
        if b.minilm_embeddings is not None and b.minilm_valid_mask is not None and liked_items.size > 0:
            l_ok = liked_items[b.minilm_valid_mask[liked_items]]
            c_ok_mask = b.minilm_valid_mask[cand_arr]
            if l_ok.size > 0 and np.any(c_ok_mask):
                sims_mat = b.minilm_embeddings[cand_arr[c_ok_mask]] @ b.minilm_embeddings[l_ok].T
                arg_j = np.argmax(sims_mat, axis=1)
                max_cos[c_ok_mask] = sims_mat[np.arange(sims_mat.shape[0]), arg_j].astype(np.float32)
                best_liked[c_ok_mask] = l_ok[arg_j]
        elif b.tfidf_matrix is not None and liked_items.size > 0:
            sims_mat = (b.tfidf_matrix[cand_arr] @ b.tfidf_matrix[liked_items].T).toarray().astype(np.float32)
            arg_j = np.argmax(sims_mat, axis=1)
            max_cos = sims_mat[np.arange(n_c), arg_j]
            best_liked = liked_items[arg_j]
        data["max_cos_to_liked"] = max_cos

        # USER stats (exact parity with build_train_stats)
        cnt = float(item_idxs.size)
        r_mean = float(ratings.mean())
        r_var = max(0.0, float(np.mean(ratings.astype(np.float64) ** 2)) - r_mean * r_mean)
        r_std = float(math.sqrt(r_var))
        if ts_arr is not None and ts_arr.size > 0 and int(ts_arr.max()) > 0:
            u_ts_since = float((b.ref_train_ts - int(ts_arr.max())) / 86_400.0)
        else:
            u_ts_since = 0.0  # Brand-new user interacting right now

        u_usual_pop = float(b.i_train_pop[item_idxs].mean())
        u_usual_lpop = float(b.i_log_train_pop[item_idxs].mean())

        g_cnt_u = b.i_genre_multihot[item_idxs].astype(np.float64).sum(axis=0)
        g_tot_u = float(g_cnt_u.sum())
        if g_tot_u > 0.0:
            probs = g_cnt_u / g_tot_u
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = np.where(probs > 0.0, np.log(probs), 0.0)
            u_entropy = float(-(probs * lp).sum())
        else:
            u_entropy = 0.0

        u_liked_g = (b.i_genre_multihot[liked_items].sum(axis=0) > 0).astype(np.float32)
        if float(u_liked_g.sum()) == 0.0:
            u_liked_g = (g_cnt_u > 0.0).astype(np.float32)
        u_liked_g_deg = float(u_liked_g.sum())

        data["u_history_len"] = np.full(n_c, cnt, dtype=np.float32)
        data["u_rating_mean"] = np.full(n_c, r_mean, dtype=np.float32)
        data["u_rating_std"] = np.full(n_c, r_std, dtype=np.float32)
        data["u_time_since_last_days"] = np.full(n_c, u_ts_since, dtype=np.float32)
        data["u_genre_entropy"] = np.full(n_c, u_entropy, dtype=np.float32)
        data["u_usual_pop"] = np.full(n_c, u_usual_pop, dtype=np.float32)

        # ITEM stats
        i_g = b.i_genre_multihot[cand_arr]
        data["i_train_pop"] = b.i_train_pop[cand_arr]
        data["i_log_train_pop"] = b.i_log_train_pop[cand_arr]
        data["i_shrunk_mean"] = b.i_shrunk_mean[cand_arr]
        data["i_release_year"] = b.i_release_year[cand_arr]
        data["i_age_at_pred"] = b.i_age_at_pred[cand_arr]
        data["i_genre_count"] = b.i_genre_count[cand_arr]
        data["i_has_overview"] = b.movie_has_overview[cand_arr]
        for gi, gname in enumerate(b.genre_vocab):
            data[f"i_g_{_genre_slug(gname)}"] = i_g[:, gi]

        # CROSS stats
        inter = (i_g.astype(np.float32) * u_liked_g[None, :]).sum(axis=1)
        union = u_liked_g_deg + b.i_genre_count[cand_arr].astype(np.float32) - inter
        data["x_genre_overlap"] = np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)
        data["x_pop_minus_user_usual"] = (b.i_train_pop[cand_arr] - np.float32(u_usual_pop)).astype(np.float32)
        data["x_log_pop_minus_user_usual"] = (b.i_log_train_pop[cand_arr] - np.float32(u_usual_lpop)).astype(np.float32)

        df = pd.DataFrame(data)
        if b.normalizer is not None:
            df = b.normalizer.transform(df)
        return df, best_liked, max_cos

    # ------------------------------------------------------------------
    # Truthful explanations (<= 3 per item)
    # ------------------------------------------------------------------
    def _build_reasons(
        self,
        cand_idx: int,
        liked_items: np.ndarray,
        liked_genres: frozenset[str],
        liked_tags: frozenset[str],
        best_liked_idx: int,
        best_liked_cos: float,
        shap_row: np.ndarray | None,
    ) -> list[RecommendationReason]:
        b = self.bundle
        reasons: list[RecommendationReason] = []

        # 1. Closest liked movie (real cosine similarity, strictly from user's own ratings)
        if best_liked_idx >= 0 and math.isfinite(best_liked_cos) and best_liked_cos > 0.05:
            lt = b.movie_titles[best_liked_idx]
            ly = int(b.movie_years[best_liked_idx]) if np.isfinite(b.movie_years[best_liked_idx]) else None
            label = f"{lt} ({ly})" if ly else lt
            reasons.append(RecommendationReason(
                kind="closest_liked_movie",
                text=f"Close to {label} (cosine {best_liked_cos:.2f})",
                detail={
                    "liked_movie_id": int(b.idx_to_movie_id[best_liked_idx]),
                    "liked_title": lt,
                    "cosine": round(float(best_liked_cos), 4),
                },
            ))

        # 2. Shared genres or shared community tags
        shared_g = sorted(b.movie_genre_sets[cand_idx] & liked_genres)
        shared_t = sorted(b.movie_tag_sets[cand_idx] & liked_tags)
        if shared_g and shared_t:
            reasons.append(RecommendationReason(
                kind="shared_genres_and_tags",
                text=f"Shares genres ({', '.join(shared_g[:2])}) & tags ({', '.join(shared_t[:2])})",
                detail={"genres": shared_g[:4], "tags": shared_t[:4]},
            ))
        elif shared_g:
            reasons.append(RecommendationReason(
                kind="shared_genres",
                text=f"Shares genres with movies you liked: {', '.join(shared_g[:3])}",
                detail={"genres": shared_g[:4]},
            ))
        elif shared_t:
            reasons.append(RecommendationReason(
                kind="shared_tags",
                text=f"Shares tags with movies you liked: {', '.join(shared_t[:3])}",
                detail={"tags": shared_t[:4]},
            ))

        # 3. Top positive SHAP signal (real LightGBM TreeSHAP contribution!)
        if shap_row is not None and shap_row.size == len(b.feature_cols):
            # Ignore binary missing_* flags so explanation names a substantive signal
            best_j = -1
            best_val = 0.0
            for j, fname in enumerate(b.feature_cols):
                if fname.startswith("missing_") or fname.startswith("i_g_"):
                    continue
                v = float(shap_row[j])
                if v > best_val:
                    best_val = v
                    best_j = j
            if best_j >= 0 and best_val > 0.01:
                fname = b.feature_cols[best_j]
                human = _FEATURE_LABELS.get(fname, fname.replace("_", " "))
                reasons.append(RecommendationReason(
                    kind="shap_signal",
                    text=f"{human} (+{best_val:.2f} SHAP)",
                    detail={"feature": fname, "shap_value": round(best_val, 4)},
                ))

        # Fallback if a very sparse item only had 0 reasons
        if not reasons:
            pop_cnt = int(round(float(b.i_train_pop[cand_idx])))
            reasons.append(RecommendationReason(
                kind="popular_fallback",
                text=f"Well-rated movie ({pop_cnt:,} ratings, {float(b.i_shrunk_mean[cand_idx]):.2f} avg)",
                detail={"train_pop": pop_cnt},
            ))
        return reasons[:3]

    # ------------------------------------------------------------------
    # Public stateless recommend() API
    # ------------------------------------------------------------------
    def recommend(
        self,
        user_ratings: Mapping[int, float] | Sequence[tuple[int, float]] | Sequence[Mapping[str, Any]] | None,
        filters: RecommendationFilters | Mapping[str, Any] | None = None,
        n: int = 10,
    ) -> list[RecommendedItem]:
        """Recommend ``n`` unseen movies for a brand-new user with zero retraining."""
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        n = max(0, int(n))
        if n == 0:
            self.last_latency_ms_ = 0.0
            return []

        flt = _coerce_filters(filters)
        b = self.bundle
        item_idxs, ratings, ts_arr, _ = _parse_user_ratings(user_ratings, b.movie_id_to_idx)
        exclude_set = set(item_idxs.tolist())

        # Empty / all-unknown rating history -> popular movies by chosen genre(s)
        if item_idxs.size == 0:
            res = self._recommend_popular_fallback(flt, exclude_set, n)
            self.last_latency_ms_ = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_timings_ms_ = {"popular_fallback_ms": self.last_latency_ms_}
            return res

        # 1. Stage 1 online fold-in & base scores
        ts = time.perf_counter()
        slot_scores = self.score_all_stage1(item_idxs, ratings)
        timings["stage1_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)

        # 2. Candidate union (strictly excluding rated & hidden/filtered movies!)
        ts = time.perf_counter()
        allowed = self._allowed_mask(flt, exclude_set)
        exc_arr = np.fromiter(exclude_set, dtype=np.int64, count=len(exclude_set))

        cand_set: set[int] = set()
        pop_cand_set: set[int] = set()
        rrf_scores: dict[int, float] = {}
        active_slots = b.slot_names or tuple(slot_scores.keys())
        for sname in active_slots:
            s_row = slot_scores.get(sname)
            if s_row is None:
                continue
            sc_mask = b.scorable_masks.get(sname, np.ones(b.n_items, dtype=bool)) & allowed
            take_k = b.popular_k if sname == "global_pop" else b.per_scorer_k
            top_items = _top_k_unseen_from_row(s_row, sc_mask, exc_arr, take_k)
            if sname == "global_pop":
                pop_cand_set.update(top_items.tolist())
            for rk, iid in enumerate(top_items.tolist(), start=1):
                cand_set.add(iid)
                rrf_scores[iid] = rrf_scores.get(iid, 0.0) + 1.0 / (b.rrf_c + rk)

        if not cand_set:
            res = self._recommend_popular_fallback(flt, exclude_set, n)
            self.last_latency_ms_ = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_timings_ms_ = timings
            return res

        ordered_cands = sorted(cand_set, key=lambda iid: (-rrf_scores[iid], iid))
        cand_arr = np.asarray(ordered_cands, dtype=np.int32)
        timings["candidates_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)

        # 3. Online feature matrix (exact offline parity!)
        ts = time.perf_counter()
        feat_df, best_liked, best_cos = self._build_online_feature_frame(
            item_idxs, ratings, ts_arr, cand_arr, slot_scores, rrf_scores, pop_cand_set, exc_arr
        )
        timings["features_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)

        # 4. LambdaMART scoring + exact fast C++ TreeSHAP contributions
        ts = time.perf_counter()
        x_mat = feat_df[b.feature_cols].to_numpy(dtype=np.float32, copy=False)
        contrib = np.asarray(b.booster.predict(x_mat, pred_contrib=True), dtype=np.float32)
        shap_mat = contrib[:, :-1]
        preds = contrib.sum(axis=1).astype(np.float32)
        timings["rank_shap_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)

        # 5. Optional post-hoc MMR or genre calibration re-ranking
        pos_mask = ratings >= b.relevant_threshold
        liked_items = item_idxs[pos_mask] if np.any(pos_mask) else item_idxs
        rank_order = np.lexsort((cand_arr, -preds))
        if flt.diversity_lambda is not None and 0.0 < float(flt.diversity_lambda) < 1.0:
            ranked_pool_i = cand_arr[rank_order]
            ranked_pool_s = preds[rank_order]
            chosen_idxs = mmr_rerank_single(
                ranked_pool_i, ranked_pool_s, self._genre_dense_norm, k=n, lam=float(flt.diversity_lambda), pool_m=min(100, len(ranked_pool_i))
            )
        elif flt.calibration_beta is not None and float(flt.calibration_beta) > 0.0:
            ranked_pool_i = cand_arr[rank_order]
            ranked_pool_s = preds[rank_order]
            u_g_sum = b.i_genre_multihot[liked_items].astype(np.float64).sum(axis=0)
            u_g_dist = (u_g_sum / u_g_sum.sum()).astype(np.float32) if u_g_sum.sum() > 0 else np.zeros(len(b.genre_vocab), dtype=np.float32)
            chosen_idxs = calibrated_rerank_single(
                ranked_pool_i, ranked_pool_s, b.i_genre_multihot, u_g_dist, k=n, beta=float(flt.calibration_beta), pool_m=min(100, len(ranked_pool_i))
            )
        else:
            chosen_idxs = cand_arr[rank_order[:n]].tolist()

        # Map chosen item_idx back to candidate row position for O(1) lookup
        pos_by_item = {int(it): pos for pos, it in enumerate(cand_arr.tolist())}
        liked_genres: frozenset[str] = frozenset().union(*(b.movie_genre_sets[int(i)] for i in liked_items.tolist()))
        liked_tags: frozenset[str] = frozenset().union(*(b.movie_tag_sets[int(i)] for i in liked_items.tolist()))

        out: list[RecommendedItem] = []
        for rk, ix_raw in enumerate(chosen_idxs[:n], start=1):
            ix = int(ix_raw)
            rp = pos_by_item[ix]
            reasons = self._build_reasons(
                ix,
                liked_items,
                liked_genres,
                liked_tags,
                int(best_liked[rp]),
                float(best_cos[rp]),
                shap_mat[rp],
            )
            yr = int(b.movie_years[ix]) if np.isfinite(b.movie_years[ix]) else None
            out.append(RecommendedItem(
                rank=rk,
                movie_id=int(b.idx_to_movie_id[ix]),
                title=b.movie_titles[ix],
                year=yr,
                genres=sorted(b.movie_genre_sets[ix]),
                score=round(float(preds[rp]), 5),
                has_overview=bool(b.movie_has_overview[ix]),
                train_pop=float(b.i_train_pop[ix]),
                shrunk_mean=round(float(b.i_shrunk_mean[ix]), 4),
                reasons=reasons,
            ))

        self.last_latency_ms_ = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_timings_ms_ = timings
        return out
