"""Additional Stage-1 / ablation signals with strict leakage guards & checkpoint support.

Signals:
1. CoRatingGraphScorer: movie co-rating graph (edges with strictly > L co-ratings in train,
   L in {10, 20, 30, 40}) scored via normalized path products over short walks (1..max_hops).
2. GenreJaccardScorer: Jaccard similarity between user's liked training genres and movie genres.
3. DemographicSimilarityScorer: age + gender peer similarity — ALLOWED FOR ML-100K/1M ONLY.
4. filter_tags_before_global_cutoff + TrainTagTFIDFScorer: training-period tags ONLY
   (strictly timestamp < global_cutoff_ts, optionally also <= per-user train cutoff).
5. GenomeAblationScorer: tag genome cosine similarity — SEPARATE LEAKY ABLATION ONLY
   (ALLOW_IN_HEADLINE = False; genome scores were computed on the full dataset).
6. check_vader_review_availability: explicit license/data guard for optional VADER sentiment.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.content_profiles import ProfileMeanCenteredScorer

logger = get_logger("recsys.models.extra_signals")

ALLOWED_DEMOGRAPHIC_DATASETS: frozenset[str] = frozenset({"ml-100k", "ml-1m"})


def _parse_iso_to_unix_s(ts_iso: str) -> int:
    dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


# ---------------------------------------------------------------------------
# 1. Co-rating graph scorer (normalised path products over short walks)
# ---------------------------------------------------------------------------
class CoRatingGraphScorer(BaseScorer):
    """Link movies with strictly > ``min_coratings`` (L) shared train raters; score via short walks."""

    def __init__(
        self,
        *,
        min_coratings: int = 20,
        max_hops: int = 2,
        hop_decay: float = 0.5,
        top_k_neighbors: int = 100,
        chunk_size: int = 512,
        max_active_items: int | None = None,
        positive_only_seed: bool = True,
        name: str | None = None,
    ) -> None:
        if min_coratings < 0:
            raise ValueError("min_coratings (L) must be >= 0.")
        if max_hops < 1 or max_hops > 4:
            raise ValueError("max_hops must be in [1, 4].")
        self.min_coratings = int(min_coratings)
        self.max_hops = int(max_hops)
        self.hop_decay = float(hop_decay)
        self.top_k_neighbors = int(top_k_neighbors)
        self.chunk_size = int(chunk_size)
        self.max_active_items = max_active_items
        self.positive_only_seed = bool(positive_only_seed)
        self.name = name or f"graph_L{self.min_coratings}_h{self.max_hops}"

        self._n_items = 0
        self._transition: sparse.csr_matrix | None = None
        self._user_seed: sparse.csr_matrix | None = None
        self._hop_weights: np.ndarray = np.empty(0, dtype=np.float32)
        self.graph_stats_: dict[str, Any] = {}

    def fit(self, split: SplitBundle) -> CoRatingGraphScorer:
        t0 = time.perf_counter()
        self._n_items = split.n_items

        # Binary observed train matrix (Rule 1 & Rule 4: observed interactions only)
        tr = split.train
        u_arr = tr["user_idx"].to_numpy(dtype=np.int32)
        i_arr = tr["item_idx"].to_numpy(dtype=np.int32)
        r_arr = tr["rating"].to_numpy(dtype=np.float32)

        obs_mat = sparse.csr_matrix(
            (np.ones(len(u_arr), dtype=np.float32), (u_arr, i_arr)),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        obs_mat.sum_duplicates()
        obs_mat.data[:] = 1.0  # binary co-rating indicator

        item_counts = np.asarray(obs_mat.sum(axis=0)).ravel()
        active_items = np.flatnonzero(item_counts > self.min_coratings).astype(np.int32)
        if self.max_active_items is not None and len(active_items) > self.max_active_items:
            order = np.argsort(-item_counts[active_items])[: self.max_active_items]
            active_items = np.sort(active_items[order])

        n_active = len(active_items)
        b_active = obs_mat[:, active_items].tocsc()
        b_active_t = b_active.T.tocsr()

        row_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []

        # Chunked co-rating count matrix keeping strictly > L edges and top-k per row
        for start in range(0, n_active, self.chunk_size):
            end = min(n_active, start + self.chunk_size)
            block = (b_active_t[start:end] @ b_active).toarray().astype(np.float32)
            # Zero diagonal (no self-loops)
            for local_r in range(end - start):
                block[local_r, start + local_r] = 0.0
            # Keep strictly > L co-ratings
            block[block <= float(self.min_coratings)] = 0.0

            k = min(self.top_k_neighbors, n_active)
            for local_r in range(end - start):
                row_v = block[local_r]
                nz = np.flatnonzero(row_v > 0.0)
                if nz.size == 0:
                    continue
                if nz.size > k:
                    top_local = np.argpartition(row_v[nz], -k)[-k:]
                    nz = nz[top_local]
                vals = row_v[nz]
                # Row-normalize -> exact 1-step random-walk transition probability P_ij
                denom = float(vals.sum())
                if denom <= 0.0:
                    continue
                vals = vals / np.float32(denom)
                row_parts.append(np.full(nz.size, active_items[start + local_r], dtype=np.int32))
                col_parts.append(active_items[nz].astype(np.int32))
                val_parts.append(vals.astype(np.float32))

        if row_parts:
            all_r = np.concatenate(row_parts)
            all_c = np.concatenate(col_parts)
            all_v = np.concatenate(val_parts)
            self._transition = sparse.csr_matrix(
                (all_v, (all_r, all_c)),
                shape=(split.n_items, split.n_items),
                dtype=np.float32,
            )
            self._transition.sort_indices()
        else:
            self._transition = sparse.csr_matrix((split.n_items, split.n_items), dtype=np.float32)

        # Normalized user seed vector from train (positive-only preferred, fallback to observed)
        if self.positive_only_seed:
            pos_mask = r_arr >= split.relevant_threshold
            seed_u = u_arr[pos_mask]
            seed_i = i_arr[pos_mask]
            seed_mat = sparse.csr_matrix(
                (np.ones(len(seed_u), dtype=np.float32), (seed_u, seed_i)),
                shape=(split.n_users, split.n_items),
                dtype=np.float32,
            )
            seed_mat.sum_duplicates()
            # Users with zero positive train ratings fall back to observed train items
            has_pos = np.diff(seed_mat.indptr) > 0
            if not np.all(has_pos):
                seed_mat = seed_mat.tolil()
                obs_rows = np.flatnonzero(~has_pos)
                for u in obs_rows.tolist():
                    s_ptr, e_ptr = obs_mat.indptr[u], obs_mat.indptr[u + 1]
                    if e_ptr > s_ptr:
                        seed_mat.rows[u] = obs_mat.indices[s_ptr:e_ptr].tolist()
                        seed_mat.data[u] = [1.0] * (e_ptr - s_ptr)
                seed_mat = seed_mat.tocsr()
        else:
            seed_mat = obs_mat.copy()

        self._user_seed = normalize(seed_mat, norm="l1", axis=1).astype(np.float32)

        raw_w = np.array([self.hop_decay**h for h in range(self.max_hops)], dtype=np.float32)
        self._hop_weights = raw_w / raw_w.sum()

        self.graph_stats_ = {
            "min_coratings_L": self.min_coratings,
            "max_hops": self.max_hops,
            "hop_decay": self.hop_decay,
            "top_k_neighbors": self.top_k_neighbors,
            "n_active_nodes": int(n_active),
            "n_edges": int(self._transition.nnz),
            "fit_s": round(time.perf_counter() - t0, 2),
        }
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._transition is not None and self._user_seed is not None
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        cur = self._user_seed[u_arr]
        acc = sparse.csr_matrix((len(u_arr), self._n_items), dtype=np.float32)
        # Iterated vector-matrix multiplication = exact normalized path products over short walks
        for h in range(self.max_hops):
            cur = cur @ self._transition
            acc = acc + cur.multiply(self._hop_weights[h])
        return acc.toarray().astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


# ---------------------------------------------------------------------------
# 2. Genre-preference Jaccard similarity
# ---------------------------------------------------------------------------
class GenreJaccardScorer(BaseScorer):
    """Jaccard similarity |G_u ∩ G_i| / |G_u ∪ G_i| between user's liked train genres and movie genres."""

    def __init__(self, *, name: str = "genre_jaccard") -> None:
        self.name = name
        self._item_genres: np.ndarray | None = None  # (n_items, n_genres) float32 binary
        self._item_deg: np.ndarray | None = None
        self._user_genres: np.ndarray | None = None  # (n_users, n_genres) float32 binary
        self._user_deg: np.ndarray | None = None
        self._n_items = 0

    def fit(self, split: SplitBundle) -> GenreJaccardScorer:
        self._n_items = split.n_items
        items = split.items.sort_values("item_idx")
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for idx, g_str in enumerate(items["genres"].astype(str).tolist()):
            toks = [g.strip() for g in g_str.split("|") if g.strip() and g.strip() not in {"(no genres listed)", "unknown"}]
            for t in sorted(set(toks)):
                col = vocab.setdefault(t, len(vocab))
                rows.append(idx)
                cols.append(col)

        n_g = max(1, len(vocab))
        g_item = np.zeros((split.n_items, n_g), dtype=np.float32)
        if rows:
            g_item[np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)] = 1.0
        self._item_genres = g_item
        self._item_deg = g_item.sum(axis=1)  # (n_items,)

        # Build user liked-genre sets strictly from split.train (Rule 1)
        tr = split.train
        u_arr = tr["user_idx"].to_numpy(dtype=np.int32)
        i_arr = tr["item_idx"].to_numpy(dtype=np.int32)
        r_arr = tr["rating"].to_numpy(dtype=np.float32)

        pos_mask = r_arr >= split.relevant_threshold
        g_item_sp = sparse.csr_matrix(g_item)
        u_pos_sp = sparse.csr_matrix(
            (np.ones(int(pos_mask.sum()), dtype=np.float32), (u_arr[pos_mask], i_arr[pos_mask])),
            shape=(split.n_users, split.n_items),
            dtype=np.float32,
        )
        u_g = (u_pos_sp @ g_item_sp).toarray().astype(np.float32)
        # Fallback to all train items for users with zero liked ratings
        empty_u = np.flatnonzero(u_g.sum(axis=1) == 0.0)
        if empty_u.size > 0:
            u_all_sp = sparse.csr_matrix(
                (np.ones(len(u_arr), dtype=np.float32), (u_arr, i_arr)),
                shape=(split.n_users, split.n_items),
                dtype=np.float32,
            )
            u_g[empty_u] = (u_all_sp[empty_u] @ g_item_sp).toarray().astype(np.float32)
        u_g = (u_g > 0.0).astype(np.float32)
        self._user_genres = u_g
        self._user_deg = u_g.sum(axis=1)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._item_genres is not None and self._user_genres is not None
        assert self._item_deg is not None and self._user_deg is not None
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        ug = self._user_genres[u_arr]
        inter = ug @ self._item_genres.T
        union = self._user_deg[u_arr, None] + self._item_deg[None, :] - inter
        return np.where(union > 0.0, inter / np.maximum(union, 1e-8), 0.0).astype(np.float32)

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


# ---------------------------------------------------------------------------
# 3. Demographics similarity (age + gender) — ML-100K / ML-1M ONLY
# ---------------------------------------------------------------------------
def demographics_supported(dataset_name: str) -> bool:
    return dataset_name.strip().lower() in ALLOWED_DEMOGRAPHIC_DATASETS


class DemographicSimilarityScorer(BaseScorer):
    """Age + gender peer preference similarity — restricted strictly to ML-100K and ML-1M."""

    def __init__(
        self,
        user_demographics: pd.DataFrame,
        *,
        dataset_name: str,
        gender_weight: float = 0.5,
        age_scale: float = 10.0,
        name: str = "demographic_age_gender",
    ) -> None:
        if not demographics_supported(dataset_name):
            raise ValueError(
                f"Demographics (age/gender) are only allowed for ML-100K/ML-1M, not '{dataset_name}'."
            )
        required = {"user_idx", "age", "gender"}
        missing = required - set(user_demographics.columns)
        if missing:
            raise ValueError(f"user_demographics missing columns: {sorted(missing)}")
        self.dataset_name = dataset_name
        self.user_demographics = user_demographics[["user_idx", "age", "gender"]].copy()
        self.gender_weight = float(gender_weight)
        self.age_scale = float(age_scale)
        self.name = name

        self._n_items = 0
        self._ages: np.ndarray | None = None
        self._genders: np.ndarray | None = None
        self._train_pos: sparse.csr_matrix | None = None

    def fit(self, split: SplitBundle) -> DemographicSimilarityScorer:
        self._n_items = split.n_items
        ages = np.full(split.n_users, np.nan, dtype=np.float32)
        genders = np.full(split.n_users, -1, dtype=np.int8)
        g_map = {"M": 1, "m": 1, "F": 0, "f": 0}
        for r in self.user_demographics.itertuples(index=False):
            u = int(r.user_idx)
            if 0 <= u < split.n_users:
                if not pd.isna(r.age):
                    ages[u] = float(r.age)
                g_val = str(r.gender).strip()
                genders[u] = g_map.get(g_val, -1)
        self._ages = ages
        self._genders = genders
        self._train_pos = split.to_sparse_matrix("train", binary_relevant=True, dtype=np.float32)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._ages is not None and self._genders is not None and self._train_pos is not None
        u_arr = np.asarray(user_idxs, dtype=np.int32)
        out = np.zeros((len(u_arr), self._n_items), dtype=np.float32)
        for ri, u_raw in enumerate(u_arr.tolist()):
            u = int(u_raw)
            g_u = self._genders[u]
            a_u = self._ages[u]
            same_g = ((self._genders == g_u) & (g_u >= 0)).astype(np.float32)
            if np.isfinite(a_u):
                diff = np.abs(self._ages - a_u)
                age_sim = np.where(np.isfinite(diff), np.exp(-diff / max(1.0, self.age_scale)), 0.0).astype(np.float32)
            else:
                age_sim = np.zeros_like(same_g)
            sim = self.gender_weight * same_g + (1.0 - self.gender_weight) * age_sim
            sim[u] = 0.0  # exclude self
            denom = float(sim.sum())
            if denom > 0.0:
                out[ri] = np.asarray((sim @ self._train_pos) / denom, dtype=np.float32).ravel()
        return out

    def score_all(self, user_idx: int) -> np.ndarray:
        return self.score_batch(np.array([int(user_idx)], dtype=np.int32))[0]


# ---------------------------------------------------------------------------
# 4. Training-period tags ONLY (strictly before global cut-off)
# ---------------------------------------------------------------------------
def filter_tags_before_global_cutoff(
    tags_df: pd.DataFrame | None,
    global_cutoff: int | str,
    *,
    user_train_cutoff: dict[int, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep strictly tags with ``timestamp < global_cutoff`` (and optional per-user train cutoff)."""
    cutoff_ts = _parse_iso_to_unix_s(global_cutoff) if isinstance(global_cutoff, str) else int(global_cutoff)
    cutoff_iso = datetime.fromtimestamp(cutoff_ts, tz=timezone.utc).isoformat()
    if tags_df is None or tags_df.empty:
        return pd.DataFrame(columns=["user_idx", "item_idx", "tag", "timestamp"]), {
            "global_cutoff_ts": cutoff_ts,
            "global_cutoff_utc": cutoff_iso,
            "n_before": 0,
            "n_after": 0,
            "n_dropped_future": 0,
        }

    n_before = len(tags_df)
    mask = tags_df["timestamp"].to_numpy(dtype=np.int64) < cutoff_ts
    if user_train_cutoff is not None:
        u_cut = tags_df["user_idx"].map(user_train_cutoff)
        mask = mask & u_cut.notna().to_numpy() & (tags_df["timestamp"].to_numpy(dtype=np.int64) <= u_cut.fillna(-1).to_numpy(dtype=np.int64))
    filtered = tags_df.loc[mask].reset_index(drop=True)
    return filtered, {
        "global_cutoff_ts": cutoff_ts,
        "global_cutoff_utc": cutoff_iso,
        "n_before": int(n_before),
        "n_after": int(len(filtered)),
        "n_dropped_future": int(n_before - len(filtered)),
    }


class TrainTagTFIDFScorer(BaseScorer):
    """TF-IDF movie tag similarity using strictly training-period tags (< global cut-off)."""

    def __init__(
        self,
        raw_tags_df: pd.DataFrame | None,
        *,
        global_cutoff: int | str,
        max_features: int = 20_000,
        min_df: int = 2,
        enforce_user_cutoff: bool = True,
        name: str = "train_tags_tfidf",
    ) -> None:
        self.raw_tags_df = raw_tags_df
        self.global_cutoff = global_cutoff
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.enforce_user_cutoff = bool(enforce_user_cutoff)
        self.name = name

        self._profile_scorer: ProfileMeanCenteredScorer | None = None
        self.filter_stats_: dict[str, Any] = {}
        self.features_: ContentFeatures | None = None

    def fit(self, split: SplitBundle) -> TrainTagTFIDFScorer:
        u_cut = split.user_train_cutoff if self.enforce_user_cutoff else None
        kept, stats = filter_tags_before_global_cutoff(
            self.raw_tags_df, self.global_cutoff, user_train_cutoff=u_cut
        )
        self.filter_stats_ = stats

        docs = [""] * split.n_items
        if not kept.empty:
            grouped = kept.groupby("item_idx")["tag"].apply(lambda s: " ".join(str(x) for x in s))
            for item_idx, text in grouped.items():
                idx = int(item_idx)
                if 0 <= idx < split.n_items:
                    docs[idx] = text

        train_items = np.sort(split.train["item_idx"].unique())
        train_docs = [docs[int(i)] for i in train_items if docs[int(i)]]
        if not train_docs:
            mat = sparse.csr_matrix((split.n_items, 1), dtype=np.float32)
            has_c = np.zeros(split.n_items, dtype=bool)
            self.features_ = ContentFeatures("train_tags_tfidf", mat, ("__empty__",), has_c)
        else:
            eff_min_df = min(self.min_df, max(1, len(train_docs)))
            vec = TfidfVectorizer(
                max_features=self.max_features,
                min_df=eff_min_df,
                ngram_range=(1, 2),
                sublinear_tf=True,
                lowercase=True,
                dtype=np.float32,
            )
            vec.fit(train_docs)
            mat = normalize(vec.transform(docs).tocsr(), norm="l2", axis=1).astype(np.float32)
            has_c = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
            self.features_ = ContentFeatures(
                "train_tags_tfidf", mat, tuple(vec.get_feature_names_out().tolist()), has_c
            )

        self._profile_scorer = ProfileMeanCenteredScorer(self.features_, name=self.name).fit(split)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._profile_scorer is not None
        return self._profile_scorer.score_batch(user_idxs)

    def score_all(self, user_idx: int) -> np.ndarray:
        assert self._profile_scorer is not None
        return self._profile_scorer.score_all(user_idx)


# ---------------------------------------------------------------------------
# 5. Tag genome similarity — SEPARATE ABLATION ONLY (NEVER in headline model)
# ---------------------------------------------------------------------------
class GenomeAblationScorer(BaseScorer):
    """SEPARATE ABLATION: Tag genome similarity (potential full-dataset leakage!).

    GroupLens computed ``genome_scores.csv`` from the FULL dataset, so these
    vectors may leak future information. Permanently flagged
    ``is_leaky_ablation = True`` and ``ALLOW_IN_HEADLINE = False``.
    """

    is_leaky_ablation: bool = True
    ALLOW_IN_HEADLINE: bool = False

    def __init__(
        self,
        *,
        center: bool = True,
        zscore: bool = True,
        name: str = "genome_ablation_ONLY",
    ) -> None:
        self.center = bool(center)
        self.zscore = bool(zscore)
        self.name = name
        self._profile_scorer: ProfileMeanCenteredScorer | None = None
        self.n_genome_items_: int = 0

    def fit(self, split: SplitBundle) -> GenomeAblationScorer:
        if split.genome_scores is None or split.genome_scores.empty:
            mat = np.zeros((split.n_items, 1), dtype=np.float32)
            feats = ContentFeatures("genome_ablation", mat, ("__empty__",), np.zeros(split.n_items, dtype=bool))
            self._profile_scorer = ProfileMeanCenteredScorer(feats, name=self.name).fit(split)
            return self

        gs = split.genome_scores
        tag_ids = np.sort(gs["tag_id"].unique())
        tag_to_col = {int(t): idx for idx, t in enumerate(tag_ids.tolist())}
        n_tags = len(tag_ids)

        dense = np.zeros((split.n_items, n_tags), dtype=np.float32)
        item_arr = gs["item_idx"].to_numpy(dtype=np.int32)
        col_arr = gs["tag_id"].map(tag_to_col).to_numpy(dtype=np.int32)
        val_arr = gs["relevance"].to_numpy(dtype=np.float32)
        valid = (item_arr >= 0) & (item_arr < split.n_items)
        dense[item_arr[valid], col_arr[valid]] = val_arr[valid]

        has_genome = np.zeros(split.n_items, dtype=bool)
        has_genome[np.unique(item_arr[valid])] = True
        self.n_genome_items_ = int(has_genome.sum())

        # Fit centering/z-score strictly on train-rated items with genome vectors
        train_items = np.unique(split.train["item_idx"].to_numpy(dtype=np.int32))
        fit_mask = np.zeros(split.n_items, dtype=bool)
        fit_mask[train_items] = True
        fit_mask &= has_genome
        if np.any(fit_mask):
            if self.center:
                mu = dense[fit_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
                dense[has_genome] -= mu
            if self.zscore:
                sd = dense[fit_mask].std(axis=0, dtype=np.float64).astype(np.float32)
                sd = np.where(sd > 1e-6, sd, 1.0)
                dense[has_genome] /= sd

        # L2-normalize items with genome vectors; leave uncovered items as exact zero vectors
        norms = np.linalg.norm(dense[has_genome], axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        dense[has_genome] = (dense[has_genome] / norms).astype(np.float32)

        feats = ContentFeatures(
            "genome_ablation",
            dense,
            tuple(f"gt_{int(t)}" for t in tag_ids.tolist()),
            has_genome,
        )
        self._profile_scorer = ProfileMeanCenteredScorer(feats, name=self.name).fit(split)
        return self

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        assert self._profile_scorer is not None
        return self._profile_scorer.score_batch(user_idxs)

    def score_all(self, user_idx: int) -> np.ndarray:
        assert self._profile_scorer is not None
        return self._profile_scorer.score_all(user_idx)


# ---------------------------------------------------------------------------
# 6. Optional VADER sentiment availability check
# ---------------------------------------------------------------------------
def check_vader_review_availability() -> dict[str, Any]:
    """Return honest status for optional VADER review sentiment."""
    return {
        "enabled": False,
        "reason": (
            "Skipped: no licensed movie review text source is present in this workspace. "
            "MovieLens tags are short phrases (not reviews), Wikipedia plots are neutral "
            "encyclopedic summaries (CC BY-SA 4.0), and TMDb text is disallowed by project rules."
        ),
    }
