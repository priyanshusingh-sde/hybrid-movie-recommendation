"""Versioned serving model bundle export & verified loading (zero raw training matrices).

Bundles all artifacts required for stateless online recommendation of brand-new users
with zero retraining:
- Item factors (ALS ``Y`` + precomputed ``Y^T Y + reg*I``, BPR ``Q`` + ``b_i``)
- Sparse neighbor/transition matrices (``item_knn``, ``user_knn`` ref pool, ``ease``, ``graph``)
- L2-normalized content matrices (``minilm_full``, ``tfidf_title_plot``, ``train_tags_tfidf``)
- Popularity & train-only item statistics (``i_train_pop``, ``i_shrunk_mean``, genres, year, etc.)
- Static movie table (titles, years, genres, IMDb/TMDb ids, ``has_overview``, ``top_tags``)
- LambdaMART booster(s) + ``feature_cols`` + non-test ``ScoreNormalizer`` + scorable masks
- Versioned ``manifest.json`` with SHA-256 checksums for every exported file

Demographic guard:
If a bundle includes a model trained with demographics (``u_age``, ``u_gender_m``),
``load_serving_bundle(..., require_no_demographics=True)`` automatically selects
``lambdamart_model_no_demo.txt`` (or raises ``ValueError`` if none is available).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from recsys.fusion.features import STANDARD_GENRES, ScoreNormalizer, TrainStats

BUNDLE_VERSION = "1.0.0"
DEMOGRAPHIC_FEATURES: frozenset[str] = frozenset({"u_age", "u_gender_m"})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_uses_demographics(feature_cols: list[str]) -> bool:
    return any(c in DEMOGRAPHIC_FEATURES for c in feature_cols)


def _extract_top_tags_per_movie(
    raw_tags: pd.DataFrame | None,
    n_items: int,
    *,
    global_cutoff: str | None = None,
    top_k: int = 8,
) -> list[str]:
    """Extract top-k frequent training-period clean tags per movie for truthful display reasons."""
    if raw_tags is None or raw_tags.empty:
        return [""] * n_items
    df = raw_tags
    if global_cutoff is not None and "timestamp" in df.columns:
        cutoff_ts = int(pd.Timestamp(global_cutoff, tz="UTC").timestamp())
        df = df.loc[df["timestamp"].to_numpy(dtype=np.int64) < cutoff_ts]
    if df.empty:
        return [""] * n_items
    idx_col = "movie_idx" if "movie_idx" in df.columns else "item_idx"
    if idx_col not in df.columns or "tag" not in df.columns:
        return [""] * n_items

    counts = (
        df[[idx_col, "tag"]]
        .dropna()
        .assign(tag=lambda d: d["tag"].astype(str).str.strip().str.lower())
    )
    counts = counts.loc[counts["tag"].str.len() > 0]
    if counts.empty:
        return [""] * n_items
    grouped = (
        counts.groupby([idx_col, "tag"], sort=False)
        .size()
        .reset_index(name="cnt")
        .sort_values([idx_col, "cnt", "tag"], ascending=[True, False, True], kind="mergesort")
    )
    out = [""] * n_items
    for m_idx, sub in grouped.groupby(idx_col, sort=False):
        mi = int(m_idx)
        if 0 <= mi < n_items:
            out[mi] = "|".join(sub["tag"].head(top_k).tolist())
    return out


@dataclass
class ServingBundle:
    """In-memory versioned bundle for stateless low-latency online recommendation."""

    bundle_dir: Path
    manifest: dict[str, Any]
    dataset_name: str
    bundle_version: str
    n_items: int
    relevant_threshold: float
    global_mean_rating: float
    ref_train_ts: int
    pred_year: int
    genre_vocab: tuple[str, ...]

    # Static movie catalog indexed by movie_idx (0..n_items-1)
    movies: pd.DataFrame
    movie_id_to_idx: dict[int, int]
    idx_to_movie_id: np.ndarray
    movie_titles: list[str]
    movie_years: np.ndarray
    movie_genres_str: list[str]
    movie_genre_sets: list[frozenset[str]]
    movie_tag_sets: list[frozenset[str]]
    movie_has_overview: np.ndarray

    # Train-only item & popularity arrays
    i_train_pop: np.ndarray
    i_log_train_pop: np.ndarray
    i_shrunk_mean: np.ndarray
    i_release_year: np.ndarray
    i_age_at_pred: np.ndarray
    i_genre_multihot: np.ndarray  # (n_items, n_genres) int8
    i_genre_count: np.ndarray
    i_global_pop_scores: np.ndarray | None = None  # exact GlobalPopularityScorer vector (positive_count)

    # Scorer-specific compact serving parameters
    als_Y: np.ndarray | None = None
    als_YtY_reg: np.ndarray | None = None
    als_alpha: float = 15.0
    als_reg: float = 10.0

    bpr_Q: np.ndarray | None = None
    bpr_b_i: np.ndarray | None = None
    bpr_reg: float = 0.001
    bpr_lr: float = 0.01

    ease_top_items: np.ndarray | None = None
    ease_B: np.ndarray | None = None

    item_knn_sim: sparse.csr_matrix | None = None
    user_knn_ref_centered: sparse.csr_matrix | None = None
    user_knn_ref_binary: sparse.csr_matrix | None = None
    user_knn_ref_norms: np.ndarray | None = None
    user_knn_k: int = 80
    user_knn_shrinkage: float = 25.0
    user_knn_min_overlap: int = 2

    graph_transition: sparse.csr_matrix | None = None
    graph_hop_decay: float = 0.5
    graph_max_hops: int = 1
    graph_hop_weights: np.ndarray | None = None

    tfidf_matrix: sparse.csr_matrix | None = None
    tags_matrix: sparse.csr_matrix | None = None
    minilm_embeddings: np.ndarray | None = None
    minilm_valid_mask: np.ndarray | None = None

    scorable_masks: dict[str, np.ndarray] = field(default_factory=dict)

    # LambdaMART + normalizer
    booster: Any = None
    feature_cols: list[str] = field(default_factory=list)
    active_model_file: str = ""
    active_model_uses_demographics: bool = False
    normalizer: ScoreNormalizer | None = None
    per_scorer_k: int = 150
    popular_k: int = 50
    rrf_c: float = 60.0
    slot_names: tuple[str, ...] = ()


def export_serving_bundle(
    out_dir: str | Path,
    *,
    dataset_name: str,
    movies_df: pd.DataFrame,
    train_stats: TrainStats,
    booster: Any,
    feature_cols: list[str],
    normalizer: ScoreNormalizer,
    scorable_masks: dict[str, np.ndarray],
    slot_names: tuple[str, ...],
    links_df: pd.DataFrame | None = None,
    overviews_df: pd.DataFrame | None = None,
    raw_tags_df: pd.DataFrame | None = None,
    global_t1: str | None = None,
    relevant_threshold: float = 4.0,
    als_scorer: Any | None = None,
    bpr_scorer: Any | None = None,
    ease_scorer: Any | None = None,
    item_knn_scorer: Any | None = None,
    user_knn_scorer: Any | None = None,
    graph_scorer: Any | None = None,
    global_pop_scores: np.ndarray | None = None,
    tfidf_matrix: sparse.csr_matrix | None = None,
    tags_matrix: sparse.csr_matrix | None = None,
    minilm_embeddings: np.ndarray | None = None,
    no_demo_booster: Any | None = None,
    no_demo_feature_cols: list[str] | None = None,
    per_scorer_k: int = 150,
    popular_k: int = 50,
    rrf_c: float = 60.0,
    bundle_version: str = BUNDLE_VERSION,
) -> Path:
    """Export a self-contained versioned serving bundle with SHA-256 manifest."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    n_items = int(train_stats.n_items)

    # 1. Static movie table enriched with imdb/tmdb/overview/top_tags
    idx_col = "movie_idx" if "movie_idx" in movies_df.columns else "item_idx"
    m_df = movies_df.copy().rename(columns={idx_col: "movie_idx"})
    if "movie_id" not in m_df.columns and "item_id" in m_df.columns:
        m_df = m_df.rename(columns={"item_id": "movie_id"})
    if "clean_title" not in m_df.columns:
        m_df["clean_title"] = m_df["title"] if "title" in m_df.columns else m_df.get("title_raw", "")
    if "title" not in m_df.columns:
        m_df["title"] = m_df["clean_title"]
    if "year" not in m_df.columns:
        m_df["year"] = np.nan
    if "genres" not in m_df.columns:
        m_df["genres"] = ""
    m_df = m_df.sort_values("movie_idx").reset_index(drop=True)

    keep_cols = [c for c in ("movie_id", "movie_idx", "title", "clean_title", "year", "genres") if c in m_df.columns]
    m_df = m_df[keep_cols].copy()
    m_df["movie_idx"] = m_df["movie_idx"].astype(np.int32)
    m_df["movie_id"] = m_df["movie_id"].astype(np.int32)
    m_df["year"] = pd.to_numeric(m_df["year"], errors="coerce").astype(np.float32)
    m_df["has_overview"] = train_stats.i_has_overview[m_df["movie_idx"].to_numpy()].astype(np.int8)

    if links_df is not None and not links_df.empty:
        l_cols = [c for c in ("movie_id", "imdb_id", "tmdb_id") if c in links_df.columns]
        if len(l_cols) > 1:
            l_dedup = links_df[l_cols].drop_duplicates(subset=["movie_id"])
            m_df = m_df.merge(l_dedup, on="movie_id", how="left")
    if overviews_df is not None and not overviews_df.empty and "overview_text" in overviews_df.columns:
        o_sub = overviews_df[["movie_id", "source_url"]].drop_duplicates(subset=["movie_id"]) if "source_url" in overviews_df.columns else None
        if o_sub is not None:
            m_df = m_df.merge(o_sub, on="movie_id", how="left")

    top_tags = _extract_top_tags_per_movie(raw_tags_df, n_items, global_cutoff=global_t1, top_k=8)
    m_df["top_tags"] = [top_tags[int(i)] if 0 <= int(i) < n_items else "" for i in m_df["movie_idx"].to_numpy()]
    m_df["train_pop"] = train_stats.i_train_pop[m_df["movie_idx"].to_numpy()].astype(np.float32)
    m_df["shrunk_mean"] = train_stats.i_shrunk_mean[m_df["movie_idx"].to_numpy()].astype(np.float32)

    files_written: list[str] = []

    def _track(rel: str) -> Path:
        files_written.append(rel)
        return dest / rel

    m_df.to_parquet(_track("movies.parquet"), index=False, compression="zstd")

    # 2. Item & popularity stats
    gpop = (
        np.asarray(global_pop_scores, dtype=np.float32)
        if global_pop_scores is not None
        else train_stats.i_train_pop.astype(np.float32)
    )
    np.savez_compressed(
        _track("item_stats.npz"),
        i_train_pop=train_stats.i_train_pop.astype(np.float32),
        i_log_train_pop=train_stats.i_log_train_pop.astype(np.float32),
        i_global_pop_scores=gpop,
        i_shrunk_mean=train_stats.i_shrunk_mean.astype(np.float32),
        i_release_year=train_stats.i_release_year.astype(np.float32),
        i_age_at_pred=train_stats.i_age_at_pred.astype(np.float32),
        i_genre_multihot=train_stats.i_genre_multihot.astype(np.int8),
        i_genre_count=train_stats.i_genre_count.astype(np.int8),
        i_has_overview=train_stats.i_has_overview.astype(np.int8),
        global_mean_rating=np.float32(train_stats.global_mean_rating),
        ref_train_ts=np.int64(train_stats.ref_train_ts),
        pred_year=np.int32(train_stats.pred_year),
        relevant_threshold=np.float32(relevant_threshold),
    )

    # 3. Item factors (ALS & BPR)
    if als_scorer is not None and getattr(als_scorer, "Y_", None) is not None:
        Y = np.asarray(als_scorer.Y_, dtype=np.float32)
        alpha = float(als_scorer.alpha)
        reg = float(als_scorer.reg)
        k = Y.shape[1]
        yty_reg = ((Y.T @ Y).astype(np.float64) + reg * np.eye(k, dtype=np.float64))
        np.savez(
            _track("als_item_factors.npz"),
            Y=Y,
            YtY_reg=yty_reg,
            alpha=np.float32(alpha),
            reg=np.float32(reg),
        )

    if bpr_scorer is not None and getattr(bpr_scorer, "Q_", None) is not None:
        np.savez(
            _track("bpr_item_factors.npz"),
            Q=np.asarray(bpr_scorer.Q_, dtype=np.float32),
            b_i=np.asarray(bpr_scorer.b_i_, dtype=np.float32),
            reg=np.float32(getattr(bpr_scorer, "reg", 0.001)),
            lr=np.float32(getattr(bpr_scorer, "lr", 0.01)),
        )

    # 4. EASE & sparse neighbor / transition matrices
    if ease_scorer is not None and getattr(ease_scorer, "_B", None) is not None:
        np.savez(
            _track("ease_item_matrix.npz"),
            top_items=np.asarray(ease_scorer._top_items, dtype=np.int32),
            B=np.asarray(ease_scorer._B, dtype=np.float32),
        )

    if item_knn_scorer is not None and getattr(item_knn_scorer, "_sim_mat", None) is not None:
        sparse.save_npz(_track("item_knn_sim.npz"), item_knn_scorer._sim_mat.tocsr().astype(np.float32))

    if user_knn_scorer is not None and getattr(user_knn_scorer, "_ref_centered", None) is not None:
        ref_c = user_knn_scorer._ref_centered.tocsr().astype(np.float32)
        ref_c.sort_indices()
        sparse.save_npz(_track("user_knn_ref_centered.npz"), ref_c)
        np.savez(
            _track("user_knn_meta.npz"),
            ref_norms=np.asarray(user_knn_scorer._ref_norms, dtype=np.float32),
            k_neighbors=np.int32(user_knn_scorer.k_neighbors),
            shrinkage=np.float32(user_knn_scorer.shrinkage),
            min_overlap=np.int32(user_knn_scorer.min_overlap),
        )

    if graph_scorer is not None and getattr(graph_scorer, "_transition", None) is not None:
        sparse.save_npz(_track("graph_transition.npz"), graph_scorer._transition.tocsr().astype(np.float32))
        np.savez(
            _track("graph_meta.npz"),
            hop_decay=np.float32(graph_scorer.hop_decay),
            max_hops=np.int32(graph_scorer.max_hops),
            hop_weights=np.asarray(graph_scorer._hop_weights, dtype=np.float32),
        )

    # 5. Embeddings & TF-IDF matrices
    if tfidf_matrix is not None:
        sparse.save_npz(_track("tfidf_title_plot.npz"), tfidf_matrix.tocsr().astype(np.float32))
    if tags_matrix is not None:
        sparse.save_npz(_track("train_tags_tfidf.npz"), tags_matrix.tocsr().astype(np.float32))
    if minilm_embeddings is not None:
        np.save(_track("minilm_embeddings.npy"), np.asarray(minilm_embeddings, dtype=np.float32))

    # 6. Exact scorable masks
    np.savez_compressed(_track("scorable_masks.npz"), **{k: np.asarray(v, dtype=bool) for k, v in scorable_masks.items()})

    # 7. Normalizer & LambdaMART model(s)
    normalizer.save(_track("score_normalizer.joblib"))

    primary_uses_demo = _model_uses_demographics(feature_cols)
    primary_model_file = "lambdamart_model.txt"
    booster.save_model(str(_track(primary_model_file)))
    models_meta: dict[str, Any] = {
        "primary": {
            "file": primary_model_file,
            "feature_cols": list(feature_cols),
            "uses_demographics": primary_uses_demo,
            "best_iteration": int(getattr(booster, "best_iteration", 0) or 0),
        }
    }
    if no_demo_booster is not None and no_demo_feature_cols is not None:
        if _model_uses_demographics(no_demo_feature_cols):
            raise ValueError("no_demo_feature_cols must not include demographic columns!")
        nd_file = "lambdamart_model_no_demo.txt"
        no_demo_booster.save_model(str(_track(nd_file)))
        models_meta["no_demographics"] = {
            "file": nd_file,
            "feature_cols": list(no_demo_feature_cols),
            "uses_demographics": False,
            "best_iteration": int(getattr(no_demo_booster, "best_iteration", 0) or 0),
        }

    # 8. Checksums & manifest
    checksums = {rel: _sha256_file(dest / rel) for rel in sorted(files_written)}
    total_bytes = sum((dest / rel).stat().st_size for rel in files_written)
    manifest: dict[str, Any] = {
        "bundle_version": bundle_version,
        "dataset_name": dataset_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_items": n_items,
        "n_users_trained": int(train_stats.n_users),
        "relevant_threshold": float(relevant_threshold),
        "genre_vocab": list(train_stats.genre_vocab),
        "slot_names": list(slot_names),
        "per_scorer_k": int(per_scorer_k),
        "popular_k": int(popular_k),
        "rrf_c": float(rrf_c),
        "has_demographics_model": primary_uses_demo,
        "has_no_demographics_model": (not primary_uses_demo) or ("no_demographics" in models_meta),
        "models": models_meta,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files_sha256": checksums,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest


def load_serving_bundle(
    bundle_dir: str | Path,
    *,
    require_no_demographics: bool = False,
    verify_hashes: bool = False,
) -> ServingBundle:
    """Load a versioned serving bundle and enforce the demographics-unavailable rule."""
    import lightgbm as lgb

    root = Path(bundle_dir)
    manifest_p = root / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Serving bundle manifest not found: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    if verify_hashes:
        for rel, expected in manifest.get("files_sha256", {}).items():
            fp = root / rel
            if not fp.exists():
                raise FileNotFoundError(f"Missing bundle file listed in manifest: {fp}")
            actual = _sha256_file(fp)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for '{rel}': expected {expected}, got {actual}")

    # Select model honoring demographic availability
    models = manifest["models"]
    primary_info = models["primary"]
    chosen = primary_info
    if require_no_demographics and primary_info.get("uses_demographics", False):
        if "no_demographics" not in models:
            raise ValueError(
                "Demographics are unavailable, but this serving bundle only contains a "
                "LambdaMART model trained WITH demographic features (and no fallback model)."
            )
        chosen = models["no_demographics"]

    booster = lgb.Booster(model_file=str(root / chosen["file"]))
    feature_cols = list(chosen["feature_cols"])
    active_uses_demo = bool(chosen.get("uses_demographics", _model_uses_demographics(feature_cols)))
    if require_no_demographics and active_uses_demo:
        raise ValueError("Selected model unexpectedly requires demographic features.")

    # Load movie table + O(1) lookup helpers
    movies_df = pd.read_parquet(root / "movies.parquet").sort_values("movie_idx").reset_index(drop=True)
    n_items = int(manifest["n_items"])
    m_ids = movies_df["movie_id"].to_numpy(dtype=np.int32)
    m_idxs = movies_df["movie_idx"].to_numpy(dtype=np.int32)
    movie_id_to_idx = {int(mid): int(ix) for mid, ix in zip(m_ids.tolist(), m_idxs.tolist())}
    idx_to_movie_id = np.full(n_items, -1, dtype=np.int32)
    idx_to_movie_id[m_idxs] = m_ids

    titles = [""] * n_items
    years = np.full(n_items, np.nan, dtype=np.float32)
    g_strs = [""] * n_items
    g_sets: list[frozenset[str]] = [frozenset()] * n_items
    t_sets: list[frozenset[str]] = [frozenset()] * n_items
    has_ov = np.zeros(n_items, dtype=np.int8)

    for r in movies_df.itertuples(index=False):
        ix = int(r.movie_idx)
        titles[ix] = str(getattr(r, "title", "") or getattr(r, "clean_title", ""))
        yr = getattr(r, "year", np.nan)
        if yr is not None and pd.notna(yr):
            years[ix] = float(yr)
        gs = str(getattr(r, "genres", "") or "")
        g_strs[ix] = gs
        g_sets[ix] = frozenset(
            t.strip() for t in gs.split("|") if t.strip() and t.strip() not in {"(no genres listed)", "unknown"}
        )
        ts = str(getattr(r, "top_tags", "") or "")
        if ts:
            t_sets[ix] = frozenset(t.strip() for t in ts.split("|") if t.strip())
        has_ov[ix] = int(getattr(r, "has_overview", 0) or 0)

    # Item stats
    ist = np.load(root / "item_stats.npz")
    normalizer = ScoreNormalizer.load(root / "score_normalizer.joblib")
    sm_npz = np.load(root / "scorable_masks.npz")
    scorable_masks = {k: sm_npz[k].astype(bool) for k in sm_npz.files}

    bundle = ServingBundle(
        bundle_dir=root,
        manifest=manifest,
        dataset_name=str(manifest["dataset_name"]),
        bundle_version=str(manifest["bundle_version"]),
        n_items=n_items,
        relevant_threshold=float(ist["relevant_threshold"]),
        global_mean_rating=float(ist["global_mean_rating"]),
        ref_train_ts=int(ist["ref_train_ts"]),
        pred_year=int(ist["pred_year"]),
        genre_vocab=tuple(manifest.get("genre_vocab", STANDARD_GENRES)),
        movies=movies_df,
        movie_id_to_idx=movie_id_to_idx,
        idx_to_movie_id=idx_to_movie_id,
        movie_titles=titles,
        movie_years=years,
        movie_genres_str=g_strs,
        movie_genre_sets=g_sets,
        movie_tag_sets=t_sets,
        movie_has_overview=has_ov,
        i_train_pop=ist["i_train_pop"].astype(np.float32),
        i_log_train_pop=ist["i_log_train_pop"].astype(np.float32),
        i_global_pop_scores=(ist["i_global_pop_scores"].astype(np.float32) if "i_global_pop_scores" in ist.files else ist["i_train_pop"].astype(np.float32)),
        i_shrunk_mean=ist["i_shrunk_mean"].astype(np.float32),
        i_release_year=ist["i_release_year"].astype(np.float32),
        i_age_at_pred=ist["i_age_at_pred"].astype(np.float32),
        i_genre_multihot=ist["i_genre_multihot"].astype(np.int8),
        i_genre_count=ist["i_genre_count"].astype(np.int8),
        scorable_masks=scorable_masks,
        booster=booster,
        feature_cols=feature_cols,
        active_model_file=str(chosen["file"]),
        active_model_uses_demographics=active_uses_demo,
        normalizer=normalizer,
        per_scorer_k=int(manifest.get("per_scorer_k", 150)),
        popular_k=int(manifest.get("popular_k", 50)),
        rrf_c=float(manifest.get("rrf_c", 60.0)),
        slot_names=tuple(manifest.get("slot_names", ())),
    )

    # Optional component loads
    als_p = root / "als_item_factors.npz"
    if als_p.exists():
        d = np.load(als_p)
        bundle.als_Y = d["Y"].astype(np.float32)
        bundle.als_YtY_reg = d["YtY_reg"].astype(np.float64)
        bundle.als_alpha = float(d["alpha"])
        bundle.als_reg = float(d["reg"])

    bpr_p = root / "bpr_item_factors.npz"
    if bpr_p.exists():
        d = np.load(bpr_p)
        bundle.bpr_Q = d["Q"].astype(np.float32)
        bundle.bpr_b_i = d["b_i"].astype(np.float32)
        bundle.bpr_reg = float(d["reg"])
        bundle.bpr_lr = float(d["lr"])

    ease_p = root / "ease_item_matrix.npz"
    if ease_p.exists():
        d = np.load(ease_p)
        bundle.ease_top_items = d["top_items"].astype(np.int32)
        bundle.ease_B = d["B"].astype(np.float32)

    ik_p = root / "item_knn_sim.npz"
    if ik_p.exists():
        bundle.item_knn_sim = sparse.load_npz(ik_p).tocsr().astype(np.float32)

    uk_p = root / "user_knn_ref_centered.npz"
    if uk_p.exists():
        ref_c = sparse.load_npz(uk_p).tocsr().astype(np.float32)
        ref_b = ref_c.copy()
        ref_b.data[:] = 1.0
        um = np.load(root / "user_knn_meta.npz")
        bundle.user_knn_ref_centered = ref_c
        bundle.user_knn_ref_binary = ref_b
        bundle.user_knn_ref_norms = um["ref_norms"].astype(np.float32)
        bundle.user_knn_k = int(um["k_neighbors"])
        bundle.user_knn_shrinkage = float(um["shrinkage"])
        bundle.user_knn_min_overlap = int(um["min_overlap"])

    gr_p = root / "graph_transition.npz"
    if gr_p.exists():
        bundle.graph_transition = sparse.load_npz(gr_p).tocsr().astype(np.float32)
        gm = np.load(root / "graph_meta.npz")
        bundle.graph_hop_decay = float(gm["hop_decay"])
        bundle.graph_max_hops = int(gm["max_hops"])
        bundle.graph_hop_weights = gm["hop_weights"].astype(np.float32)

    tf_p = root / "tfidf_title_plot.npz"
    if tf_p.exists():
        bundle.tfidf_matrix = sparse.load_npz(tf_p).tocsr().astype(np.float32)

    tg_p = root / "train_tags_tfidf.npz"
    if tg_p.exists():
        bundle.tags_matrix = sparse.load_npz(tg_p).tocsr().astype(np.float32)

    emb_p = root / "minilm_embeddings.npy"
    if emb_p.exists():
        emb = np.load(emb_p).astype(np.float32)
        bundle.minilm_embeddings = emb
        bundle.minilm_valid_mask = np.linalg.norm(emb, axis=1) > 1e-8

    return bundle
