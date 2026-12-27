"""Backend service helpers: movie seeding, similar movies, onboarding, trends, model info."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.backend.models import Movie
from app.backend.schemas import MovieCard, SimilarMovieItem, TrendsResponse
from recsys.logger import get_logger
from recsys.serve import ServingBundle

logger = get_logger("app.backend.services")


def split_pipe(val: str | None) -> list[str]:
    if not val:
        return []
    return [t.strip() for t in str(val).split("|") if t.strip() and t.strip() not in {"(no genres listed)", "unknown"}]


def movie_to_card(m: Movie) -> MovieCard:
    return MovieCard(
        movie_id=m.movie_id,
        title=m.title,
        year=m.year,
        genres=split_pipe(m.genres),
        has_overview=bool(m.has_overview),
        train_pop=float(m.train_pop),
        shrunk_mean=float(m.shrunk_mean),
        imdb_id=m.imdb_id,
        tmdb_id=m.tmdb_id,
        top_tags=split_pipe(m.top_tags),
    )


def seed_movies_if_empty(
    db: Session,
    bundle: ServingBundle,
    *,
    overviews_parquet: Path | None = None,
) -> int:
    """Idempotently populate the ``movies`` table from the serving bundle."""
    existing = db.scalar(select(func.count(Movie.movie_id))) or 0
    if existing > 0:
        return int(existing)

    ov_text_map: dict[int, str] = {}
    ov_url_map: dict[int, str] = {}
    if overviews_parquet is not None and overviews_parquet.exists():
        try:
            ov_df = pq.read_table(overviews_parquet, columns=["movie_id", "overview_text", "source_url", "has_overview"]).to_pandas()
            for r in ov_df.itertuples(index=False):
                if bool(getattr(r, "has_overview", False)):
                    mid = int(r.movie_id)
                    ov_text_map[mid] = str(getattr(r, "overview_text", "") or "")
                    url = getattr(r, "source_url", None)
                    if url is not None and pd.notna(url):
                        ov_url_map[mid] = str(url)
        except Exception as exc:  # pragma: no cover - defensive on optional metadata
            logger.warning("Could not read overviews parquet (%s): %s", overviews_parquet, exc)

    rows: list[Movie] = []
    for r in bundle.movies.itertuples(index=False):
        mid = int(r.movie_id)
        yr_raw = getattr(r, "year", None)
        yr = int(yr_raw) if (yr_raw is not None and pd.notna(yr_raw)) else None
        imdb_raw = getattr(r, "imdb_id", None)
        tmdb_raw = getattr(r, "tmdb_id", None)
        src_url = getattr(r, "source_url", None)
        final_url = str(src_url) if (src_url is not None and pd.notna(src_url)) else ov_url_map.get(mid)
        rows.append(
            Movie(
                movie_id=mid,
                movie_idx=int(r.movie_idx),
                title=str(getattr(r, "title", "") or ""),
                clean_title=str(getattr(r, "clean_title", "") or ""),
                year=yr,
                genres=str(getattr(r, "genres", "") or ""),
                has_overview=bool(getattr(r, "has_overview", 0)),
                overview_text=ov_text_map.get(mid),
                source_url=final_url,
                imdb_id=str(imdb_raw) if (imdb_raw is not None and pd.notna(imdb_raw)) else None,
                tmdb_id=str(tmdb_raw) if (tmdb_raw is not None and pd.notna(tmdb_raw)) else None,
                top_tags=str(getattr(r, "top_tags", "") or ""),
                train_pop=float(getattr(r, "train_pop", 0.0) or 0.0),
                shrunk_mean=float(getattr(r, "shrunk_mean", 0.0) or 0.0),
            )
        )

    db.bulk_save_objects(rows)
    db.commit()
    logger.info("Seeded %d movies into database from serving bundle.", len(rows))
    return len(rows)


def compute_similar_movies(
    db: Session,
    bundle: ServingBundle,
    movie_id: int,
    *,
    limit: int = 10,
) -> list[SimilarMovieItem]:
    """Return top-``limit`` content-similar movies (MiniLM embeddings, fallback TF-IDF)."""
    ix = bundle.movie_id_to_idx.get(int(movie_id))
    if ix is None:
        return []

    method = "none"
    sims: np.ndarray | None = None
    if (
        bundle.minilm_embeddings is not None
        and bundle.minilm_valid_mask is not None
        and bool(bundle.minilm_valid_mask[ix])
    ):
        vec = bundle.minilm_embeddings[ix]
        sims = (bundle.minilm_embeddings @ vec).astype(np.float32)
        sims[~bundle.minilm_valid_mask] = -np.inf
        method = "all-MiniLM-L6-v2_cosine"
    elif bundle.tfidf_matrix is not None:
        row = bundle.tfidf_matrix.getrow(ix)
        sims = (bundle.tfidf_matrix @ row.T).toarray().ravel().astype(np.float32)
        method = "tfidf_title_plot_cosine"

    if sims is None:
        return []
    sims[ix] = -np.inf
    k = min(limit, int(np.sum(np.isfinite(sims))))
    if k <= 0:
        return []
    top_ix = np.argpartition(sims, -k)[-k:]
    order = top_ix[np.lexsort((top_ix, -sims[top_ix]))]
    sim_ids = [int(bundle.idx_to_movie_id[int(i)]) for i in order.tolist()]
    movies = db.scalars(select(Movie).where(Movie.movie_id.in_(sim_ids))).all()
    m_map = {m.movie_id: m for m in movies}

    out: list[SimilarMovieItem] = []
    for i_raw in order.tolist():
        mid = int(bundle.idx_to_movie_id[int(i_raw)])
        mv = m_map.get(mid)
        if mv is None:
            continue
        out.append(SimilarMovieItem(movie=movie_to_card(mv), similarity=round(float(sims[int(i_raw)]), 4), method=method))
    return out


def get_onboarding_movies(db: Session, *, count: int = 12) -> list[MovieCard]:
    """Curated diverse starter set across genres (high popularity + distinct picks)."""
    top_pool = db.scalars(select(Movie).order_by(Movie.train_pop.desc(), Movie.shrunk_mean.desc()).limit(250)).all()
    if not top_pool:
        return []
    chosen: list[Movie] = []
    seen_ids: set[int] = set()
    covered_genres: set[str] = set()

    # Pass 1: maximize primary genre diversity across top popular movies
    for mv in top_pool:
        if len(chosen) >= count:
            break
        gs = split_pipe(mv.genres)
        if not gs:
            continue
        if gs[0] not in covered_genres:
            chosen.append(mv)
            seen_ids.add(mv.movie_id)
            covered_genres.add(gs[0])

    # Pass 2: fill remaining slots with popular movies spanning eras
    for mv in top_pool:
        if len(chosen) >= count:
            break
        if mv.movie_id not in seen_ids:
            chosen.append(mv)
            seen_ids.add(mv.movie_id)
    return [movie_to_card(m) for m in chosen]


def load_trends_payload(eda_stats_json: Path, db: Session) -> TrendsResponse:
    """Serve verified descriptive EDA trends from disk (never invented numbers)."""
    if eda_stats_json.exists():
        data = json.loads(eda_stats_json.read_text(encoding="utf-8"))
        return TrendsResponse(
            descriptive_only=True,
            dataset=str(data.get("dataset", "ml-20m")),
            note="Descriptive historical EDA only (computed on full processed dataset; never fed to model selection).",
            overview=data.get("overview", {}),
            rating_distribution=data.get("rating_distribution", {}),
            yearly_ratings=data.get("yearly_ratings", []),
            genre_shrunk_means=data.get("genre_shrunk_means", []),
            top_rising_tags=data.get("top_rising_tags", []),
            top_falling_tags=data.get("top_falling_tags", []),
        )

    # Lightweight DB-only fallback if eda_stats.json isn't present
    total_movies = db.scalar(select(func.count(Movie.movie_id))) or 0
    return TrendsResponse(
        descriptive_only=True,
        dataset="app_catalog",
        note="EDA stats JSON not found; returning catalog summary only.",
        overview={"n_catalog_movies": int(total_movies)},
    )
