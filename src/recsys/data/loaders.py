"""Unified dataset loader for ML-100K, ML-1M, and ML-20M (handles .csv and .zip)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys.config import DatasetConfig
from recsys.data.schema import DatasetBundle

ML100K_GENRES: tuple[str, ...] = (
    "unknown",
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
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def _extract_year(titles: pd.Series) -> pd.Series:
    """Extract trailing 4-digit release year; leaves anomalies as nullable Int32 NA."""
    extracted = titles.astype(str).str.extract(_YEAR_RE)[0]
    return pd.to_numeric(extracted, errors="coerce").astype("Int32")


def _parse_timestamps_to_unix(series: pd.Series) -> np.ndarray:
    """Parse unix integer seconds or ISO datetime strings to int64 unix seconds."""
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=np.int64)
    # Try numeric strings first
    as_num = pd.to_numeric(series, errors="coerce")
    if as_num.notna().all():
        return as_num.to_numpy(dtype=np.int64)
    dt = pd.to_datetime(series, errors="raise")
    # Convert datetime64[ns|us|s] safely to int64 seconds
    return (dt.astype("datetime64[s]").astype(np.int64)).to_numpy()


def _read_table(data_dir: Path, stem: str, **read_csv_kwargs: Any) -> pd.DataFrame:
    """Read ``{stem}.csv`` or ``{stem}.csv.zip`` transparently."""
    csv_path = data_dir / f"{stem}.csv"
    zip_path = data_dir / f"{stem}.csv.zip"
    if csv_path.exists():
        return pd.read_csv(csv_path, **read_csv_kwargs)
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [
                n for n in zf.namelist()
                if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
            ]
            if not csv_names:
                raise FileNotFoundError(f"No CSV file inside archive: {zip_path}")
            with zf.open(csv_names[0], "r") as fh:
                return pd.read_csv(fh, **read_csv_kwargs)
    raise FileNotFoundError(f"Expected {csv_path} or {zip_path}")


def _table_exists(data_dir: Path, stem: str) -> bool:
    return (data_dir / f"{stem}.csv").exists() or (data_dir / f"{stem}.csv.zip").exists()


def _dedupe_interactions(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    dup_mask = df.duplicated(subset=["user_id", "item_id"], keep=False)
    if not dup_mask.any():
        return df
    if strategy == "error":
        n_dups = int(df.duplicated(subset=["user_id", "item_id"]).sum())
        raise ValueError(f"Found {n_dups} duplicate (user_id, item_id) pairs.")
    return (
        df.sort_values(["user_id", "item_id", "timestamp"], kind="mergesort")
        .drop_duplicates(subset=["user_id", "item_id"], keep="last")
        .reset_index(drop=True)
    )


def _finalize_bundle(
    *,
    name: str,
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    dedupe_strategy: str,
    min_user_interactions: int,
    tags: pd.DataFrame | None = None,
    genome_scores: pd.DataFrame | None = None,
    genome_tags: pd.DataFrame | None = None,
    links: pd.DataFrame | None = None,
) -> DatasetBundle:
    """Validate observed ratings, filter tiny users, and assign contiguous indices."""
    if interactions["rating"].isna().any():
        raise ValueError("Rule 4 violation: raw ratings contain missing/NaN values.")

    interactions = _dedupe_interactions(interactions, dedupe_strategy)

    if min_user_interactions > 1:
        counts = interactions["user_id"].value_counts()
        keep_users = counts[counts >= min_user_interactions].index
        interactions = interactions[interactions["user_id"].isin(keep_users)].reset_index(drop=True)

    # Canonical contiguous IDs (items ordered by item_id, users by user_id)
    items = items.sort_values("item_id").drop_duplicates(subset=["item_id"]).reset_index(drop=True)
    unique_users = np.sort(interactions["user_id"].unique())
    unique_items = items["item_id"].to_numpy(dtype=np.int64)

    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
    item_id_to_idx = {int(iid): idx for idx, iid in enumerate(unique_items)}

    # Drop any interaction referencing an item absent from the catalog
    in_catalog = interactions["item_id"].isin(item_id_to_idx)
    if not in_catalog.all():
        interactions = interactions[in_catalog].reset_index(drop=True)

    interactions["user_idx"] = interactions["user_id"].map(user_id_to_idx).astype(np.int32)
    interactions["item_idx"] = interactions["item_id"].map(item_id_to_idx).astype(np.int32)
    interactions["rating"] = interactions["rating"].astype(np.float32)
    interactions["timestamp"] = interactions["timestamp"].astype(np.int64)

    items["item_idx"] = items["item_id"].map(item_id_to_idx).astype(np.int32)
    items["year"] = _extract_year(items["title"])

    if tags is not None:
        tags = tags[
            tags["user_id"].isin(user_id_to_idx) & tags["item_id"].isin(item_id_to_idx)
        ].copy()
        tags["user_idx"] = tags["user_id"].map(user_id_to_idx).astype(np.int32)
        tags["item_idx"] = tags["item_id"].map(item_id_to_idx).astype(np.int32)
        tags["tag"] = tags["tag"].astype(str)
        tags = tags[tags["tag"].str.strip() != ""].reset_index(drop=True)

    if genome_scores is not None:
        genome_scores = genome_scores[genome_scores["item_id"].isin(item_id_to_idx)].copy()
        genome_scores["item_idx"] = genome_scores["item_id"].map(item_id_to_idx).astype(np.int32)
        genome_scores["tag_id"] = genome_scores["tag_id"].astype(np.int32)
        genome_scores["relevance"] = genome_scores["relevance"].astype(np.float32)
        genome_scores = genome_scores[["item_idx", "tag_id", "relevance"]].reset_index(drop=True)

    if links is not None:
        links = links[links["item_id"].isin(item_id_to_idx)].copy()
        links["item_idx"] = links["item_id"].map(item_id_to_idx).astype(np.int32)
        links = links[["item_id", "item_idx", "imdb_id", "tmdb_id"]].reset_index(drop=True)

    return DatasetBundle(
        name=name,
        interactions=interactions[["user_id", "item_id", "rating", "timestamp", "user_idx", "item_idx"]],
        items=items[["item_id", "item_idx", "title", "genres", "year"]],
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
        tags=tags,
        genome_scores=genome_scores,
        genome_tags=genome_tags,
        links=links,
        metadata={
            "n_users": len(user_id_to_idx),
            "n_items": len(item_id_to_idx),
            "n_interactions": int(len(interactions)),
            "has_tags": tags is not None,
            "has_genome": genome_scores is not None,
            "has_links": links is not None,
        },
    )


def _load_ml100k(config: DatasetConfig) -> DatasetBundle:
    d = config.data_dir
    interactions = pd.read_csv(
        d / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": np.int64, "item_id": np.int64, "rating": np.float32, "timestamp": np.int64},
    )
    item_cols = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        *ML100K_GENRES,
    ]
    raw_items = pd.read_csv(d / "u.item", sep="|", names=item_cols, encoding="latin-1")
    genre_matrix = raw_items[list(ML100K_GENRES)].to_numpy(dtype=np.int8)
    genre_strings: list[str] = []
    for row in genre_matrix:
        gs = [g for flag, g in zip(row, ML100K_GENRES, strict=True) if flag == 1 and g != "unknown"]
        genre_strings.append("|".join(gs) if gs else "(no genres listed)")
    items = pd.DataFrame({
        "item_id": raw_items["item_id"].astype(np.int64),
        "title": raw_items["title"].astype(str),
        "genres": genre_strings,
    })
    return _finalize_bundle(
        name=config.name,
        interactions=interactions,
        items=items,
        dedupe_strategy=config.dedupe_strategy,
        min_user_interactions=config.min_user_interactions,
    )


def _load_ml1m(config: DatasetConfig) -> DatasetBundle:
    d = config.data_dir
    interactions = pd.read_csv(
        d / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": np.int64, "item_id": np.int64, "rating": np.float32, "timestamp": np.int64},
    )
    raw_items = pd.read_csv(
        d / "movies.dat",
        sep="::",
        engine="python",
        names=["item_id", "title", "genres"],
        encoding="latin-1",
    )
    items = pd.DataFrame({
        "item_id": raw_items["item_id"].astype(np.int64),
        "title": raw_items["title"].astype(str),
        "genres": raw_items["genres"].fillna("(no genres listed)").astype(str),
    })
    return _finalize_bundle(
        name=config.name,
        interactions=interactions,
        items=items,
        dedupe_strategy=config.dedupe_strategy,
        min_user_interactions=config.min_user_interactions,
    )


def _load_ml20m(config: DatasetConfig) -> DatasetBundle:
    d = config.data_dir
    raw_ratings = _read_table(
        d,
        "rating",
        dtype={"userId": np.int64, "movieId": np.int64, "rating": np.float32, "timestamp": str},
    )
    interactions = pd.DataFrame({
        "user_id": raw_ratings["userId"].to_numpy(dtype=np.int64),
        "item_id": raw_ratings["movieId"].to_numpy(dtype=np.int64),
        "rating": raw_ratings["rating"].to_numpy(dtype=np.float32),
        "timestamp": _parse_timestamps_to_unix(raw_ratings["timestamp"]),
    })

    raw_items = _read_table(
        d,
        "movie",
        dtype={"movieId": np.int64, "title": str, "genres": str},
    )
    items = pd.DataFrame({
        "item_id": raw_items["movieId"].astype(np.int64),
        "title": raw_items["title"].fillna("").astype(str),
        "genres": raw_items["genres"].fillna("(no genres listed)").astype(str),
    })

    tags: pd.DataFrame | None = None
    if config.has_tags and _table_exists(d, "tag"):
        # keep_default_na=False prevents dropping literal tags like "na"
        raw_tags = _read_table(
            d,
            "tag",
            dtype={"userId": np.int64, "movieId": np.int64, "tag": str, "timestamp": str},
            keep_default_na=False,
        )
        tags = pd.DataFrame({
            "user_id": raw_tags["userId"].to_numpy(dtype=np.int64),
            "item_id": raw_tags["movieId"].to_numpy(dtype=np.int64),
            "tag": raw_tags["tag"].astype(str),
            "timestamp": _parse_timestamps_to_unix(raw_tags["timestamp"]),
        })

    genome_scores: pd.DataFrame | None = None
    genome_tags: pd.DataFrame | None = None
    if config.has_genome and _table_exists(d, "genome_scores") and _table_exists(d, "genome_tags"):
        raw_gs = _read_table(
            d,
            "genome_scores",
            dtype={"movieId": np.int64, "tagId": np.int32, "relevance": np.float32},
        )
        genome_scores = raw_gs.rename(columns={"movieId": "item_id", "tagId": "tag_id"})
        raw_gt = _read_table(
            d,
            "genome_tags",
            dtype={"tagId": np.int32, "tag": str},
            keep_default_na=False,
        )
        genome_tags = raw_gt.rename(columns={"tagId": "tag_id"})[["tag_id", "tag"]]

    links: pd.DataFrame | None = None
    if config.has_links and _table_exists(d, "link"):
        raw_links = _read_table(d, "link", dtype=str, keep_default_na=False)
        tmdb_col = "tmdbId" if "tmdbId" in raw_links.columns else ("tmbdId" if "tmbdId" in raw_links.columns else None)
        if tmdb_col is None:
            raise ValueError(f"Missing tmdbId (or tmbdId) column in link table: {list(raw_links.columns)}")
        imdb_padded = raw_links["imdbId"].str.strip().apply(
            lambda s: f"tt{s.zfill(7)}" if s.isdigit() and len(s) < 7 else (f"tt{s}" if s.isdigit() else None)
        )
        tmdb_num = pd.to_numeric(raw_links[tmdb_col].str.strip(), errors="coerce").astype("Int32")
        links = pd.DataFrame({
            "item_id": raw_links["movieId"].astype(np.int64),
            "imdb_id": imdb_padded,
            "tmdb_id": tmdb_num,
        })

    return _finalize_bundle(
        name=config.name,
        interactions=interactions,
        items=items,
        dedupe_strategy=config.dedupe_strategy,
        min_user_interactions=config.min_user_interactions,
        tags=tags,
        genome_scores=genome_scores,
        genome_tags=genome_tags,
        links=links,
    )


def load_dataset(config: DatasetConfig) -> DatasetBundle:
    """Load ML-100K, ML-1M, or ML-20M through a single config-driven interface."""
    if config.format == "ml-100k":
        return _load_ml100k(config)
    if config.format == "ml-1m":
        return _load_ml1m(config)
    if config.format == "ml-20m":
        return _load_ml20m(config)
    raise ValueError(f"Unsupported dataset format: {config.format}")


class DatasetLoader:
    """Config-driven loader returning a normalized :class:`DatasetBundle`.

    Wraps dataset-specific adapters (ML-100K, ML-1M, ML-20M) behind one class
    so pipeline stages stay independent of raw file formats.
    """

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

    def load(self) -> DatasetBundle:
        """Read, normalize, and return the configured dataset bundle."""
        return load_dataset(self.config)
