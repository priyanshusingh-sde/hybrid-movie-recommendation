"""Repeatable, deterministic, leak-free cleaning step (NO means, popularity, or scalers).

Reads interim Parquet tables written by ``adapter.py`` and writes cleaned
Parquet tables, contiguous ID mappings, genre multi-hot CSR matrix, and
observed-only sparse user-item CSR matrix to ``data/processed/{dataset}/``.
Every rule logs rows before/after and reason to ``reports/cleaning_log.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

from recsys.config import CleaningConfig, DatasetConfig
from recsys.logger import get_logger

logger = get_logger("recsys.data.cleaning")

# Regex patterns for title cleaning
_TRAILING_YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*[\")]?\s*$")
_TRAILING_EXTRA_PAREN_YEAR_RE = re.compile(r"\s*\((\d{4})\)\)\s*$")
_TRAILING_ARTICLE_RE = re.compile(r"^(.*?),\s*(The|A|An)(\s*:.*)?$", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[!?.,;:]+$")

# Obvious spelling & punctuation variants (grounded in ML-20M genome/tag EDA)
TAG_VARIANT_MAP: dict[str, str] = {
    "sci fi": "sci-fi",
    "scifi": "sci-fi",
    "sci_fi": "sci-fi",
    "science fiction": "sci-fi",
    "super hero": "superhero",
    "super-hero": "superhero",
    "post apocalyptic": "post-apocalyptic",
    "postapocalyptic": "post-apocalyptic",
    "non linear": "nonlinear",
    "non-linear": "nonlinear",
    "stop motion": "stop-motion",
    "stopmotion": "stop-motion",
    "coming of age": "coming-of-age",
    "father son relationship": "father-son relationship",
    "videogame": "video game",
    "video-game": "video game",
    "distopia": "dystopia",
    "dystopic": "dystopia",
    "hillarious": "hilarious",
    "francis ford copolla": "francis ford coppola",
    "imdb top 250": "imdb top 250",
    "based on book": "based on a book",
    "black & white": "black and white",
    "b&w": "black and white",
    "rom com": "rom-com",
    "romcom": "rom-com",
    "world war ii": "wwii",
    "world war 2": "wwii",
    "ww2": "wwii",
}


@dataclass
class CleaningLogEntry:
    """Single row recorded in ``reports/cleaning_log.csv``."""

    dataset: str
    table: str
    rule: str
    rows_before: int
    rows_after: int
    rows_dropped: int
    reason: str


def _log_rule(
    log_rows: list[CleaningLogEntry],
    dataset: str,
    table: str,
    rule: str,
    before: int,
    after: int,
    reason: str,
) -> None:
    log_rows.append(
        CleaningLogEntry(
            dataset=dataset,
            table=table,
            rule=rule,
            rows_before=int(before),
            rows_after=int(after),
            rows_dropped=int(before - after),
            reason=reason,
        )
    )


def _sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def clean_title_and_year(raw_title: str) -> tuple[str, int | None]:
    """Split release year, normalize whitespace, and move trailing English article."""
    s = str(raw_title) if raw_title is not None else ""
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if not s:
        return "", None

    year: int | None = None
    # Strip trailing year (also handles occasional stray closing paren/quote)
    m = _TRAILING_EXTRA_PAREN_YEAR_RE.search(s)
    if m:
        year = int(m.group(1))
        s = s[: m.start()].strip()
    else:
        m = _TRAILING_YEAR_RE.search(s)
        if m:
            candidate = int(m.group(1))
            if 1850 <= candidate <= 2100:
                year = candidate
                s = s[: m.start()].strip()

    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    # Move trailing article ("Matrix, The" -> "The Matrix")
    am = _TRAILING_ARTICLE_RE.match(s)
    if am:
        base = am.group(1).strip()
        article = am.group(2)
        suffix = am.group(3) or ""
        if base:
            # Preserve article capitalization nicely ("The", "A", "An")
            art_fmt = article[0].upper() + article[1:].lower()
            s = f"{art_fmt} {base}{suffix}"

    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s, year


def normalize_tag_text(raw_tag: str) -> str:
    """Lowercase, trim, collapse spaces, strip trailing punctuation, merge variants."""
    if raw_tag is None:
        return ""
    s = _MULTI_SPACE_RE.sub(" ", str(raw_tag).strip().lower())
    if not s:
        return ""
    s = _TRAILING_PUNCT_RE.sub("", s).strip()
    s = _MULTI_SPACE_RE.sub(" ", s)
    if s in TAG_VARIANT_MAP:
        return TAG_VARIANT_MAP[s]
    # Also try hyphen-normalized lookup
    no_hyph = _MULTI_SPACE_RE.sub(" ", s.replace("-", " ").replace("_", " ")).strip()
    if no_hyph in TAG_VARIANT_MAP:
        return TAG_VARIANT_MAP[no_hyph]
    return s


def _detect_burst_users(
    user_ids: np.ndarray,
    ts_ms: np.ndarray,
    threshold: int,
) -> dict[str, Any]:
    """Detect users with >= threshold ratings inside any single UTC 1-hour bucket."""
    if len(user_ids) == 0:
        return {"threshold_per_hour": threshold, "n_burst_users": 0, "burst_user_ids": [], "top_bursts": []}

    hour_bucket = (ts_ms // 3_600_000).astype(np.int64)
    packed = (user_ids.astype(np.int64) << 32) | (hour_bucket & 0xFFFFFFFF)
    packed.sort()

    # Fast run-length encoding on sorted int64 keys
    changes = np.flatnonzero(packed[1:] != packed[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(packed)]))
    counts = ends - starts

    hot = np.flatnonzero(counts >= threshold)
    if hot.size == 0:
        max_seen = int(counts.max()) if counts.size else 0
        return {
            "threshold_per_hour": threshold,
            "n_burst_users": 0,
            "max_ratings_in_one_hour": max_seen,
            "burst_user_ids": [],
            "top_bursts": [],
        }

    # Aggregate max single-hour count per burst user
    user_max: dict[int, int] = {}
    for idx in hot.tolist():
        uid = int(packed[starts[idx]] >> 32)
        cnt = int(counts[idx])
        if cnt > user_max.get(uid, 0):
            user_max[uid] = cnt

    top_sorted = sorted(user_max.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "threshold_per_hour": threshold,
        "n_burst_users": len(user_max),
        "max_ratings_in_one_hour": int(top_sorted[0][1]),
        "burst_user_ids": sorted(user_max.keys()),
        "top_bursts": [{"user_id": uid, "max_ratings_in_one_hour": cnt} for uid, cnt in top_sorted[:10]],
    }


def _build_genre_multihot(
    genres_col: pd.Series,
    n_movies: int,
) -> tuple[sparse.csr_matrix, list[str]]:
    vocab: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []

    raw_lists: list[list[str]] = []
    for g_str in genres_col.tolist():
        if not g_str or str(g_str).strip() in {"", "(no genres listed)"}:
            toks = ["unknown"]
        else:
            toks = [t.strip() for t in str(g_str).split("|") if t.strip()]
            toks = ["unknown" if t == "(no genres listed)" else t for t in toks] or ["unknown"]
        raw_lists.append(toks)
        for t in toks:
            vocab[t] = 0

    sorted_vocab = sorted(vocab.keys())
    tok_to_col = {t: i for i, t in enumerate(sorted_vocab)}
    for movie_idx, toks in enumerate(raw_lists):
        for t in sorted(set(toks)):
            rows.append(movie_idx)
            cols.append(tok_to_col[t])

    vals = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_movies, len(sorted_vocab)), dtype=np.float32)
    return mat, sorted_vocab


def clean_dataset(
    dataset_cfg: DatasetConfig,
    cleaning_cfg: CleaningConfig,
    *,
    interim_dir: Path | None = None,
    processed_dir: Path | None = None,
    log_csv_path: Path | None = Path("reports/cleaning_log.csv"),
    summary_json_path: Path | None = Path("reports/cleaning_summary.json"),
    hashes_json_path: Path | None = Path("reports/cleaning_hashes.json"),
) -> dict[str, Any]:
    """Run deterministic, leak-free cleaning on interim Parquet tables."""
    t0 = time.perf_counter()
    in_dir = interim_dir or (Path("data/interim") / dataset_cfg.name)
    out_dir = processed_dir or (Path("data/processed") / dataset_cfg.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_rows: list[CleaningLogEntry] = []
    summary: dict[str, Any] = {
        "dataset": dataset_cfg.name,
        "format": dataset_cfg.format,
        "filter_burst_users": cleaning_cfg.filter_burst_users,
        "burst_threshold_per_hour": cleaning_cfg.burst_ratings_per_hour_threshold,
    }
    ds = dataset_cfg.name

    # --- 1. MOVIES (never drop for missing text!) ---
    movies_raw = pq.read_table(in_dir / "movies.parquet").to_pandas()
    movies_raw["movie_id"] = movies_raw["movie_id"].astype(np.int32)
    n_m0 = len(movies_raw)
    _log_rule(log_rows, ds, "movies", "load", n_m0, n_m0, "loaded interim movies")

    movies = movies_raw.drop_duplicates(subset=["movie_id"], keep="first").sort_values("movie_id", kind="mergesort").reset_index(drop=True)
    _log_rule(log_rows, ds, "movies", "dedupe_movie_id", n_m0, len(movies), "keep first row per movie_id")

    cleaned_titles: list[str] = []
    extracted_years: list[int | None] = []
    for raw_t, existing_y in zip(movies["title"].fillna("").tolist(), movies["year"].tolist(), strict=True):
        ct, cy = clean_title_and_year(raw_t)
        cleaned_titles.append(ct)
        if cy is not None:
            extracted_years.append(cy)
        elif pd.notna(existing_y):
            extracted_years.append(int(existing_y))
        else:
            extracted_years.append(None)

    movies["title_raw"] = movies["title"].fillna("").astype(str)
    movies["clean_title"] = cleaned_titles
    movies["year"] = pd.array(extracted_years, dtype="Int32")
    movies["is_missing_year"] = movies["year"].isna()
    movies["genres"] = movies["genres"].fillna("unknown").astype(str).replace({"": "unknown", "(no genres listed)": "unknown"})
    movies["genres"] = movies["genres"].str.replace("(no genres listed)", "unknown", regex=False)

    # Flag duplicate titles (normalized lowercase clean_title + year)
    title_year_key = movies["clean_title"].str.lower() + "||" + movies["year"].astype(str)
    movies["is_duplicate_title"] = title_year_key.duplicated(keep=False)

    n_dup_title_rows = int(movies["is_duplicate_title"].sum())
    n_missing_year = int(movies["is_missing_year"].sum())
    _log_rule(log_rows, ds, "movies", "normalize_title_and_year", len(movies), len(movies), f"never dropped; missing_year={n_missing_year}, duplicate_title_rows={n_dup_title_rows}")

    valid_movie_ids = set(movies["movie_id"].to_numpy(dtype=np.int32).tolist())
    movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(movies["movie_id"].to_numpy(dtype=np.int32).tolist())}
    movies["movie_idx"] = np.arange(len(movies), dtype=np.int32)

    # --- 2. RATINGS ---
    ratings = pq.read_table(in_dir / "ratings.parquet").to_pandas()
    n_r0 = len(ratings)
    _log_rule(log_rows, ds, "ratings", "load", n_r0, n_r0, "loaded interim ratings")

    # Drop nulls
    b = len(ratings)
    ratings = ratings.dropna(subset=["user_id", "movie_id", "rating", "timestamp"])
    _log_rule(log_rows, ds, "ratings", "drop_nulls", b, len(ratings), "drop rows with null key/rating/timestamp")

    ratings["user_id"] = ratings["user_id"].astype(np.int32)
    ratings["movie_id"] = ratings["movie_id"].astype(np.int32)
    ratings["rating"] = ratings["rating"].astype(np.float32)

    # Rating domain & step check
    b = len(ratings)
    r_vals = ratings["rating"].to_numpy(dtype=np.float32)
    if dataset_cfg.format == "ml-20m":
        valid_mask = (r_vals >= 0.5) & (r_vals <= 5.0) & (np.abs(r_vals * 2.0 - np.round(r_vals * 2.0)) <= 1e-4)
        reason_dom = "keep 0.5..5.0 in 0.5 half-star steps (ML-20M)"
    else:
        valid_mask = (r_vals >= 1.0) & (r_vals <= 5.0) & (np.abs(r_vals - np.round(r_vals)) <= 1e-4)
        reason_dom = "keep 1..5 integer steps (ML-100K/ML-1M)"
    if not valid_mask.all():
        ratings = ratings.loc[valid_mask]
    _log_rule(log_rows, ds, "ratings", "filter_valid_rating_range", b, len(ratings), reason_dom)

    # Drop orphan movie_ids
    b = len(ratings)
    in_catalog = ratings["movie_id"].isin(valid_movie_ids)
    if not in_catalog.all():
        ratings = ratings.loc[in_catalog]
    _log_rule(log_rows, ds, "ratings", "drop_orphan_movie_ids", b, len(ratings), "drop movie_id not present in movies catalog")

    # Deduplicate (user_id, movie_id): keep latest timestamp, tie-break deterministically by movie_id
    b = len(ratings)
    keep_mode = "last" if cleaning_cfg.dedupe_ratings_keep == "last" else "first"
    ratings = ratings.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    ).drop_duplicates(subset=["user_id", "movie_id"], keep=keep_mode).reset_index(drop=True)
    _log_rule(log_rows, ds, "ratings", "dedupe_user_movie", b, len(ratings), f"keep {keep_mode} timestamp; tie-break by movie_id")

    # Detect (and report, NEVER silently remove) heavy/burst users
    ts_ms = ratings["timestamp"].astype("datetime64[ms, UTC]").astype("int64").to_numpy()
    burst_info = _detect_burst_users(
        ratings["user_id"].to_numpy(dtype=np.int32),
        ts_ms,
        cleaning_cfg.burst_ratings_per_hour_threshold,
    )
    summary["burst_users"] = burst_info
    b = len(ratings)
    if cleaning_cfg.filter_burst_users and burst_info["burst_user_ids"]:
        bad_u = set(burst_info["burst_user_ids"])
        ratings = ratings.loc[~ratings["user_id"].isin(bad_u)].reset_index(drop=True)
        _log_rule(
            log_rows,
            ds,
            "ratings",
            "filter_burst_users",
            b,
            len(ratings),
            f"config flag ON: removed {len(bad_u)} users with >= {cleaning_cfg.burst_ratings_per_hour_threshold} ratings/hour",
        )
    else:
        _log_rule(
            log_rows,
            ds,
            "ratings",
            "report_burst_users",
            b,
            len(ratings),
            f"flag OFF (reported only): {burst_info['n_burst_users']} users with >= {cleaning_cfg.burst_ratings_per_hour_threshold} ratings/hour (max={burst_info.get('max_ratings_in_one_hour', 0)})",
        )

    # Flag movies with no ratings (structural flag only — NOT popularity!)
    rated_movie_ids = set(ratings["movie_id"].unique().tolist())
    movies["has_ratings"] = movies["movie_id"].isin(rated_movie_ids)
    n_unrated = int((~movies["has_ratings"]).sum())
    _log_rule(log_rows, ds, "movies", "flag_unrated_movies", len(movies), len(movies), f"flagged {n_unrated} movies with zero ratings (kept)")

    # Contiguous user index mapping (deterministic sorted by user_id)
    unique_users = np.sort(ratings["user_id"].unique().astype(np.int32))
    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users.tolist())}
    user_map_df = pd.DataFrame({
        "user_id": unique_users,
        "user_idx": np.arange(len(unique_users), dtype=np.int32),
    })
    movie_map_df = pd.DataFrame({
        "movie_id": movies["movie_id"].to_numpy(dtype=np.int32),
        "movie_idx": movies["movie_idx"].to_numpy(dtype=np.int32),
    })

    ratings["user_idx"] = ratings["user_id"].map(user_id_to_idx).astype(np.int32)
    ratings["movie_idx"] = ratings["movie_id"].map(movie_id_to_idx).astype(np.int32)
    # Final canonical sort for exact rerun determinism
    ratings = ratings[["user_id", "user_idx", "movie_id", "movie_idx", "rating", "timestamp"]].sort_values(
        ["user_idx", "timestamp", "movie_idx"], kind="mergesort"
    ).reset_index(drop=True)

    # --- 3. TAGS ---
    tags_out: pd.DataFrame | None = None
    tags_path = in_dir / "tags.parquet"
    if dataset_cfg.has_tags and tags_path.exists():
        tags = pq.read_table(tags_path).to_pandas()
        n_t0 = len(tags)
        _log_rule(log_rows, ds, "tags", "load", n_t0, n_t0, "loaded interim tags")

        b = len(tags)
        tags = tags.dropna(subset=["user_id", "movie_id", "tag", "timestamp"])
        tags["tag"] = tags["tag"].astype(str).map(normalize_tag_text)
        tags = tags.loc[tags["tag"] != ""].reset_index(drop=True)
        _log_rule(log_rows, ds, "tags", "clean_and_normalize_tags", b, len(tags), "drop empty; lowercase, trim, strip trailing punctuation, merge spelling/punctuation variants")

        b = len(tags)
        tags["user_id"] = tags["user_id"].astype(np.int32)
        tags["movie_id"] = tags["movie_id"].astype(np.int32)
        tags = tags.loc[tags["movie_id"].isin(valid_movie_ids) & tags["user_id"].isin(user_id_to_idx)].reset_index(drop=True)
        _log_rule(log_rows, ds, "tags", "drop_orphan_tag_ids", b, len(tags), "drop tags referencing missing movie_id or filtered user_id")

        b = len(tags)
        t_keep = "last" if cleaning_cfg.dedupe_tags_keep == "last" else "first"
        tags = tags.sort_values(
            ["user_id", "movie_id", "tag", "timestamp"], kind="mergesort"
        ).drop_duplicates(subset=["user_id", "movie_id", "tag"], keep=t_keep).reset_index(drop=True)
        _log_rule(log_rows, ds, "tags", "dedupe_user_movie_tag", b, len(tags), f"remove repeated (user, movie, tag), keep {t_keep} timestamp")

        tags["user_idx"] = tags["user_id"].map(user_id_to_idx).astype(np.int32)
        tags["movie_idx"] = tags["movie_id"].map(movie_id_to_idx).astype(np.int32)
        tags_out = tags[["user_id", "user_idx", "movie_id", "movie_idx", "tag", "timestamp"]].sort_values(
            ["user_idx", "movie_idx", "tag", "timestamp"], kind="mergesort"
        ).reset_index(drop=True)
        summary["tags"] = {"rows_after": len(tags_out), "unique_normalized_tags": int(tags_out["tag"].nunique())}

    # --- 4. LINKS ---
    links_out: pd.DataFrame | None = None
    links_path = in_dir / "links.parquet"
    if dataset_cfg.has_links and links_path.exists():
        links = pq.read_table(links_path).to_pandas()
        n_l0 = len(links)
        _log_rule(log_rows, ds, "links", "load", n_l0, n_l0, "loaded interim links")

        links["movie_id"] = links["movie_id"].astype(np.int32)
        links["is_missing_imdb_id"] = links["imdb_id"].isna() | (links["imdb_id"].astype(str).str.strip() == "")
        links["is_missing_tmdb_id"] = links["tmdb_id"].isna()

        non_miss_imdb = ~links["is_missing_imdb_id"]
        links["is_dup_imdb_id"] = False
        if non_miss_imdb.any():
            links.loc[non_miss_imdb, "is_dup_imdb_id"] = links.loc[non_miss_imdb, "imdb_id"].duplicated(keep=False)

        non_miss_tmdb = ~links["is_missing_tmdb_id"]
        links["is_dup_tmdb_id"] = False
        if non_miss_tmdb.any():
            links.loc[non_miss_tmdb, "is_dup_tmdb_id"] = links.loc[non_miss_tmdb, "tmdb_id"].duplicated(keep=False)

        links["movie_idx"] = links["movie_id"].map(movie_id_to_idx).astype("Int32")
        links_out = links.sort_values("movie_id", kind="mergesort").reset_index(drop=True)
        _log_rule(
            log_rows,
            ds,
            "links",
            "flag_missing_or_duplicate_ids",
            len(links_out),
            len(links_out),
            (
                f"missing_imdb={int(links_out['is_missing_imdb_id'].sum())}, "
                f"missing_tmdb={int(links_out['is_missing_tmdb_id'].sum())}, "
                f"dup_imdb_rows={int(links_out['is_dup_imdb_id'].sum())}, "
                f"dup_tmdb_rows={int(links_out['is_dup_tmdb_id'].sum())}"
            ),
        )
        summary["links"] = {
            "missing_imdb_id": int(links_out["is_missing_imdb_id"].sum()),
            "missing_tmdb_id": int(links_out["is_missing_tmdb_id"].sum()),
            "dup_imdb_id_rows": int(links_out["is_dup_imdb_id"].sum()),
            "dup_tmdb_id_rows": int(links_out["is_dup_tmdb_id"].sum()),
        }

    # --- 5. GENOME ---
    gs_out: pd.DataFrame | None = None
    gt_out: pd.DataFrame | None = None
    gs_path = in_dir / "genome_scores.parquet"
    gt_path = in_dir / "genome_tags.parquet"
    genome_movie_ids: set[int] = set()
    if dataset_cfg.has_genome and gs_path.exists() and gt_path.exists():
        gt_out = pq.read_table(gt_path).to_pandas().sort_values("tag_id", kind="mergesort").reset_index(drop=True)
        gs = pq.read_table(gs_path).to_pandas()
        n_g0 = len(gs)
        _log_rule(log_rows, ds, "genome_scores", "load", n_g0, n_g0, "loaded interim genome_scores")

        b = len(gs)
        rel = gs["relevance"].to_numpy(dtype=np.float32)
        in_unit = (rel >= 0.0) & (rel <= 1.0) & np.isfinite(rel)
        if not in_unit.all():
            gs = gs.loc[in_unit].reset_index(drop=True)
        _log_rule(log_rows, ds, "genome_scores", "filter_relevance_0_to_1", b, len(gs), "keep finite relevance in [0, 1]")

        b = len(gs)
        gs = gs.loc[gs["movie_id"].isin(valid_movie_ids)].reset_index(drop=True)
        _log_rule(log_rows, ds, "genome_scores", "drop_orphan_movie_ids", b, len(gs), "keep movie_id present in movies catalog")

        gs["movie_idx"] = gs["movie_id"].map(movie_id_to_idx).astype(np.int32)
        gs_out = gs[["movie_id", "movie_idx", "tag_id", "relevance"]].sort_values(
            ["movie_idx", "tag_id"], kind="mergesort"
        ).reset_index(drop=True)
        genome_movie_ids = set(gs_out["movie_id"].unique().tolist())
        summary["genome"] = {
            "rows_after": len(gs_out),
            "movies_with_genome": len(genome_movie_ids),
            "movies_without_genome": len(movies) - len(genome_movie_ids),
            "tag_count": int(len(gt_out)),
        }

    movies["has_genome"] = movies["movie_id"].isin(genome_movie_ids)
    movies_out = movies[[
        "movie_id", "movie_idx", "title_raw", "clean_title", "year",
        "genres", "is_missing_year", "is_duplicate_title", "has_ratings", "has_genome",
    ]].copy()

    # --- 6. Build Genre Multi-Hot & Observed-Only Sparse User-Item Matrix ---
    genre_mat, genre_vocab = _build_genre_multihot(movies_out["genres"], len(movies_out))
    ui_mat = sparse.csr_matrix(
        (
            ratings["rating"].to_numpy(dtype=np.float32),
            (
                ratings["user_idx"].to_numpy(dtype=np.int32),
                ratings["movie_idx"].to_numpy(dtype=np.int32),
            ),
        ),
        shape=(len(user_map_df), len(movie_map_df)),
        dtype=np.float32,
    )
    ui_mat.sum_duplicates()

    # --- 7. Persist outputs deterministically ---
    written_files: dict[str, Path] = {}

    def _save_pq(df: pd.DataFrame, fname: str) -> None:
        p = out_dir / fname
        tbl = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(tbl, p, compression="snappy")
        written_files[fname] = p

    _save_pq(movies_out, "movies.parquet")
    _save_pq(ratings, "ratings.parquet")
    _save_pq(user_map_df, "user_mapping.parquet")
    _save_pq(movie_map_df, "movie_mapping.parquet")
    if tags_out is not None:
        _save_pq(tags_out, "tags.parquet")
    if links_out is not None:
        _save_pq(links_out, "links.parquet")
    if gs_out is not None and gt_out is not None:
        _save_pq(gs_out, "genome_scores.parquet")
        _save_pq(gt_out, "genome_tags.parquet")

    genre_npz = out_dir / "genre_multihot.npz"
    sparse.save_npz(genre_npz, genre_mat, compressed=False)
    written_files["genre_multihot.npz"] = genre_npz

    genre_vocab_path = out_dir / "genre_vocab.json"
    genre_vocab_path.write_text(json.dumps(genre_vocab, indent=2), encoding="utf-8")
    written_files["genre_vocab.json"] = genre_vocab_path

    ui_npz = out_dir / "user_item_matrix.npz"
    sparse.save_npz(ui_npz, ui_mat, compressed=False)
    written_files["user_item_matrix.npz"] = ui_npz

    # Compute deterministic SHA-256 hashes (uncompressed npz avoids gzip mtime nondeterminism!)
    hashes = {name: _sha256_file(path) for name, path in sorted(written_files.items())}

    summary["n_users"] = int(len(user_map_df))
    summary["n_movies"] = int(len(movie_map_df))
    summary["n_ratings"] = int(len(ratings))
    summary["n_unrated_movies"] = n_unrated
    summary["n_duplicate_title_rows"] = n_dup_title_rows
    summary["n_missing_year_movies"] = n_missing_year
    summary["n_genres"] = len(genre_vocab)
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    summary["hashes"] = hashes

    if log_csv_path is not None:
        log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with log_csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "table", "rule", "rows_before", "rows_after", "rows_dropped", "reason"])
            for entry in log_rows:
                w.writerow([
                    entry.dataset,
                    entry.table,
                    entry.rule,
                    entry.rows_before,
                    entry.rows_after,
                    entry.rows_dropped,
                    entry.reason,
                ])

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if hashes_json_path is not None:
        hashes_json_path.parent.mkdir(parents=True, exist_ok=True)
        hashes_json_path.write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    logger.info(
        "Cleaned %s in %.2fs -> %s (%d users, %d movies, %d ratings, %d burst users reported).",
        dataset_cfg.name,
        summary["elapsed_seconds"],
        out_dir,
        summary["n_users"],
        summary["n_movies"],
        summary["n_ratings"],
        burst_info["n_burst_users"],
    )
    return summary


class DataCleaner:
    """Deterministic, leak-free cleaner converting interim Parquet to processed tables.

    Never computes rating means, popularity counts, or scalers — those belong
    strictly after splitting (Rule 1).
    """

    def __init__(self, dataset_cfg: DatasetConfig, cleaning_cfg: CleaningConfig) -> None:
        self.dataset_cfg = dataset_cfg
        self.cleaning_cfg = cleaning_cfg

    def clean(
        self,
        *,
        interim_dir: Path | None = None,
        processed_dir: Path | None = None,
        log_csv_path: Path | None = Path("reports/cleaning_log.csv"),
        summary_json_path: Path | None = Path("reports/cleaning_summary.json"),
        hashes_json_path: Path | None = Path("reports/cleaning_hashes.json"),
    ) -> dict[str, Any]:
        """Run all cleaning rules and return the summary dictionary with output hashes."""
        return clean_dataset(
            self.dataset_cfg,
            self.cleaning_cfg,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            log_csv_path=log_csv_path,
            summary_json_path=summary_json_path,
            hashes_json_path=hashes_json_path,
        )
