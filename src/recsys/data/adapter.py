"""Streaming chunked dataset adapter, validator, and Parquet writer (8 GB RAM safe).

Supports ML-20M, ML-1M, and ML-100K with identical canonical Arrow/Parquet schemas:
  - ratings.parquet:       user_id (int32), movie_id (int32), rating (float32), timestamp (timestamp[s, UTC])
  - movies.parquet:        movie_id (int32), title (string), genres (string), year (int32, nullable)
  - tags.parquet:          user_id (int32), movie_id (int32), tag (string), timestamp (timestamp[s, UTC])
  - links.parquet:         movie_id (int32), imdb_id (string, zero-padded ttXXXXXXX), tmdb_id (int32, nullable)
  - genome_scores.parquet: movie_id (int32), tag_id (int32), relevance (float32)
  - genome_tags.parquet:   tag_id (int32), tag (string)
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from recsys.config import DatasetConfig
from recsys.logger import get_logger

logger = get_logger("recsys.data.adapter")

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
_DEFAULT_CHUNKSIZE = 500_000

# Canonical shared Parquet schemas across ML-100K, ML-1M, and ML-20M
RATINGS_SCHEMA = pa.schema([
    pa.field("user_id", pa.int32(), nullable=False),
    pa.field("movie_id", pa.int32(), nullable=False),
    pa.field("rating", pa.float32(), nullable=False),
    pa.field("timestamp", pa.timestamp("ms", tz="UTC"), nullable=False),
])

MOVIES_SCHEMA = pa.schema([
    pa.field("movie_id", pa.int32(), nullable=False),
    pa.field("title", pa.string(), nullable=False),
    pa.field("genres", pa.string(), nullable=False),
    pa.field("year", pa.int32(), nullable=True),
])

TAGS_SCHEMA = pa.schema([
    pa.field("user_id", pa.int32(), nullable=False),
    pa.field("movie_id", pa.int32(), nullable=False),
    pa.field("tag", pa.string(), nullable=False),
    pa.field("timestamp", pa.timestamp("ms", tz="UTC"), nullable=False),
])

LINKS_SCHEMA = pa.schema([
    pa.field("movie_id", pa.int32(), nullable=False),
    pa.field("imdb_id", pa.string(), nullable=True),
    pa.field("tmdb_id", pa.int32(), nullable=True),
])

GENOME_SCORES_SCHEMA = pa.schema([
    pa.field("movie_id", pa.int32(), nullable=False),
    pa.field("tag_id", pa.int32(), nullable=False),
    pa.field("relevance", pa.float32(), nullable=False),
])

GENOME_TAGS_SCHEMA = pa.schema([
    pa.field("tag_id", pa.int32(), nullable=False),
    pa.field("tag", pa.string(), nullable=False),
])

EXPECTED_SCHEMAS: dict[str, pa.Schema] = {
    "ratings": RATINGS_SCHEMA,
    "movies": MOVIES_SCHEMA,
    "tags": TAGS_SCHEMA,
    "links": LINKS_SCHEMA,
    "genome_scores": GENOME_SCORES_SCHEMA,
    "genome_tags": GENOME_TAGS_SCHEMA,
}

# Published MovieLens 20M reference counts (Harper & Konstan / GroupLens README)
ML20M_PUBLISHED_REFERENCE: dict[str, Any] = {
    "ratings": 20_000_263,
    "tags": 465_564,
    "movies": 27_278,
    "users": 138_493,
    "min_ratings_per_user": 20,
    "date_min": "1995-01-09",
    "date_max": "2015-03-31",
}


@dataclass
class CheckResult:
    """Single validation or reference-comparison check."""

    name: str
    passed: bool
    expected: str
    actual: str
    details: str = ""


@dataclass
class ValidationReport:
    """Structured dataset validation result."""

    dataset_name: str
    dataset_format: str
    output_dir: str
    elapsed_seconds: float
    tables_written: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)


def parse_timestamps_utc(series: pd.Series) -> pd.Series:
    """Parse Unix integer seconds or datetime strings into tz-aware UTC milliseconds.

    Milliseconds match the Parquet TIMESTAMP logical type so schemas round-trip
    exactly without implicit unit promotion.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is None:
            dt = series.dt.tz_localize("UTC")
        else:
            dt = series.dt.tz_convert("UTC")
        return dt.dt.as_unit("ms")

    if pd.api.types.is_numeric_dtype(series):
        dt = pd.to_datetime(series.astype("int64"), unit="s", utc=True, errors="raise")
        return dt.dt.as_unit("ms")

    # String column: try numeric Unix epoch seconds first, else parse datetime strings
    stripped = series.astype(str).str.strip()
    as_num = pd.to_numeric(stripped, errors="coerce")
    if as_num.notna().all():
        dt = pd.to_datetime(as_num.astype("int64"), unit="s", utc=True, errors="raise")
        return dt.dt.as_unit("ms")

    # Fast exact format for standard ML-20M strings; fallback to mixed ISO parsing
    try:
        dt = pd.to_datetime(stripped, format="%Y-%m-%d %H:%M:%S", utc=True, errors="raise")
    except ValueError:
        dt = pd.to_datetime(stripped, utc=True, errors="raise", format="mixed")
    return dt.dt.as_unit("ms")


def format_imdb_id(raw_value: Any) -> str | None:
    """Format an IMDb numeric id keeping zero-padding as ``ttXXXXXXX``."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return None
    s = str(raw_value).strip()
    if not s:
        return None
    if s.lower().startswith("tt"):
        s = s[2:]
    if not s.isdigit():
        return None
    # Standard IMDb IDs are at least 7 digits (8-digit IDs remain intact)
    padded = s.zfill(7) if len(s) < 7 else s
    return f"tt{padded}"


def _extract_year(titles: pd.Series) -> pd.Series:
    extracted = titles.astype(str).str.extract(_YEAR_RE)[0]
    return pd.to_numeric(extracted, errors="coerce").astype("Int32")


def _resolve_csv_source(data_dir: Path, stem: str) -> tuple[Path, bool]:
    csv_path = data_dir / f"{stem}.csv"
    zip_path = data_dir / f"{stem}.csv.zip"
    if csv_path.exists():
        return csv_path, False
    if zip_path.exists():
        return zip_path, True
    raise FileNotFoundError(f"Expected {csv_path} or {zip_path}")


def _source_exists(data_dir: Path, stem: str) -> bool:
    return (data_dir / f"{stem}.csv").exists() or (data_dir / f"{stem}.csv.zip").exists()


def _open_table_handle(data_dir: Path, stem: str) -> tuple[zipfile.ZipFile | None, Any, str]:
    path, is_zip = _resolve_csv_source(data_dir, stem)
    if not is_zip:
        return None, path.open("rb"), path.name
    zf = zipfile.ZipFile(path, "r")
    csv_names = [
        n for n in zf.namelist()
        if n.lower().endswith(".csv") and not n.startswith("__MACOSX")
    ]
    if not csv_names:
        zf.close()
        raise FileNotFoundError(f"No CSV file inside archive: {path}")
    return zf, zf.open(csv_names[0], "r"), f"{path.name}!{csv_names[0]}"


def _check_required_cols(actual: list[str], required: set[str], source: str) -> None:
    missing = required - set(actual)
    if missing:
        raise ValueError(f"Missing required columns in {source}: {sorted(missing)} (found {actual})")


def _pack_pair_keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.int64) << 32) | (b.astype(np.int64) & 0xFFFFFFFF)


def _count_duplicate_keys(key_chunks: list[np.ndarray]) -> int:
    if not key_chunks:
        return 0
    all_keys = np.concatenate(key_chunks)
    all_keys.sort()
    return int(np.sum(all_keys[1:] == all_keys[:-1]))


def _table_meta(parquet_path: Path) -> dict[str, Any]:
    pf = pq.ParquetFile(parquet_path)
    return {
        "path": str(parquet_path),
        "rows": int(pf.metadata.num_rows),
        "size_mb": round(parquet_path.stat().st_size / (1024 * 1024), 2),
        "columns": {f.name: str(f.type) for f in pf.schema_arrow},
    }


def _record_check(
    report: ValidationReport,
    name: str,
    passed: bool,
    expected: str,
    actual: str,
    details: str = "",
) -> None:
    report.checks.append(CheckResult(name=name, passed=passed, expected=expected, actual=actual, details=details))
    if not passed:
        msg = f"{name}: expected {expected}, got {actual}"
        if details:
            msg += f" ({details})"
        report.mismatches.append(msg)


def _validate_parquet_schema(report: ValidationReport, table_name: str, path: Path) -> None:
    expected = EXPECTED_SCHEMAS[table_name]
    actual = pq.read_schema(path)
    ok = (
        actual.names == expected.names
        and all(actual.field(i).type == expected.field(i).type for i in range(len(expected)))
    )
    _record_check(
        report,
        f"schema.{table_name}",
        ok,
        str([(f.name, str(f.type)) for f in expected]),
        str([(f.name, str(f.type)) for f in actual]),
    )


def _ingest_ml20m(
    config: DatasetConfig,
    out_dir: Path,
    report: ValidationReport,
    chunksize: int,
) -> dict[str, Any]:
    data_dir = config.data_dir
    stats: dict[str, Any] = {}

    # 1. Movies (small — read whole)
    zf, fh, src = _open_table_handle(data_dir, "movie")
    try:
        raw_movies = pd.read_csv(fh, dtype={"movieId": np.int32, "title": str, "genres": str})
    finally:
        fh.close()
        if zf is not None:
            zf.close()
    _check_required_cols(list(raw_movies.columns), {"movieId", "title", "genres"}, src)

    movies_df = pd.DataFrame({
        "movie_id": raw_movies["movieId"].astype(np.int32),
        "title": raw_movies["title"].fillna("").astype(str),
        "genres": raw_movies["genres"].fillna("(no genres listed)").astype(str),
        "year": _extract_year(raw_movies["title"].fillna("")),
    })
    movies_table = pa.Table.from_pandas(movies_df, schema=MOVIES_SCHEMA, preserve_index=False)
    movies_path = out_dir / "movies.parquet"
    pq.write_table(movies_table, movies_path, compression="snappy")
    report.tables_written["movies"] = _table_meta(movies_path)
    _validate_parquet_schema(report, "movies", movies_path)

    movie_ids_set = set(movies_df["movie_id"].to_numpy(dtype=np.int32).tolist())
    dup_movie_ids = int(movies_df["movie_id"].duplicated().sum())
    dup_titles = int(movies_df["title"].duplicated().sum())
    missing_years = int(movies_df["year"].isna().sum())
    stats["movies"] = {
        "rows": int(len(movies_df)),
        "unique_movie_ids": len(movie_ids_set),
        "dup_movie_ids": dup_movie_ids,
        "dup_titles": dup_titles,
        "missing_years": missing_years,
    }
    _record_check(report, "keys.movies.unique_movie_id", dup_movie_ids == 0, "0 duplicates", str(dup_movie_ids))

    # 2. Links (accept both tmdbId and tmbdId!)
    if config.has_links and _source_exists(data_dir, "link"):
        zf, fh, src = _open_table_handle(data_dir, "link")
        try:
            raw_links = pd.read_csv(fh, dtype=str, keep_default_na=False)
        finally:
            fh.close()
            if zf is not None:
                zf.close()

        # Accept misspelled 'tmbdId' column transparently
        tmdb_col = "tmdbId" if "tmdbId" in raw_links.columns else ("tmbdId" if "tmbdId" in raw_links.columns else None)
        if tmdb_col is None:
            raise ValueError(f"Missing tmdbId (or tmbdId) column in {src}: {list(raw_links.columns)}")
        _check_required_cols(list(raw_links.columns), {"movieId", "imdbId"}, src)
        if tmdb_col == "tmbdId":
            logger.warning("Accepted misspelled column 'tmbdId' as 'tmdb_id' in %s", src)

        imdb_fmt = [format_imdb_id(v) for v in raw_links["imdbId"].tolist()]
        tmdb_num = pd.to_numeric(raw_links[tmdb_col].str.strip(), errors="coerce").astype("Int32")
        links_df = pd.DataFrame({
            "movie_id": raw_links["movieId"].astype(np.int32),
            "imdb_id": pd.Series(imdb_fmt, dtype="object"),
            "tmdb_id": tmdb_num,
        })
        links_table = pa.Table.from_pandas(links_df, schema=LINKS_SCHEMA, preserve_index=False)
        links_path = out_dir / "links.parquet"
        pq.write_table(links_table, links_path, compression="snappy")
        report.tables_written["links"] = _table_meta(links_path)
        _validate_parquet_schema(report, "links", links_path)

        link_ids = set(links_df["movie_id"].to_numpy(dtype=np.int32).tolist())
        orphan_links = len(link_ids - movie_ids_set)
        missing_imdb = int(links_df["imdb_id"].isna().sum())
        missing_tmdb = int(links_df["tmdb_id"].isna().sum())
        non_empty_tmdb = links_df["tmdb_id"].dropna()
        dup_tmdb = int(non_empty_tmdb.duplicated().sum())
        stats["links"] = {
            "rows": int(len(links_df)),
            "tmdb_source_column": tmdb_col,
            "missing_imdb_id": missing_imdb,
            "missing_tmdb_id": missing_tmdb,
            "dup_tmdb_id": dup_tmdb,
            "orphan_movie_ids": orphan_links,
        }
        _record_check(report, "keys.links.unique_movie_id", int(links_df["movie_id"].duplicated().sum()) == 0, "0 duplicates", str(int(links_df["movie_id"].duplicated().sum())))
        _record_check(report, "fk.links.movie_id_in_movies", orphan_links == 0, "0 orphans", str(orphan_links))
        _record_check(report, "format.links.imdb_id_zero_padded", bool(links_df["imdb_id"].dropna().str.match(r"^tt\d{7,}$").all()), "all ^tt\\d{7,}$", "valid" if bool(links_df["imdb_id"].dropna().str.match(r"^tt\d{7,}$").all()) else "invalid")

    # 3. Ratings (chunked streaming -> ParquetWriter, compact int32/float32 + UTC)
    ratings_path = out_dir / "ratings.parquet"
    zf, fh, src = _open_table_handle(data_dir, "rating")
    r_rows = 0
    r_nulls = 0
    r_out_of_range = 0
    r_invalid_step = 0
    r_orphan_movies = 0
    r_min_ts: pd.Timestamp | None = None
    r_max_ts: pd.Timestamp | None = None
    r_user_counts: Counter[int] = Counter()
    r_movie_ids: set[int] = set()
    r_key_chunks: list[np.ndarray] = []

    writer: pq.ParquetWriter | None = None
    try:
        reader = pd.read_csv(
            fh,
            dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32, "timestamp": str},
            chunksize=chunksize,
        )
        for chunk_idx, chunk in enumerate(reader, start=1):
            if chunk_idx == 1:
                _check_required_cols(list(chunk.columns), {"userId", "movieId", "rating", "timestamp"}, src)
                writer = pq.ParquetWriter(ratings_path, schema=RATINGS_SCHEMA, compression="snappy")

            r_nulls += int(chunk[["userId", "movieId", "rating", "timestamp"]].isna().sum().sum())
            u_arr = chunk["userId"].to_numpy(dtype=np.int32)
            m_arr = chunk["movieId"].to_numpy(dtype=np.int32)
            rat_arr = chunk["rating"].to_numpy(dtype=np.float32)
            ts_utc = parse_timestamps_utc(chunk["timestamp"])

            r_rows += len(chunk)
            r_out_of_range += int(np.sum((rat_arr < 0.5) | (rat_arr > 5.0)))
            r_invalid_step += int(np.sum(np.abs((rat_arr * 2.0) - np.round(rat_arr * 2.0)) > 1e-4))

            uniq_m = np.unique(m_arr).tolist()
            r_movie_ids.update(uniq_m)
            for mid in uniq_m:
                if mid not in movie_ids_set:
                    r_orphan_movies += 1

            uc = pd.Series(u_arr).value_counts()
            for uid, cnt in uc.items():
                r_user_counts[int(uid)] += int(cnt)

            r_key_chunks.append(_pack_pair_keys(u_arr, m_arr))

            cmin, cmax = ts_utc.min(), ts_utc.max()
            if r_min_ts is None or cmin < r_min_ts:
                r_min_ts = cmin
            if r_max_ts is None or cmax > r_max_ts:
                r_max_ts = cmax

            out_df = pd.DataFrame({
                "user_id": u_arr,
                "movie_id": m_arr,
                "rating": rat_arr,
                "timestamp": ts_utc,
            })
            assert writer is not None
            writer.write_table(pa.Table.from_pandas(out_df, schema=RATINGS_SCHEMA, preserve_index=False))
            if chunk_idx % 10 == 0:
                logger.info("Ingested %s rating rows...", f"{r_rows:,}")
    finally:
        if writer is not None:
            writer.close()
        fh.close()
        if zf is not None:
            zf.close()

    r_dups = _count_duplicate_keys(r_key_chunks)
    del r_key_chunks
    rating_users_set = set(r_user_counts.keys())
    min_r_per_user = min(r_user_counts.values()) if r_user_counts else 0
    date_min_str = r_min_ts.strftime("%Y-%m-%d") if r_min_ts is not None else ""
    date_max_str = r_max_ts.strftime("%Y-%m-%d") if r_max_ts is not None else ""

    report.tables_written["ratings"] = _table_meta(ratings_path)
    _validate_parquet_schema(report, "ratings", ratings_path)
    _record_check(report, "nulls.ratings", r_nulls == 0, "0 nulls", str(r_nulls))
    _record_check(report, "range.ratings_0.5_to_5.0", r_out_of_range == 0, "0 out-of-range", str(r_out_of_range))
    _record_check(report, "range.ratings_half_star_step", r_invalid_step == 0, "0 invalid steps", str(r_invalid_step))
    _record_check(report, "keys.ratings.unique_user_movie", r_dups == 0, "0 duplicates", str(r_dups))
    _record_check(report, "fk.ratings.movie_id_in_movies", r_orphan_movies == 0, "0 orphans", str(r_orphan_movies))

    stats["ratings"] = {
        "rows": r_rows,
        "unique_users": len(rating_users_set),
        "unique_movies": len(r_movie_ids),
        "min_ratings_per_user": min_r_per_user,
        "date_min_utc": str(r_min_ts),
        "date_max_utc": str(r_max_ts),
        "nulls": r_nulls,
        "dup_user_movie_pairs": r_dups,
        "orphan_movies": r_orphan_movies,
    }

    # 4. Tags (keep_default_na=False so literal "na" tags are preserved!)
    tag_rows = 0
    empty_tags = 0
    tag_orphan_movies = 0
    tag_orphan_users = 0
    if config.has_tags and _source_exists(data_dir, "tag"):
        tags_path = out_dir / "tags.parquet"
        zf, fh, src = _open_table_handle(data_dir, "tag")
        tag_writer: pq.ParquetWriter | None = None
        try:
            reader = pd.read_csv(
                fh,
                dtype={"userId": np.int32, "movieId": np.int32, "tag": str, "timestamp": str},
                keep_default_na=False,
                chunksize=chunksize,
            )
            for chunk_idx, chunk in enumerate(reader, start=1):
                if chunk_idx == 1:
                    _check_required_cols(list(chunk.columns), {"userId", "movieId", "tag", "timestamp"}, src)
                    tag_writer = pq.ParquetWriter(tags_path, schema=TAGS_SCHEMA, compression="snappy")
                u_arr = chunk["userId"].to_numpy(dtype=np.int32)
                m_arr = chunk["movieId"].to_numpy(dtype=np.int32)
                t_str = chunk["tag"].astype(str)
                ts_utc = parse_timestamps_utc(chunk["timestamp"])

                tag_rows += len(chunk)
                empty_tags += int((t_str.str.strip() == "").sum())
                for mid in np.unique(m_arr).tolist():
                    if mid not in movie_ids_set:
                        tag_orphan_movies += 1
                for uid in np.unique(u_arr).tolist():
                    if uid not in rating_users_set:
                        tag_orphan_users += 1

                out_df = pd.DataFrame({
                    "user_id": u_arr,
                    "movie_id": m_arr,
                    "tag": t_str,
                    "timestamp": ts_utc,
                })
                assert tag_writer is not None
                tag_writer.write_table(pa.Table.from_pandas(out_df, schema=TAGS_SCHEMA, preserve_index=False))
        finally:
            if tag_writer is not None:
                tag_writer.close()
            fh.close()
            if zf is not None:
                zf.close()

        report.tables_written["tags"] = _table_meta(tags_path)
        _validate_parquet_schema(report, "tags", tags_path)
        _record_check(report, "fk.tags.movie_id_in_movies", tag_orphan_movies == 0, "0 orphans", str(tag_orphan_movies))
        _record_check(report, "fk.tags.user_id_in_ratings", tag_orphan_users == 0, "0 orphans", str(tag_orphan_users))
        stats["tags"] = {
            "rows": tag_rows,
            "empty_or_whitespace_tags": empty_tags,
            "orphan_movies": tag_orphan_movies,
            "orphan_users": tag_orphan_users,
        }

    # 5. Genome tags & genome scores (chunked streaming -> ParquetWriter)
    if config.has_genome and _source_exists(data_dir, "genome_tags") and _source_exists(data_dir, "genome_scores"):
        zf, fh, src = _open_table_handle(data_dir, "genome_tags")
        try:
            raw_gt = pd.read_csv(fh, dtype={"tagId": np.int32, "tag": str}, keep_default_na=False)
        finally:
            fh.close()
            if zf is not None:
                zf.close()
        _check_required_cols(list(raw_gt.columns), {"tagId", "tag"}, src)
        gt_df = pd.DataFrame({
            "tag_id": raw_gt["tagId"].astype(np.int32),
            "tag": raw_gt["tag"].astype(str),
        })
        gt_path = out_dir / "genome_tags.parquet"
        pq.write_table(pa.Table.from_pandas(gt_df, schema=GENOME_TAGS_SCHEMA, preserve_index=False), gt_path, compression="snappy")
        report.tables_written["genome_tags"] = _table_meta(gt_path)
        _validate_parquet_schema(report, "genome_tags", gt_path)
        gtag_ids_set = set(gt_df["tag_id"].to_numpy(dtype=np.int32).tolist())
        dup_gtag = int(gt_df["tag_id"].duplicated().sum())
        _record_check(report, "keys.genome_tags.unique_tag_id", dup_gtag == 0, "0 duplicates", str(dup_gtag))

        gs_path = out_dir / "genome_scores.parquet"
        zf, fh, src = _open_table_handle(data_dir, "genome_scores")
        gs_rows = 0
        gs_nulls = 0
        gs_out_of_range = 0
        gs_orphan_movies = 0
        gs_orphan_tags = 0
        gs_movies: set[int] = set()
        gs_key_chunks: list[np.ndarray] = []
        gs_writer: pq.ParquetWriter | None = None
        try:
            reader = pd.read_csv(
                fh,
                dtype={"movieId": np.int32, "tagId": np.int32, "relevance": np.float32},
                chunksize=chunksize,
            )
            for chunk_idx, chunk in enumerate(reader, start=1):
                if chunk_idx == 1:
                    _check_required_cols(list(chunk.columns), {"movieId", "tagId", "relevance"}, src)
                    gs_writer = pq.ParquetWriter(gs_path, schema=GENOME_SCORES_SCHEMA, compression="snappy")
                gs_nulls += int(chunk[["movieId", "tagId", "relevance"]].isna().sum().sum())
                m_arr = chunk["movieId"].to_numpy(dtype=np.int32)
                t_arr = chunk["tagId"].to_numpy(dtype=np.int32)
                rel_arr = chunk["relevance"].to_numpy(dtype=np.float32)

                gs_rows += len(chunk)
                gs_out_of_range += int(np.sum((rel_arr < 0.0) | (rel_arr > 1.0)))
                uniq_m = np.unique(m_arr).tolist()
                gs_movies.update(uniq_m)
                for mid in uniq_m:
                    if mid not in movie_ids_set:
                        gs_orphan_movies += 1
                for tid in np.unique(t_arr).tolist():
                    if tid not in gtag_ids_set:
                        gs_orphan_tags += 1

                gs_key_chunks.append(_pack_pair_keys(m_arr, t_arr))
                out_df = pd.DataFrame({
                    "movie_id": m_arr,
                    "tag_id": t_arr,
                    "relevance": rel_arr,
                })
                assert gs_writer is not None
                gs_writer.write_table(pa.Table.from_pandas(out_df, schema=GENOME_SCORES_SCHEMA, preserve_index=False))
        finally:
            if gs_writer is not None:
                gs_writer.close()
            fh.close()
            if zf is not None:
                zf.close()

        gs_dups = _count_duplicate_keys(gs_key_chunks)
        del gs_key_chunks
        report.tables_written["genome_scores"] = _table_meta(gs_path)
        _validate_parquet_schema(report, "genome_scores", gs_path)
        _record_check(report, "nulls.genome_scores", gs_nulls == 0, "0 nulls", str(gs_nulls))
        _record_check(report, "range.genome_relevance_0_to_1", gs_out_of_range == 0, "0 out-of-range", str(gs_out_of_range))
        _record_check(report, "keys.genome_scores.unique_movie_tag", gs_dups == 0, "0 duplicates", str(gs_dups))
        _record_check(report, "fk.genome_scores.movie_id_in_movies", gs_orphan_movies == 0, "0 orphans", str(gs_orphan_movies))
        _record_check(report, "fk.genome_scores.tag_id_in_genome_tags", gs_orphan_tags == 0, "0 orphans", str(gs_orphan_tags))
        stats["genome_tags"] = {"rows": int(len(gt_df)), "dup_tag_ids": dup_gtag}
        stats["genome_scores"] = {
            "rows": gs_rows,
            "unique_movies": len(gs_movies),
            "dup_movie_tag_pairs": gs_dups,
            "orphan_movies": gs_orphan_movies,
            "orphan_tags": gs_orphan_tags,
        }

    # 6. Compare against published MovieLens 20M reference counts (report EVERY mismatch!)
    ref = ML20M_PUBLISHED_REFERENCE
    _record_check(report, "published.ratings_count", r_rows == ref["ratings"], f"{ref['ratings']:,}", f"{r_rows:,}")
    if config.has_tags and "tags" in stats:
        _record_check(report, "published.tags_count", tag_rows == ref["tags"], f"{ref['tags']:,}", f"{tag_rows:,}")
    _record_check(report, "published.movies_count", len(movies_df) == ref["movies"], f"{ref['movies']:,}", f"{len(movies_df):,}")
    _record_check(report, "published.users_count", len(rating_users_set) == ref["users"], f"{ref['users']:,}", f"{len(rating_users_set):,}")
    _record_check(report, "published.min_ratings_per_user", min_r_per_user >= ref["min_ratings_per_user"], f">= {ref['min_ratings_per_user']}", str(min_r_per_user))
    _record_check(report, "published.date_min_utc", date_min_str == ref["date_min"], ref["date_min"], date_min_str, f"exact UTC: {r_min_ts}")
    _record_check(report, "published.date_max_utc", date_max_str == ref["date_max"], ref["date_max"], date_max_str, f"exact UTC: {r_max_ts}")

    return stats


def _ingest_ml100k_or_ml1m(
    config: DatasetConfig,
    out_dir: Path,
    report: ValidationReport,
) -> dict[str, Any]:
    d = config.data_dir
    if config.format == "ml-100k":
        raw_r = pd.read_csv(
            d / "u.data",
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
            dtype={"user_id": np.int32, "movie_id": np.int32, "rating": np.float32, "timestamp": np.int64},
        )
        item_cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url", *ML100K_GENRES]
        raw_m = pd.read_csv(d / "u.item", sep="|", names=item_cols, encoding="latin-1")
        g_mat = raw_m[list(ML100K_GENRES)].to_numpy(dtype=np.int8)
        genres = [
            "|".join(g for f, g in zip(row, ML100K_GENRES) if f == 1 and g != "unknown") or "(no genres listed)"
            for row in g_mat
        ]
        movies_df = pd.DataFrame({
            "movie_id": raw_m["movie_id"].astype(np.int32),
            "title": raw_m["title"].astype(str),
            "genres": genres,
            "year": _extract_year(raw_m["title"].astype(str)),
        })
    else:
        raw_r = pd.read_csv(
            d / "ratings.dat",
            sep="::",
            engine="python",
            names=["user_id", "movie_id", "rating", "timestamp"],
            dtype={"user_id": np.int32, "movie_id": np.int32, "rating": np.float32, "timestamp": np.int64},
        )
        raw_m = pd.read_csv(
            d / "movies.dat",
            sep="::",
            engine="python",
            names=["movie_id", "title", "genres"],
            encoding="latin-1",
        )
        movies_df = pd.DataFrame({
            "movie_id": raw_m["movie_id"].astype(np.int32),
            "title": raw_m["title"].astype(str),
            "genres": raw_m["genres"].fillna("(no genres listed)").astype(str),
            "year": _extract_year(raw_m["title"].astype(str)),
        })

    ratings_df = pd.DataFrame({
        "user_id": raw_r["user_id"].astype(np.int32),
        "movie_id": raw_r["movie_id"].astype(np.int32),
        "rating": raw_r["rating"].astype(np.float32),
        "timestamp": parse_timestamps_utc(raw_r["timestamp"]),
    })

    movies_path = out_dir / "movies.parquet"
    ratings_path = out_dir / "ratings.parquet"
    pq.write_table(pa.Table.from_pandas(movies_df, schema=MOVIES_SCHEMA, preserve_index=False), movies_path, compression="snappy")
    pq.write_table(pa.Table.from_pandas(ratings_df, schema=RATINGS_SCHEMA, preserve_index=False), ratings_path, compression="snappy")
    report.tables_written["movies"] = _table_meta(movies_path)
    report.tables_written["ratings"] = _table_meta(ratings_path)
    _validate_parquet_schema(report, "movies", movies_path)
    _validate_parquet_schema(report, "ratings", ratings_path)

    movie_ids = set(movies_df["movie_id"].to_numpy(dtype=np.int32).tolist())
    r_nulls = int(ratings_df.isna().sum().sum())
    r_oor = int(np.sum((ratings_df["rating"] < 1.0) | (ratings_df["rating"] > 5.0)))
    r_dups = _count_duplicate_keys([_pack_pair_keys(ratings_df["user_id"].to_numpy(), ratings_df["movie_id"].to_numpy())])
    r_orphans = len(set(ratings_df["movie_id"].to_numpy(dtype=np.int32).tolist()) - movie_ids)
    _record_check(report, "nulls.ratings", r_nulls == 0, "0 nulls", str(r_nulls))
    _record_check(report, "range.ratings_1_to_5", r_oor == 0, "0 out-of-range", str(r_oor))
    _record_check(report, "keys.ratings.unique_user_movie", r_dups == 0, "0 duplicates", str(r_dups))
    _record_check(report, "fk.ratings.movie_id_in_movies", r_orphans == 0, "0 orphans", str(r_orphans))

    return {
        "movies": {"rows": int(len(movies_df))},
        "ratings": {
            "rows": int(len(ratings_df)),
            "unique_users": int(ratings_df["user_id"].nunique()),
            "unique_movies": int(ratings_df["movie_id"].nunique()),
            "date_min_utc": str(ratings_df["timestamp"].min()),
            "date_max_utc": str(ratings_df["timestamp"].max()),
        },
    }


def write_validation_markdown(
    report: ValidationReport,
    stats: dict[str, Any],
    md_path: Path,
) -> None:
    """Write a transparent Markdown validation report (Rule 6: no hidden mismatches)."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    status = "PASS" if report.all_passed else "MISMATCH / FAIL DETECTED"
    lines: list[str] = [
        f"# Data Validation Report — `{report.dataset_name}`",
        "",
        f"- **Format:** `{report.dataset_format}`",
        f"- **Parquet output directory:** `{report.output_dir}`",
        f"- **Status:** **{status}** ({sum(c.passed for c in report.checks)}/{len(report.checks)} checks passed)",
        f"- **Elapsed time:** `{report.elapsed_seconds:.2f}s`",
        "",
        "## 1. Parquet Outputs (Compact Types + UTC Timestamps)",
        "",
        "| Table | Rows | Size (MB) | Schema |",
        "| --- | ---: | ---: | --- |",
    ]
    for name, meta in report.tables_written.items():
        schema_str = ", ".join(f"`{col}: {typ}`" for col, typ in meta["columns"].items())
        lines.append(f"| `{name}.parquet` | {meta['rows']:,} | {meta['size_mb']:.2f} | {schema_str} |")

    lines.extend([
        "",
        "## 2. Schema, Range, Key, Integrity & Published Reference Checks",
        "",
        "| Check | Result | Expected | Actual | Notes |",
        "| --- | --- | --- | --- | --- |",
    ])
    for c in report.checks:
        badge = "PASS" if c.passed else "FAIL"
        lines.append(f"| `{c.name}` | {badge} | {c.expected} | {c.actual} | {c.details} |")

    lines.extend(["", "## 3. Mismatches", ""])
    if report.mismatches:
        for m in report.mismatches:
            lines.append(f"- {m}")
    else:
        lines.append("- None — all schema, value range, key, integrity, and published count checks matched.")

    if "links" in stats or "movies" in stats or "tags" in stats:
        lines.extend(["", "## 4. Observed Data Quality Notes (Informative)", ""])
        if "movies" in stats:
            mv = stats["movies"]
            if "dup_titles" in mv:
                lines.append(f"- `movies`: {mv['dup_titles']} duplicate exact titles, {mv['missing_years']} titles without trailing `(YYYY)` year.")
        if "links" in stats:
            lk = stats["links"]
            lines.append(
                f"- `links`: source TMDB column `{lk['tmdb_source_column']}`, "
                f"{lk['missing_imdb_id']} missing `imdb_id`, {lk['missing_tmdb_id']} missing `tmdb_id`, "
                f"{lk['dup_tmdb_id']} duplicate non-empty `tmdb_id` values."
            )
        if "tags" in stats:
            tg = stats["tags"]
            lines.append(f"- `tags`: {tg['empty_or_whitespace_tags']} empty/whitespace tag strings (literal `'na'` tags preserved via `keep_default_na=False`).")
        if "genome_scores" in stats:
            gs = stats["genome_scores"]
            lines.append(f"- `genome_scores`: covers {gs['unique_movies']:,} unique movies across {stats['genome_tags']['rows']:,} tags.")

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def ingest_to_parquet(
    config: DatasetConfig,
    *,
    output_dir: Path | None = None,
    report_path: Path | None = None,
    chunksize: int = _DEFAULT_CHUNKSIZE,
) -> ValidationReport:
    """Ingest raw dataset in chunks to compact UTC Parquet files and validate."""
    t0 = time.perf_counter()
    out_dir = output_dir or (Path("data/interim") / config.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ValidationReport(
        dataset_name=config.name,
        dataset_format=config.format,
        output_dir=str(out_dir),
        elapsed_seconds=0.0,
    )

    logger.info("Starting ingestion for %s (%s) -> %s", config.name, config.format, out_dir)
    if config.format == "ml-20m":
        stats = _ingest_ml20m(config, out_dir, report, chunksize=chunksize)
    elif config.format in {"ml-100k", "ml-1m"}:
        stats = _ingest_ml100k_or_ml1m(config, out_dir, report)
    else:
        raise ValueError(f"Unsupported dataset format: {config.format}")

    report.elapsed_seconds = time.perf_counter() - t0
    if report_path is not None:
        write_validation_markdown(report, stats, report_path)
        json_path = report_path.with_suffix(".json")
        json_path.write_text(json.dumps({"report": asdict(report), "stats": stats}, indent=2, default=str), encoding="utf-8")
        logger.info("Wrote validation report to %s", report_path)

    return report
