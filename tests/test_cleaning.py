"""Fixture tests covering every cleaning rule and rerun SHA-256 determinism."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import CleaningConfig, DatasetConfig
from recsys.data.adapter import (
    GENOME_SCORES_SCHEMA,
    GENOME_TAGS_SCHEMA,
    LINKS_SCHEMA,
    MOVIES_SCHEMA,
    RATINGS_SCHEMA,
    TAGS_SCHEMA,
)
from recsys.data.cleaning import clean_dataset, clean_title_and_year, normalize_tag_text


def _write_pq(df: pd.DataFrame, path: Path, schema: pa.Schema | None = None) -> None:
    tbl = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(tbl, path, compression="snappy")


def _build_fixture_interim(interim: Path) -> None:
    interim.mkdir(parents=True, exist_ok=True)
    # Movies: trailing article, missing year, range year, whitespace, duplicate title, no-genre, unrated, missing text
    movies = pd.DataFrame({
        "movie_id": np.array([10, 20, 30, 40, 50, 60], dtype=np.int32),
        "title": [
            "Matrix,   The (1999)",
            "matrix, the (1999)",          # duplicate clean_title + year
            "Fugitive, A (1993)",
            "Show (1975-1979)",            # range year -> missing year
            "",                            # missing text -> MUST NOT be dropped
            "American in Paris, An (1951)",
        ],
        "genres": [
            "Action|Sci-Fi",
            "Action|Sci-Fi",
            "(no genres listed)",          # -> unknown
            "Drama",
            "",                            # -> unknown
            "Musical|Romance",
        ],
        "year": pd.array([1999, 1999, 1993, pd.NA, pd.NA, 1951], dtype="Int32"),
    })
    _write_pq(movies, interim / "movies.parquet", MOVIES_SCHEMA)

    # Ratings: valid half-star, invalid step (3.25), out of range (5.5), null rating, orphan movie (999),
    # repeated (user, movie) keeping latest, plus burst user (user 99: 4 ratings in 1 hour -> threshold 4)
    ts_base = pd.Timestamp("2010-01-01 12:00:00", tz="UTC")
    ratings = pd.DataFrame({
        "user_id": pd.array([1, 1, 1, 1, 1, 2, 2, 99, 99, 99, 99], dtype="int32"),
        "movie_id": pd.array([10, 10, 20, 30, 999, 10, 40, 10, 20, 30, 40], dtype="int32"),
        "rating": pd.array([3.5, 4.5, 3.25, 5.5, 4.0, np.nan, 4.0, 5.0, 4.0, 3.0, 2.0], dtype="float32"),
        "timestamp": pd.Series([
            ts_base,
            ts_base + pd.Timedelta(minutes=10),  # latest for (1, 10) -> keep 4.5
            ts_base + pd.Timedelta(minutes=20),  # invalid step 3.25 -> drop
            ts_base + pd.Timedelta(minutes=30),  # out of range 5.5 -> drop
            ts_base + pd.Timedelta(minutes=40),  # orphan 999 -> drop
            ts_base + pd.Timedelta(minutes=50),  # NaN rating -> drop
            ts_base + pd.Timedelta(minutes=60),
            ts_base + pd.Timedelta(minutes=1),
            ts_base + pd.Timedelta(minutes=2),
            ts_base + pd.Timedelta(minutes=3),
            ts_base + pd.Timedelta(minutes=4),
        ]).dt.as_unit("ms"),
    })
    _write_pq(ratings, interim / "ratings.parquet")

    # Tags: empty, variants ("Sci Fi", "SCI-FI!", "scifi"), duplicate (user, movie, normalized_tag)
    tags = pd.DataFrame({
        "user_id": np.array([1, 1, 1, 1, 2], dtype=np.int32),
        "movie_id": np.array([10, 10, 10, 20, 10], dtype=np.int32),
        "tag": ["   ", "  Sci Fi ", "SCI-FI!", "distopia", "boring!"],
        "timestamp": pd.Series([
            ts_base,
            ts_base + pd.Timedelta(minutes=1),
            ts_base + pd.Timedelta(minutes=5),  # latest dup for (1, 10, "sci-fi")
            ts_base + pd.Timedelta(minutes=6),
            ts_base + pd.Timedelta(minutes=7),
        ]).dt.as_unit("ms"),
    })
    _write_pq(tags, interim / "tags.parquet", TAGS_SCHEMA)

    # Links: missing tmdb_id, duplicate imdb_id, duplicate tmdb_id
    links = pd.DataFrame({
        "movie_id": np.array([10, 20, 30, 40], dtype=np.int32),
        "imdb_id": ["tt0133093", "tt0133093", None, "tt0000123"],
        "tmdb_id": pd.array([603, 603, 999, pd.NA], dtype="Int32"),
    })
    _write_pq(links, interim / "links.parquet", LINKS_SCHEMA)

    # Genome: one out-of-range relevance (1.2 -> dropped), covers movies 10 and 20 only
    gt = pd.DataFrame({
        "tag_id": np.array([1, 2], dtype=np.int32),
        "tag": ["sci-fi", "cyberpunk"],
    })
    gs = pd.DataFrame({
        "movie_id": np.array([10, 10, 20, 20], dtype=np.int32),
        "tag_id": np.array([1, 2, 1, 2], dtype=np.int32),
        "relevance": np.array([0.9, 1.2, 0.4, 0.1], dtype=np.float32),
    })
    _write_pq(gt, interim / "genome_tags.parquet", GENOME_TAGS_SCHEMA)
    _write_pq(gs, interim / "genome_scores.parquet", GENOME_SCORES_SCHEMA)


class TestCleaningRules(unittest.TestCase):
    def test_title_and_tag_helpers(self) -> None:
        self.assertEqual(clean_title_and_year("Matrix,   The (1999)"), ("The Matrix", 1999))
        self.assertEqual(clean_title_and_year("Fugitive, A (1993)"), ("A Fugitive", 1993))
        self.assertEqual(clean_title_and_year("American in Paris, An (1951)"), ("An American in Paris", 1951))
        self.assertEqual(clean_title_and_year("Babylon 5"), ("Babylon 5", None))
        self.assertEqual(clean_title_and_year("Show (1975-1979)"), ("Show (1975-1979)", None))
        self.assertEqual(normalize_tag_text("  SCI-FI! "), "sci-fi")
        self.assertEqual(normalize_tag_text("Sci Fi"), "sci-fi")
        self.assertEqual(normalize_tag_text("distopia"), "dystopia")
        self.assertEqual(normalize_tag_text("   "), "")

    def test_all_rules_and_rerun_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            interim = root / "interim"
            _build_fixture_interim(interim)
            ds_cfg = DatasetConfig(
                name="ml-20m-tiny",
                format="ml-20m",
                data_dir=root / "raw",
                has_tags=True,
                has_genome=True,
                has_links=True,
            )
            cl_cfg = CleaningConfig(filter_burst_users=False, burst_ratings_per_hour_threshold=4)

            s1 = clean_dataset(
                ds_cfg,
                cl_cfg,
                interim_dir=interim,
                processed_dir=root / "proc1",
                log_csv_path=root / "log.csv",
                summary_json_path=root / "summary.json",
                hashes_json_path=root / "hashes.json",
            )
            s2 = clean_dataset(
                ds_cfg,
                cl_cfg,
                interim_dir=interim,
                processed_dir=root / "proc2",
                log_csv_path=root / "log2.csv",
                summary_json_path=root / "summary2.json",
                hashes_json_path=root / "hashes2.json",
            )
            # Determinism: exact SHA-256 match across reruns for EVERY artifact!
            self.assertEqual(s1["hashes"], s2["hashes"])

            # Cleaning log CSV exists and tracks before/after/reason
            with (root / "log.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertTrue(len(rows) >= 8)
            self.assertEqual(set(rows[0].keys()), {"dataset", "table", "rule", "rows_before", "rows_after", "rows_dropped", "reason"})

            # Ratings checks: burst user 99 REPORTED, NOT removed (flag OFF)
            r_df = pq.read_table(root / "proc1" / "ratings.parquet").to_pandas()
            self.assertEqual(s1["burst_users"]["n_burst_users"], 1)
            self.assertEqual(s1["burst_users"]["burst_user_ids"], [99])
            self.assertIn(99, set(r_df["user_id"]))
            # (1, 10) deduplicated to latest 4.5
            r_1_10 = r_df[(r_df["user_id"] == 1) & (r_df["movie_id"] == 10)]
            self.assertEqual(len(r_1_10), 1)
            self.assertAlmostEqual(float(r_1_10["rating"].iloc[0]), 4.5)
            # 6 valid rows total: (1,10), (2,40), and 4 rows from user 99
            self.assertEqual(len(r_df), 6)

            # Movies: NONE dropped (even empty title movie_id=50 kept!), flags set
            m_df = pq.read_table(root / "proc1" / "movies.parquet").to_pandas()
            self.assertEqual(len(m_df), 6)
            self.assertEqual(m_df.loc[m_df["movie_id"] == 10, "clean_title"].iloc[0], "The Matrix")
            self.assertTrue(bool(m_df.loc[m_df["movie_id"] == 10, "is_duplicate_title"].iloc[0]))
            self.assertTrue(bool(m_df.loc[m_df["movie_id"] == 20, "is_duplicate_title"].iloc[0]))
            self.assertEqual(m_df.loc[m_df["movie_id"] == 30, "genres"].iloc[0], "unknown")
            self.assertTrue(bool(m_df.loc[m_df["movie_id"] == 40, "is_missing_year"].iloc[0]))
            self.assertFalse(bool(m_df.loc[m_df["movie_id"] == 50, "has_ratings"].iloc[0]))
            self.assertFalse(bool(m_df.loc[m_df["movie_id"] == 60, "has_ratings"].iloc[0]))
            self.assertTrue(bool(m_df.loc[m_df["movie_id"] == 10, "has_genome"].iloc[0]))
            self.assertFalse(bool(m_df.loc[m_df["movie_id"] == 60, "has_genome"].iloc[0]))

            # Tags: empty dropped, variants merged, dup (1, 10, sci-fi) deduped to 1 row keeping latest
            t_df = pq.read_table(root / "proc1" / "tags.parquet").to_pandas()
            self.assertEqual(len(t_df), 3)
            self.assertEqual(set(t_df["tag"]), {"sci-fi", "dystopia", "boring"})
            self.assertEqual(str(t_df["timestamp"].dt.tz), "UTC")

            # Links: flags set without dropping
            l_df = pq.read_table(root / "proc1" / "links.parquet").to_pandas()
            self.assertEqual(len(l_df), 4)
            self.assertEqual(int(l_df["is_dup_imdb_id"].sum()), 2)
            self.assertEqual(int(l_df["is_dup_tmdb_id"].sum()), 2)
            self.assertEqual(int(l_df["is_missing_imdb_id"].sum()), 1)
            self.assertEqual(int(l_df["is_missing_tmdb_id"].sum()), 1)

            # Genome: relevance 1.2 dropped -> 3 rows remaining
            gs_df = pq.read_table(root / "proc1" / "genome_scores.parquet").to_pandas()
            self.assertEqual(len(gs_df), 3)
            self.assertEqual(s1["genome"]["movies_with_genome"], 2)
            self.assertEqual(s1["genome"]["movies_without_genome"], 4)

            # Contiguous indexes & observed-only sparse matrix
            u_map = pq.read_table(root / "proc1" / "user_mapping.parquet").to_pandas()
            m_map = pq.read_table(root / "proc1" / "movie_mapping.parquet").to_pandas()
            self.assertEqual(u_map["user_idx"].tolist(), list(range(len(u_map))))
            self.assertEqual(m_map["movie_idx"].tolist(), list(range(len(m_map))))

            ui = sparse.load_npz(root / "proc1" / "user_item_matrix.npz")
            self.assertEqual(ui.shape, (len(u_map), len(m_map)))
            self.assertEqual(ui.nnz, 6)

            g_mat = sparse.load_npz(root / "proc1" / "genre_multihot.npz")
            self.assertEqual(g_mat.shape[0], 6)

    def test_ml100k_integer_filter_and_burst_flag_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            interim = root / "interim"
            interim.mkdir()
            ts = pd.Timestamp("2000-01-01 00:00:00", tz="UTC")
            _write_pq(
                pd.DataFrame({
                    "movie_id": np.array([1, 2], dtype=np.int32),
                    "title": ["One (1995)", "Two (1996)"],
                    "genres": ["Drama", "Comedy"],
                    "year": pd.array([1995, 1996], dtype="Int32"),
                }),
                interim / "movies.parquet",
                MOVIES_SCHEMA,
            )
            _write_pq(
                pd.DataFrame({
                    "user_id": np.array([1, 1, 2, 2], dtype=np.int32),
                    "movie_id": np.array([1, 2, 1, 2], dtype=np.int32),
                    "rating": np.array([3.5, 4.0, 5.0, 2.0], dtype=np.float32),  # 3.5 invalid for ML-100K!
                    "timestamp": pd.Series([ts, ts, ts, ts]).dt.as_unit("ms"),
                }),
                interim / "ratings.parquet",
                RATINGS_SCHEMA,
            )
            summary = clean_dataset(
                DatasetConfig(name="ml-100k-tiny", format="ml-100k", data_dir=root / "raw"),
                CleaningConfig(filter_burst_users=True, burst_ratings_per_hour_threshold=2),
                interim_dir=interim,
                processed_dir=root / "proc",
                log_csv_path=root / "log.csv",
                summary_json_path=root / "summary.json",
                hashes_json_path=root / "hashes.json",
            )
            # 3.5 dropped -> user 1 has 1 rating (below threshold 2), user 2 has 2 ratings (filtered!)
            self.assertEqual(summary["n_ratings"], 1)
            self.assertEqual(summary["burst_users"]["burst_user_ids"], [2])


if __name__ == "__main__":
    unittest.main()
