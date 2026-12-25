"""Schema, timestamp UTC, zero-padding, typo, and integrity tests for dataset adapters."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import DatasetConfig
from recsys.data.adapter import (
    EXPECTED_SCHEMAS,
    MOVIES_SCHEMA,
    RATINGS_SCHEMA,
    format_imdb_id,
    ingest_to_parquet,
    parse_timestamps_utc,
)


class TestAdapterAndSchemas(unittest.TestCase):
    def test_parse_timestamps_utc_all_formats(self) -> None:
        unix_int = pd.Series([0, 789_652_004], dtype="int64")
        unix_str = pd.Series(["0", "789652004"], dtype="object")
        iso_str = pd.Series(["1970-01-01 00:00:00", "1995-01-09 11:46:44"], dtype="object")

        a = parse_timestamps_utc(unix_int)
        b = parse_timestamps_utc(unix_str)
        c = parse_timestamps_utc(iso_str)

        for s in (a, b, c):
            self.assertEqual(str(s.dt.tz), "UTC")
        pd.testing.assert_series_equal(a, b)
        pd.testing.assert_series_equal(a, c)

    def test_format_imdb_id_preserves_zero_padding(self) -> None:
        self.assertEqual(format_imdb_id("114709"), "tt0114709")
        self.assertEqual(format_imdb_id("0114709"), "tt0114709")
        self.assertEqual(format_imdb_id("123"), "tt0000123")
        self.assertEqual(format_imdb_id("tt42"), "tt0000042")
        self.assertEqual(format_imdb_id("12345678"), "tt12345678")
        self.assertIsNone(format_imdb_id(""))
        self.assertIsNone(format_imdb_id(None))

    def test_ml20m_adapter_tmbdid_typo_utc_parquet_and_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            out_dir = root / "interim"
            report_md = root / "validation.md"
            raw_dir.mkdir()

            # Use Unix timestamps in rating.csv (zipped) and ISO date strings in tag.csv
            with zipfile.ZipFile(raw_dir / "rating.csv.zip", "w") as zf:
                zf.writestr(
                    "rating.csv",
                    "userId,movieId,rating,timestamp\n"
                    "1,1,4.5,789652004\n"
                    "1,2,3.0,789652100\n"
                    "2,1,5.0,1427784002\n",
                )
            with zipfile.ZipFile(raw_dir / "movie.csv.zip", "w") as zf:
                zf.writestr(
                    "movie.csv",
                    "movieId,title,genres\n1,Toy Story (1995),Adventure|Animation\n2,Jumanji (1995),Adventure\n",
                )
            # Misspelled 'tmbdId' header must be accepted cleanly!
            (raw_dir / "link.csv").write_text(
                "movieId,imdbId,tmbdId\n1,114709,862\n2,123,\n",
                encoding="utf-8",
            )
            (raw_dir / "tag.csv").write_text(
                "userId,movieId,tag,timestamp\n"
                "1,1,na,2009-04-24 18:19:40\n"
                "2,2,classic,2010-01-01 00:00:00\n",
                encoding="utf-8",
            )
            (raw_dir / "genome_tags.csv").write_text(
                "tagId,tag\n1,007\n2,toys\n",
                encoding="utf-8",
            )
            (raw_dir / "genome_scores.csv").write_text(
                "movieId,tagId,relevance\n1,1,0.025\n1,2,0.999\n2,1,0.01\n2,2,0.4\n",
                encoding="utf-8",
            )

            report = ingest_to_parquet(
                DatasetConfig(
                    name="ml-20m-test",
                    format="ml-20m",
                    data_dir=raw_dir,
                    has_tags=True,
                    has_genome=True,
                    has_links=True,
                ),
                output_dir=out_dir,
                report_path=report_md,
                chunksize=2,
            )

            # Verify exact compact Arrow schemas on every Parquet output
            for tbl, expected in EXPECTED_SCHEMAS.items():
                actual = pq.read_schema(out_dir / f"{tbl}.parquet")
                self.assertEqual(actual.names, expected.names, f"names mismatch for {tbl}")
                for i in range(len(expected)):
                    self.assertEqual(actual.field(i).type, expected.field(i).type, f"type mismatch for {tbl}.{expected.field(i).name}")

            # Verify IMDb zero-padding & tmbdId typo handling
            links = pq.read_table(out_dir / "links.parquet").to_pandas()
            self.assertEqual(links.loc[links["movie_id"] == 1, "imdb_id"].iloc[0], "tt0114709")
            self.assertEqual(links.loc[links["movie_id"] == 2, "imdb_id"].iloc[0], "tt0000123")
            self.assertEqual(int(links.loc[links["movie_id"] == 1, "tmdb_id"].iloc[0]), 862)
            self.assertTrue(pd.isna(links.loc[links["movie_id"] == 2, "tmdb_id"].iloc[0]))

            # Verify literal "na" tag preserved and UTC stored
            tags = pq.read_table(out_dir / "tags.parquet").to_pandas()
            self.assertIn("na", set(tags["tag"]))
            self.assertEqual(str(tags["timestamp"].dt.tz), "UTC")

            # Verify published mismatches are reported openly (never hidden!)
            self.assertFalse(report.all_passed)
            self.assertTrue(any("published.ratings_count" in m for m in report.mismatches))
            md = report_md.read_text(encoding="utf-8")
            self.assertIn("20,000,263", md)
            self.assertIn("MISMATCH / FAIL DETECTED", md)

    def test_ml100k_and_ml1m_match_canonical_parquet_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # ML-100K
            d100 = root / "ml100k"
            d100.mkdir()
            (d100 / "u.data").write_text("1\t1\t4\t881250949\n1\t2\t5\t881251000\n", encoding="utf-8")
            flags = "0|" * 18 + "1"
            (d100 / "u.item").write_text(
                f"1|One (1995)|01-Jan-1995||http://x|{flags}\n2|Two (1996)|01-Jan-1996||http://y|{flags}\n",
                encoding="latin-1",
            )
            r100 = ingest_to_parquet(
                DatasetConfig(name="ml-100k", format="ml-100k", data_dir=d100),
                output_dir=root / "out100",
            )
            self.assertTrue(r100.all_passed)
            self.assertEqual(pq.read_schema(root / "out100" / "ratings.parquet").types, RATINGS_SCHEMA.types)
            self.assertEqual(pq.read_schema(root / "out100" / "movies.parquet").types, MOVIES_SCHEMA.types)

            # ML-1M
            d1m = root / "ml1m"
            d1m.mkdir()
            (d1m / "ratings.dat").write_text("1::1::4::978300760\n1::2::3::978302109\n", encoding="utf-8")
            (d1m / "movies.dat").write_text("1::Alpha (1995)::Drama\n2::Beta (1996)::Comedy\n", encoding="latin-1")
            r1m = ingest_to_parquet(
                DatasetConfig(name="ml-1m", format="ml-1m", data_dir=d1m),
                output_dir=root / "out1m",
            )
            self.assertTrue(r1m.all_passed)
            self.assertEqual(pq.read_schema(root / "out1m" / "ratings.parquet").types, RATINGS_SCHEMA.types)
            self.assertEqual(pq.read_schema(root / "out1m" / "movies.parquet").types, MOVIES_SCHEMA.types)

    def test_detects_bad_rating_duplicate_and_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "rating.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,1,6.0,789652004\n"   # out of range
                "1,1,4.0,789652005\n"   # duplicate key
                "1,999,3.5,789652006\n", # orphan movieId
                encoding="utf-8",
            )
            (raw / "movie.csv").write_text(
                "movieId,title,genres\n1,Only One (1995),Drama\n",
                encoding="utf-8",
            )
            report = ingest_to_parquet(
                DatasetConfig(name="bad", format="ml-20m", data_dir=raw),
                output_dir=root / "out",
            )
            check_map = {c.name: c.passed for c in report.checks}
            self.assertFalse(check_map["range.ratings_0.5_to_5.0"])
            self.assertFalse(check_map["keys.ratings.unique_user_movie"])
            self.assertFalse(check_map["fk.ratings.movie_id_in_movies"])


if __name__ == "__main__":
    unittest.main()
