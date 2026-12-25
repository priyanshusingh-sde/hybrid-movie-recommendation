"""Tests for unified dataset loaders across ML-100K, ML-1M, and ML-20M formats."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import DatasetConfig
from recsys.data.loaders import load_dataset


class TestLoaders(unittest.TestCase):
    def test_ml100k_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = []
            for u in (1, 2):
                for m in range(1, 7):
                    rows.append(f"{u}\t{m}\t{4 if m % 2 == 0 else 2}\t{1000 + m}")
            (d / "u.data").write_text("\n".join(rows), encoding="utf-8")

            item_lines = []
            for m in range(1, 7):
                flags = [0] * 19
                flags[1] = 1  # Action
                if m % 2 == 0:
                    flags[8] = 1  # Drama
                item_lines.append(f"{m}|Movie {m} (199{m})|01-Jan-199{m}||http://x|{'|'.join(map(str, flags))}")
            (d / "u.item").write_text("\n".join(item_lines), encoding="latin-1")

            bundle = load_dataset(
                DatasetConfig(name="ml-100k-syn", format="ml-100k", data_dir=d, min_user_interactions=5)
            )
            self.assertEqual(bundle.n_users, 2)
            self.assertEqual(bundle.n_items, 6)
            self.assertEqual(len(bundle.interactions), 12)
            self.assertIn("Action|Drama", set(bundle.items["genres"]))
            self.assertEqual(int(bundle.items.loc[0, "year"]), 1991)

    def test_ml1m_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            r_lines = [f"{u}::{m}::{(m % 5) + 1}::{2000 + m}" for u in (10, 20) for m in (101, 102, 103, 104, 105)]
            (d / "ratings.dat").write_text("\n".join(r_lines), encoding="utf-8")
            m_lines = [f"{m}::Film {m} (200{i})::Comedy|Drama" for i, m in enumerate((101, 102, 103, 104, 105))]
            (d / "movies.dat").write_text("\n".join(m_lines), encoding="latin-1")

            bundle = load_dataset(
                DatasetConfig(name="ml-1m-syn", format="ml-1m", data_dir=d, min_user_interactions=5)
            )
            self.assertEqual(bundle.n_users, 2)
            self.assertEqual(bundle.n_items, 5)
            self.assertEqual(bundle.user_id_to_idx, {10: 0, 20: 1})

    def test_ml20m_zip_and_data_quirks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Ratings inside zip
            rating_csv = "userId,movieId,rating,timestamp\n" + "\n".join(
                f"{u},{m},{4.0 if m % 2 == 0 else 2.5},2005-01-{m // 10:02d} 12:00:00"
                for u in (1, 2)
                for m in (10, 20, 30, 40, 50)
            )
            with zipfile.ZipFile(d / "rating.csv.zip", "w") as zf:
                zf.writestr("rating.csv", rating_csv)

            # Movies with non-contiguous IDs and missing year edge case
            movie_csv = (
                "movieId,title,genres\n"
                "10,Alpha (1995),Action|Sci-Fi\n"
                "20,Beta (1999),Drama\n"
                "30,Gamma Series (1975-1979),Comedy\n"
                "40,Delta (2001),Horror\n"
                "50,Epsilon (2010),(no genres listed)\n"
            )
            with zipfile.ZipFile(d / "movie.csv.zip", "w") as zf:
                zf.writestr("movie.csv", movie_csv)

            # Tags with literal "na" tag and whitespace empty tag
            tag_csv = (
                "userId,movieId,tag,timestamp\n"
                "1,10,na,2005-01-01 00:00:00\n"
                "1,20,   ,2005-01-02 00:00:00\n"
                "2,20,mind-bending,2005-01-03 00:00:00\n"
            )
            with zipfile.ZipFile(d / "tag.csv.zip", "w") as zf:
                zf.writestr("tag.csv", tag_csv)

            # Links with unpadded imdbId and missing tmdbId
            (d / "link.csv").write_text(
                "movieId,imdbId,tmdbId\n"
                "10,114709,862\n"
                "20,123,\n"
                "30,4567,10\n"
                "40,8910,20\n"
                "50,11121,30\n",
                encoding="utf-8",
            )

            bundle = load_dataset(
                DatasetConfig(
                    name="ml-20m-syn",
                    format="ml-20m",
                    data_dir=d,
                    has_tags=True,
                    has_links=True,
                    min_user_interactions=5,
                )
            )
            self.assertEqual(bundle.n_users, 2)
            self.assertEqual(bundle.n_items, 5)
            # Literal "na" tag preserved; empty whitespace tag dropped
            self.assertIsNotNone(bundle.tags)
            assert bundle.tags is not None
            self.assertEqual(set(bundle.tags["tag"]), {"na", "mind-bending"})
            # Non-zero-padded imdbId padded to tt + 7 digits
            self.assertIsNotNone(bundle.links)
            assert bundle.links is not None
            self.assertEqual(bundle.links.loc[bundle.links["item_id"] == 10, "imdb_id"].iloc[0], "tt0114709")
            self.assertEqual(bundle.links.loc[bundle.links["item_id"] == 20, "imdb_id"].iloc[0], "tt0000123")
            self.assertTrue(pd.isna(bundle.links.loc[bundle.links["item_id"] == 20, "tmdb_id"].iloc[0]))
            # Range year left as NA
            self.assertTrue(pd.isna(bundle.items.loc[bundle.items["item_id"] == 30, "year"].iloc[0]))

    def test_nan_rating_raises_rule4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "rating.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,1,4.0,100\n1,2,,101\n1,3,3.0,102\n1,4,5.0,103\n1,5,2.0,104\n",
                encoding="utf-8",
            )
            (d / "movie.csv").write_text(
                "movieId,title,genres\n1,A (2000),Drama\n2,B (2000),Drama\n3,C (2000),Drama\n4,D (2000),Drama\n5,E (2000),Drama\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset(DatasetConfig(name="bad", format="ml-20m", data_dir=d))


if __name__ == "__main__":
    unittest.main()
