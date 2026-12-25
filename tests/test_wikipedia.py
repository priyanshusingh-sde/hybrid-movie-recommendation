"""Unit tests for wikitext Plot/lead extraction and polite cached Wikipedia collector."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import DatasetConfig
from recsys.features.wiki_parser import clean_wikitext, extract_plot_or_lead
from recsys.features.wikipedia import (
    WIKI_LICENSE,
    PoliteHttpClient,
    build_fallback_text,
    collect_movie_overviews,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, handler: Any) -> None:
        self.headers: dict[str, str] = {}
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float = 30.0) -> _FakeResponse:
        del timeout
        self.calls.append((url, params))
        return self._handler(url, params, len(self.calls))


class TestWikiParser(unittest.TestCase):
    def test_extracts_plot_section_and_strips_markup(self) -> None:
        wt = (
            "{{Infobox film | name = Toy Story}}\n"
            "'''Toy Story''' is a 1995 animated film.\n\n"
            "== Plot ==\n"
            "In a world where [[toys]] come to life, [[Woody (Toy Story)|Woody]] "
            "feels threatened when [[Buzz Lightyear]] arrives.<ref>cite book</ref> "
            "They eventually become friends and return home safely.\n\n"
            "== Voice cast ==\n* Tom Hanks as Woody\n"
        )
        text, sec = extract_plot_or_lead(wt)
        self.assertEqual(sec, "plot")
        assert text is not None
        self.assertIn("Woody feels threatened when Buzz Lightyear arrives.", text)
        self.assertNotIn("cite book", text)
        self.assertNotIn("Tom Hanks", text)
        self.assertNotIn("[[", text)

    def test_falls_back_to_lead_then_fallback(self) -> None:
        wt_lead_only = (
            "{{Short description|1999 documentary}}\n"
            "'''Some Film''' is a 1999 documentary exploring urban architecture and civic design across Europe.\n\n"
            "== Reception ==\nPraised by critics.\n"
        )
        text, sec = extract_plot_or_lead(wt_lead_only)
        self.assertEqual(sec, "lead")
        assert text is not None
        self.assertIn("urban architecture", text)

        text_none, sec_none = extract_plot_or_lead("{{Infobox film}}")
        self.assertIsNone(text_none)
        self.assertEqual(sec_none, "fallback")

    def test_clean_wikitext_nested_templates(self) -> None:
        raw = "Alpha {{cite web|title=x|nested={{date|2020}}}} beta [[Link|shown]] gamma."
        self.assertEqual(clean_wikitext(raw), "Alpha beta shown gamma.")


class TestWikiCollector(unittest.TestCase):
    def test_wikidata_p345_caching_attribution_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "proc"
            proc.mkdir()
            movies = pd.DataFrame({
                "movie_id": np.array([1, 2, 3], dtype=np.int32),
                "movie_idx": np.array([0, 1, 2], dtype=np.int32),
                "clean_title": ["Toy Story", "Obscure Film", "No Link Film"],
                "year": pd.array([1995, 2001, 2005], dtype="Int32"),
                "genres": ["Adventure|Animation", "Drama", "Comedy"],
            })
            links = pd.DataFrame({
                "movie_id": np.array([1, 2, 3], dtype=np.int32),
                "imdb_id": ["tt0114709", "tt9999999", None],
            })
            pq.write_table(pa.Table.from_pandas(movies, preserve_index=False), proc / "movies.parquet")
            pq.write_table(pa.Table.from_pandas(links, preserve_index=False), proc / "links.parquet")

            def handler(url: str, params: dict[str, Any], n_call: int) -> _FakeResponse:
                if "wikidata" in url:
                    if n_call == 1:
                        # Exercise 429 retry handling once!
                        return _FakeResponse(429, {}, headers={"Retry-After": "0"})
                    return _FakeResponse(200, {
                        "results": {
                            "bindings": [
                                {
                                    "imdb": {"value": "tt0114709"},
                                    "item": {"value": "http://www.wikidata.org/entity/Q171048"},
                                    "title": {"value": "Toy Story"},
                                }
                            ]
                        }
                    })
                if params.get("list") == "search":
                    # Fuzzy match for movie 3 (no IMDb ID)
                    return _FakeResponse(200, {
                        "query": {
                            "search": [
                                {"title": "No Link Filmz (2005 film)", "snippet": "2005 comedy film"}
                            ]
                        }
                    })
                return _FakeResponse(200, {
                    "query": {
                        "pages": [
                            {
                                "title": "Toy Story",
                                "fullurl": "https://en.wikipedia.org/wiki/Toy_Story",
                                "revisions": [{
                                    "revid": 123456,
                                    "slots": {"main": {"content": "== Plot ==\nWoody and Buzz Lightyear go on a big rescue adventure back to Andy's house together."}},
                                }],
                            },
                            {
                                "title": "No Link Filmz (2005 film)",
                                "fullurl": "https://en.wikipedia.org/wiki/No_Link_Filmz_(2005_film)",
                                "revisions": [{
                                    "revid": 789012,
                                    "slots": {"main": {"content": "No Link Filmz is a 2005 comedy film about a quirky neighborhood road trip across town."}},
                                }],
                            },
                        ]
                    }
                })

            fake_sess = _FakeSession(handler)
            client = PoliteHttpClient(min_interval_seconds=0.0, session=fake_sess, max_retries=2)
            cfg = DatasetConfig(name="ml-20m-tiny", format="ml-20m", data_dir=root / "raw", has_links=True)

            df1, stats1 = collect_movie_overviews(
                cfg,
                processed_dir=proc,
                cache_path=root / "wiki_cache.sqlite",
                output_parquet=proc / "movie_overviews.parquet",
                report_md=root / "report.md",
                summary_json=root / "summary.json",
                fuzzy_csv=root / "fuzzy.csv",
                sample_50_csv=root / "sample50.csv",
                client=client,
            )
            self.assertEqual(stats1.has_overview_count, 2)
            self.assertEqual(stats1.plot_count, 1)
            self.assertEqual(stats1.lead_count, 1)
            self.assertEqual(stats1.fallback_count, 1)
            self.assertEqual(stats1.fuzzy_count, 1)

            row1 = df1[df1["movie_id"] == 1].iloc[0]
            self.assertTrue(bool(row1["has_overview"]))
            self.assertEqual(row1["license"], WIKI_LICENSE)
            self.assertEqual(int(row1["revision_id"]), 123456)
            self.assertEqual(row1["source_url"], "https://en.wikipedia.org/wiki/Toy_Story")

            row2 = df1[df1["movie_id"] == 2].iloc[0]
            self.assertFalse(bool(row2["has_overview"]))
            self.assertEqual(row2["overview_text"], build_fallback_text("Obscure Film", 2001, "Drama"))

            with (root / "fuzzy.csv").open("r", encoding="utf-8") as fh:
                fuzz = list(csv.DictReader(fh))
            self.assertEqual(len(fuzz), 1)
            self.assertEqual(fuzz[0]["movie_id"], "3")

            # Verify User-Agent set politely
            self.assertIn("HybridMovieRecommendationResearch", fake_sess.headers["User-Agent"])

            # Resume test: second run MUST make ZERO new HTTP calls!
            calls_after_run1 = len(fake_sess.calls)
            df2, _ = collect_movie_overviews(
                cfg,
                processed_dir=proc,
                cache_path=root / "wiki_cache.sqlite",
                output_parquet=proc / "movie_overviews.parquet",
                report_md=root / "report.md",
                summary_json=root / "summary.json",
                fuzzy_csv=root / "fuzzy.csv",
                sample_50_csv=root / "sample50.csv",
                client=client,
            )
            self.assertEqual(len(fake_sess.calls), calls_after_run1)
            pd.testing.assert_frame_equal(df1, df2)


if __name__ == "__main__":
    unittest.main()
