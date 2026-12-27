"""Polite, cached, resumable Wikipedia plot collector via Wikidata P345 (no TMDb text).

Usage:
  python -m recsys.features.wikipedia --config configs/ml20m.yaml [--limit 200]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import time
import urllib.parse
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from recsys.config import DatasetConfig, load_config
from recsys.features.wiki_parser import extract_plot_or_lead
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.features.wikipedia")

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
ENWIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_LICENSE = "CC BY-SA 4.0"
DEFAULT_USER_AGENT = (
    "HybridMovieRecommendationResearch/0.1 "
    "(academic project; https://github.com/priyanshusingh-sde/hybrid-movie-recommendation)"
)


def build_fallback_text(clean_title: str, year: int | None, genres: str) -> str:
    """Fallback text = title + year + genres (no TMDb text ever used)."""
    title = (clean_title or "Unknown").strip()
    g_clean = (genres or "unknown").replace("|", ", ").strip()
    if year is not None and not pd.isna(year):
        return f"{title} ({int(year)}) — {g_clean}"
    return f"{title} — {g_clean}"


class RateLimiter:
    """Enforce a polite minimum interval between outbound HTTP requests."""

    def __init__(self, min_interval_seconds: float = 0.5) -> None:
        self.min_interval = max(0.0, float(min_interval_seconds))
        self._last_ts = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_ts = time.monotonic()


class PoliteHttpClient:
    """requests.Session wrapper with User-Agent, rate limiting, and retry/backoff."""

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        min_interval_seconds: float = 0.5,
        max_retries: int = 4,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.session = session or requests.Session()
        self.ua = user_agent or os.environ.get("WIKI_USER_AGENT", DEFAULT_USER_AGENT)
        self.session.headers.update({"User-Agent": self.ua, "Accept": "application/json"})
        self.limiter = RateLimiter(min_interval_seconds)
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds

    def get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else min(30.0, 2.0 ** attempt)
                    if attempt < self.max_retries:
                        logger.warning("HTTP %d from %s — retrying in %.1fs (attempt %d/%d)", resp.status_code, url, delay, attempt + 1, self.max_retries)
                        time.sleep(delay)
                        continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    delay = min(30.0, 1.5 ** (attempt + 1))
                    logger.warning("Request error (%s) — retrying in %.1fs", exc, delay)
                    time.sleep(delay)
                else:
                    raise
        assert last_exc is not None
        raise last_exc


class WikiCache:
    """SQLite cache enabling full resumability without re-querying Wikimedia."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wikidata_map (
                imdb_id TEXT PRIMARY KEY,
                wiki_title TEXT,
                wikidata_qid TEXT,
                status TEXT NOT NULL,
                fetched_at REAL NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS title_matches (
                movie_id INTEGER PRIMARY KEY,
                wiki_title TEXT,
                match_method TEXT NOT NULL,
                match_confidence REAL NOT NULL,
                status TEXT NOT NULL,
                fetched_at REAL NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wiki_pages (
                wiki_title TEXT PRIMARY KEY,
                resolved_title TEXT,
                source_url TEXT,
                revision_id INTEGER,
                section_used TEXT NOT NULL,
                overview_text TEXT,
                status TEXT NOT NULL,
                error TEXT,
                fetched_at REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def get_wikidata(self, imdb_ids: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(imdb_ids), 500):
            chunk = imdb_ids[i : i + 500]
            qmarks = ",".join("?" for _ in chunk)
            cur = self.conn.execute(
                f"SELECT imdb_id, wiki_title, wikidata_qid, status FROM wikidata_map WHERE imdb_id IN ({qmarks})",
                chunk,
            )
            for imdb_id, title, qid, status in cur.fetchall():
                out[imdb_id] = {"wiki_title": title, "wikidata_qid": qid, "status": status}
        return out

    def put_wikidata_batch(self, rows: list[tuple[str, str | None, str | None, str]]) -> None:
        now = time.time()
        self.conn.executemany(
            "INSERT OR REPLACE INTO wikidata_map (imdb_id, wiki_title, wikidata_qid, status, fetched_at) VALUES (?, ?, ?, ?, ?)",
            [(a, b, c, d, now) for a, b, c, d in rows],
        )
        self.conn.commit()

    def get_title_match(self, movie_id: int) -> dict[str, Any] | None:
        cur = self.conn.execute(
            "SELECT wiki_title, match_method, match_confidence, status FROM title_matches WHERE movie_id = ?",
            (int(movie_id),),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return {"wiki_title": row[0], "match_method": row[1], "match_confidence": float(row[2]), "status": row[3]}

    def put_title_match(self, movie_id: int, wiki_title: str | None, method: str, conf: float, status: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO title_matches (movie_id, wiki_title, match_method, match_confidence, status, fetched_at) VALUES (?, ?, ?, ?, ?, ?)",
            (int(movie_id), wiki_title, method, float(conf), status, time.time()),
        )
        self.conn.commit()

    def get_pages(self, titles: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(titles), 500):
            chunk = titles[i : i + 500]
            qmarks = ",".join("?" for _ in chunk)
            cur = self.conn.execute(
                f"SELECT wiki_title, resolved_title, source_url, revision_id, section_used, overview_text, status, error FROM wiki_pages WHERE wiki_title IN ({qmarks})",
                chunk,
            )
            for row in cur.fetchall():
                out[row[0]] = {
                    "resolved_title": row[1],
                    "source_url": row[2],
                    "revision_id": row[3],
                    "section_used": row[4],
                    "overview_text": row[5],
                    "status": row[6],
                    "error": row[7],
                }
        return out

    def put_pages_batch(self, rows: list[tuple[Any, ...]]) -> None:
        now = time.time()
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO wiki_pages
            (wiki_title, resolved_title, source_url, revision_id, section_used, overview_text, status, error, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(*r, now) for r in rows],
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _canonical_wiki_url(title: str) -> str:
    slug = title.replace(" ", "_")
    return f"https://en.wikipedia.org/wiki/{urllib.parse.quote(slug, safe='()_:-,.!')}"


def map_imdb_to_wikipedia_batch(
    client: PoliteHttpClient,
    imdb_ids: list[str],
    cache: WikiCache,
    *,
    batch_size: int = 50,
) -> dict[str, dict[str, Any]]:
    """Map IMDb IDs (``ttXXXXXXX``) -> English Wikipedia title via Wikidata P345."""
    cached = cache.get_wikidata(imdb_ids)
    missing = [iid for iid in imdb_ids if iid and iid not in cached]
    if not missing:
        return cached

    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        values_clause = " ".join(f'"{iid}"' for iid in batch)
        sparql = f"""
        SELECT ?imdb ?item ?title WHERE {{
          VALUES ?imdb {{ {values_clause} }}
          ?item wdt:P345 ?imdb .
          ?article schema:about ?item ;
                   schema:isPartOf <https://en.wikipedia.org/> ;
                   schema:name ?title .
        }}
        """
        found: dict[str, tuple[str, str]] = {}
        try:
            payload = client.get_json(WIKIDATA_SPARQL_URL, {"query": sparql, "format": "json"})
            bindings = payload.get("results", {}).get("bindings", [])
            for b in bindings:
                iid = b.get("imdb", {}).get("value", "")
                title = b.get("title", {}).get("value")
                qid = b.get("item", {}).get("value", "").rsplit("/", 1)[-1] or None
                if iid and title and iid not in found:
                    found[iid] = (title, qid or "")
            rows_to_store = []
            for iid in batch:
                if iid in found:
                    t, q = found[iid]
                    rows_to_store.append((iid, t, q or None, "matched"))
                    cached[iid] = {"wiki_title": t, "wikidata_qid": q or None, "status": "matched"}
                else:
                    rows_to_store.append((iid, None, None, "not_found"))
                    cached[iid] = {"wiki_title": None, "wikidata_qid": None, "status": "not_found"}
            cache.put_wikidata_batch(rows_to_store)
        except Exception as exc:  # noqa: BLE001
            logger.error("Wikidata batch %d..%d failed: %s", i, i + len(batch), exc)
            # Do not permanently cache transient failures as not_found so resume retries them
            for iid in batch:
                cached[iid] = {"wiki_title": None, "wikidata_qid": None, "status": f"error:{type(exc).__name__}"}

    return cached


def match_movie_by_title_year(
    client: PoliteHttpClient,
    movie_id: int,
    clean_title: str,
    year: int | None,
    cache: WikiCache,
    *,
    fuzzy_threshold: float = 0.78,
) -> dict[str, Any]:
    """Match ML-100K/1M movie without IMDb ID to English Wikipedia using title + year."""
    prev = cache.get_title_match(movie_id)
    if prev is not None:
        return prev

    query = f"{clean_title} {int(year)} film" if year is not None and not pd.isna(year) else f"{clean_title} film"
    try:
        payload = client.get_json(
            ENWIKI_API_URL,
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 5,
                "format": "json",
                "formatversion": 2,
            },
        )
        results = payload.get("query", {}).get("search", [])
    except Exception as exc:  # noqa: BLE001
        return {"wiki_title": None, "match_method": "fallback", "match_confidence": 0.0, "status": f"error:{type(exc).__name__}"}

    target_norm = clean_title.lower().strip()
    best_title: str | None = None
    best_score = 0.0
    best_method = "fallback"

    for r in results:
        cand_title = str(r.get("title", ""))
        cand_base = cand_title.split(" (")[0].lower().strip()
        ratio = SequenceMatcher(None, target_norm, cand_base).ratio()
        # Bonus when release year appears in disambiguated title or snippet
        year_bonus = 0.0
        if year is not None and not pd.isna(year):
            ystr = str(int(year))
            if ystr in cand_title or ystr in str(r.get("snippet", "")):
                year_bonus = 0.08
        score = min(1.0, ratio + year_bonus)
        if cand_base == target_norm and (year is None or pd.isna(year) or str(int(year)) in cand_title or str(int(year)) in str(r.get("snippet", ""))):
            best_title, best_score, best_method = cand_title, 1.0, "title_year_exact"
            break
        if score > best_score:
            best_title, best_score = cand_title, score
            best_method = "title_year_fuzzy"

    if best_title is not None and best_score >= fuzzy_threshold:
        cache.put_title_match(movie_id, best_title, best_method, best_score, "matched")
        return {"wiki_title": best_title, "match_method": best_method, "match_confidence": best_score, "status": "matched"}

    cache.put_title_match(movie_id, None, "fallback", best_score, "not_found")
    return {"wiki_title": None, "match_method": "fallback", "match_confidence": best_score, "status": "not_found"}


def fetch_wikipedia_pages_batch(
    client: PoliteHttpClient,
    titles: list[str],
    cache: WikiCache,
    *,
    batch_size: int = 20,
) -> dict[str, dict[str, Any]]:
    """Fetch revision ID + wikitext for English Wikipedia articles in polite batches."""
    uniq_titles = list(dict.fromkeys(t for t in titles if t))
    cached = cache.get_pages(uniq_titles)
    missing = [t for t in uniq_titles if t not in cached]
    if not missing:
        return cached

    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        try:
            payload = client.get_json(
                ENWIKI_API_URL,
                {
                    "action": "query",
                    "prop": "revisions|info",
                    "rvprop": "ids|content",
                    "rvslots": "main",
                    "inprop": "url",
                    "redirects": 1,
                    "titles": "|".join(batch),
                    "format": "json",
                    "formatversion": 2,
                },
            )
            query_obj = payload.get("query", {})
            # Build normalization & redirect maps so requested title -> final page title
            norm_map = {n["from"]: n["to"] for n in query_obj.get("normalized", [])}
            redir_map = {r["from"]: r["to"] for r in query_obj.get("redirects", [])}

            def _resolve(
                t: str,
                _norm_map: dict[str, str] = norm_map,
                _redir_map: dict[str, str] = redir_map,
            ) -> str:
                cur = _norm_map.get(t, t)
                seen = set()
                while cur in _redir_map and cur not in seen:
                    seen.add(cur)
                    cur = _redir_map[cur]
                return cur

            pages_by_title: dict[str, dict[str, Any]] = {}
            for p in query_obj.get("pages", []):
                pages_by_title[p.get("title", "")] = p

            rows_to_store: list[tuple[Any, ...]] = []
            for req_title in batch:
                res_title = _resolve(req_title)
                page = pages_by_title.get(res_title)
                if not page or page.get("missing"):
                    entry = (req_title, res_title, None, None, "fallback", None, "missing_page", "page missing on enwiki")
                    rows_to_store.append(entry)
                    cached[req_title] = {
                        "resolved_title": res_title, "source_url": None, "revision_id": None,
                        "section_used": "fallback", "overview_text": None, "status": "missing_page", "error": "page missing on enwiki",
                    }
                    continue

                revs = page.get("revisions") or []
                rev_id = int(revs[0]["revid"]) if revs and "revid" in revs[0] else None
                wikitext = ""
                if revs:
                    slots = revs[0].get("slots") or {}
                    wikitext = slots.get("main", {}).get("content", "") or revs[0].get("content", "") or ""
                text, section = extract_plot_or_lead(wikitext)
                url = page.get("fullurl") or _canonical_wiki_url(res_title)
                status = "ok" if text else "empty_text"
                err = None if text else "no usable plot or lead text"
                rows_to_store.append((req_title, res_title, url, rev_id, section, text, status, err))
                cached[req_title] = {
                    "resolved_title": res_title, "source_url": url, "revision_id": rev_id,
                    "section_used": section, "overview_text": text, "status": status, "error": err,
                }
            cache.put_pages_batch(rows_to_store)
        except Exception as exc:  # noqa: BLE001
            logger.error("Wikipedia batch %d..%d failed: %s", i, i + len(batch), exc)
            for req_title in batch:
                cached[req_title] = {
                    "resolved_title": None, "source_url": None, "revision_id": None,
                    "section_used": "fallback", "overview_text": None, "status": f"error:{type(exc).__name__}", "error": str(exc),
                }

    return cached


@dataclass
class CollectionStats:
    total_movies: int
    matched_count: int
    has_overview_count: int
    plot_count: int
    lead_count: int
    fallback_count: int
    fuzzy_count: int
    failure_reasons: dict[str, int]
    elapsed_seconds: float


def collect_movie_overviews(
    dataset_cfg: DatasetConfig,
    *,
    processed_dir: Path | None = None,
    cache_path: Path | None = None,
    output_parquet: Path | None = None,
    report_md: Path = Path("reports/wiki_collection_report.md"),
    summary_json: Path = Path("reports/wiki_collection_summary.json"),
    fuzzy_csv: Path = Path("reports/wiki_fuzzy_review.csv"),
    sample_50_csv: Path = Path("reports/wiki_sample_50_review.csv"),
    limit: int | None = None,
    seed: int = 42,
    min_interval_seconds: float = 0.5,
    client: PoliteHttpClient | None = None,
) -> tuple[pd.DataFrame, CollectionStats]:
    """Collect one Wikipedia plot/lead text per movie with caching, attribution, and fallback."""
    t0 = time.perf_counter()
    proc_dir = processed_dir or (Path("data/processed") / dataset_cfg.name)
    movies = pq.read_table(proc_dir / "movies.parquet").to_pandas()
    links_path = proc_dir / "links.parquet"
    if links_path.exists():
        links = pq.read_table(links_path, columns=["movie_id", "imdb_id"]).to_pandas()
        movies = movies.merge(links, on="movie_id", how="left")
    else:
        movies["imdb_id"] = None

    if limit is not None:
        # Deterministic reproducible subset when smoke-testing
        movies = movies.sort_values("movie_id", kind="mergesort").head(limit).reset_index(drop=True)

    c_path = cache_path or (Path("data/interim") / dataset_cfg.name / "wiki_cache.sqlite")
    cache = WikiCache(c_path)
    http = client or PoliteHttpClient(min_interval_seconds=min_interval_seconds)

    try:
        # Step 1: Map movies -> English Wikipedia titles
        imdb_list = [str(v) for v in movies["imdb_id"].dropna().unique().tolist() if str(v).strip()]
        wd_map = map_imdb_to_wikipedia_batch(http, imdb_list, cache) if imdb_list else {}

        match_records: list[dict[str, Any]] = []
        fuzzy_rows: list[dict[str, Any]] = []
        titles_to_fetch: list[str] = []

        for row in movies.itertuples(index=False):
            mid = int(row.movie_id)
            iid = str(row.imdb_id) if pd.notna(row.imdb_id) and str(row.imdb_id).strip() else None
            year_val = int(row.year) if pd.notna(row.year) else None
            clean_title = str(row.clean_title)

            if iid and iid in wd_map and wd_map[iid]["wiki_title"]:
                wt = wd_map[iid]["wiki_title"]
                rec = {"wiki_title": wt, "match_method": "wikidata_p345", "match_confidence": 1.0, "status": "matched"}
            elif iid and iid in wd_map:
                rec = {"wiki_title": None, "match_method": "fallback", "match_confidence": 0.0, "status": wd_map[iid]["status"]}
            else:
                # ML-100K/1M or missing IMDb ID -> title + year search
                rec = match_movie_by_title_year(http, mid, clean_title, year_val, cache)
                if rec["match_method"] == "title_year_fuzzy":
                    fuzzy_rows.append({
                        "movie_id": mid,
                        "clean_title": clean_title,
                        "year": year_val,
                        "wiki_title": rec["wiki_title"],
                        "confidence": round(rec["match_confidence"], 4),
                        "manual_review_ok": "",
                    })
            if rec["wiki_title"]:
                titles_to_fetch.append(rec["wiki_title"])
            match_records.append(rec)

        # Step 2: Fetch Wikipedia Plot/lead wikitext + revid in polite batches
        page_map = fetch_wikipedia_pages_batch(http, titles_to_fetch, cache)

        # Step 3: Assemble output table with CC BY-SA attribution & fallback
        out_rows: list[dict[str, Any]] = []
        failure_reasons: dict[str, int] = {}
        plot_cnt = lead_cnt = fallback_cnt = matched_cnt = overview_cnt = 0

        for row, mrec in zip(movies.itertuples(index=False), match_records, strict=True):
            mid = int(row.movie_id)
            midx = int(row.movie_idx)
            iid = str(row.imdb_id) if pd.notna(row.imdb_id) and str(row.imdb_id).strip() else None
            year_val = int(row.year) if pd.notna(row.year) else None
            clean_title = str(row.clean_title)
            genres = str(row.genres)
            wt = mrec["wiki_title"]

            if wt:
                matched_cnt += 1
            page = page_map.get(wt) if wt else None
            if page and page.get("overview_text"):
                overview_cnt += 1
                sec = str(page["section_used"])
                if sec == "plot":
                    plot_cnt += 1
                else:
                    lead_cnt += 1
                out_rows.append({
                    "movie_id": mid,
                    "movie_idx": midx,
                    "imdb_id": iid,
                    "clean_title": clean_title,
                    "year": year_val,
                    "wiki_title": page.get("resolved_title") or wt,
                    "source_url": page.get("source_url"),
                    "revision_id": page.get("revision_id"),
                    "license": WIKI_LICENSE,
                    "match_method": mrec["match_method"],
                    "match_confidence": float(mrec["match_confidence"]),
                    "section_used": sec,
                    "overview_text": page["overview_text"],
                    "has_overview": True,
                })
            else:
                fallback_cnt += 1
                reason = page["status"] if page else mrec["status"]
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                out_rows.append({
                    "movie_id": mid,
                    "movie_idx": midx,
                    "imdb_id": iid,
                    "clean_title": clean_title,
                    "year": year_val,
                    "wiki_title": wt,
                    "source_url": page.get("source_url") if page else None,
                    "revision_id": page.get("revision_id") if page else None,
                    "license": WIKI_LICENSE if page and page.get("source_url") else None,
                    "match_method": mrec["match_method"],
                    "match_confidence": float(mrec["match_confidence"]),
                    "section_used": "fallback",
                    "overview_text": build_fallback_text(clean_title, year_val, genres),
                    "has_overview": False,
                })
    finally:
        cache.close()

    out_df = pd.DataFrame(out_rows)
    out_pq = output_parquet or (proc_dir / "movie_overviews.parquet")
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_pq, compression="snappy")

    elapsed = round(time.perf_counter() - t0, 2)
    stats = CollectionStats(
        total_movies=len(out_df),
        matched_count=matched_cnt,
        has_overview_count=overview_cnt,
        plot_count=plot_cnt,
        lead_count=lead_cnt,
        fallback_count=fallback_cnt,
        fuzzy_count=len(fuzzy_rows),
        failure_reasons=failure_reasons,
        elapsed_seconds=elapsed,
    )

    # Save fuzzy review CSV
    fuzzy_csv.parent.mkdir(parents=True, exist_ok=True)
    with fuzzy_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["movie_id", "clean_title", "year", "wiki_title", "confidence", "manual_review_ok"])
        w.writeheader()
        w.writerows(fuzzy_rows)

    # Save deterministic 50-row random match sample for hand verification
    matched_df = out_df[out_df["has_overview"]].copy()
    if len(matched_df) > 0:
        n_sample = min(50, len(matched_df))
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(len(matched_df), size=n_sample, replace=False)
        sample_df = matched_df.iloc[np.sort(sample_idx)].copy()
        sample_df["snippet"] = sample_df["overview_text"].astype(str).str.slice(0, 180).str.replace("\n", " ", regex=False)
        sample_df["manual_check_ok"] = ""
        sample_df["notes"] = ""
        sample_df[[
            "movie_id", "clean_title", "year", "imdb_id", "wiki_title",
            "source_url", "revision_id", "section_used", "match_method", "snippet",
            "manual_check_ok", "notes",
        ]].to_csv(sample_50_csv, index=False, encoding="utf-8")

    # Save summary JSON & Markdown report
    match_rate = 100.0 * matched_cnt / len(out_df) if len(out_df) else 0.0
    overview_rate = 100.0 * overview_cnt / len(out_df) if len(out_df) else 0.0
    summary_payload = {
        "dataset": dataset_cfg.name,
        "limit": limit,
        "seed": seed,
        "license": WIKI_LICENSE,
        "tmdb_text_used": False,
        "total_movies": stats.total_movies,
        "matched_count": stats.matched_count,
        "match_rate_pct": round(match_rate, 2),
        "has_overview_count": stats.has_overview_count,
        "overview_rate_pct": round(overview_rate, 2),
        "plot_section_count": stats.plot_count,
        "lead_section_count": stats.lead_count,
        "fallback_count": stats.fallback_count,
        "fuzzy_match_count": stats.fuzzy_count,
        "failure_reasons": stats.failure_reasons,
        "elapsed_seconds": stats.elapsed_seconds,
        "output_parquet": str(out_pq),
        "cache_path": str(c_path),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    lines = [
        f"# Wikipedia Plot Collection Report — `{dataset_cfg.name}`",
        "",
        f"- **Scope:** `{stats.total_movies:,}` movies" + (f" (limited run: `--limit {limit}`)" if limit else " (full catalog)"),
        f"- **License / Attribution:** `{WIKI_LICENSE}` (`source_url`, `revision_id`, `license` stored per row)",
        "- **TMDb text used:** **No** (`tmdb_text_used: false`)",
        f"- **Cache (resumable):** `{c_path}`",
        f"- **Elapsed:** `{elapsed:.2f}s`",
        "",
        "## Match & Coverage Summary",
        "",
        "| Metric | Count | Share |",
        "| --- | ---: | ---: |",
        f"| Total movies processed | {stats.total_movies:,} | 100.00% |",
        f"| Mapped to English Wikipedia article | {stats.matched_count:,} | {match_rate:.2f}% |",
        f"| Retrieved plot/lead text (`has_overview=True`) | {stats.has_overview_count:,} | {overview_rate:.2f}% |",
        f"| — From `Plot` section | {stats.plot_count:,} | {100.0 * plot_cnt / max(1, stats.total_movies):.2f}% |",
        f"| — From lead section | {stats.lead_count:,} | {100.0 * lead_cnt / max(1, stats.total_movies):.2f}% |",
        f"| Fallback (`title + year + genres`, `has_overview=False`) | {stats.fallback_count:,} | {100.0 * fallback_cnt / max(1, stats.total_movies):.2f}% |",
        f"| Fuzzy matches logged for manual review | {stats.fuzzy_count:,} | — |",
        "",
        "## Failures / Fallback Reasons",
        "",
        "| Reason | Count |",
        "| --- | ---: |",
    ]
    if failure_reasons:
        for reason, cnt in sorted(failure_reasons.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{reason}` | {cnt:,} |")
    else:
        lines.append("| None | 0 |")
    lines.extend([
        "",
        "## Review Artifacts",
        f"- Random 50-match review sample: `{sample_50_csv}`",
        f"- Fuzzy match review log: `{fuzzy_csv}`",
        "",
    ])
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines), encoding="utf-8")
    logger.info(
        "Collected %s: %d/%d matched (%.2f%%), %d plot / %d lead / %d fallback in %.2fs.",
        dataset_cfg.name, matched_cnt, stats.total_movies, match_rate, plot_cnt, lead_cnt, fallback_cnt, elapsed,
    )
    return out_df, stats


class WikipediaCollector:
    """Polite, cached English Wikipedia plot collector keyed by Wikidata P345 IMDb IDs.

    Wraps :func:`collect_movie_overviews` behind a reusable object configured once
    for a dataset so pipelines compose data collection cleanly without global state.
    """

    def __init__(self, dataset_cfg: DatasetConfig, **default_kwargs: Any) -> None:
        self.dataset_cfg = dataset_cfg
        self.default_kwargs = default_kwargs

    def collect(self, **overrides: Any) -> tuple[pd.DataFrame, CollectionStats]:
        """Run or resume overview collection, returning ``(overviews_df, stats)``."""
        params = {**self.default_kwargs, **overrides}
        return collect_movie_overviews(self.dataset_cfg, **params)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect English Wikipedia plots via Wikidata P345.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--limit", type=int, default=None, help="Optional movie limit for smoke runs.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for 50-match random sample.")
    parser.add_argument("--min-interval", type=float, default=0.5, help="Seconds between HTTP requests.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    collect_movie_overviews(
        cfg.dataset,
        limit=args.limit,
        seed=args.seed,
        min_interval_seconds=args.min_interval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
