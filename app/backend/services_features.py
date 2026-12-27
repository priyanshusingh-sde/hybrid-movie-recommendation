"""Modular service logic for the 9 feature-flagged capabilities."""

from __future__ import annotations

import json
import math
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.backend.models import Movie
from app.backend.services import movie_to_card, split_pipe
from recsys.logger import get_logger
from recsys.serve import OnlineRecommender, RecommendationFilters, ServingBundle

logger = get_logger("app.backend.services_features")

# Curated mood / theme presets mapped to real MovieLens pre-cutoff tags + genre hints
MOOD_PRESETS: dict[str, dict[str, Any]] = {
    "mind-bending": {
        "label": "Mind-Bending",
        "tags": ["twist", "mindfuck", "surreal", "time travel", "dream", "memory", "psychological", "sci-fi"],
        "genres": ["Sci-Fi", "Mystery", "Thriller"],
    },
    "dark": {
        "label": "Dark & Gritty",
        "tags": ["dark", "noir", "gritty", "dystopia", "serial killer", "revenge", "bleak", "violence"],
        "genres": ["Thriller", "Crime", "Horror", "Film-Noir"],
    },
    "feel-good": {
        "label": "Feel-Good",
        "tags": ["feel-good", "heartwarming", "uplifting", "friendship", "inspiring", "wholesome", "funny"],
        "genres": ["Comedy", "Animation", "Family", "Children"],
    },
    "slow-burn": {
        "label": "Slow-Burn",
        "tags": ["atmospheric", "slow", "meditative", "quiet", "tense", "character study", "subtle"],
        "genres": ["Drama", "Mystery", "Sci-Fi"],
    },
    "epic-adventure": {
        "label": "Epic Adventure",
        "tags": ["adventure", "epic", "space", "fantasy", "hero", "journey", "quest", "action"],
        "genres": ["Adventure", "Fantasy", "Sci-Fi", "Action"],
    },
    "romantic": {
        "label": "Romantic",
        "tags": ["romance", "love", "relationship", "sweet", "wedding", "paris", "emotional"],
        "genres": ["Romance", "Drama", "Comedy"],
    },
    "classic": {
        "label": "Timeless Classic",
        "tags": ["classic", "masterpiece", "oscar", "golden age", "criterion", "cult"],
        "genres": ["Drama", "Film-Noir", "Crime"],
    },
    "mystery-heist": {
        "label": "Heist & Mystery",
        "tags": ["heist", "detective", "conspiracy", "mystery", "crime", "investigation", "whodunit"],
        "genres": ["Crime", "Mystery", "Thriller"],
    },
}

_ENCODER_LOCK = threading.Lock()
_CACHED_ENCODER: Any = None
_ENCODER_FAILED = False


def _get_sentence_encoder() -> Any | None:
    """Lazily load all-MiniLM-L6-v2 only on first live NL search (never slows tests/startup)."""
    global _CACHED_ENCODER, _ENCODER_FAILED
    if _CACHED_ENCODER is not None:
        return _CACHED_ENCODER
    if _ENCODER_FAILED:
        return None
    with _ENCODER_LOCK:
        if _CACHED_ENCODER is not None:
            return _CACHED_ENCODER
        if _ENCODER_FAILED:
            return None
        try:
            from sentence_transformers import SentenceTransformer

            _CACHED_ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded sentence-transformers all-MiniLM-L6-v2 for NL search.")
            return _CACHED_ENCODER
        except Exception as exc:
            _ENCODER_FAILED = True
            logger.warning("Sentence encoder unavailable (%s); falling back to lexical matching.", exc)
            return None


def mood_matches_movie(mood_key: str, genres: list[str], tags: list[str]) -> bool:
    preset = MOOD_PRESETS.get(mood_key.strip().lower())
    if preset is None:
        return True
    g_low = {g.lower() for g in genres}
    t_low = {t.lower() for t in tags}
    if any(tok in t_low or any(tok in mt for mt in t_low) for tok in preset["tags"]):
        return True
    return any(g.lower() in g_low for g in preset["genres"])


def filter_movie_ids_by_mood(bundle: ServingBundle, mood_key: str) -> set[int]:
    preset = MOOD_PRESETS.get(mood_key.strip().lower())
    if preset is None:
        return set()
    want_tags = [t.lower() for t in preset["tags"]]
    want_genres = {g.lower() for g in preset["genres"]}
    out: set[int] = set()
    for ix in range(bundle.n_items):
        gs = {g.lower() for g in bundle.movie_genre_sets[ix]}
        ts = bundle.movie_tag_sets[ix]
        if (gs & want_genres) or any(wt in mt for wt in want_tags for mt in ts):
            out.add(int(bundle.idx_to_movie_id[ix]))
    return out


def semantic_search_movies(
    db: Session,
    bundle: ServingBundle,
    query: str,
    *,
    limit: int = 12,
    use_sentence_encoder: bool = True,
    encoder_override: Any | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Natural-language search over L2-normalized MiniLM embeddings (lexical fallback if offline)."""
    q = query.strip()
    if not q:
        return [], "none"

    encoder_used = "lexical_fallback"
    sims: np.ndarray | None = None

    enc = encoder_override if encoder_override is not None else (_get_sentence_encoder() if use_sentence_encoder else None)
    if enc is not None and bundle.minilm_embeddings is not None and bundle.minilm_valid_mask is not None:
        try:
            q_vec = np.asarray(enc.encode([q], normalize_embeddings=True), dtype=np.float32).ravel()
            if q_vec.shape[0] == bundle.minilm_embeddings.shape[1]:
                sims = (bundle.minilm_embeddings @ q_vec).astype(np.float32)
                sims[~bundle.minilm_valid_mask] = -np.inf
                encoder_used = "all-MiniLM-L6-v2_cosine"
        except Exception as exc:
            logger.warning("NL encode failed (%s); falling back to lexical.", exc)
            sims = None

    if sims is None:
        # Honest transparent lexical fallback over title + genres + pre-cutoff tags
        tokens = [t for t in q.lower().replace("-", " ").split() if len(t) >= 2]
        if not tokens:
            return [], "lexical_fallback"
        scores = np.zeros(bundle.n_items, dtype=np.float32)
        for ix in range(bundle.n_items):
            hay = (
                bundle.movie_titles[ix].lower()
                + " "
                + bundle.movie_genres_str[ix].lower().replace("|", " ")
                + " "
                + " ".join(bundle.movie_tag_sets[ix])
            )
            hits = sum(1 for tok in tokens if tok in hay)
            if hits > 0:
                scores[ix] = float(hits) / float(len(tokens)) + 0.01 * math.log1p(float(bundle.i_train_pop[ix]))
        sims = np.where(scores > 0, scores, -np.inf).astype(np.float32)

    k = min(limit, int(np.sum(np.isfinite(sims))))
    if k <= 0:
        return [], encoder_used
    top_ix = np.argpartition(sims, -k)[-k:]
    order = top_ix[np.lexsort((top_ix, -sims[top_ix]))]
    mids = [int(bundle.idx_to_movie_id[int(i)]) for i in order.tolist()]
    movies = db.scalars(select(Movie).where(Movie.movie_id.in_(mids))).all()
    m_map = {m.movie_id: m for m in movies}

    results: list[dict[str, Any]] = []
    for i_raw in order.tolist():
        mid = int(bundle.idx_to_movie_id[int(i_raw)])
        mv = m_map.get(mid)
        if mv is None:
            continue
        results.append(
            {
                "movie": movie_to_card(mv).model_dump(),
                "score": round(float(sims[int(i_raw)]), 4),
            }
        )
    return results, encoder_used


def compute_group_recommendations(
    recommender: OnlineRecommender,
    members: list[dict[str, Any]],
    *,
    genres: list[str] | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    hidden_ids: list[int] | None = None,
    n: int = 8,
) -> dict[str, Any]:
    """Score 2–4 members independently and compare Average vs. Least-Misery consensus."""
    b = recommender.bundle
    all_rated: set[int] = set(hidden_ids or [])
    for mem in members:
        for r in mem.get("ratings", []):
            all_rated.add(int(r["movie_id"]))

    pool_n = max(40, n * 5)
    member_scores: list[dict[int, float]] = []
    member_items: list[dict[int, Any]] = []
    union_ids: set[int] = set()

    for mem in members:
        ur = [{"movie_id": int(r["movie_id"]), "rating": float(r["rating"])} for r in mem.get("ratings", [])]
        recs = recommender.recommend(
            ur,
            filters=RecommendationFilters(
                genres=genres,
                min_year=min_year,
                max_year=max_year,
                hidden_movie_ids=sorted(all_rated),
            ),
            n=pool_n,
        )
        s_map = {it.movie_id: float(it.score) for it in recs}
        i_map = {it.movie_id: it for it in recs}
        member_scores.append(s_map)
        member_items.append(i_map)
        union_ids.update(s_map.keys())

    # Build normalized per-member scores (z-score or min-max inside pool so scales are comparable)
    def _norm_map(sm: dict[int, float]) -> dict[int, float]:
        if not sm:
            return {}
        vals = np.array(list(sm.values()), dtype=np.float64)
        lo, hi = float(vals.min()), float(vals.max())
        span = hi - lo if (hi - lo) > 1e-8 else 1.0
        return {k: (v - lo) / span for k, v in sm.items()}

    norm_maps = [_norm_map(sm) for sm in member_scores]
    names = [str(m.get("name", f"Member {i + 1}")) for i, m in enumerate(members)]

    rows = []
    for mid in union_ids:
        if mid in all_rated:
            continue
        per_m = [round(float(nm.get(mid, 0.0)), 4) for nm in norm_maps]
        avg_s = float(np.mean(per_m))
        lm_s = float(np.min(per_m))
        spread = float(max(per_m) - min(per_m))
        ref_item = next((im[mid] for im in member_items if mid in im), None)
        if ref_item is None:
            continue
        rows.append(
            {
                "movie_id": mid,
                "title": ref_item.title,
                "year": ref_item.year,
                "genres": ref_item.genres,
                "average_score": round(avg_s, 4),
                "least_misery_score": round(lm_s, 4),
                "fairness_spread": round(spread, 4),
                "member_scores": {names[i]: per_m[i] for i in range(len(names))},
                "train_pop": float(b.i_train_pop[b.movie_id_to_idx[mid]]) if mid in b.movie_id_to_idx else 0.0,
            }
        )

    avg_top = sorted(rows, key=lambda x: (-x["average_score"], x["movie_id"]))[:n]
    lm_top = sorted(rows, key=lambda x: (-x["least_misery_score"], -x["average_score"], x["movie_id"]))[:n]
    for rk, it in enumerate(avg_top, 1):
        it["rank"] = rk
    for rk, it in enumerate(lm_top, 1):
        it["rank"] = rk

    avg_ids = {x["movie_id"] for x in avg_top}
    lm_ids = {x["movie_id"] for x in lm_top}
    return {
        "status": "demo-only",
        "members": names,
        "average": avg_top,
        "least_misery": lm_top,
        "overlap_count": len(avg_ids & lm_ids),
        "avg_mean_spread": round(float(np.mean([x["fairness_spread"] for x in avg_top])), 4) if avg_top else 0.0,
        "least_misery_mean_spread": round(float(np.mean([x["fairness_spread"] for x in lm_top])), 4) if lm_top else 0.0,
    }


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Bounded Jensen-Shannon divergence in [0, 1] (base-2 log)."""
    ps = p.sum()
    qs = q.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    pn = p / ps
    qn = q / qs
    m = 0.5 * (pn + qn)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(np.clip(0.5 * _kl(pn, m) + 0.5 * _kl(qn, m), 0.0, 1.0))


def compute_taste_profile(
    rating_items: list[tuple[float, int | None, list[str], float]],
    *,
    genre_vocab: tuple[str, ...],
) -> dict[str, Any]:
    """Compute genre mix, favorite release eras, and older-vs-recent taste drift (JSD + year shift).

    ``rating_items`` must be ordered chronologically (oldest -> newest):
    ``(rating, release_year_or_None, genres_list, timestamp_float)``.
    """
    n = len(rating_items)
    if n == 0:
        return {
            "status": "demo-only",
            "total_ratings": 0,
            "mean_rating": 0.0,
            "genre_mix": [],
            "favorite_eras": [],
            "drift_detector": {
                "method": "Jensen-Shannon Divergence (genre distribution) + mean release-year shift",
                "js_divergence": 0.0,
                "year_shift": 0.0,
                "drift_detected": False,
                "summary": "Rate at least 4 movies to detect taste drift between older and recent ratings.",
                "older_count": 0,
                "recent_count": 0,
                "older_top_genres": [],
                "recent_top_genres": [],
            },
        }

    g_to_i = {g: idx for idx, g in enumerate(genre_vocab)}
    g_counts = Counter()
    g_pos_counts = Counter()
    era_counts = Counter()
    era_sums: dict[str, float] = {}

    for r, yr, gs, _ in rating_items:
        for g in gs:
            g_counts[g] += 1
            if r >= 4.0:
                g_pos_counts[g] += 1
        if yr is not None:
            dec = f"{(int(yr) // 10) * 10}s"
            era_counts[dec] += 1
            era_sums[dec] = era_sums.get(dec, 0.0) + float(r)

    tot_g = max(1, sum(g_counts.values()))
    genre_mix = [
        {
            "genre": g,
            "count": int(cnt),
            "share_pct": round(100.0 * cnt / tot_g, 1),
            "liked_count": int(g_pos_counts[g]),
        }
        for g, cnt in g_counts.most_common(12)
    ]
    favorite_eras = [
        {
            "decade": dec,
            "count": int(cnt),
            "mean_rating": round(era_sums[dec] / cnt, 2),
        }
        for dec, cnt in sorted(era_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Drift detector: split chronologically oldest half vs recent half
    if n < 4:
        drift = {
            "method": "Jensen-Shannon Divergence (genre distribution) + mean release-year shift",
            "js_divergence": 0.0,
            "year_shift": 0.0,
            "drift_detected": False,
            "summary": "Need at least 4 chronological ratings to compare older vs. recent taste.",
            "older_count": n,
            "recent_count": 0,
            "older_top_genres": [g for g, _ in g_counts.most_common(3)],
            "recent_top_genres": [],
        }
    else:
        mid = n // 2
        older = rating_items[:mid]
        recent = rating_items[mid:]
        p_old = np.zeros(len(genre_vocab), dtype=np.float64)
        p_rec = np.zeros(len(genre_vocab), dtype=np.float64)
        c_old, c_rec = Counter(), Counter()
        y_old, y_rec = [], []

        for r, yr, gs, _ in older:
            w = max(0.2, r - 2.0) if r >= 3.0 else 0.1
            for g in gs:
                c_old[g] += 1
                if g in g_to_i:
                    p_old[g_to_i[g]] += w
            if yr is not None:
                y_old.append(yr)
        for r, yr, gs, _ in recent:
            w = max(0.2, r - 2.0) if r >= 3.0 else 0.1
            for g in gs:
                c_rec[g] += 1
                if g in g_to_i:
                    p_rec[g_to_i[g]] += w
            if yr is not None:
                y_rec.append(yr)

        jsd = _js_divergence(p_old, p_rec)
        y_shift = (float(np.mean(y_rec)) - float(np.mean(y_old))) if (y_old and y_rec) else 0.0
        detected = bool(jsd >= 0.25 or abs(y_shift) >= 8.0)
        if detected:
            summary = f"Taste drift detected (JSD={jsd:.2f}, era shift={y_shift:+.1f} yrs): recent ratings shifted toward {', '.join(g for g, _ in c_rec.most_common(2)) or 'new genres'}."
        else:
            summary = f"Taste is relatively stable (JSD={jsd:.2f}, era shift={y_shift:+.1f} yrs)."
        drift = {
            "method": "Jensen-Shannon Divergence (genre distribution) + mean release-year shift",
            "js_divergence": round(jsd, 4),
            "year_shift": round(y_shift, 2),
            "drift_detected": detected,
            "summary": summary,
            "older_count": len(older),
            "recent_count": len(recent),
            "older_top_genres": [g for g, _ in c_old.most_common(3)],
            "recent_top_genres": [g for g, _ in c_rec.most_common(3)],
        }

    return {
        "status": "demo-only",
        "total_ratings": n,
        "mean_rating": round(float(np.mean([x[0] for x in rating_items])), 2),
        "genre_mix": genre_mix,
        "favorite_eras": favorite_eras,
        "drift_detector": drift,
    }


def pick_surprise_movie(
    recommender: OnlineRecommender,
    user_ratings: list[dict[str, Any]],
    hidden_ids: list[int],
    *,
    genres: list[str] | None = None,
) -> dict[str, Any] | None:
    """Return a single relevant long-tail pick (low popularity percentile, high model score)."""
    b = recommender.bundle
    pos_pops = b.i_train_pop[b.i_train_pop > 0]
    pop_cap = float(np.percentile(pos_pops, 75)) if pos_pops.size > 0 else 100.0

    pool = recommender.recommend(
        user_ratings,
        filters=RecommendationFilters(genres=genres, hidden_movie_ids=hidden_ids),
        n=50,
    )
    if not pool:
        return None
    # Prefer strictly long-tail items inside top-50 personalized recommendations
    long_tail = [it for it in pool if it.train_pop <= pop_cap and it.shrunk_mean >= 3.2]
    chosen = long_tail[0] if long_tail else min(pool[min(5, len(pool) - 1) :], key=lambda x: x.train_pop)
    pct = float(np.mean(pos_pops <= chosen.train_pop) * 100.0) if pos_pops.size > 0 else 0.0
    return {
        "status": "demo-only",
        "long_tail_threshold_pop": round(pop_cap, 1),
        "popularity_percentile": round(pct, 1),
        "item": {
            "rank": chosen.rank,
            "movie_id": chosen.movie_id,
            "title": chosen.title,
            "year": chosen.year,
            "genres": chosen.genres,
            "score": chosen.score,
            "has_overview": chosen.has_overview,
            "train_pop": chosen.train_pop,
            "shrunk_mean": chosen.shrunk_mean,
            "reasons": [{"kind": r.kind, "text": r.text, "detail": r.detail} for r in chosen.reasons],
        },
    }


def load_admin_model_comparison(repo_root: Path) -> dict[str, Any]:
    """Load verified saved test_s10k model metrics & Holm-corrected tests (zero invented numbers)."""
    cap_path = repo_root / "reports" / "capstone_analysis_summary.json"
    pairwise: list[dict[str, Any]] = []
    if cap_path.exists():
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        pairwise = cap.get("pairwise_stats", [])[:10]

    # Parse real verified rows directly from reports/MASTER_RESULTS.md table!
    master_md = repo_root / "reports" / "MASTER_RESULTS.md"
    models: list[dict[str, Any]] = []
    if master_md.exists():
        for line in master_md.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|") or "---" in line or "Test NDCG@10" in line:
                continue
            parts = [p.strip().strip("*`") for p in line.strip().strip("|").split("|")]
            if len(parts) < 13:
                continue
            # Only parse Section 1 unified ML-20M leaderboard rows (col 3 is float or mean±std)
            def _num(s: str) -> float | None:
                s = s.replace("—", "").strip()
                if not s:
                    return None
                try:
                    return float(s.split("±")[0].strip())
                except ValueError:
                    return None

            ndcg = _num(parts[3])
            if ndcg is None:
                continue
            models.append(
                {
                    "stage": parts[0],
                    "experiment": parts[1],
                    "model": parts[2],
                    "ndcg@10": ndcg,
                    "ndcg_display": parts[3],
                    "recall@10": _num(parts[4]),
                    "recall@20": _num(parts[5]),
                    "coverage@10": _num(parts[9]),
                    "ild@10": _num(parts[10]),
                    "novelty@10": _num(parts[11]),
                    "gini@10": _num(parts[12]),
                }
            )
    return {
        "status": "evaluated",
        "protocol": "ML-20M per-user chronological 70/10/20, full-catalogue unseen ranking, test_s10k (n=9,801 eval users)",
        "source": "reports/MASTER_RESULTS.md & reports/capstone_analysis_summary.json",
        "models": models,
        "pairwise_stats": pairwise,
    }
