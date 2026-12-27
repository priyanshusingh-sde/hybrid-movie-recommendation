"""Export the versioned ML-20M serving bundle and benchmark stateless recommend() latency."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import ContentFeatures
from recsys.fusion.features import ScoreNormalizer, build_train_stats
from recsys.logger import get_logger
from recsys.models.candidates import infer_scorable_item_mask
from recsys.models.cf import BPRMFScorer, EASEScorer, ImplicitALSScorer, ItemKNNAdjustedCosine, UserKNNPearson
from recsys.models.extra_signals import CoRatingGraphScorer, TrainTagTFIDFScorer
from recsys.models.non_personalized import GlobalPopularityScorer
from recsys.serve import (
    BUNDLE_VERSION,
    OnlineRecommender,
    RecommendationFilters,
    export_serving_bundle,
    load_serving_bundle,
)

logger = get_logger("recsys.reports.export_serve")

CF_DIR = Path("artifacts/cf_ml20m")
EMB_DIR = Path("data/processed/ml-20m/embeddings")
NORM_PATH = Path("artifacts/meta_ml20m/score_normalizer.joblib")
LGBM_PATH = Path("artifacts/fusion_ml20m/e9_lgbm_best.txt")
LGBM_META_PATH = Path("artifacts/fusion_ml20m/e9_lgbm_best.meta.json")
PROC_DIR = Path("data/processed/ml-20m")
OUT_DIR = Path("artifacts/serve/ml-20m_v1.0.0")


def main() -> None:
    import lightgbm as lgb

    t0 = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    global_t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"

    logger.info("Loading ML-20M processed bundle & split...")
    ds = _load_bundle_fast(cfg)
    raw_tags = ds.tags
    movies_df = pq.read_table(PROC_DIR / "movies.parquet").to_pandas()
    links_df = pq.read_table(PROC_DIR / "links.parquet").to_pandas() if (PROC_DIR / "links.parquet").exists() else None
    ov_df = pq.read_table(PROC_DIR / "movie_overviews.parquet").to_pandas() if (PROC_DIR / "movie_overviews.parquet").exists() else None
    split = split_dataset(ds, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    del ds
    gc.collect()

    logger.info("Computing train-only item & popularity stats...")
    train_stats = build_train_stats(split, overviews_df=ov_df, user_demographics=None, dataset_name=cfg.dataset.name, shrunk_m=20.0)

    logger.info("Loading Stage 1 CF models & fitting graph/tag sparse matrices...")
    ease = EASEScorer.load(CF_DIR / "ease.joblib")
    ease.name = "ease"
    iknn = ItemKNNAdjustedCosine.load(CF_DIR / "item_knn_adj_cosine.joblib")
    iknn.name = "item_knn"
    uknn = UserKNNPearson.load(CF_DIR / "user_knn_pearson.joblib")
    uknn.name = "user_knn"
    als = ImplicitALSScorer.load(CF_DIR / "implicit_als.joblib")
    als.name = "implicit_als"
    bpr = BPRMFScorer.load(CF_DIR / "bpr_mf.joblib")
    bpr.name = "bpr_mf"
    graph = CoRatingGraphScorer(min_coratings=30, max_hops=1, top_k_neighbors=100, max_active_items=4000, chunk_size=512, name="graph_L30_h1").fit(split)
    tag_sc = TrainTagTFIDFScorer(raw_tags, global_cutoff=global_t1, max_features=20_000, min_df=2, enforce_user_cutoff=True, name="train_tags_tfidf").fit(split)
    pop_sc = GlobalPopularityScorer().fit(split)
    pop_sc.name = "global_pop"

    tfidf_mat = sparse.load_npz(EMB_DIR / "e4b_tfidf_title_plot.npz").tocsr().astype(np.float32)
    minilm_emb = np.load(EMB_DIR / "e4d_all-MiniLM-L6-v2_full.npy").astype(np.float32)
    tags_mat = tag_sc.features_.matrix.tocsr().astype(np.float32) if tag_sc.features_ is not None else None

    # Build exact scorable masks matching run_candidates_ml20m.py
    masks: dict[str, np.ndarray] = {}
    for sc in (ease, iknn, uknn, als, bpr, graph, tag_sc):
        masks[sc.name] = infer_scorable_item_mask(sc, split)
    masks["tfidf_title_plot"] = np.asarray(tfidf_mat.getnnz(axis=1) > 0, dtype=bool)
    masks["minilm_full"] = np.linalg.norm(minilm_emb, axis=1) > 1e-8
    tr_items = np.unique(split.train["item_idx"].to_numpy(dtype=np.int32))
    pop_mask = np.zeros(split.n_items, dtype=bool)
    pop_mask[tr_items] = True
    masks["global_pop"] = pop_mask

    slot_names = (
        "ease", "item_knn", "user_knn", "implicit_als", "bpr_mf",
        "graph_L30_h1", "tfidf_title_plot", "minilm_full", "train_tags_tfidf", "global_pop",
    )

    normalizer = ScoreNormalizer.load(NORM_PATH)
    meta = json.loads(LGBM_META_PATH.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(LGBM_PATH))
    feature_cols = list(meta["feature_cols"])

    logger.info("Exporting versioned serving bundle -> %s ...", OUT_DIR)
    bdir = export_serving_bundle(
        OUT_DIR,
        dataset_name="ml-20m",
        movies_df=movies_df,
        train_stats=train_stats,
        booster=booster,
        feature_cols=feature_cols,
        normalizer=normalizer,
        scorable_masks=masks,
        slot_names=slot_names,
        links_df=links_df,
        overviews_df=ov_df,
        raw_tags_df=raw_tags,
        global_t1=global_t1,
        relevant_threshold=cfg.eval.relevant_threshold,
        als_scorer=als,
        bpr_scorer=bpr,
        ease_scorer=ease,
        item_knn_scorer=iknn,
        user_knn_scorer=uknn,
        graph_scorer=graph,
        global_pop_scores=pop_sc.scores_,
        tfidf_matrix=tfidf_mat,
        tags_matrix=tags_mat,
        minilm_embeddings=minilm_emb,
        per_scorer_k=150,
        popular_k=50,
        bundle_version=BUNDLE_VERSION,
    )
    export_s = time.perf_counter() - t0
    del split, ease, iknn, uknn, als, bpr, graph, tag_sc, tfidf_mat, minilm_emb, tags_mat
    gc.collect()

    # Load & verify checksums + latency benchmark
    t_ld = time.perf_counter()
    bundle = load_serving_bundle(bdir, require_no_demographics=True, verify_hashes=True)
    load_s = time.perf_counter() - t_ld
    rec = OnlineRecommender(bundle)
    logger.info(
        "Loaded & SHA-256 verified bundle %s v%s (%.2f MB) in %.2fs | active_model=%s (uses_demo=%s)",
        bundle.dataset_name, bundle.bundle_version, bundle.manifest["total_size_mb"],
        load_s, bundle.active_model_file, bundle.active_model_uses_demographics,
    )

    # Empty-rating fallback demo (Sci-Fi)
    t_e = time.perf_counter()
    fb = rec.recommend({}, filters=RecommendationFilters(genres=["Sci-Fi"]), n=5)
    fb_ms = (time.perf_counter() - t_e) * 1000.0

    # Brand-new user demo (pick 6 iconic Sci-Fi/Thriller movie_ids present in catalog)
    scifi_ids = bundle.movies.loc[bundle.movies["genres"].str.contains("Sci-Fi", na=False)].sort_values("train_pop", ascending=False).head(15)["movie_id"].tolist()
    demo_ratings = {int(scifi_ids[0]): 5.0, int(scifi_ids[1]): 5.0, int(scifi_ids[2]): 4.5, int(scifi_ids[4]): 4.0, int(scifi_ids[8]): 2.0}
    hide_ids = [int(scifi_ids[3])]
    demo_recs = rec.recommend(demo_ratings, filters=RecommendationFilters(hidden_movie_ids=hide_ids), n=10)

    # Latency benchmark across 20 varied brand-new user histories (3 to 30 ratings)
    rng = np.random.default_rng(42)
    top_mids = bundle.movies.sort_values("train_pop", ascending=False).head(1000)["movie_id"].tolist()
    latencies: list[float] = []
    stage_totals: dict[str, list[float]] = {}
    for q in range(20):
        k_r = int(rng.choice([3, 5, 10, 15, 25]))
        chosen = rng.choice(top_mids, size=k_r, replace=False).tolist()
        ur = {int(mid): float(rng.choice([2.0, 3.0, 4.0, 4.5, 5.0])) for mid in chosen}
        out_q = rec.recommend(ur, n=10)
        assert len(out_q) == 10
        latencies.append(rec.last_latency_ms_)
        for sk, sv in rec.last_timings_ms_.items():
            stage_totals.setdefault(sk, []).append(sv)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    mx = float(np.max(latencies))
    mn = float(np.mean(latencies))
    logger.info("Latency across 20 brand-new users (full 27,278 catalog): mean=%.1fms | p50=%.1fms | p95=%.1fms | max=%.1fms", mn, p50, p95, mx)

    lines = [
        "# Versioned Serving Bundle & Online Latency Report (`ML-20M`)",
        "",
        f"- **Bundle directory:** `{bdir}` (gitignored)",
        f"- **Version:** `{bundle.bundle_version}` | **Dataset:** `{bundle.dataset_name}` | **Items:** `{bundle.n_items:,}`",
        f"- **Bundle size:** **`{bundle.manifest['total_size_mb']} MB`** (SHA-256 verified on load, zero 138k-user training matrices)",
        f"- **Active LambdaMART model:** `{bundle.active_model_file}` (`{len(bundle.feature_cols)}` features, `uses_demographics={bundle.active_model_uses_demographics}`)",
        f"- **Export time:** `{export_s:.1f}s` | **Cold bundle load (+ SHA-256 verify):** `{load_s:.2f}s`",
        "",
        "## 1. Stateless `recommend()` Latency (`n=20` Brand-New Users, Full `27,278`-Movie Catalogue)",
        "",
        "| Metric | Value | Target |",
        "| --- | ---: | ---: |",
        f"| Mean latency | **`{mn:.1f} ms`** | `< 1,000 ms` |",
        f"| Median (`p50`) | **`{p50:.1f} ms`** | `< 1,000 ms` |",
        f"| `p95` latency | **`{p95:.1f} ms`** | `< 1,000 ms` |",
        f"| Max latency | **`{mx:.1f} ms`** | `< 1,000 ms` |",
        f"| Empty-rating genre fallback | **`{fb_ms:.1f} ms`** | `< 1,000 ms` |",
        "",
        "### Mean Per-Stage Breakdown",
        "| Stage | Mean (ms) |",
        "| --- | ---: |",
    ]
    for sk, vals in stage_totals.items():
        lines.append(f"| `{sk}` | `{float(np.mean(vals)):.1f}` |")

    lines.extend([
        "",
        "## 2. Sample Live Recommendation Output (Brand-New Sci-Fi Fan, Zero Retraining)",
        "",
        f"> Rated `{len(demo_ratings)}` movies (excluded); hidden `{hide_ids}` (excluded).",
        "",
        "| Rank | Movie | Genres | Score | Truthful Reasons (≤ 3) |",
        "| ---: | --- | --- | ---: | --- |",
    ])
    for item in demo_recs[:5]:
        rs = " · ".join(r.text for r in item.reasons)
        lines.append(f"| {item.rank} | {item.title} ({item.year}) | {', '.join(item.genres[:3])} | `{item.score:.3f}` | {rs} |")

    lines.extend([
        "",
        "## 3. Empty-Rating Fallback Demo (`genres=['Sci-Fi']`)",
        "",
        "| Rank | Movie | Popularity | Shrunk Mean | Reasons |",
        "| ---: | --- | ---: | ---: | --- |",
    ])
    for item in fb:
        rs = " · ".join(r.text for r in item.reasons)
        lines.append(f"| {item.rank} | {item.title} ({item.year}) | {int(item.train_pop):,} | `{item.shrunk_mean:.3f}` | {rs} |")

    lines.append("")
    Path("reports/serve_bundle_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote reports/serve_bundle_report.md")


if __name__ == "__main__":
    main()
