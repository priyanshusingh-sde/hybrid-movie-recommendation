"""RQ1 ML-20M benchmark: E4a/E4b/E4c/E4d encoders (title vs title+plot) + E5(a/b/c) profiles.

Selects winning encoder strictly on VALIDATION NDCG@10 (never test!).
Reports cold items separately (H1) and slices by has_overview (True vs False).
Caches all L2-normalized embedding matrices + version metadata under data/processed/ml-20m/embeddings/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import FullCatalogEvaluator, sample_eval_users
from recsys.eval.ranking import hit_rate_at_k, ndcg_at_k, recall_at_k
from recsys.eval.runner import _append_ledger, _compute_split_data_hash, _get_git_info, _load_bundle_fast, _serialize_config
from recsys.eval.tables import build_e1_e15_tables
from recsys.features.content import ContentFeatures
from recsys.features.encoders import (
    build_movie_texts,
    encode_genre_multihot,
    encode_llr_word2vec,
    encode_sentence_embeddings,
    encode_tfidf,
)
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.content_profiles import (
    ProfileMeanCenteredScorer,
    ProfileMultiInterestKMeansScorer,
    ProfileRecencyScorer,
)
from recsys.seed import set_seed

logger = get_logger("recsys.reports.rq1")

VAL_SAMPLE_N = 2_000
TEST_SAMPLE_N = 10_000
SAMPLE_SEED = 42
CACHE_DIR = Path("data/processed/ml-20m/embeddings")


def _eval_has_overview_slice(
    scorer: BaseScorer,
    split: Any,
    has_overview: np.ndarray,
    users: list[int],
    *,
    part: str,
    mask_val: bool,
) -> dict[str, dict[str, Any]]:
    """Slice NDCG@10 / Recall@10 / HR@10 by whether target relevant movies have Wikipedia plots."""
    seen_map = split.seen_items_by_user(include_val=(part == "test" and mask_val))
    rel_map = split.relevant_items_by_user(part=part, threshold=split.relevant_threshold)
    ov_set = set(np.flatnonzero(has_overview).tolist())

    res: dict[str, list[tuple[float, float, float]]] = {"has_overview_true": [], "has_overview_false": []}
    for start in range(0, len(users), 256):
        bu = np.asarray(users[start : start + 256], dtype=np.int32)
        smat = scorer.score_batch(bu)
        for ri, u in enumerate(bu.tolist()):
            rel = rel_map.get(u, set())
            if not rel:
                continue
            row = smat[ri].copy()
            exc = seen_map.get(u)
            if exc:
                row[np.fromiter(exc, dtype=np.int64, count=len(exc))] = -np.inf
            idx = np.argpartition(row, -10)[-10:]
            order = np.lexsort((idx, -row[idx]))
            top10 = idx[order].astype(np.int32).tolist()

            rel_t = rel & ov_set
            rel_f = rel - ov_set
            if rel_t:
                res["has_overview_true"].append((ndcg_at_k(top10, rel_t, 10), recall_at_k(top10, rel_t, 10), hit_rate_at_k(top10, rel_t, 10)))
            if rel_f:
                res["has_overview_false"].append((ndcg_at_k(top10, rel_f, 10), recall_at_k(top10, rel_f, 10), hit_rate_at_k(top10, rel_f, 10)))

    out: dict[str, dict[str, Any]] = {}
    for k, vals in res.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "n_users_with_targets": int(len(vals)),
                "ndcg@10": round(float(arr[:, 0].mean()), 5),
                "recall@10": round(float(arr[:, 1].mean()), 5),
                "hit_rate@10": round(float(arr[:, 2].mean()), 5),
            }
        else:
            out[k] = {"n_users_with_targets": 0, "ndcg@10": None, "recall@10": None, "hit_rate@10": None}
    return out


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading ML-20M processed bundle & Wikipedia overviews...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    data_hash = _compute_split_data_hash(split)
    git_commit, git_dirty = _get_git_info()

    ov_path = Path("data/processed/ml-20m/movie_overviews.parquet")
    overviews_df = pq.read_table(ov_path).to_pandas() if ov_path.exists() else None
    tb_title = build_movie_texts(split.items, overviews_df, mode="title_only")
    tb_tplot = build_movie_texts(split.items, overviews_df, mode="title_plot")
    tb_full = build_movie_texts(split.items, overviews_df, mode="full")
    logger.info("Overviews available: %d / %d movies (has_overview=True)", tb_full.n_with_overview, split.n_items)

    # --- Build / Load all E4 encoders (cached, L2-normalized, version metadata saved) ---
    encoders: list[tuple[str, str, ContentFeatures, dict[str, Any]]] = []
    f_g, m_g = encode_genre_multihot(split, cache_dir=CACHE_DIR)
    encoders.append(("E4a", "genre_multihot", f_g, m_g))

    f_t_to, m_t_to = encode_tfidf(split, tb_title.texts, input_mode="title_only", max_features=20000, min_df=2, cache_dir=CACHE_DIR)
    encoders.append(("E4b", "tfidf_title_only", f_t_to, m_t_to))
    f_t_tp, m_t_tp = encode_tfidf(split, tb_tplot.texts, input_mode="title_plot", max_features=20000, min_df=2, cache_dir=CACHE_DIR)
    encoders.append(("E4b", "tfidf_title_plot", f_t_tp, m_t_tp))

    f_w, m_w = encode_llr_word2vec(split, tb_tplot.texts, input_mode="title_plot", vector_size=128, min_df=2, epochs=6, seed=42, cache_dir=CACHE_DIR)
    encoders.append(("E4c", "llr_word2vec_title_plot", f_w, m_w))

    # E4d sentence encoders (check import availability)
    st_models = [
        ("all-MiniLM-L6-v2", "title_only", tb_title.texts),
        ("all-MiniLM-L6-v2", "full", tb_full.texts),
        ("BAAI/bge-small-en-v1.5", "full", tb_full.texts),
        ("all-mpnet-base-v2", "full", tb_full.texts),
    ]
    for model_name, mode, txts in st_models:
        try:
            f_st, m_st = encode_sentence_embeddings(
                model_name, txts, input_mode=mode, cache_dir=CACHE_DIR, batch_size=64, max_words=180, overlap_words=30
            )
            label = f"{model_name.split('/')[-1]}_{mode}"
            encoders.append(("E4d", label, f_st, m_st))
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping E4d %s (%s): %s", model_name, mode, exc)

    # --- Evaluate ALL E4 encoders on VALIDATION NDCG@10 with E5a (mean-centred) ---
    evaluator = FullCatalogEvaluator(cfg.eval, diversity_features=f_g, batch_size=256)
    val_users_sample, _ = sample_eval_users(split.eval_users("val"), sample_n=VAL_SAMPLE_N, seed=SAMPLE_SEED)
    test_users_sample, _ = sample_eval_users(split.eval_users("test"), sample_n=TEST_SAMPLE_N, seed=SAMPLE_SEED)

    e4_rows: list[dict[str, Any]] = []
    best_enc_tuple: tuple[str, str, ContentFeatures, dict[str, Any]] | None = None
    best_val_ndcg = -1.0

    for eid, label, feats, meta in encoders:
        t0 = time.perf_counter()
        scorer = ProfileMeanCenteredScorer(feats, name=f"{eid}_{label}").fit(split)
        rep = evaluator.evaluate(scorer, split, part="val", sample_n_users=VAL_SAMPLE_N, sample_seed=SAMPLE_SEED)
        ov_sl = _eval_has_overview_slice(scorer, split, tb_full.has_overview, val_users_sample, part="val", mask_val=False)
        row = {
            "exp": eid,
            "encoder": label,
            "val_ndcg@10": rep.metrics["ndcg@10"],
            "val_recall@10": rep.metrics["recall@10"],
            "val_recall@20": rep.metrics["recall@20"],
            "val_coverage@10": rep.metrics["coverage@10"],
            "val_cold_ndcg@10": rep.slices["item_warmth"]["cold"]["ndcg@10"],
            "val_cold_n_users": rep.slices["item_warmth"]["cold"]["n_users_with_targets"],
            "has_ov_true_ndcg@10": ov_sl["has_overview_true"]["ndcg@10"],
            "has_ov_false_ndcg@10": ov_sl["has_overview_false"]["ndcg@10"],
            "zero_centered_fallback_users": scorer.n_zero_centered_fallback_users_,
            "encode_s": meta.get("elapsed_s"),
            "eval_s": round(time.perf_counter() - t0, 2),
            "meta": meta,
        }
        e4_rows.append(row)
        logger.info(
            "VAL %s | %-34s -> NDCG@10=%.5f | Rec@10=%.5f | Cold=%.5f | Cov=%.4f (%.1fs)",
            eid, label, rep.metrics["ndcg@10"], rep.metrics["recall@10"],
            rep.slices["item_warmth"]["cold"]["ndcg@10"] or 0.0,
            rep.metrics["coverage@10"], row["eval_s"],
        )
        if rep.metrics["ndcg@10"] > best_val_ndcg:
            best_val_ndcg = rep.metrics["ndcg@10"]
            best_enc_tuple = (eid, label, feats, meta)

    assert best_enc_tuple is not None
    win_eid, win_label, win_feats, win_meta = best_enc_tuple
    logger.info("WINNER encoder on validation NDCG@10: %s (%s) = %.5f", win_label, win_eid, best_val_ndcg)

    # --- E5 profile comparison using the WINNING encoder on VALIDATION ---
    e5_rows: list[dict[str, Any]] = []
    # (a) Mean-centred
    s_a = ProfileMeanCenteredScorer(win_feats, name=f"E5a_centered_{win_label}").fit(split)
    r_a = evaluator.evaluate(s_a, split, part="val", sample_n_users=VAL_SAMPLE_N, sample_seed=SAMPLE_SEED)
    e5_rows.append({"profile": "E5a_mean_centered", "params": {"zero_centered_fallback_users": s_a.n_zero_centered_fallback_users_}, "val_ndcg@10": r_a.metrics["ndcg@10"], "val_recall@10": r_a.metrics["recall@10"], "val_cold_ndcg@10": r_a.slices["item_warmth"]["cold"]["ndcg@10"], "val_coverage@10": r_a.metrics["coverage@10"]})

    # (b) Recency-weighted (tune half_life_days on val NDCG@10)
    best_hl, best_hl_s, best_r_b = 365.0, -1.0, None
    for hl in (90.0, 180.0, 365.0, 730.0, 1825.0):
        s_b = ProfileRecencyScorer(win_feats, half_life_days=hl, name=f"E5b_recency_{int(hl)}d").fit(split)
        r_b = evaluator.evaluate(s_b, split, part="val", sample_n_users=VAL_SAMPLE_N, sample_seed=SAMPLE_SEED)
        logger.info("VAL E5b half_life=%dd -> NDCG@10=%.5f", int(hl), r_b.metrics["ndcg@10"])
        if r_b.metrics["ndcg@10"] > best_hl_s:
            best_hl_s, best_hl, best_r_b = r_b.metrics["ndcg@10"], hl, r_b
    assert best_r_b is not None
    e5_rows.append({"profile": "E5b_recency_weighted", "params": {"half_life_days": best_hl}, "val_ndcg@10": best_r_b.metrics["ndcg@10"], "val_recall@10": best_r_b.metrics["recall@10"], "val_cold_ndcg@10": best_r_b.slices["item_warmth"]["cold"]["ndcg@10"], "val_coverage@10": best_r_b.metrics["coverage@10"]})

    # (c) Multi-interest k-means (k=2, 3)
    best_k, best_k_s, best_r_c = 2, -1.0, None
    for k_c in (2, 3):
        s_c = ProfileMultiInterestKMeansScorer(win_feats, k_clusters=k_c, seed=42, name=f"E5c_kmeans{k_c}").fit(split)
        r_c = evaluator.evaluate(s_c, split, part="val", sample_n_users=VAL_SAMPLE_N, sample_seed=SAMPLE_SEED)
        logger.info("VAL E5c kmeans k=%d -> NDCG@10=%.5f", k_c, r_c.metrics["ndcg@10"])
        if r_c.metrics["ndcg@10"] > best_k_s:
            best_k_s, best_k, best_r_c = r_c.metrics["ndcg@10"], k_c, r_c
    assert best_r_c is not None
    e5_rows.append({"profile": "E5c_multi_interest_kmeans", "params": {"k_clusters": best_k}, "val_ndcg@10": best_r_c.metrics["ndcg@10"], "val_recall@10": best_r_c.metrics["recall@10"], "val_cold_ndcg@10": best_r_c.slices["item_warmth"]["cold"]["ndcg@10"], "val_coverage@10": best_r_c.metrics["coverage@10"]})

    # Choose best E5 profile on val NDCG@10
    best_e5 = max(e5_rows, key=lambda x: x["val_ndcg@10"])
    if best_e5["profile"] == "E5a_mean_centered":
        final_model: BaseScorer = ProfileMeanCenteredScorer(win_feats, name=f"{win_label}_e5a").fit(split)
    elif best_e5["profile"] == "E5b_recency_weighted":
        final_model = ProfileRecencyScorer(win_feats, half_life_days=best_hl, name=f"{win_label}_e5b").fit(split)
    else:
        final_model = ProfileMultiInterestKMeansScorer(win_feats, k_clusters=best_k, seed=42, name=f"{win_label}_e5c").fit(split)

    # --- Single TEST evaluation of winning RQ1 content model (10k sample, Rule 2) ---
    logger.info("Evaluating winning content model (%s) ONCE on TEST (n=%d)...", final_model.name, TEST_SAMPLE_N)
    rid = f"E4E5_{win_label}_{best_e5['profile']}_ml20m_test_s10k"
    run_dir = Path("reports/experiments") / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    test_rep = evaluator.evaluate(
        final_model, split, part="test",
        sample_n_users=TEST_SAMPLE_N, sample_seed=SAMPLE_SEED,
        save_per_user_path=run_dir / "per_user.parquet",
    )
    test_ov_sl = _eval_has_overview_slice(final_model, split, tb_full.has_overview, test_users_sample, part="test", mask_val=True)

    # Map winning encoder to master E1-E15 ID (E4 genre, E5 tfidf, E7 llr, E9 sentence embeddings)
    master_eid = {"E4a": "E4", "E4b": "E5", "E4c": "E7", "E4d": "E9"}.get(win_eid, "E9")
    import yaml
    resolved_payload = _serialize_config(
        cfg,
        experiment_id=master_eid,
        model_name=final_model.name,
        model_params={"encoder": win_label, "profile": best_e5["profile"], **best_e5["params"]},
        part="test",
        sample_n_users=TEST_SAMPLE_N,
        sample_seed=SAMPLE_SEED,
        tuned=True,
        tuning_budget=len(encoders) + 7,
        tune_sample_users=VAL_SAMPLE_N,
        data_hash=data_hash,
        git_commit=git_commit,
    )
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_payload, sort_keys=False), encoding="utf-8")
    test_payload = {
        "run_id": rid,
        "experiment_id": master_eid,
        "model_name": final_model.name,
        "encoder_meta": win_meta,
        "profile_winner": best_e5,
        "has_overview_slices": test_ov_sl,
        "data_hash": data_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        **test_rep.to_summary_dict(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(test_payload, indent=2, default=str), encoding="utf-8")
    _append_ledger(Path("reports/experiment_runs.csv"), {
        "run_id": rid,
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "experiment_id": master_eid,
        "dataset": cfg.dataset.name,
        "split_strategy": split.strategy,
        "is_diagnostic_e6": False,
        "part": "test",
        "model_name": final_model.name,
        "eval_label": test_rep.evaluation_label,
        "is_sampled_users": test_rep.is_sampled_users,
        "n_users_evaluated": test_rep.n_users_evaluated,
        "n_users_skipped_no_relevant": test_rep.n_users_skipped_no_relevant,
        **{k: round(v, 6) for k, v in test_rep.metrics.items()},
        "tuning_budget": len(encoders),
        "budget_mode": "val_encoder_select",
        "tune_sample_users": VAL_SAMPLE_N,
        "seed": cfg.split.seed,
        "data_hash": data_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "runtime_s": round(time.perf_counter() - t_all, 2),
        "peak_mem_mb": "",
        "peak_rss_mb": "",
        "resolved_config_path": str(run_dir / "resolved_config.yaml"),
    })
    build_e1_e15_tables()

    # --- Write comprehensive RQ1 report ---
    lines = [
        "# RQ1 Content Encoder & User Profile Report — ML-20M (`E4a`–`E4d`, `E5a`–`E5c`)",
        "",
        f"> **Encoder selection:** chosen strictly on **validation `NDCG@10`** (`sampled users n={VAL_SAMPLE_N:,}, seed={SAMPLE_SEED}`). Zero test leakage.",
        f"> **Wikipedia coverage note:** `{tb_full.n_with_overview:,} / {split.n_items:,}` movies currently have `has_overview=True` (from the live 200-movie smoke collection); the remaining movies use the fallback `title + year + genres` text (no TMDb text used).",
        "",
        "## 1. E4 Encoder Comparison (Validation `NDCG@10`, E5a Mean-Centred Profile)",
        "",
        "| Exp | Encoder | **Val NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | Cold Items (H1) NDCG@10 (`n`) | `has_overview=True` | `has_overview=False` | Encode (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(e4_rows, key=lambda x: x["val_ndcg@10"], reverse=True):
        c_s = f"{r['val_cold_ndcg@10']:.5f} ({r['val_cold_n_users']})" if r["val_cold_ndcg@10"] is not None else "—"
        ht = f"{r['has_ov_true_ndcg@10']:.5f}" if r["has_ov_true_ndcg@10"] is not None else "—"
        hf = f"{r['has_ov_false_ndcg@10']:.5f}" if r["has_ov_false_ndcg@10"] is not None else "—"
        lines.append(
            f"| `{r['exp']}` | `{r['encoder']}` | **{r['val_ndcg@10']:.5f}** | {r['val_recall@10']:.5f} | "
            f"{r['val_recall@20']:.5f} | {r['val_coverage@10']:.5f} | {c_s} | {ht} | {hf} | {r['encode_s']} |"
        )

    lines.extend([
        "",
        f"**Selected winning encoder (val `NDCG@10`):** **`{win_label}`** (`{win_eid}`, val `NDCG@10 = {best_val_ndcg:.5f}`)",
        "",
        "## 2. E5 User Profile Comparison on Winning Encoder (Validation `NDCG@10`)",
        "",
        "| Profile | Tuned Params | **Val NDCG@10** | Recall@10 | Cold (H1) NDCG@10 | Coverage@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for er in e5_rows:
        cs = f"{er['val_cold_ndcg@10']:.5f}" if er["val_cold_ndcg@10"] is not None else "—"
        ps = ", ".join(f"{k}={v}" for k, v in er["params"].items())
        lines.append(f"| `{er['profile']}` | `{ps}` | **{er['val_ndcg@10']:.5f}** | {er['val_recall@10']:.5f} | {cs} | {er['val_coverage@10']:.5f} |")

    tm = test_rep.metrics
    tw = test_rep.slices["item_warmth"]
    lines.extend([
        "",
        f"## 3. Winning Content Model Test Result (`test`, `sampled users n={TEST_SAMPLE_N:,}, seed={SAMPLE_SEED}`)",
        "",
        "| Model | **NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Cold (H1) NDCG@10 | Warm NDCG@10 | `has_overview=True` | `has_overview=False` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `{final_model.name}` | **{tm['ndcg@10']:.5f}** | {tm['recall@10']:.5f} | {tm['recall@20']:.5f} | {tm['coverage@10']:.5f} | "
        f"{tm['ild@10']:.5f} | {tm['novelty@10']:.4f} | {tm['gini@10']:.5f} | "
        f"{tw['cold']['ndcg@10'] or 0.0:.5f} | {tw['warm']['ndcg@10'] or 0.0:.5f} | "
        f"{test_ov_sl['has_overview_true']['ndcg@10'] or 0.0:.5f} | {test_ov_sl['has_overview_false']['ndcg@10'] or 0.0:.5f} |",
        "",
        "## 4. Encoder Versions & Caching",
        "",
        "| Encoder | Backend / Model | Shape | Version Metadata |",
        "| --- | --- | --- | --- |",
    ])
    for r in e4_rows:
        mt = r["meta"]
        ver = mt.get("sentence_transformers_version") or mt.get("gensim_version") or mt.get("sklearn_version") or "unknown"
        bk = mt.get("model_name") or mt.get("backend") or r["encoder"]
        lines.append(f"| `{r['encoder']}` | `{bk}` | `{mt.get('shape')}` | `{ver}` |")
    lines.extend([
        "",
        f"- Zero-centred fallback users (all train ratings identical): `{s_a.n_zero_centered_fallback_users_:,}`",
        f"- Total elapsed: `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/rq1_e4_e5_content.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/rq1_e4_e5_summary.json").write_text(
        json.dumps({"e4_val": e4_rows, "e5_val": e5_rows, "test_winner": test_payload}, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("RQ1 report written to reports/rq1_e4_e5_content.md in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
