"""Config-driven RQ4 split comparison (random vs user-chrono vs global-time) + final-refit.

Runs identically on ML-1M and ML-20M by changing ``--config`` ONLY:
    python -u reports/run_rq4_cross_dataset.py --config configs/ml1m.yaml
    python -u reports/run_rq4_cross_dataset.py --config configs/ml20m.yaml
    python -u reports/run_rq4_cross_dataset.py --summarize

Checkpointed atomically via CheckpointManager (artifacts/checkpoints/rq4_<dataset>/).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import PipelineConfig, load_config
from recsys.data.schema import SplitBundle
from recsys.data.split_protocols import (
    canonical_order,
    global_time_split,
    primary_chronological_user_split,
    random_80_10_10_split,
)
from recsys.eval.protocol import sample_eval_users
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import GenreFeatureBuilder
from recsys.fusion.features import (
    ScoreNormalizer,
    build_train_stats,
    enrich_candidates_with_features,
    sample_meta_negatives,
)
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns, split_users_for_inner_val
from recsys.fusion.stage2 import (
    evaluate_candidate_predictions,
    fit_linear_blend_ndcg,
    fit_linear_blend_rmse,
)
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.models.cf import BPRMFScorer, EASEScorer, ImplicitALSScorer, ItemKNNAdjustedCosine, UserKNNPearson
from recsys.models.content_profiles import ProfileMeanCenteredScorer
from recsys.models.extra_signals import CoRatingGraphScorer, GenreJaccardScorer
from recsys.models.non_personalized import GlobalPopularityScorer
from recsys.prototype import _build_tfidf_content
from recsys.seed import set_seed

logger = get_logger("recsys.reports.rq4")

SAMPLE_SEED = 42


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def _scale_limits(cfg: PipelineConfig) -> dict[str, Any]:
    """Documented memory/runtime caps selected purely by catalog size (config-driven)."""
    is_large = cfg.dataset.name == "ml-20m"
    if is_large:
        return {
            "val_sample_n": 2500,
            "test_sample_n": 2500,
            "ease_max_items": 3000,
            "graph_max_items": 4000,
            "user_knn_max_ref": 3000,
            "als_iters": 5,
            "bpr_epochs": 6,
            "per_scorer_k": 100,
            "popular_k": 30,
            "sampling_notes": [
                "val_sample_n = 2,500 users (seed=42) for Stage 2 meta-training & selection",
                "test_sample_n = 2,500 users (seed=42) for final per-split evaluation",
                "EASE restricted to top 3,000 most-rated train items (8 GB RAM)",
                "CoRatingGraph restricted to top 4,000 most-rated train items, top-80 neighbors (8 GB RAM)",
                "UserKNN reference pool sampled to 3,000 users (avoids 138k x 138k matrix)",
                "ALS iterations=5, BPR epochs=6 for bounded CPU runtime",
                "Negative sampling neg_per_pos=50 (uniform) for Stage 2 meta-training",
            ],
        }
    return {
        "val_sample_n": None,  # FULL users on ML-1M!
        "test_sample_n": None,  # FULL users on ML-1M!
        "ease_max_items": 3000,
        "graph_max_items": 3000,
        "user_knn_max_ref": 4000,
        "als_iters": 8,
        "bpr_epochs": 10,
        "per_scorer_k": 100,
        "popular_k": 30,
        "sampling_notes": [
            "FULL users evaluated (zero user sampling on ML-1M)",
            "UserKNN reference pool capped at 4,000 users (out of ~6,040)",
            "Negative sampling neg_per_pos=50 (uniform) for Stage 2 meta-training",
        ],
    }


def _build_split_bundle(bundle: Any, ordered: pd.DataFrame, res: Any, *, thr: float) -> SplitBundle:
    tr = ordered.loc[res.train_mask].reset_index(drop=True)
    va = ordered.loc[res.val_mask].reset_index(drop=True)
    te = ordered.loc[res.test_mask].reset_index(drop=True)
    cut = tr.groupby("user_idx")["timestamp"].max().astype(int).to_dict() if not tr.empty else {}
    return SplitBundle(
        name=bundle.name,
        strategy=res.protocol,
        is_diagnostic_e6=bool(res.is_diagnostic_e6),
        train=tr,
        val=va,
        test=te,
        items=bundle.items,
        n_users=bundle.n_users,
        n_items=bundle.n_items,
        relevant_threshold=thr,
        user_train_cutoff=cut,
    )


def _fit_stage1(split: SplitBundle, lim: dict[str, Any], seed: int) -> tuple[list[BaseScorer], BaseScorer, Any]:
    tfidf_feats = _build_tfidf_content(split)
    pop_sc = GlobalPopularityScorer().fit(split)
    pop_sc.name = "global_pop"

    ease = EASEScorer(l2_reg=500.0, max_items=min(lim["ease_max_items"], split.n_items)).fit(split)
    item_knn = ItemKNNAdjustedCosine(k_neighbors=20, shrinkage=20.0, min_overlap=2).fit(split)
    item_knn.name = "item_knn"
    user_knn = UserKNNPearson(k_neighbors=60, shrinkage=20.0, min_overlap=2, max_ref_users=lim["user_knn_max_ref"], seed=seed).fit(split)
    user_knn.name = "user_knn"
    als = ImplicitALSScorer(factors=32, alpha=15.0, reg=10.0, iterations=lim["als_iters"], seed=seed).fit(split)
    als.name = "implicit_als"
    bpr = BPRMFScorer(factors=32, lr=0.01, reg=0.01, epochs=lim["bpr_epochs"], seed=seed).fit(split)
    bpr.name = "bpr_mf"
    graph = CoRatingGraphScorer(min_coratings=20, max_hops=1, top_k_neighbors=80, max_active_items=min(lim["graph_max_items"], split.n_items), name="graph_L20_h1").fit(split)
    content_tf = ProfileMeanCenteredScorer(tfidf_feats, name="tfidf_title_genres").fit(split)
    genre_jac = GenreJaccardScorer(name="genre_jaccard").fit(split)

    scorers: list[BaseScorer] = [ease, item_knn, user_knn, als, bpr, graph, content_tf, genre_jac]
    return scorers, pop_sc, tfidf_feats


def _run_one_split(
    split_label: str,
    split: SplitBundle,
    cfg: PipelineConfig,
    lim: dict[str, Any],
    *,
    do_final_refit: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    peak_rss = _rss_mb()

    def _track_rss() -> None:
        nonlocal peak_rss
        peak_rss = max(peak_rss, _rss_mb())

    genre_feats = GenreFeatureBuilder().fit_transform(split)
    scorers, pop_sc, tfidf_feats = _fit_stage1(split, lim, SAMPLE_SEED)
    cand_names = tuple(s.name for s in scorers) + (pop_sc.name,)
    masks = {s.name: infer_scorable_item_mask(s, split) for s in scorers + [pop_sc]}
    _track_rss()

    gen = CandidateGenerator(
        scorers, per_scorer_k=lim["per_scorer_k"], max_candidates=None,
        popular_scorer=pop_sc, popular_k=lim["popular_k"], scorable_masks=masks,
    )
    val_u_all = split.eval_users("val")
    test_u_all = split.eval_users("test")
    val_users, val_sampled = sample_eval_users(val_u_all, sample_n=lim["val_sample_n"], seed=SAMPLE_SEED)
    test_users, test_sampled = sample_eval_users(test_u_all, sample_n=lim["test_sample_n"], seed=SAMPLE_SEED)
    rel_val_map = split.relevant_items_by_user("val", threshold=cfg.eval.relevant_threshold)
    rel_test_map = split.relevant_items_by_user("test", threshold=cfg.eval.relevant_threshold)

    val_cand, _ = gen.generate_batch(val_users, seen_map=split.seen_items_by_user(include_val=False), rel_map=rel_val_map, part="val", inject_positives=False, recall_k=200)
    test_cand, test_cst = gen.generate_batch(test_users, seen_map=split.seen_items_by_user(include_val=True), rel_map=rel_test_map, part="test", inject_positives=False, recall_k=200)
    _track_rss()

    stats = build_train_stats(split, dataset_name=cfg.dataset.name, shrunk_m=20.0)
    val_sub = split.val.loc[split.val["user_idx"].isin(set(val_users))]
    val_lookup = {
        (int(uu), int(ii)): float(rr)
        for uu, ii, rr in zip(val_sub["user_idx"].to_numpy(dtype=np.int32), val_sub["item_idx"].to_numpy(dtype=np.int32), val_sub["rating"].to_numpy(dtype=np.float32))
    }
    emb_dense = tfidf_feats.matrix.toarray().astype(np.float32)
    val_feat = enrich_candidates_with_features(val_cand, stats, emb_matrix=emb_dense, val_ratings_lookup=val_lookup, relevant_threshold=cfg.eval.relevant_threshold)
    test_feat = enrich_candidates_with_features(test_cand, stats, emb_matrix=emb_dense, val_ratings_lookup=None)

    fit_full, sel_df, _, _ = split_users_for_inner_val(val_feat, val_frac=0.20, seed=SAMPLE_SEED)
    fit_sampled = sample_meta_negatives(fit_full, neg_per_pos=50, strategy="uniform", label_col="label_bin", seed=SAMPLE_SEED)
    norm = ScoreNormalizer().fit(fit_sampled, part_label="val_meta_train")
    fit_df = norm.transform(fit_sampled)
    sel_n = norm.transform(sel_df)
    test_n = norm.transform(test_feat)
    feature_cols = [c for c in select_feature_columns(fit_df) if c in test_n.columns]
    in_tr, in_va, _, _ = split_users_for_inner_val(fit_df, val_frac=0.20, seed=SAMPLE_SEED)
    _track_rss()

    fit_ratings = np.array(
        [val_lookup.get((int(uu), int(ii)), np.nan) for uu, ii in zip(fit_df["user_idx"].to_numpy(dtype=np.int32), fit_df["item_idx"].to_numpy(dtype=np.int32))],
        dtype=np.float32,
    )
    m_e6, _ = fit_linear_blend_rmse(fit_df, fit_ratings, cand_names)
    m_e7, _ = fit_linear_blend_ndcg(sel_n, rel_val_map, cand_names, n_random_trials=20, seed=SAMPLE_SEED)
    m_e9 = LGBMLambdaRanker(
        num_boost_round=400, num_leaves=31, learning_rate=0.05, min_data_in_leaf=20,
        early_stopping_rounds=30, label_col="label_bin", seed=SAMPLE_SEED,
    ).fit(in_tr, in_va, feature_cols=feature_cols)

    # Single test evaluation for E6, E7a, E9
    models_out: dict[str, dict[str, Any]] = {}
    for mn, preds, is_e6 in (
        ("E6_linear_rmse_diag", m_e6.predict(test_n), True),
        ("E7a_linear_ndcg10", m_e7.predict(test_n), False),
        ("E9_lgbm_lambdarank", m_e9.predict(test_n), False),
    ):
        rep = evaluate_candidate_predictions(
            test_n, preds, split, cfg.eval,
            model_name=mn, part="test", diversity_features=genre_feats,
            is_diagnostic_e6=is_e6 or split.is_diagnostic_e6, sample_seed=SAMPLE_SEED,
        )
        models_out[mn] = rep.metrics

    # Optional FINAL-REFIT variant: refit Stage 1 on (train + val) ONLY, score test with frozen E7a & E9!
    final_refit_out: dict[str, Any] | None = None
    if do_final_refit:
        tr_refit = pd.concat([split.train, split.val], ignore_index=True)
        cut_refit = tr_refit.groupby("user_idx")["timestamp"].max().astype(int).to_dict()
        sp_refit = SplitBundle(
            name=split.name,
            strategy=split.strategy,
            is_diagnostic_e6=False,
            train=tr_refit,
            val=split.val.iloc[0:0].copy(),
            test=split.test,
            items=split.items,
            n_users=split.n_users,
            n_items=split.n_items,
            relevant_threshold=split.relevant_threshold,
            user_train_cutoff=cut_refit,
        )
        rf_scorers, rf_pop, rf_tfidf = _fit_stage1(sp_refit, lim, SAMPLE_SEED)
        rf_masks = {s.name: infer_scorable_item_mask(s, sp_refit) for s in rf_scorers + [rf_pop]}
        rf_gen = CandidateGenerator(
            rf_scorers, per_scorer_k=lim["per_scorer_k"], max_candidates=None,
            popular_scorer=rf_pop, popular_k=lim["popular_k"], scorable_masks=rf_masks,
        )
        rf_test_cand, _ = rf_gen.generate_batch(
            test_users, seen_map=sp_refit.seen_items_by_user(include_val=False),
            rel_map=rel_test_map, part="test", inject_positives=False, recall_k=200,
        )
        rf_stats = build_train_stats(sp_refit, dataset_name=cfg.dataset.name, shrunk_m=20.0)
        rf_emb = rf_tfidf.matrix.toarray().astype(np.float32)
        rf_feat = enrich_candidates_with_features(rf_test_cand, rf_stats, emb_matrix=rf_emb, val_ratings_lookup=None)
        rf_n = norm.transform(rf_feat)
        _track_rss()

        rf_metrics: dict[str, dict[str, float]] = {}
        for mn, preds in (
            ("E7a_linear_ndcg10_refit", m_e7.predict(rf_n)),
            ("E9_lgbm_lambdarank_refit", m_e9.predict(rf_n)),
        ):
            rp_rf = evaluate_candidate_predictions(
                rf_n, preds, split, cfg.eval,
                model_name=mn, part="test", diversity_features=genre_feats, sample_seed=SAMPLE_SEED,
            )
            rf_metrics[mn] = rp_rf.metrics
        final_refit_out = {"stage1_rows": int(len(tr_refit)), "models": rf_metrics}

    tr_cnt = np.bincount(split.train["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items)
    cold_pct = round(100.0 * float((tr_cnt[split.test["item_idx"].to_numpy(dtype=np.int32)] == 0).mean()), 2)
    return {
        "dataset": cfg.dataset.name,
        "split": split_label,
        "is_diagnostic_e6": bool(split.is_diagnostic_e6),
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_test": int(len(split.test)),
        "cold_test_pct": cold_pct,
        "val_users_used": len(val_users),
        "val_sampled": val_sampled,
        "test_users_used": len(test_users),
        "test_sampled": test_sampled,
        "union_recall_test": round(float(np.mean(test_cst["union_recalls"])), 5) if test_cst["union_recalls"] else 0.0,
        "mean_pool_test": round(float(np.mean(test_cst["pool_sizes"])), 1) if test_cst["pool_sizes"] else 0.0,
        "models": models_out,
        "final_refit": final_refit_out,
        "runtime_s": round(time.perf_counter() - t0, 1),
        "peak_rss_mb": peak_rss,
    }


def run_dataset(config_path: Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(SAMPLE_SEED)
    lim = _scale_limits(cfg)
    ckpt = CheckpointManager(Path("artifacts/checkpoints") / f"rq4_{cfg.dataset.name}", keep_last=5, fmt="joblib")

    logger.info("=== RQ4 Cross-Dataset Pipeline: %s (%s) ===", cfg.dataset.name, config_path)
    bundle = _load_bundle_fast(cfg)
    ordered = canonical_order(bundle.interactions)

    split_specs = [
        ("random_e6", lambda: random_80_10_10_split(ordered, seed=SAMPLE_SEED, already_sorted=True), False),
        ("user_chrono_70_10_20", lambda: primary_chronological_user_split(ordered, train_ratio=0.70, val_ratio=0.10, already_sorted=True), True),
        ("global_time", lambda: global_time_split(ordered, t1_utc=str(cfg.split.global_t1), t2_utc=str(cfg.split.global_t2), already_sorted=True), False),
    ]

    results: dict[str, Any] = {}
    for s_label, s_fn, do_refit in split_specs:
        if ckpt.is_stage_done(s_label):
            cached = ckpt.load_stage(s_label)
            assert cached is not None
            results[s_label] = cached
            logger.info("Resumed %s/%s from checkpoint (E9=%.5f)", cfg.dataset.name, s_label, cached["models"]["E9_lgbm_lambdarank"]["ndcg@10"])
            continue

        ord_s, res_s = s_fn()
        sp = _build_split_bundle(bundle, ord_s, res_s, thr=cfg.eval.relevant_threshold)
        out_s = _run_one_split(s_label, sp, cfg, lim, do_final_refit=do_refit)
        ckpt.save_stage(s_label, out_s)
        results[s_label] = out_s
        logger.info(
            "DONE %s | %-20s | E6=%.5f | E7a=%.5f | E9=%.5f | cold=%.1f%% | %.1fs | RSS=%.0f MB",
            cfg.dataset.name, s_label,
            out_s["models"]["E6_linear_rmse_diag"]["ndcg@10"],
            out_s["models"]["E7a_linear_ndcg10"]["ndcg@10"],
            out_s["models"]["E9_lgbm_lambdarank"]["ndcg@10"],
            out_s["cold_test_pct"], out_s["runtime_s"], out_s["peak_rss_mb"],
        )
        gc.collect()

    out_json = Path("reports") / f"rq4_{cfg.dataset.name}_summary.json"
    doc = {
        "dataset": cfg.dataset.name,
        "config_path": str(config_path),
        "global_t1": cfg.split.global_t1,
        "global_t2": cfg.split.global_t2,
        "limits_and_sampling": lim,
        "splits": results,
    }
    out_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    logger.info("Saved %s", out_json)
    return doc


def write_cross_dataset_report() -> None:
    p1 = Path("reports/rq4_ml-1m_summary.json")
    p20 = Path("reports/rq4_ml-20m_summary.json")
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in (p1, p20) if p.exists()]
    if not docs:
        raise FileNotFoundError("No RQ4 summary JSON files found.")

    lines = [
        "# RQ4 Split Comparison & Cross-Dataset Report (`ML-1M` & `ML-20M`)",
        "",
        "> **Config-driven:** identical pipeline code (`reports/run_rq4_cross_dataset.py`), switched solely via `--config configs/ml1m.yaml` vs `--config configs/ml20m.yaml`.",
        "> **Rule 3:** `random_e6` (`80/10/10`) and `E6_linear_rmse_diag` are comparison-only diagnostics.",
        "",
        "## 1. RQ4 Split-Protocol Impact (`E6`, `E7a`, `E9` Test `NDCG@10`)",
        "",
        "| Dataset | Split Protocol | Cold Test % | Users Eval | `E6` (RMSE diag) | `E7a` (linear) | **`E9` (LambdaRank)** | Union Rec | Runtime (s) | Peak RSS (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for doc in docs:
        for sl in ("random_e6", "user_chrono_70_10_20", "global_time"):
            s = doc["splits"][sl]
            u_lbl = f"{s['test_users_used']:,}" + (" (sampled)" if s["test_sampled"] else " (full)")
            lines.append(
                f"| `{doc['dataset']}` | `{sl}` | {s['cold_test_pct']:.1f}% | {u_lbl} | "
                f"{s['models']['E6_linear_rmse_diag']['ndcg@10']:.5f} | {s['models']['E7a_linear_ndcg10']['ndcg@10']:.5f} | "
                f"**{s['models']['E9_lgbm_lambdarank']['ndcg@10']:.5f}** | {s['union_recall_test']:.4f} | {s['runtime_s']:.1f} | {s['peak_rss_mb']:.0f} |"
            )

    lines.extend([
        "",
        "## 2. Accuracy Drop: Random → Per-User Chronological → Global-Time (`RQ4`)",
        "",
        "| Dataset | Model | Random `NDCG@10` | User-Chrono (`Δ` vs Rand) | Global-Time (`Δ` vs Rand) |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for doc in docs:
        for mn in ("E6_linear_rmse_diag", "E9_lgbm_lambdarank"):
            r = doc["splits"]["random_e6"]["models"][mn]["ndcg@10"]
            c = doc["splits"]["user_chrono_70_10_20"]["models"][mn]["ndcg@10"]
            g = doc["splits"]["global_time"]["models"][mn]["ndcg@10"]
            lines.append(
                f"| `{doc['dataset']}` | `{mn}` | {r:.5f} | {c:.5f} (`{c-r:+.5f}`, `{100*(c-r)/max(r,1e-9):+.1f}%`) | {g:.5f} (`{g-r:+.5f}`, `{100*(g-r)/max(r,1e-9):+.1f}%`) |"
            )

    lines.extend([
        "",
        "## 3. Final-Refit Variant (Stage 1 on `train + validation`, Reported Separately)",
        "",
        "| Dataset | Model | Standard (`train` only) | Final-Refit (`train + val`) | `Δ NDCG@10` | Refit Recall@10 | Refit Coverage@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for doc in docs:
        sp = doc["splits"]["user_chrono_70_10_20"]
        rf = sp.get("final_refit")
        if not rf:
            continue
        for base_m, rf_m in (("E7a_linear_ndcg10", "E7a_linear_ndcg10_refit"), ("E9_lgbm_lambdarank", "E9_lgbm_lambdarank_refit")):
            b_n = sp["models"][base_m]["ndcg@10"]
            r_mt = rf["models"][rf_m]
            lines.append(
                f"| `{doc['dataset']}` | `{base_m}` | {b_n:.5f} | **{r_mt['ndcg@10']:.5f}** | `{r_mt['ndcg@10']-b_n:+.5f}` | {r_mt['recall@10']:.5f} | {r_mt['coverage@10']:.5f} |"
            )

    lines.extend(["", "## 4. Documented Sampling & Memory Caps (`8 GB RAM`)", ""])
    for doc in docs:
        lines.append(f"### `{doc['dataset']}` (`global_t1={doc['global_t1']}`, `global_t2={doc['global_t2']}`)")
        for note in doc["limits_and_sampling"]["sampling_notes"]:
            lines.append(f"- {note}")
        lines.append("")

    Path("reports/rq4_cross_dataset.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote reports/rq4_cross_dataset.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.config is not None:
        run_dataset(args.config)
    if args.summarize or args.config is None:
        write_cross_dataset_report()


if __name__ == "__main__":
    main()
