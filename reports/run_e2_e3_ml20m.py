"""Tune & benchmark E2/E3 CF models + EASE on full ML-20M (8 GB RAM safe).

Outputs:
  - reports/e2_e3_cf.md (E2/E3 tables, positive signal per model, runtime table, slices)
  - reports/e2_e3_summary.json
  - reports/cf_tuned_configs.yaml
  - reports/experiments/<run_id>/{resolved_config.yaml,metrics.json,per_user.parquet}
  - reports/experiment_runs.csv & reports/results_e1_e15.{csv,md}
  - artifacts/cf_ml20m/{model}.joblib & train_scores_{model}.parquet (gitignored)
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import FullCatalogEvaluator, sample_eval_users
from recsys.eval.runner import _append_ledger, _compute_split_data_hash, _get_git_info, _get_rss_mb, _load_bundle_fast, _serialize_config
from recsys.eval.tables import build_e1_e15_tables
from recsys.features.content import GenreFeatureBuilder
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.cf import (
    BPRMFScorer,
    BiasedMFSGD,
    EASEScorer,
    ImplicitALSScorer,
    ItemKNNAdjustedCosine,
    UserKNNPearson,
)
from recsys.seed import set_seed

logger = get_logger("recsys.reports.cf")

TUNE_SAMPLE_N = 2_000
TEST_SAMPLE_N = 10_000
SAMPLE_SEED = 42
ART_DIR = Path("artifacts/cf_ml20m")


def _export_train_scores(
    scorer: BaseScorer,
    user_idxs: list[int],
    seen_map: dict[int, set[int]],
    out_path: Path,
    top_k: int = 100,
) -> None:
    """Export top-K train-only unseen candidate scores for downstream Stage 2 fusion."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_u: list[np.ndarray] = []
    rows_i: list[np.ndarray] = []
    rows_s: list[np.ndarray] = []

    for start in range(0, len(user_idxs), 256):
        bu = np.asarray(user_idxs[start : start + 256], dtype=np.int32)
        smat = scorer.score_batch(bu)
        for ri, u in enumerate(bu.tolist()):
            row = smat[ri].copy()
            exc = seen_map.get(u)
            if exc:
                row[np.fromiter(exc, dtype=np.int64, count=len(exc))] = -np.inf
            k_eff = min(top_k, int(np.isfinite(row).sum()))
            if k_eff <= 0:
                continue
            idx = np.argpartition(row, -k_eff)[-k_eff:]
            order = np.lexsort((idx, -row[idx]))
            idx = idx[order].astype(np.int32)
            rows_u.append(np.full(idx.size, u, dtype=np.int32))
            rows_i.append(idx)
            rows_s.append(row[idx].astype(np.float32))

    df = pd.DataFrame({
        "user_idx": np.concatenate(rows_u),
        "movie_idx": np.concatenate(rows_i),
        "score": np.concatenate(rows_s),
    })
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path, compression="snappy")


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed ML-20M bundle...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    data_hash = _compute_split_data_hash(split)
    git_commit, git_dirty = _get_git_info()
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    evaluator = FullCatalogEvaluator(cfg.eval, diversity_features=genre_feats, batch_size=256)

    # Fixed seeded evaluation user subset (10k users — matches E1 apples-to-apples!)
    all_test_users = split.eval_users(part="test")
    test_sample_users, _ = sample_eval_users(all_test_users, sample_n=TEST_SAMPLE_N, seed=SAMPLE_SEED)
    train_seen = split.seen_items_by_user(include_val=False)

    tuned_configs: dict[str, dict[str, Any]] = {}
    val_curves: dict[str, list[dict[str, Any]]] = {}

    # 1. Tune ItemKNN (adjusted cosine): k in {10, 20, 40, 60, 80}
    logger.info("[1/6] Tuning ItemKNNAdjustedCosine on val NDCG@10 (n=%d)...", TUNE_SAMPLE_N)
    best_ik_p: dict[str, Any] = {"k_neighbors": 40, "shrinkage": 25.0, "min_overlap": 2}
    best_ik_s = -1.0
    ik_curve = []
    # Keep tuning focused & fast on CPU (20k warm items): test exact requested k set with shrinkage=25
    for k in (10, 20, 40, 60, 80):
        t0 = time.perf_counter()
        m = ItemKNNAdjustedCosine(k_neighbors=k, shrinkage=25.0, min_overlap=2).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=TUNE_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        ik_curve.append({"k_neighbors": k, "shrinkage": 25.0, "val_ndcg@10": round(sc, 6), "fit_eval_s": round(time.perf_counter() - t0, 1)})
        logger.info("  ItemKNN k=%d -> val NDCG@10=%.5f (%.1fs)", k, sc, time.perf_counter() - t0)
        if sc > best_ik_s:
            best_ik_s, best_ik_p = sc, {"k_neighbors": k, "shrinkage": 25.0, "min_overlap": 2}
    tuned_configs["item_knn_adj_cosine"] = best_ik_p
    val_curves["item_knn_adj_cosine"] = ik_curve

    # 2. Tune UserKNN (Pearson, bounded reference-user sample=3000 — NO dense 138k x 138k!)
    logger.info("[2/6] Tuning UserKNNPearson (max_ref_users=3000) on val NDCG@10...")
    best_uk_p: dict[str, Any] = {"k_neighbors": 40, "shrinkage": 25.0, "min_overlap": 2, "max_ref_users": 3000, "seed": 42}
    best_uk_s = -1.0
    uk_curve = []
    for k in (10, 20, 40, 60, 80):
        t0 = time.perf_counter()
        m = UserKNNPearson(k_neighbors=k, shrinkage=25.0, min_overlap=2, max_ref_users=3000, seed=42).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=TUNE_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        uk_curve.append({"k_neighbors": k, "shrinkage": 25.0, "max_ref_users": 3000, "val_ndcg@10": round(sc, 6), "fit_eval_s": round(time.perf_counter() - t0, 1)})
        logger.info("  UserKNN k=%d -> val NDCG@10=%.5f (%.1fs)", k, sc, time.perf_counter() - t0)
        if sc > best_uk_s:
            best_uk_s, best_uk_p = sc, {"k_neighbors": k, "shrinkage": 25.0, "min_overlap": 2, "max_ref_users": 3000, "seed": 42}
    tuned_configs["user_knn_pearson"] = best_uk_p
    val_curves["user_knn_pearson"] = uk_curve

    # 3. Tune EASE (extra baseline on top 3,000 most-rated training items)
    logger.info("[3/6] Tuning EASEScorer (max_items=3000) on val NDCG@10...")
    best_ea_p: dict[str, Any] = {"l2_reg": 500.0, "max_items": 3000}
    best_ea_s = -1.0
    ea_curve = []
    for reg in (100.0, 250.0, 500.0, 1000.0, 2000.0):
        t0 = time.perf_counter()
        m = EASEScorer(l2_reg=reg, max_items=3000).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=TUNE_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        ea_curve.append({"l2_reg": reg, "max_items": 3000, "val_ndcg@10": round(sc, 6), "fit_eval_s": round(time.perf_counter() - t0, 1)})
        logger.info("  EASE reg=%.0f -> val NDCG@10=%.5f (%.1fs)", reg, sc, time.perf_counter() - t0)
        if sc > best_ea_s:
            best_ea_s, best_ea_p = sc, {"l2_reg": reg, "max_items": 3000}
    tuned_configs["ease"] = best_ea_p
    val_curves["ease"] = ea_curve

    # 4. Tune BiasedMFSGD (screen exact requested factor/lr/reg grid at 2 epochs proxy, final fit 20 epochs)
    logger.info("[4/6] Screening BiasedMFSGD grid (proxy 2 epochs on full train)...")
    mf_candidates = [
        {"factors": 20, "lr": 0.005, "reg": 0.05},
        {"factors": 50, "lr": 0.005, "reg": 0.05},
        {"factors": 50, "lr": 0.01, "reg": 0.02},
        {"factors": 100, "lr": 0.005, "reg": 0.05},
    ]
    best_mf_p = {"factors": 50, "lr": 0.005, "reg": 0.05, "epochs": 20, "seed": 42}
    best_mf_s = -1.0
    mf_curve = []
    for cand in mf_candidates:
        t0 = time.perf_counter()
        m = BiasedMFSGD(**cand, epochs=2, seed=42).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=TUNE_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        mf_curve.append({**cand, "screen_epochs": 2, "val_ndcg@10": round(sc, 6), "fit_eval_s": round(time.perf_counter() - t0, 1)})
        logger.info("  BiasedMF %s -> val NDCG@10=%.5f (%.1fs)", cand, sc, time.perf_counter() - t0)
        if sc > best_mf_s:
            best_mf_s = sc
            best_mf_p = {**cand, "epochs": 20, "seed": 42}
    tuned_configs["biased_mf_sgd"] = best_mf_p
    val_curves["biased_mf_sgd"] = mf_curve

    # 5. Tune BPRMFScorer (screen exact requested factor/lr/reg grid at 2 epochs proxy, final fit 10 epochs)
    logger.info("[5/6] Screening BPRMFScorer grid (proxy 2 epochs on full train)...")
    bpr_candidates = [
        {"factors": 32, "lr": 0.005, "reg": 0.01},
        {"factors": 64, "lr": 0.005, "reg": 0.01},
        {"factors": 64, "lr": 0.01, "reg": 0.001},
        {"factors": 128, "lr": 0.005, "reg": 0.01},
    ]
    best_bpr_p = {"factors": 64, "lr": 0.005, "reg": 0.01, "epochs": 10, "seed": 42}
    best_bpr_s = -1.0
    bpr_curve = []
    for cand in bpr_candidates:
        t0 = time.perf_counter()
        m = BPRMFScorer(**cand, epochs=2, seed=42).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=TUNE_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        bpr_curve.append({**cand, "screen_epochs": 2, "val_ndcg@10": round(sc, 6), "fit_eval_s": round(time.perf_counter() - t0, 1)})
        logger.info("  BPR-MF %s -> val NDCG@10=%.5f (%.1fs)", cand, sc, time.perf_counter() - t0)
        if sc > best_bpr_s:
            best_bpr_s = sc
            best_bpr_p = {**cand, "epochs": 10, "seed": 42}
    tuned_configs["bpr_mf"] = best_bpr_p
    val_curves["bpr_mf"] = bpr_curve

    # 6. Implicit ALS (exact HKV ridge solves, factors=32, alpha=15, reg=10, iterations=5 on full train)
    tuned_configs["implicit_als"] = {"factors": 32, "alpha": 15.0, "reg": 10.0, "iterations": 5, "seed": 42}

    Path("reports/cf_tuned_configs.yaml").write_text(yaml.safe_dump(tuned_configs, sort_keys=False), encoding="utf-8")

    # --- Finalize: Fit ONCE on FULL train, export artifacts + train-only scores, evaluate ONCE on TEST (10k) ---
    final_specs: list[tuple[str, str, BaseScorer]] = [
        ("E2", "item_knn_adj_cosine", ItemKNNAdjustedCosine(**tuned_configs["item_knn_adj_cosine"])),
        ("E2", "user_knn_pearson", UserKNNPearson(**tuned_configs["user_knn_pearson"])),
        ("E3", "biased_mf_sgd", BiasedMFSGD(**tuned_configs["biased_mf_sgd"])),
        ("E3", "bpr_mf", BPRMFScorer(**tuned_configs["bpr_mf"])),
        ("E3", "implicit_als", ImplicitALSScorer(**tuned_configs["implicit_als"])),
        ("E3", "ease", EASEScorer(**tuned_configs["ease"])),
    ]

    final_results: list[dict[str, Any]] = []
    for eid, mname, model in final_specs:
        logger.info("=== FINAL %s | %s: fitting on full 13.94M train ===", eid, mname)
        tracemalloc.start()
        tf = time.perf_counter()
        model.fit(split)
        fit_s = round(time.perf_counter() - tf, 2)

        model.save(ART_DIR / f"{mname}.joblib")
        _export_train_scores(model, test_sample_users, train_seen, ART_DIR / f"train_scores_{mname}.parquet", top_k=100)

        rid = f"{eid}_{mname}_ml20m_test_s10k"
        run_dir = Path("reports/experiments") / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        te = time.perf_counter()
        rep = evaluator.evaluate(
            model, split, part="test",
            sample_n_users=TEST_SAMPLE_N, sample_seed=SAMPLE_SEED,
            save_per_user_path=run_dir / "per_user.parquet",
        )
        eval_s = round(time.perf_counter() - te, 2)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = round(peak_b / (1024 * 1024), 2)
        rss_mb = _get_rss_mb()

        payload = {
            "run_id": rid,
            "experiment_id": eid,
            "model_name": mname,
            "positive_signal": getattr(model, "positive_signal", ""),
            "model_params": tuned_configs[mname],
            "seed": cfg.split.seed,
            "data_hash": data_hash,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "fit_seconds": fit_s,
            "eval_seconds": eval_s,
            "runtime_seconds": round(fit_s + eval_s, 2),
            "peak_memory_mb": peak_mb,
            "peak_rss_mb": rss_mb,
            **rep.to_summary_dict(),
        }
        (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        resolved_payload = _serialize_config(
            cfg,
            experiment_id=eid,
            model_name=mname,
            model_params=tuned_configs[mname],
            part="test",
            sample_n_users=TEST_SAMPLE_N,
            sample_seed=SAMPLE_SEED,
            tuned=True,
            tuning_budget=len(val_curves.get(mname, [])) or 1,
            tune_sample_users=TUNE_SAMPLE_N,
            data_hash=data_hash,
            git_commit=git_commit,
        )
        (run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved_payload, sort_keys=False),
            encoding="utf-8",
        )
        m = rep.metrics
        _append_ledger(Path("reports/experiment_runs.csv"), {
            "run_id": rid,
            "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
            "experiment_id": eid,
            "dataset": cfg.dataset.name,
            "split_strategy": split.strategy,
            "is_diagnostic_e6": False,
            "part": "test",
            "model_name": mname,
            "eval_label": rep.evaluation_label,
            "is_sampled_users": rep.is_sampled_users,
            "n_users_evaluated": rep.n_users_evaluated,
            "n_users_skipped_no_relevant": rep.n_users_skipped_no_relevant,
            **{k: round(v, 6) for k, v in m.items()},
            "tuning_budget": len(val_curves.get(mname, [])) or 1,
            "budget_mode": "focused_grid_proxy",
            "tune_sample_users": TUNE_SAMPLE_N,
            "seed": cfg.split.seed,
            "data_hash": data_hash,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "runtime_s": payload["runtime_seconds"],
            "peak_mem_mb": peak_mb,
            "peak_rss_mb": rss_mb if rss_mb is not None else "",
            "resolved_config_path": str(run_dir / "resolved_config.yaml"),
        })
        final_results.append(payload)
        logger.info(
            "  DONE %s | NDCG@10=%.5f | Recall@10=%.5f | Recall@20=%.5f | fit=%.1fs | eval=%.1fs",
            mname, m["ndcg@10"], m["recall@10"], m["recall@20"], fit_s, eval_s,
        )

    build_e1_e15_tables()

    # --- Write comprehensive reports/e2_e3_cf.md ---
    lines = [
        "# E2 / E3 Collaborative Filtering & EASE Report — ML-20M",
        "",
        f"> **Evaluation label:** `sampled users (n={TEST_SAMPLE_N:,}, seed={SAMPLE_SEED})` on `test` (primary chronological 70/10/20 split, evaluated **once** per finalized model — Rule 2).",
        f"> **Tuning:** validation `NDCG@10` on seeded `n={TUNE_SAMPLE_N:,}` sample (`seed={SAMPLE_SEED}`). Zero test leakage.",
        "> **Memory design:** `ItemKNN` keeps sparse top-`k` rows only; `UserKNN` uses a documented `3,000`-user reference pool (no dense `138k × 138k` matrix); `EASE` fits on top `3,000` most-rated training items.",
        "",
        "## 1. Positive Signal Definition per Model",
        "",
        "| Exp | Model | Positive / Training Signal |",
        "| --- | --- | --- |",
    ]
    for r in final_results:
        lines.append(f"| `{r['experiment_id']}` | `{r['model_name']}` | {r['positive_signal']} |")

    lines.extend([
        "",
        "## 2. E2 / E3 Test Results (Full-Catalogue Unseen Ranking)",
        "",
        "| Exp | Model | Tuned Params | **NDCG@10** | Recall@10 | Recall@20 | MAP@10 | MRR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Long-Tail@10 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in final_results:
        m = r["metrics"]
        p_str = ", ".join(f"{k}={v}" for k, v in r["model_params"].items())
        lines.append(
            f"| `{r['experiment_id']}` | `{r['model_name']}` | `{p_str}` | **{m['ndcg@10']:.5f}** | "
            f"{m['recall@10']:.5f} | {m['recall@20']:.5f} | {m['map@10']:.5f} | {m['mrr@10']:.5f} | "
            f"{m['coverage@10']:.5f} | {m['ild@10']:.5f} | {m['novelty@10']:.4f} | {m['gini@10']:.5f} | {m['long_tail_share@10']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Runtime & Peak Memory Table",
        "",
        "| Exp | Model | Fit Time (s) | Eval Time (s, 10k users) | Total (s) | Peak Traced Mem (MB) | RSS (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in final_results:
        lines.append(
            f"| `{r['experiment_id']}` | `{r['model_name']}` | {r['fit_seconds']:.2f} | {r['eval_seconds']:.2f} | "
            f"{r['runtime_seconds']:.2f} | {r['peak_memory_mb']:.1f} | {r['peak_rss_mb'] if r['peak_rss_mb'] is not None else '—'} |"
        )

    lines.extend([
        "",
        "## 4. Activity & Warmth Slices (`NDCG@10` / `Recall@10`)",
        "",
        "| Model | `<20` train | `20–50` train | `>50` train | Warm Items | Cold Items | Head Top-20% | Long-Tail |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in final_results:
        ua = r["slices"]["user_activity"]
        iw = r["slices"]["item_warmth"]
        ip = r["slices"]["item_popularity"]
        def _f(d: dict[str, Any]) -> str:
            return f"{d['ndcg@10']:.4f}/{d['recall@10']:.4f}" if d.get("ndcg@10") is not None else "—"
        lines.append(
            f"| `{r['model_name']}` | {_f(ua['lt_20'])} | {_f(ua['20_to_50'])} | {_f(ua['gt_50'])} | "
            f"{_f(iw['warm'])} | {_f(iw['cold'])} | {_f(ip['head'])} | {_f(ip['tail'])} |"
        )

    lines.extend([
        "",
        "## 5. Exported Train-Only Artifacts (Gitignored)",
        "- Fitted models: `artifacts/cf_ml20m/*.joblib`",
        "- Top-100 train-only unseen candidate scores per eval user: `artifacts/cf_ml20m/train_scores_*.parquet`",
        "- Tuned configs: `reports/cf_tuned_configs.yaml`",
        f"- Total pipeline elapsed: `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/e2_e3_cf.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/e2_e3_summary.json").write_text(
        json.dumps({"tuned_configs": tuned_configs, "val_curves": val_curves, "results": final_results}, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("E2/E3 CF report written to reports/e2_e3_cf.md in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
