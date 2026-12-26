"""Run real E1 baselines on cleaned ML-20M (tune window/priors on val, evaluate test once).

Saves:
  - reports/experiments/<run_id>/{resolved_config.yaml,metrics.json,per_user.parquet}
  - reports/experiment_runs.csv
  - reports/results_e1_e15.{csv,md}
  - reports/e1_baselines.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import FullCatalogEvaluator
from recsys.eval.ranking import evaluate_rating_predictions
from recsys.eval.runner import _load_bundle_fast, run_experiment
from recsys.features.content import GenreFeatureBuilder
from recsys.logger import get_logger
from recsys.models.non_personalized import (
    GlobalPopularityScorer,
    RecentPopularityScorer,
    ShrunkMeanRatingScorer,
    UserItemBiasScorer,
)
from recsys.seed import set_seed

logger = get_logger("recsys.reports.e1")

DEV_SAMPLE_N = 10_000
SAMPLE_SEED = 42


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)

    logger.info("Loading processed ML-20M bundle once...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    evaluator = FullCatalogEvaluator(cfg.eval, diversity_features=genre_feats, batch_size=256)

    # --- Tune key hyperparameters strictly on VALIDATION NDCG@10 (10k seeded sample) ---
    logger.info("Tuning recent_popularity window_days on val NDCG@10 (sampled n=%d)...", DEV_SAMPLE_N)
    window_grid = [90, 180, 365, 730, 1095, 1825, 2555]
    best_win = 365
    best_win_ndcg = -1.0
    win_curve: list[dict[str, Any]] = []
    for w in window_grid:
        m = RecentPopularityScorer(window_days=w, mode="positive_count").fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=DEV_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        win_curve.append({"window_days": w, "val_ndcg@10": round(sc, 6)})
        logger.info("  window=%dd -> val NDCG@10=%.5f", w, sc)
        if sc > best_win_ndcg:
            best_win_ndcg = sc
            best_win = w

    logger.info("Tuning shrunk_mean prior_strength on val NDCG@10 (sampled n=%d)...", DEV_SAMPLE_N)
    prior_grid = [5.0, 25.0, 100.0, 250.0, 500.0, 1000.0]
    best_prior = 100.0
    best_prior_ndcg = -1.0
    prior_curve: list[dict[str, Any]] = []
    for p in prior_grid:
        m = ShrunkMeanRatingScorer(prior_strength=p).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=DEV_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        prior_curve.append({"prior_strength": p, "val_ndcg@10": round(sc, 6)})
        logger.info("  prior=%.1f -> val NDCG@10=%.5f", p, sc)
        if sc > best_prior_ndcg:
            best_prior_ndcg = sc
            best_prior = p

    logger.info("Tuning user_item_bias reg_item on val NDCG@10 (sampled n=%d)...", DEV_SAMPLE_N)
    reg_grid = [5.0, 25.0, 100.0, 250.0]
    best_reg = 25.0
    best_reg_ndcg = -1.0
    for rg in reg_grid:
        m = UserItemBiasScorer(reg_item=rg, reg_user=10.0, n_iters=10).fit(split)
        rep = evaluator.evaluate(m, split, part="val", sample_n_users=DEV_SAMPLE_N, sample_seed=SAMPLE_SEED)
        sc = rep.metrics["ndcg@10"]
        logger.info("  reg_item=%.1f -> val NDCG@10=%.5f", rg, sc)
        if sc > best_reg_ndcg:
            best_reg_ndcg = sc
            best_reg = rg

    # --- Evaluate each finalized E1 model ONCE on TEST (fixed seeded 10k sample, clearly labeled) ---
    e1_specs: list[tuple[str, dict[str, Any]]] = [
        ("global_popularity", {"mode": "positive_count"}),
        ("recent_popularity", {"window_days": best_win, "mode": "positive_count"}),
        ("shrunk_mean", {"prior_strength": best_prior}),
        ("user_item_bias", {"reg_item": best_reg, "reg_user": 10.0, "n_iters": 10}),
    ]
    results: list[dict[str, Any]] = []
    for idx, (mname, params) in enumerate(e1_specs, start=1):
        res = run_experiment(
            cfg,
            experiment_id="E1",
            model_name=mname,
            model_params=params,
            part="test",
            tune=False,
            sample_n_users=DEV_SAMPLE_N,
            sample_seed=SAMPLE_SEED,
            bundle=bundle,
            run_id=f"E1_{mname}_ml20m_test_s10k",
        )
        results.append(res)

    # Diagnostic RMSE/MAE on TEST for explicit rating predictors ONLY (Rule 3: never used for selection!)
    te_u = split.test["user_idx"].to_numpy(dtype=np.int32)
    te_i = split.test["item_idx"].to_numpy(dtype=np.int32)
    te_r = split.test["rating"].to_numpy(dtype=np.float32)

    sm_model = ShrunkMeanRatingScorer(prior_strength=best_prior).fit(split)
    ub_model = UserItemBiasScorer(reg_item=best_reg, reg_user=10.0, n_iters=10).fit(split)
    rating_diag = {
        "shrunk_mean": evaluate_rating_predictions(te_r, sm_model.score(te_u, te_i)),
        "user_item_bias": evaluate_rating_predictions(te_r, ub_model.score(te_u, te_i)),
    }

    # --- Write reports/e1_baselines.md ---
    lines = [
        "# E1 Baseline Report — ML-20M (Primary Chronological 70/10/20 Split)",
        "",
        f"> **Evaluation label:** `sampled users (n={DEV_SAMPLE_N:,}, seed={SAMPLE_SEED})` on `test` (each finalized model evaluated once — Rule 2).",
        "> Hyperparameters (`window_days`, `prior_strength`, `reg_item`) were tuned strictly on **validation `NDCG@10`** (same 10k seeded sample). Zero test leakage.",
        "",
        "## 1. Headline & Full Ranking Metrics (Test, Full-Catalogue Unseen Ranking)",
        "",
        "| Model | Best Params (val-tuned) | NDCG@10 | Recall@10 | Recall@20 | MAP@10 | MRR@10 | Precision@10 | F1@10 | HR@10 | ARHR@10 | Skipped (no rel) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in results:
        m = res["metrics"]
        p_str = ", ".join(f"{k}={v}" for k, v in res["model_params"].items())
        lines.append(
            f"| `{res['model_name']}` | `{p_str}` | **{m['ndcg@10']:.5f}** | {m['recall@10']:.5f} | {m['recall@20']:.5f} | "
            f"{m['map@10']:.5f} | {m['mrr@10']:.5f} | {m['precision@10']:.5f} | {m['f1@10']:.5f} | "
            f"{m['hit_rate@10']:.5f} | {m['arhr@10']:.5f} | {res['n_users_skipped_no_relevant']:,} ({res['pct_users_skipped_no_relevant']:.2f}%) |"
        )

    lines.extend([
        "",
        "## 2. Beyond-Accuracy Metrics (RQ5)",
        "",
        "| Model | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Mean Pop@10 | Long-Tail Share@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for res in results:
        m = res["metrics"]
        lines.append(
            f"| `{res['model_name']}` | {m['coverage@10']:.5f} | {m['ild@10']:.5f} | {m['novelty@10']:.4f} | "
            f"{m['gini@10']:.5f} | {m['mean_popularity@10']:.1f} | {m['long_tail_share@10']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Slices (`NDCG@10` / `Recall@10`)",
        "",
        "### 3a. User Training Activity Slices",
        "",
        "| Model | `< 20` train (`n`) | `20–50` train (`n`) | `> 50` train (`n`) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for res in results:
        ua = res["slices"]["user_activity"]
        def _fmt_s(d: dict[str, Any]) -> str:
            if d["n_users"] == 0 or d["ndcg@10"] is None:
                return f"— (0)"
            return f"{d['ndcg@10']:.5f} / {d['recall@10']:.5f} ({d['n_users']:,})"
        lines.append(f"| `{res['model_name']}` | {_fmt_s(ua['lt_20'])} | {_fmt_s(ua['20_to_50'])} | {_fmt_s(ua['gt_50'])} |")

    lines.extend([
        "",
        "### 3b. Item Warmth & Popularity Target Slices (`NDCG@10` / `Recall@10`)",
        "",
        "| Model | Warm Items (`n_users`) | Cold Items (`n_users`) | Head Top-20% (`n_users`) | Long-Tail (`n_users`) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for res in results:
        iw = res["slices"]["item_warmth"]
        ip = res["slices"]["item_popularity"]
        def _fmt_i(d: dict[str, Any]) -> str:
            if d["n_users_with_targets"] == 0 or d["ndcg@10"] is None:
                return "— (0)"
            return f"{d['ndcg@10']:.5f} / {d['recall@10']:.5f} ({d['n_users_with_targets']:,})"
        lines.append(
            f"| `{res['model_name']}` | {_fmt_i(iw['warm'])} | {_fmt_i(iw['cold'])} | {_fmt_i(ip['head'])} | {_fmt_i(ip['tail'])} |"
        )

    lines.extend([
        "",
        "## 4. Validation Tuning Curves (Selection Metric: Val `NDCG@10`)",
        "",
        f"- **Recent popularity window_days** (best = `{best_win}` days, val `NDCG@10` = `{best_win_ndcg:.5f}`): "
        + ", ".join(f"`{d['window_days']}d`: {d['val_ndcg@10']:.5f}" for d in win_curve),
        f"- **Shrunk mean prior_strength** (best = `{best_prior}`, val `NDCG@10` = `{best_prior_ndcg:.5f}`): "
        + ", ".join(f"`m={d['prior_strength']:.0f}`: {d['val_ndcg@10']:.5f}" for d in prior_curve),
        f"- **User+item bias `reg_item`** (best = `{best_reg}`, val `NDCG@10` = `{best_reg_ndcg:.5f}`)",
        "",
        "## 5. Rating-Model Error Diagnostics Only (Rule 3: NOT Used for Selection)",
        "",
        "| Model | Test RMSE (full 4.12M rows) | Test MAE (full 4.12M rows) |",
        "| --- | ---: | ---: |",
        f"| `shrunk_mean` | {rating_diag['shrunk_mean']['rmse']:.5f} | {rating_diag['shrunk_mean']['mae']:.5f} |",
        f"| `user_item_bias` | {rating_diag['user_item_bias']['rmse']:.5f} | {rating_diag['user_item_bias']['mae']:.5f} |",
        "",
        f"- Total elapsed: `{time.perf_counter() - t0:.2f}s`",
        "",
    ])

    Path("reports/e1_baselines.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/e1_summary.json").write_text(
        json.dumps({"window_curve": win_curve, "prior_curve": prior_curve, "rating_diag": rating_diag, "models": results}, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("E1 report written to reports/e1_baselines.md in %.2fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
