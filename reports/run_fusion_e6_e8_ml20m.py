"""ML-20M Stage 2 fusion benchmark: E6 (RMSE + Yang et al.), E7 (NDCG@10 + RRF), E8 (LogReg), RQ3 (n/(n+kappa)).

All models use the EXACT same saved candidate tables and shared full-catalogue evaluator
(``evaluate_candidate_predictions``) reserved for E9:
- Fit on meta_train_val_s20k_neg50.parquet (excluding val_s5k users -> zero overlap!)
- Select hyperparameters on meta_eval_val_s5k.parquet (validation NDCG@10 only; E6 RMSE comparison-only!)
- Evaluate ONCE on meta_eval_test_s10k.parquet (n=10,000, seed=42, full-catalogue denominators)

Checkpointed atomically under artifacts/checkpoints/fusion_e6_e8_ml20m/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import GenreFeatureBuilder
from recsys.fusion.stage2 import (
    DEFAULT_STAGE1_SCORERS,
    AdaptiveHistoryWeightFusion,
    LogisticStacker,
    RRFFusion,
    evaluate_candidate_predictions,
    fast_ndcg_at_10_from_candidates,
    fit_linear_blend_ndcg,
    fit_linear_blend_rmse,
    yang_et_al_style_blend,
)
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.reports.fusion_e6_e8")

META_DIR = Path("data/processed/ml-20m/meta_features")
CKPT_DIR = Path("artifacts/checkpoints/fusion_e6_e8_ml20m")
MODEL_DIR = Path("artifacts/fusion_ml20m")
EXP_DIR = Path("reports/experiments")
SAMPLE_SEED = 42


def _needed_columns(include_labels: bool) -> list[str]:
    cols = ["user_idx", "item_idx", "u_history_len"]
    for s in DEFAULT_STAGE1_SCORERS:
        cols.extend([f"norm_score_{s}", f"rank_{s}", f"missing_{s}"])
    if include_labels:
        cols.extend(["label_bin", "label_graded"])
    return cols


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle & split...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    rel_val_map = split.relevant_items_by_user(part="val", threshold=cfg.eval.relevant_threshold)

    logger.info("Loading compact Stage 2 candidate columns (low RAM)...")
    val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet", columns=_needed_columns(False)).to_pandas()
    val_users_set = set(val_df["user_idx"].unique().tolist())

    fit_df = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet", columns=_needed_columns(True)).to_pandas()
    # Hold out val_s5k users so ZERO overlap between Stage 2 fitting and val selection!
    fit_df = fit_df.loc[~fit_df["user_idx"].isin(val_users_set)].reset_index(drop=True)
    n_fit_users = int(fit_df["user_idx"].nunique())
    logger.info("Fit users (disjoint from val_s5k): %d (%d rows) | Val select users: %d (%d rows)", n_fit_users, len(fit_df), len(val_users_set), len(val_df))

    # Build val ratings array ONLY for E6 diagnostic RMSE fit (strictly disjoint fit users!)
    fit_u_set = set(fit_df["user_idx"].unique().tolist())
    val_sub = split.val.loc[split.val["user_idx"].isin(fit_u_set)]
    r_lookup = {
        (int(uu), int(ii)): float(rr)
        for uu, ii, rr in zip(
            val_sub["user_idx"].to_numpy(dtype=np.int32),
            val_sub["item_idx"].to_numpy(dtype=np.int32),
            val_sub["rating"].to_numpy(dtype=np.float32),
        )
    }
    fit_ratings = np.array(
        [r_lookup.get((int(uu), int(ii)), np.nan) for uu, ii in zip(fit_df["user_idx"].to_numpy(dtype=np.int32), fit_df["item_idx"].to_numpy(dtype=np.int32))],
        dtype=np.float32,
    )

    # Fit / load all 6 models with atomic checkpoints
    models_meta: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}

    # 1. E6a: Linear blend tuned on RMSE (old design, comparison ONLY — Rule 3!)
    if ckpt.is_stage_done("e6_linear_rmse"):
        m_e6r = joblib.load(MODEL_DIR / "e6_linear_rmse.joblib")
        models_meta["E6a_linear_rmse_diag"] = ckpt.load_stage("e6_linear_rmse")
    else:
        m_e6r, info_r = fit_linear_blend_rmse(fit_df, fit_ratings, DEFAULT_STAGE1_SCORERS)
        joblib.dump(m_e6r, MODEL_DIR / "e6_linear_rmse.joblib")
        info_r["weights"] = m_e6r.weights
        info_r["is_diagnostic_e6"] = True
        ckpt.save_stage("e6_linear_rmse", info_r)
        models_meta["E6a_linear_rmse_diag"] = info_r
    val_preds["E6a_linear_rmse_diag"] = m_e6r.predict(val_df)
    logger.info("E6a_linear_rmse_diag (COMPARISON ONLY) fit_rmse=%s", models_meta["E6a_linear_rmse_diag"].get("fit_rmse"))

    # 2. E6b: Yang et al. (2025) style blend (no demographics on ML-20M!)
    m_e6y, info_y = yang_et_al_style_blend(DEFAULT_STAGE1_SCORERS, has_demographics=False)
    joblib.dump(m_e6y, MODEL_DIR / "e6_yang_style.joblib")
    models_meta["E6b_yang_style_blend_diag"] = info_y
    val_preds["E6b_yang_style_blend_diag"] = m_e6y.predict(val_df)

    # 3. E7a: Linear blend tuned strictly on validation NDCG@10
    if ckpt.is_stage_done("e7_linear_ndcg10"):
        m_e7l = joblib.load(MODEL_DIR / "e7_linear_ndcg10.joblib")
        models_meta["E7a_linear_ndcg10"] = ckpt.load_stage("e7_linear_ndcg10")
    else:
        m_e7l, info_7l = fit_linear_blend_ndcg(val_df, rel_val_map, DEFAULT_STAGE1_SCORERS, n_random_trials=40, seed=42)
        joblib.dump(m_e7l, MODEL_DIR / "e7_linear_ndcg10.joblib")
        ckpt.save_stage("e7_linear_ndcg10", info_7l)
        models_meta["E7a_linear_ndcg10"] = info_7l
    val_preds["E7a_linear_ndcg10"] = m_e7l.predict(val_df)
    logger.info("E7a_linear_ndcg10 val_ndcg@10=%.5f", models_meta["E7a_linear_ndcg10"]["val_ndcg@10"])

    # 4. E7b: Reciprocal Rank Fusion (tune k on val NDCG@10)
    u_v = val_df["user_idx"].to_numpy(dtype=np.int32)
    i_v = val_df["item_idx"].to_numpy(dtype=np.int32)
    best_k, best_k_s = 60.0, -1.0
    rrf_sweep: dict[str, float] = {}
    for k_c in (20.0, 40.0, 60.0, 100.0):
        sc = fast_ndcg_at_10_from_candidates(u_v, i_v, RRFFusion(k_rrf=k_c).predict(val_df), rel_val_map)
        rrf_sweep[str(int(k_c))] = round(sc, 5)
        if sc > best_k_s:
            best_k_s, best_k = sc, k_c
    m_e7r = RRFFusion(k_rrf=best_k, scorer_names=DEFAULT_STAGE1_SCORERS, name="E7b_rrf")
    joblib.dump(m_e7r, MODEL_DIR / "e7_rrf.joblib")
    models_meta["E7b_rrf"] = {"best_k": best_k, "val_ndcg@10": round(best_k_s, 5), "sweep": rrf_sweep}
    val_preds["E7b_rrf"] = m_e7r.predict(val_df)
    logger.info("E7b_rrf best_k=%d val_ndcg@10=%.5f", int(best_k), best_k_s)

    # 5. E8: Logistic Regression stacker (fit strictly on disjoint fit_df!)
    if ckpt.is_stage_done("e8_logreg_stacker"):
        m_e8 = joblib.load(MODEL_DIR / "e8_logreg_stacker.joblib")
        models_meta["E8_logreg_stacker"] = ckpt.load_stage("e8_logreg_stacker")
    else:
        best_c, best_c_s, best_lr = 1.0, -1.0, None
        lr_sweep: dict[str, float] = {}
        for c_val in (0.1, 1.0, 10.0):
            lr_cand = LogisticStacker(DEFAULT_STAGE1_SCORERS, c_reg=c_val, include_missing=True, include_ranks=True).fit(fit_df)
            sc = fast_ndcg_at_10_from_candidates(u_v, i_v, lr_cand.predict(val_df), rel_val_map)
            lr_sweep[str(c_val)] = round(sc, 5)
            logger.info("E8 LogReg C=%.1f -> val NDCG@10=%.5f", c_val, sc)
            if sc > best_c_s:
                best_c_s, best_c, best_lr = sc, c_val, lr_cand
        assert best_lr is not None
        m_e8 = best_lr
        joblib.dump(m_e8, MODEL_DIR / "e8_logreg_stacker.joblib")
        info_lr = {"best_c": best_c, "val_ndcg@10": round(best_c_s, 5), "sweep": lr_sweep, "n_features": len(m_e8.feature_cols_)}
        ckpt.save_stage("e8_logreg_stacker", info_lr)
        models_meta["E8_logreg_stacker"] = info_lr
    val_preds["E8_logreg_stacker"] = m_e8.predict(val_df)

    # 6. RQ3 baseline: Adaptive weight n / (n + kappa)
    best_kap, best_kap_s = 20.0, -1.0
    kap_sweep: dict[str, float] = {}
    for kap in (5.0, 10.0, 20.0, 40.0, 80.0, 150.0):
        sc = fast_ndcg_at_10_from_candidates(u_v, i_v, AdaptiveHistoryWeightFusion(kappa=kap).predict(val_df), rel_val_map)
        kap_sweep[str(int(kap))] = round(sc, 5)
        if sc > best_kap_s:
            best_kap_s, best_kap = sc, kap
    m_rq3 = AdaptiveHistoryWeightFusion(kappa=best_kap, name="RQ3_adaptive_n_kappa")
    joblib.dump(m_rq3, MODEL_DIR / "rq3_adaptive_n_kappa.joblib")
    models_meta["RQ3_adaptive_n_kappa"] = {"best_kappa": best_kap, "val_ndcg@10": round(best_kap_s, 5), "sweep": kap_sweep}
    val_preds["RQ3_adaptive_n_kappa"] = m_rq3.predict(val_df)
    logger.info("RQ3_adaptive_n_kappa best_kappa=%d val_ndcg@10=%.5f", int(best_kap), best_kap_s)

    # Evaluate ALL 6 on validation (same shared evaluator)
    val_reports: dict[str, dict[str, Any]] = {}
    for name, preds in val_preds.items():
        rep = evaluate_candidate_predictions(
            val_df, preds, split, cfg.eval,
            model_name=name, part="val", diversity_features=genre_feats, sample_seed=SAMPLE_SEED,
        )
        val_reports[name] = rep.to_summary_dict()
        logger.info("VAL  %-28s | NDCG@10=%.5f | Rec@10=%.5f | Cov@10=%.4f", name, rep.metrics["ndcg@10"], rep.metrics["recall@10"], rep.metrics["coverage@10"])

    # Free fit_df & val_df before loading 8.1M test rows (8 GB RAM safe!)
    del fit_df, fit_ratings, val_df, val_preds

    # Single TEST evaluation for each finalized Stage 2 model (Rule 2; same candidates & evaluator as E9!)
    logger.info("Loading compact test candidates (meta_eval_test_s10k.parquet)...")
    test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=_needed_columns(False)).to_pandas()
    all_models = {
        "E6a_linear_rmse_diag": m_e6r,
        "E6b_yang_style_blend_diag": m_e6y,
        "E7a_linear_ndcg10": m_e7l,
        "E7b_rrf": m_e7r,
        "E8_logreg_stacker": m_e8,
        "RQ3_adaptive_n_kappa": m_rq3,
    }
    test_reports: dict[str, dict[str, Any]] = {}
    for name, mod in all_models.items():
        pu_path = EXP_DIR / f"S2_{name}_ml20m_test_s10k" / "per_user.parquet"
        preds_t = mod.predict(test_df)
        rep_t = evaluate_candidate_predictions(
            test_df, preds_t, split, cfg.eval,
            model_name=name, part="test", diversity_features=genre_feats,
            save_per_user_path=pu_path, sample_seed=SAMPLE_SEED,
        )
        test_reports[name] = rep_t.to_summary_dict()
        (pu_path.parent / "metrics.json").write_text(json.dumps(test_reports[name], indent=2), encoding="utf-8")
        logger.info(
            "TEST %-28s | NDCG@10=%.5f | Rec@10=%.5f | Rec@20=%.5f | Cov@10=%.4f | ILD=%.4f | Gini=%.4f",
            name, rep_t.metrics["ndcg@10"], rep_t.metrics["recall@10"], rep_t.metrics["recall@20"],
            rep_t.metrics["coverage@10"], rep_t.metrics["ild@10"], rep_t.metrics["gini@10"],
        )

    # Write markdown + JSON report
    lines = [
        "# Stage 2 Fusion Results — `E6`, `E7`, `E8`, and RQ3 `n/(n+κ)` Baseline (ML-20M)",
        "",
        "> **Shared candidates & evaluator (identical to future `E9`):**",
        "> - Fit users: **`{:,}`** (from `meta_train_val_s20k_neg50.parquet`, **disjoint** from `val_s5k` selection users).",
        "> - Validation selection: `meta_eval_val_s5k.parquet` (`n=5,000, seed=42`, full unsampled pool).",
        "> - Final test evaluation: `meta_eval_test_s10k.parquet` (`n=10,000, seed=42`, full unsampled pool, **full-catalogue denominators**).",
        "> - **Rule 3 note:** `E6a_linear_rmse_diag` and `E6b_yang_style_blend_diag` are **comparison-only diagnostics** — never used for headline selection.",
        "",
        "## 1. Test Leaderboard (`test`, `sampled users n=10,000, seed=42`)",
        "",
        "| Model | Role | **Val NDCG@10** | **Test NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines[3] = lines[3].format(n_fit_users)
    roles = {
        "E6a_linear_rmse_diag": "Diag (RMSE old design)",
        "E6b_yang_style_blend_diag": "Diag (Yang et al. style)",
        "E7a_linear_ndcg10": "Headline (linear NDCG@10)",
        "E7b_rrf": f"Headline (RRF k={int(best_k)})",
        "E8_logreg_stacker": f"Headline (LogReg C={models_meta['E8_logreg_stacker']['best_c']})",
        "RQ3_adaptive_n_kappa": f"RQ3 baseline (κ={int(best_kap)})",
    }
    ordered_names = sorted(test_reports.keys(), key=lambda n: test_reports[n]["metrics"]["ndcg@10"], reverse=True)
    for name in ordered_names:
        vm = val_reports[name]["metrics"]
        tm = test_reports[name]["metrics"]
        lines.append(
            f"| `{name}` | {roles[name]} | {vm['ndcg@10']:.5f} | **{tm['ndcg@10']:.5f}** | "
            f"{tm['recall@10']:.5f} | {tm['recall@20']:.5f} | {tm['precision@10']:.5f} | {tm['f1@10']:.5f} | "
            f"{tm['hit_rate@10']:.5f} | {tm['coverage@10']:.5f} | {tm['ild@10']:.4f} | {tm['novelty@10']:.3f} | {tm['gini@10']:.5f} |"
        )

    lines.extend([
        "",
        "## 2. Activity Slices on Test (`NDCG@10` by train interactions)",
        "",
        "| Model | `<20` | `20–50` | `>50` |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name in ordered_names:
        ac = test_reports[name]["slices"]["user_activity"]
        lines.append(f"| `{name}` | {ac['lt_20']['ndcg@10'] or 0.0:.5f} | {ac['20_to_50']['ndcg@10'] or 0.0:.5f} | {ac['gt_50']['ndcg@10'] or 0.0:.5f} |")

    lines.extend([
        "",
        "## 3. What Cannot Be Reproduced in Yang et al. Style Blend (ML-20M)",
        "",
    ])
    for note in info_y["cannot_reproduce"]:
        lines.append(f"- {note}")

    lines.extend([
        "",
        "## 4. Learned / Tuned Weights",
        "",
        f"- **`E6a_linear_rmse_diag` weights (fit RMSE=`{models_meta['E6a_linear_rmse_diag'].get('fit_rmse')}`):** `{models_meta['E6a_linear_rmse_diag']['weights']}`",
        f"- **`E7a_linear_ndcg10` weights:** `{models_meta['E7a_linear_ndcg10']['weights']}`",
        f"- **`E7b_rrf` sweep (`k -> val NDCG@10`):** `{models_meta['E7b_rrf']['sweep']}`",
        f"- **`E8_logreg_stacker` sweep (`C -> val NDCG@10`):** `{models_meta['E8_logreg_stacker']['sweep']}`",
        f"- **`RQ3_adaptive_n_kappa` sweep (`κ -> val NDCG@10`):** `{models_meta['RQ3_adaptive_n_kappa']['sweep']}`",
        f"- Total elapsed: `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/fusion_e6_e8_results.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/fusion_e6_e8_summary.json").write_text(
        json.dumps({"models_meta": models_meta, "val": val_reports, "test": test_reports}, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote reports/fusion_e6_e8_results.md in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
