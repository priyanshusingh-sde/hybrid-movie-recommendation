"""ML-20M E9 LightGBM LambdaRank benchmark (search, 5 seeds, slices, E6-E8 comparison).

Uses the EXACT same saved candidate tables and full-catalogue evaluator as E6-E8:
- Fit / inner-val user split from meta_train_val_s20k_neg50.parquet (disjoint from val_s5k!)
- Select best config strictly on meta_eval_val_s5k.parquet (NDCG@10)
- Evaluate 5 seeds + 5-seed ensemble on meta_eval_test_s10k.parquet (n=10,000, seed=42)
- Checkpointed atomically per trial & per seed under artifacts/checkpoints/e9_lgbm_ml20m/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import GenreFeatureBuilder
from recsys.fusion.features import sample_meta_negatives
from recsys.fusion.lgbm_ranker import (
    LGBMLambdaRanker,
    select_feature_columns,
    split_users_for_inner_val,
)
from recsys.fusion.stage2 import evaluate_candidate_predictions, fast_ndcg_at_10_from_candidates
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.reports.e9_lgbm")

META_DIR = Path("data/processed/ml-20m/meta_features")
CKPT_DIR = Path("artifacts/checkpoints/e9_lgbm_ml20m")
MODEL_DIR = Path("artifacts/fusion_ml20m")
OUT_EXP_DIR = Path("reports/experiments/E9_lgbm_lambdarank_ml20m")
PU_DIR = Path("reports/experiments/S2_E9_lgbm_lambdarank_ml20m_test_s10k")
SEEDS = (42, 43, 44, 45, 46)
SAMPLE_SEED = 42


def _trial_grid() -> list[dict[str, Any]]:
    """Structured search covering trees 100-800, leaves 15-63, lr 0.02-0.1, min_data 20-100, neg 20/50, uniform/pop."""
    return [
        {"id": "t01_l31_lr05_n50_uni", "num_boost_round": 600, "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 40, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t02_l15_lr04_n50_uni", "num_boost_round": 800, "num_leaves": 15, "learning_rate": 0.04, "min_data_in_leaf": 60, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t03_l63_lr02_n50_uni", "num_boost_round": 800, "num_leaves": 63, "learning_rate": 0.02, "min_data_in_leaf": 100, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t04_l31_lr10_n50_uni", "num_boost_round": 400, "num_leaves": 31, "learning_rate": 0.10, "min_data_in_leaf": 20, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t05_l31_lr05_n20_uni", "num_boost_round": 600, "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 40, "neg_per_pos": 20, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t06_l31_lr05_n20_pop", "num_boost_round": 600, "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 40, "neg_per_pos": 20, "neg_strategy": "popularity", "label_col": "label_bin"},
        {"id": "t07_l47_lr03_n50_uni", "num_boost_round": 800, "num_leaves": 47, "learning_rate": 0.03, "min_data_in_leaf": 80, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_bin"},
        {"id": "t08_l31_lr05_n50_graded", "num_boost_round": 600, "num_leaves": 31, "learning_rate": 0.05, "min_data_in_leaf": 40, "neg_per_pos": 50, "neg_strategy": "uniform", "label_col": "label_graded"},
    ]


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    PU_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle & split...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    rel_val_map = split.relevant_items_by_user(part="val", threshold=cfg.eval.relevant_threshold)

    logger.info("Loading Stage 2 meta-feature tables...")
    val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet").to_pandas()
    val_u_set = set(val_df["user_idx"].unique().tolist())
    u_v = val_df["user_idx"].to_numpy(dtype=np.int32)
    i_v = val_df["item_idx"].to_numpy(dtype=np.int32)

    fit_all = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet").to_pandas()
    # Keep val_s5k 100% unseen during E9 training & early stopping!
    fit_all = fit_all.loc[~fit_all["user_idx"].isin(val_u_set)].reset_index(drop=True)
    feature_cols = select_feature_columns(fit_all)
    # Also ensure every feature exists in val_df
    feature_cols = [c for c in feature_cols if c in val_df.columns]
    logger.info("Using %d features (zero IDs/labels); disjoint fit rows=%d (%d users)", len(feature_cols), len(fit_all), fit_all["user_idx"].nunique())

    # Split USERS (not rows!) for inner train / inner val early stopping
    inner_tr, inner_va, tr_u_list, va_u_list = split_users_for_inner_val(fit_all, val_frac=0.20, seed=42)
    logger.info("Inner USER split: train=%d users (%d rows) | early-stop val=%d users (%d rows)", len(tr_u_list), len(inner_tr), len(va_u_list), len(inner_va))
    del fit_all

    # --- Phase 1: Structured hyperparameter search (checkpointed per trial!) ---
    trials_out: list[dict[str, Any]] = []
    for tcfg in _trial_grid():
        sk = f"trial_{tcfg['id']}"
        if ckpt.is_stage_done(sk):
            cached = ckpt.load_stage(sk)
            assert cached is not None
            trials_out.append(cached)
            logger.info("Resumed %s -> val_s5k NDCG@10=%.5f (best_iter=%d)", tcfg["id"], cached["val_s5k_ndcg@10"], cached["best_iteration"])
            continue

        t0 = time.perf_counter()
        if int(tcfg["neg_per_pos"]) < 50 or tcfg["neg_strategy"] == "popularity":
            tr_use = sample_meta_negatives(
                inner_tr,
                neg_per_pos=int(tcfg["neg_per_pos"]),
                strategy=tcfg["neg_strategy"],
                label_col="label_bin",
                seed=42,
            )
        else:
            tr_use = inner_tr

        ranker = LGBMLambdaRanker(
            num_boost_round=int(tcfg["num_boost_round"]),
            num_leaves=int(tcfg["num_leaves"]),
            learning_rate=float(tcfg["learning_rate"]),
            min_data_in_leaf=int(tcfg["min_data_in_leaf"]),
            early_stopping_rounds=40,
            label_col=str(tcfg["label_col"]),
            seed=42,
        )
        ranker.fit(tr_use, inner_va, feature_cols=feature_cols)
        val_preds = ranker.predict(val_df)
        val_ndcg = fast_ndcg_at_10_from_candidates(u_v, i_v, val_preds, rel_val_map)
        res = {
            **tcfg,
            "best_iteration": ranker.best_iteration_,
            "inner_val_ndcg@10": round(ranker.best_val_ndcg10_, 5),
            "val_s5k_ndcg@10": round(val_ndcg, 5),
            "train_rows": int(len(tr_use)),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ckpt.save_stage(sk, res)
        trials_out.append(res)
        logger.info("Trial %-26s | iter=%3d | inner=%.5f | val_s5k=%.5f [%.1fs]", tcfg["id"], res["best_iteration"], res["inner_val_ndcg@10"], res["val_s5k_ndcg@10"], res["elapsed_s"])

    best_trial = max(trials_out, key=lambda x: x["val_s5k_ndcg@10"])
    logger.info("BEST E9 trial on val_s5k NDCG@10: %s = %.5f", best_trial["id"], best_trial["val_s5k_ndcg@10"])

    # --- Phase 2: 5-seed training with atomic checkpoints ---
    seed_models: list[LGBMLambdaRanker] = []
    seed_val_scores: list[float] = []
    tr_best_base = inner_tr
    if int(best_trial["neg_per_pos"]) < 50 or best_trial["neg_strategy"] == "popularity":
        tr_best_base = sample_meta_negatives(
            inner_tr,
            neg_per_pos=int(best_trial["neg_per_pos"]),
            strategy=best_trial["neg_strategy"],
            label_col="label_bin",
            seed=42,
        )

    for sd in SEEDS:
        m_path = MODEL_DIR / f"e9_lgbm_seed{sd}.joblib"
        sk = f"seed_{sd}"
        if ckpt.is_stage_done(sk) and m_path.exists():
            import joblib
            rk = joblib.load(m_path)
            meta = ckpt.load_stage(sk)
            assert meta is not None
            seed_models.append(rk)
            seed_val_scores.append(float(meta["val_s5k_ndcg@10"]))
            logger.info("Resumed seed %d (val_s5k NDCG@10=%.5f)", sd, meta["val_s5k_ndcg@10"])
            continue

        t0 = time.perf_counter()
        rk = LGBMLambdaRanker(
            num_boost_round=int(best_trial["num_boost_round"]),
            num_leaves=int(best_trial["num_leaves"]),
            learning_rate=float(best_trial["learning_rate"]),
            min_data_in_leaf=int(best_trial["min_data_in_leaf"]),
            early_stopping_rounds=40,
            label_col=str(best_trial["label_col"]),
            seed=sd,
        )
        rk.fit(tr_best_base, inner_va, feature_cols=feature_cols)
        vp = rk.predict(val_df)
        vn = fast_ndcg_at_10_from_candidates(u_v, i_v, vp, rel_val_map)
        import joblib
        joblib.dump(rk, m_path)
        ckpt.save_stage(sk, {"seed": sd, "best_iteration": rk.best_iteration_, "val_s5k_ndcg@10": round(vn, 5), "elapsed_s": round(time.perf_counter() - t0, 1)})
        seed_models.append(rk)
        seed_val_scores.append(vn)
        logger.info("Seed %d | iter=%3d | val_s5k NDCG@10=%.5f [%.1fs]", sd, rk.best_iteration_, vn, time.perf_counter() - t0)

    # Save best single seed model (.txt + .meta.json) + feature list + importances + config
    best_sd_idx = int(np.argmax(seed_val_scores))
    best_model = seed_models[best_sd_idx]
    best_model.save(MODEL_DIR / "e9_lgbm_best.txt")
    (OUT_EXP_DIR / "feature_list.json").write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    (OUT_EXP_DIR / "search_trials.json").write_text(json.dumps(trials_out, indent=2), encoding="utf-8")
    base_cfg_dict = yaml.safe_load(Path("configs/ml20m.yaml").read_text(encoding="utf-8"))
    base_cfg_dict["run"] = {
        "experiment_id": "E9",
        "model_name": "E9_lgbm_lambdarank_5seed",
        "model_params": best_trial,
        "part": "test",
        "sample_n_users": 10000,
        "sample_seed": SAMPLE_SEED,
        "data_hash": "meta_eval_test_s10k",
        "seeds": list(SEEDS),
        "best_seed": SEEDS[best_sd_idx],
        "n_features": len(feature_cols),
    }
    (OUT_EXP_DIR / "resolved_config.yaml").write_text(
        yaml.safe_dump(base_cfg_dict, sort_keys=False),
        encoding="utf-8",
    )
    imp_df = best_model.feature_importances()
    imp_df.to_csv(OUT_EXP_DIR / "feature_importances.csv", index=False)

    # Val evaluation of 5-seed ensemble
    val_ens_preds = np.mean([m.predict(val_df) for m in seed_models], axis=0).astype(np.float32)
    val_ens_rep = evaluate_candidate_predictions(
        val_df, val_ens_preds, split, cfg.eval,
        model_name="E9_lgbm_lambdarank_5seed", part="val", diversity_features=genre_feats, sample_seed=SAMPLE_SEED,
    )
    logger.info("VAL  E9_lgbm_lambdarank_5seed | NDCG@10=%.5f | Rec@10=%.5f | Cov@10=%.4f", val_ens_rep.metrics["ndcg@10"], val_ens_rep.metrics["recall@10"], val_ens_rep.metrics["coverage@10"])
    del inner_tr, inner_va, tr_best_base, val_df, val_ens_preds

    # --- Phase 3: Single TEST evaluation on identical meta_eval_test_s10k.parquet ---
    logger.info("Loading meta_eval_test_s10k.parquet for final test evaluation...")
    test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + feature_cols).to_pandas()
    seed_test_ndcgs: list[float] = []
    ens_test_acc = np.zeros(len(test_df), dtype=np.float64)
    for sd, rk in zip(SEEDS, seed_models):
        tp = rk.predict(test_df)
        ens_test_acc += tp
        rep_s = evaluate_candidate_predictions(
            test_df, tp, split, cfg.eval, model_name=f"E9_seed{sd}", part="test", sample_seed=SAMPLE_SEED,
        )
        seed_test_ndcgs.append(rep_s.metrics["ndcg@10"])
        logger.info("TEST E9 seed=%d | NDCG@10=%.5f | Rec@10=%.5f", sd, rep_s.metrics["ndcg@10"], rep_s.metrics["recall@10"])

    ens_test_preds = (ens_test_acc / len(seed_models)).astype(np.float32)
    test_rep = evaluate_candidate_predictions(
        test_df, ens_test_preds, split, cfg.eval,
        model_name="E9_lgbm_lambdarank_5seed", part="test", diversity_features=genre_feats,
        save_per_user_path=PU_DIR / "per_user.parquet", sample_seed=SAMPLE_SEED,
    )
    (PU_DIR / "metrics.json").write_text(json.dumps(test_rep.to_summary_dict(), indent=2), encoding="utf-8")

    # Paired statistical test vs E7a_linear_ndcg10 on exact same 9,801 test users
    e7_pu_path = Path("reports/experiments/S2_E7a_linear_ndcg10_ml20m_test_s10k/per_user.parquet")
    sig_info: dict[str, Any] = {}
    if e7_pu_path.exists():
        e7_pu = pq.read_table(e7_pu_path, columns=["user_idx", "ndcg@10"]).to_pandas()
        e9_pu = test_rep.per_user_df[["user_idx", "ndcg@10"]]  # type: ignore[index]
        merged = e9_pu.merge(e7_pu, on="user_idx", suffixes=("_e9", "_e7"))
        diff = merged["ndcg@10_e9"].to_numpy() - merged["ndcg@10_e7"].to_numpy()
        t_stat, t_p = ttest_rel(merged["ndcg@10_e9"], merged["ndcg@10_e7"])
        w_stat, w_p = wilcoxon(diff) if np.any(diff != 0.0) else (0.0, 1.0)
        sig_info = {
            "n_paired_users": int(len(merged)),
            "mean_diff_e9_minus_e7a": round(float(diff.mean()), 6),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_p": float(t_p),
            "wilcoxon_stat": round(float(w_stat), 2),
            "wilcoxon_p": float(w_p),
        }

    # Load E6-E8 summary for identical side-by-side comparison
    e6_e8_sum = json.loads(Path("reports/fusion_e6_e8_summary.json").read_text(encoding="utf-8"))
    comp_rows = []
    for m_name, m_rep in e6_e8_sum["test"].items():
        comp_rows.append({"model": m_name, "val_ndcg@10": e6_e8_sum["val"][m_name]["metrics"]["ndcg@10"], **m_rep["metrics"], "slices": m_rep["slices"]["user_activity"]})
    comp_rows.append({"model": "E9_lgbm_lambdarank_5seed", "val_ndcg@10": val_ens_rep.metrics["ndcg@10"], **test_rep.metrics, "slices": test_rep.slices["user_activity"]})
    comp_rows.sort(key=lambda r: r["ndcg@10"], reverse=True)

    mean_5 = float(np.mean(seed_test_ndcgs))
    std_5 = float(np.std(seed_test_ndcgs, ddof=1))
    delta_vs_e7 = round(test_rep.metrics["ndcg@10"] - e6_e8_sum["test"]["E7a_linear_ndcg10"]["metrics"]["ndcg@10"], 5)

    # Write markdown + JSON report
    lines = [
        "# Stage 2 `E9` LightGBM LambdaRank Report — ML-20M",
        "",
        f"> **Identical conditions as `E6`–`E8`:** same `meta_eval_val_s5k.parquet` (`n=5,000`) & `meta_eval_test_s10k.parquet` (`n=10,000, seed=42`), same full-catalogue evaluator (`evaluate_candidate_predictions`), `val_s5k` held completely unseen during training & early stopping.",
        f"> **Inner validation:** **user-level split** (`{len(tr_u_list):,}` train users / `{len(va_u_list):,}` early-stop val users, zero user overlap).",
        f"> **5-seed test `NDCG@10`:** mean **`{mean_5:.5f} ± {std_5:.5f}`** (per-seed: `{[round(x, 5) for x in seed_test_ndcgs]}`); 5-seed ensemble **`{test_rep.metrics['ndcg@10']:.5f}`**.",
        f"> **Negative sampling note:** searched `neg_per_pos ∈ {{20, 50}}` × `uniform`/`popularity` (plus `label_graded` check). `neg_per_pos=100` was not sampled because saved `meta_train_val_s20k_neg50.parquet` caps at `50` negatives per positive.",
        "",
        "## 1. Side-by-Side Test Leaderboard (`E6`–`E9` + RQ3 Baseline)",
        "",
        "| Model | Val NDCG@10 | **Test NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp_rows:
        lines.append(
            f"| `{r['model']}` | {r['val_ndcg@10']:.5f} | **{r['ndcg@10']:.5f}** | {r['recall@10']:.5f} | "
            f"{r['recall@20']:.5f} | {r['precision@10']:.5f} | {r['f1@10']:.5f} | {r['hit_rate@10']:.5f} | "
            f"{r['coverage@10']:.5f} | {r['ild@10']:.4f} | {r['novelty@10']:.3f} | {r['gini@10']:.5f} |"
        )

    lines.extend([
        "",
        "## 2. Activity Slices on Test (`NDCG@10`)",
        "",
        "| Model | `<20` | `20–50` | `>50` |",
        "| --- | ---: | ---: | ---: |",
    ])
    for r in comp_rows:
        sl = r["slices"]
        lines.append(f"| `{r['model']}` | {sl['lt_20']['ndcg@10'] or 0.0:.5f} | {sl['20_to_50']['ndcg@10'] or 0.0:.5f} | {sl['gt_50']['ndcg@10'] or 0.0:.5f} |")

    lines.extend([
        "",
        "## 3. Paired Statistical Test (`E9` Ensemble vs. `E7a_linear_ndcg10`)",
        "",
        f"- **Paired users:** `{sig_info.get('n_paired_users', 0):,}`",
        f"- **`Δ NDCG@10 (E9 − E7a)`:** **`{delta_vs_e7:+.5f}`**",
        f"- **Paired t-test:** `t = {sig_info.get('paired_t_stat')}`, `p = {sig_info.get('paired_t_p')}`",
        f"- **Wilcoxon signed-rank:** `W = {sig_info.get('wilcoxon_stat')}`, `p = {sig_info.get('wilcoxon_p')}`",
        "",
        "## 4. Top 15 Features by Gain Importance (`e9_lgbm_best.txt`)",
        "",
        "| Rank | Feature | Gain | Splits |",
        "| ---: | --- | ---: | ---: |",
    ])
    for rk_i, row in enumerate(imp_df.head(15).itertuples(index=False), start=1):
        lines.append(f"| {rk_i} | `{row.feature}` | {row.gain:,.1f} | {int(row.split):,} |")

    lines.extend([
        "",
        "## 5. Hyperparameter Search Trials (Selected on `val_s5k NDCG@10`)",
        "",
        "| Trial | Leaves | LR | Min Data | Negs | Label | Best Iter | Inner Val | **Val s5k NDCG@10** |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ])
    for tr in sorted(trials_out, key=lambda x: x["val_s5k_ndcg@10"], reverse=True):
        lines.append(
            f"| `{tr['id']}` | {tr['num_leaves']} | {tr['learning_rate']} | {tr['min_data_in_leaf']} | "
            f"{tr['neg_per_pos']} ({tr['neg_strategy'][:3]}) | `{tr['label_col']}` | {tr['best_iteration']} | "
            f"{tr['inner_val_ndcg@10']:.5f} | **{tr['val_s5k_ndcg@10']:.5f}** |"
        )
    lines.extend([
        "",
        f"- **Artifacts saved:** `artifacts/fusion_ml20m/e9_lgbm_best.txt`, `{OUT_EXP_DIR}/feature_list.json`, `{OUT_EXP_DIR}/resolved_config.yaml`, `{OUT_EXP_DIR}/feature_importances.csv`, `{PU_DIR}/per_user.parquet`.",
        f"- **Total elapsed:** `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/e9_lgbm_results.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/e9_lgbm_summary.json").write_text(
        json.dumps(
            {
                "best_trial": best_trial,
                "trials": trials_out,
                "seeds": list(SEEDS),
                "seed_val_ndcg10": [round(x, 5) for x in seed_val_scores],
                "seed_test_ndcg10": seed_test_ndcgs,
                "mean_5seed_test_ndcg10": round(mean_5, 5),
                "std_5seed_test_ndcg10": round(std_5, 5),
                "val_ensemble": val_ens_rep.to_summary_dict(),
                "test_ensemble": test_rep.to_summary_dict(),
                "paired_vs_e7a": sig_info,
                "top_15_features": imp_df.head(15).to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Done! E9 ensemble TEST NDCG@10=%.5f (Δ vs E7a = %+.5f) in %.1fs", test_rep.metrics["ndcg@10"], delta_vs_e7, time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
