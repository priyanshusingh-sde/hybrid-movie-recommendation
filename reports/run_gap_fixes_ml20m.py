"""Targeted gap-fix benchmark on ML-20M (checkpointed atomically under gap_fixes_ml20m/).

1. Check A — E9 era-feature ablation sanity check:
   Retrains E9 (t04 winning config, seed=42) WITHOUT u_time_since_last_days,
   i_release_year, and i_age_at_pred to quantify pure meta-ranking vs. era alignment.
2. Fix B — Resume E10 capped seeds (45 & 46) directly from epoch_0012.pt up to max_epochs=24,
   patience=4 using live CheckpointManager latest-5 .pt resume! Recomputes E10 5-seed stats.
3. Fix C — E9 neg_per_pos in {20, 50, 100} (uniform vs popularity) fair ablation on the exact
   same disjoint 4,000-user inner-train candidate pool evaluated on held-out val_s5k.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import GenreFeatureBuilder
from recsys.fusion.features import build_train_stats, enrich_candidates_with_features, sample_meta_negatives
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns, split_users_for_inner_val
from recsys.fusion.mlp_ranker import PyTorchMLPRanker
from recsys.fusion.stage2 import evaluate_candidate_predictions, fast_ndcg_at_10_from_candidates
from recsys.logger import get_logger
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.seed import set_seed
from reports.run_candidates_ml20m import PER_SCORER_K, POPULAR_K, _load_stage1_scorers

logger = get_logger("recsys.reports.gap_fixes")

META_DIR = Path("data/processed/ml-20m/meta_features")
EMB_PATH = Path("data/processed/ml-20m/embeddings/e4d_all-MiniLM-L6-v2_full.npy")
OV_PATH = Path("data/processed/ml-20m/movie_overviews.parquet")
NORM_PATH = Path("artifacts/meta_ml20m/score_normalizer.joblib")
E10_CKPT_ROOT = Path("artifacts/checkpoints/e10_mlp_ml20m")
MODEL_DIR = Path("artifacts/fusion_ml20m")
CKPT_DIR = Path("artifacts/checkpoints/gap_fixes_ml20m")
ERA_COLS = {"u_time_since_last_days", "i_release_year", "i_age_at_pred"}


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    bundle = _load_bundle_fast(cfg)
    raw_tags = bundle.tags
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    rel_val_map = split.relevant_items_by_user(part="val", threshold=cfg.eval.relevant_threshold)

    val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet").to_pandas()
    val_u_set = set(val_df["user_idx"].unique().tolist())
    u_v = val_df["user_idx"].to_numpy(dtype=np.int32)
    i_v = val_df["item_idx"].to_numpy(dtype=np.int32)

    fit_all = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet").to_pandas()
    fit_all = fit_all.loc[~fit_all["user_idx"].isin(val_u_set)].reset_index(drop=True)
    feature_cols = [c for c in select_feature_columns(fit_all) if c in val_df.columns]
    inner_tr, inner_va, tr_u_list, _ = split_users_for_inner_val(fit_all, val_frac=0.20, seed=42)
    del fit_all

    # --- Check A: E9 era-feature ablation sanity check ---
    if ckpt.is_stage_done("check_a_no_era"):
        era_res = ckpt.load_stage("check_a_no_era")
        assert era_res is not None
        logger.info("Resumed Check A: %s", era_res)
    else:
        t0 = time.perf_counter()
        no_era_cols = [c for c in feature_cols if c not in ERA_COLS]
        rk_no_era = LGBMLambdaRanker(
            num_boost_round=400, num_leaves=31, learning_rate=0.10, min_data_in_leaf=20,
            early_stopping_rounds=40, label_col="label_bin", seed=42,
        )
        rk_no_era.fit(inner_tr, inner_va, feature_cols=no_era_cols)
        val_p = rk_no_era.predict(val_df)
        val_n = fast_ndcg_at_10_from_candidates(u_v, i_v, val_p, rel_val_map)

        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + no_era_cols).to_pandas()
        test_p = rk_no_era.predict(test_df)
        test_rep = evaluate_candidate_predictions(
            test_df, test_p, split, cfg.eval, model_name="E9_no_era_seed42", part="test", sample_seed=42
        )
        del test_df, test_p
        era_res = {
            "dropped_features": sorted(ERA_COLS),
            "n_features": len(no_era_cols),
            "best_iteration": rk_no_era.best_iteration_,
            "inner_val_ndcg@10": round(rk_no_era.best_val_ndcg10_, 5),
            "val_s5k_ndcg@10": round(val_n, 5),
            "test_s10k_ndcg@10": test_rep.metrics["ndcg@10"],
            "test_s10k_recall@10": test_rep.metrics["recall@10"],
            "test_s10k_recall@20": test_rep.metrics["recall@20"],
            "top_10_features": rk_no_era.feature_importances().head(10).to_dict(orient="records"),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ckpt.save_stage("check_a_no_era", era_res)
        logger.info(
            "Check A (E9 WITHOUT era features) | val_s5k=%.5f | test_s10k=%.5f (vs full E9 seed42 0.15801) [%.1fs]",
            era_res["val_s5k_ndcg@10"], era_res["test_s10k_ndcg@10"], era_res["elapsed_s"],
        )

    # --- Fix B: Resume E10 capped seeds (45 & 46) from epoch_0012.pt up to max_epochs=24 ---
    if ckpt.is_stage_done("fix_b_e10_resume"):
        e10_upd = ckpt.load_stage("fix_b_e10_resume")
        assert e10_upd is not None
        logger.info("Resumed Fix B: %s", e10_upd)
    else:
        t0 = time.perf_counter()
        e10_models: list[PyTorchMLPRanker] = []
        e10_val_sc: dict[int, float] = {}
        e10_eps: dict[int, int] = {}
        for sd in (42, 43, 44, 45, 46):
            if sd in (45, 46):
                # Resume directly from epoch_0012.pt via CheckpointManager!
                rk = PyTorchMLPRanker(
                    hidden_sizes=(128, 64), dropout=0.2, learning_rate=0.001,
                    loss_mode="listwise", max_epochs=24, patience=4, users_per_batch=256, seed=sd,
                )
                rk.fit(inner_tr, inner_va, feature_cols=feature_cols, checkpoint_dir=E10_CKPT_ROOT / f"final_seed_{sd}", keep_last_epochs=5)
                rk.save(MODEL_DIR / f"e10_mlp_seed{sd}_resumed.pt")
                logger.info("Resumed E10 seed=%d -> best_ep=%d (epochs=%d) inner=%.5f", sd, rk.best_epoch_, len(rk.history_), rk.best_inner_ndcg10_)
            else:
                rk = PyTorchMLPRanker.load(MODEL_DIR / f"e10_mlp_seed{sd}.pt")
            vp = rk.predict(val_df)
            vn = fast_ndcg_at_10_from_candidates(u_v, i_v, vp, rel_val_map)
            e10_models.append(rk)
            e10_val_sc[sd] = round(vn, 5)
            e10_eps[sd] = rk.best_epoch_

        # Re-evaluate updated 5-seed E10 on test_s10k
        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + feature_cols).to_pandas()
        seed_test: list[float] = []
        ens_acc = np.zeros(len(test_df), dtype=np.float64)
        for sd, rk in zip((42, 43, 44, 45, 46), e10_models):
            tp = rk.predict(test_df)
            ens_acc += tp
            rs = evaluate_candidate_predictions(test_df, tp, split, cfg.eval, model_name=f"E10_res_seed{sd}", part="test", sample_seed=42)
            seed_test.append(rs.metrics["ndcg@10"])
        ens_rep = evaluate_candidate_predictions(
            test_df, (ens_acc / 5.0).astype(np.float32), split, cfg.eval,
            model_name="E10_pytorch_mlp_5seed_resumed", part="test", diversity_features=genre_feats, sample_seed=42,
        )
        del test_df
        e10_upd = {
            "best_epochs": e10_eps,
            "val_s5k_by_seed": e10_val_sc,
            "test_s10k_by_seed": [round(x, 5) for x in seed_test],
            "mean_5seed_test_ndcg@10": round(float(np.mean(seed_test)), 5),
            "std_5seed_test_ndcg@10": round(float(np.std(seed_test, ddof=1)), 5),
            "ensemble_test_ndcg@10": ens_rep.metrics["ndcg@10"],
            "ensemble_test_recall@10": ens_rep.metrics["recall@10"],
            "ensemble_test_recall@20": ens_rep.metrics["recall@20"],
            "ensemble_coverage@10": ens_rep.metrics["coverage@10"],
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ckpt.save_stage("fix_b_e10_resume", e10_upd)
        logger.info(
            "Fix B (E10 resumed 45/46->24ep) | mean=%.5f ± %.5f | ens=%.5f [%.1fs]",
            e10_upd["mean_5seed_test_ndcg@10"], e10_upd["std_5seed_test_ndcg@10"],
            e10_upd["ensemble_test_ndcg@10"], e10_upd["elapsed_s"],
        )

    # --- Fix C: E9 neg_per_pos in {20, 50, 100} (uniform vs popularity) fair ablation ---
    if ckpt.is_stage_done("fix_c_neg100"):
        neg_res = ckpt.load_stage("fix_c_neg100")
        assert neg_res is not None
        logger.info("Resumed Fix C: %s", neg_res)
    else:
        import joblib
        t0 = time.perf_counter()
        rng = np.random.default_rng(42)
        sub_users = sorted(rng.choice(tr_u_list, size=min(4000, len(tr_u_list)), replace=False).tolist())
        sub_u_set = set(sub_users)
        logger.info("Building full unsampled candidate pool for %d disjoint inner-train users (neg 20/50/100 test)...", len(sub_users))

        ov_df = pq.read_table(OV_PATH).to_pandas() if OV_PATH.exists() else None
        emb_mat = np.load(EMB_PATH).astype(np.float32) if EMB_PATH.exists() else None
        stats = build_train_stats(split, overviews_df=ov_df, dataset_name=cfg.dataset.name, shrunk_m=20.0)
        norm = joblib.load(NORM_PATH)
        global_t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"
        scorers, pop_sc = _load_stage1_scorers(split, raw_tags, global_t1)
        masks = {s.name: infer_scorable_item_mask(s, split) for s in scorers + [pop_sc]}
        gen = CandidateGenerator(scorers, per_scorer_k=PER_SCORER_K, max_candidates=None, popular_scorer=pop_sc, popular_k=POPULAR_K, scorable_masks=masks)

        seen_val = split.seen_items_by_user(include_val=False)
        val_sub = split.val.loc[split.val["user_idx"].isin(sub_u_set)]
        v_lookup = {
            (int(uu), int(ii)): float(rr)
            for uu, ii, rr in zip(val_sub["user_idx"].to_numpy(dtype=np.int32), val_sub["item_idx"].to_numpy(dtype=np.int32), val_sub["rating"].to_numpy(dtype=np.float32))
        }
        parts = []
        for s_off in range(0, len(sub_users), 250):
            bu = sub_users[s_off : s_off + 250]
            dc, _ = gen.generate_batch(bu, seen_map=seen_val, rel_map=rel_val_map, part="val", inject_positives=False, recall_k=200)
            if dc.empty:
                continue
            de = enrich_candidates_with_features(dc, stats, emb_matrix=emb_mat, val_ratings_lookup=v_lookup, relevant_threshold=cfg.eval.relevant_threshold)
            de = norm.transform(de)
            parts.append(de)
        full_sub_df = pd.concat(parts, ignore_index=True)

        rows_neg: list[dict[str, Any]] = []
        for strat in ("uniform", "popularity"):
            for npp in (20, 50, 100):
                tr_s = sample_meta_negatives(full_sub_df, neg_per_pos=npp, strategy=strat, label_col="label_bin", seed=42)
                rk = LGBMLambdaRanker(
                    num_boost_round=400, num_leaves=31, learning_rate=0.10, min_data_in_leaf=20,
                    early_stopping_rounds=40, label_col="label_bin", seed=42,
                )
                rk.fit(tr_s, inner_va, feature_cols=feature_cols)
                vp = rk.predict(val_df)
                vn = fast_ndcg_at_10_from_candidates(u_v, i_v, vp, rel_val_map)
                rec = {"strategy": strat, "neg_per_pos": npp, "train_rows": int(len(tr_s)), "best_iter": rk.best_iteration_, "inner_val": round(rk.best_val_ndcg10_, 5), "val_s5k_ndcg@10": round(vn, 5)}
                rows_neg.append(rec)
                logger.info("Neg ablation %-10s npp=%3d | rows=%6d | iter=%3d | val_s5k=%.5f", strat, npp, rec["train_rows"], rec["best_iter"], vn)

        neg_res = {"n_users": len(sub_users), "results": rows_neg, "elapsed_s": round(time.perf_counter() - t0, 1)}
        ckpt.save_stage("fix_c_neg100", neg_res)

    summary = {"check_a_no_era": era_res, "fix_b_e10_resumed": e10_upd, "fix_c_neg100": neg_res, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    Path("reports/gap_fixes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write markdown report
    lines = [
        "# Gap Fixes & Scientific Sanity Checks — ML-20M",
        "",
        "## 1. Check A: `E9` Era-Feature Ablation Sanity Check (Seed 42)",
        "",
        "> Dropped `u_time_since_last_days`, `i_release_year`, and `i_age_at_pred` to measure how much of `E9`'s gain comes from pure Stage-1 meta-ranking vs. chronological era alignment.",
        "",
        "| Variant | Features | Val s5k NDCG@10 | **Test s10k NDCG@10** | Recall@10 | Recall@20 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `E9` full (seed 42) | 82 | 0.15481 | **0.15801** | 0.12848 | — |",
        f"| `E9` **no era features** (seed 42) | {era_res['n_features']} | {era_res['val_s5k_ndcg@10']:.5f} | **{era_res['test_s10k_ndcg@10']:.5f}** | {era_res['test_s10k_recall@10']:.5f} | {era_res['test_s10k_recall@20']:.5f} |",
        "| `E7a_linear_ndcg10` | 10 | 0.12450 | **0.13699** | 0.10913 | 0.17997 |",
        "",
        "## 2. Fix B: `E10` PyTorch MLP Resumed from `epoch_0012.pt` (Seeds 45 & 46 → `max_epochs=24`)",
        "",
        f"- **Updated best epochs:** `{e10_upd['best_epochs']}`",
        f"- **Original `E10` (12ep cap):** mean `0.14780 ± 0.00111`, ensemble `0.14924`",
        f"- **Resumed `E10` (24ep cap):** mean **`{e10_upd['mean_5seed_test_ndcg@10']:.5f} ± {e10_upd['std_5seed_test_ndcg@10']:.5f}`**, ensemble **`{e10_upd['ensemble_test_ndcg@10']:.5f}`**",
        f"- **Per-seed test `NDCG@10` (`42..46`):** `{e10_upd['test_s10k_by_seed']}`",
        "",
        f"## 3. Fix C: `E9` Negative Sampling Ablation (`neg_per_pos ∈ {{20, 50, 100}}`, `{neg_res['n_users']:,}` Disjoint Users)",
        "",
        "| Strategy | `neg_per_pos` | Train Rows | Best Iter | Inner Val | **Val s5k NDCG@10** |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in neg_res["results"]:
        lines.append(f"| `{r['strategy']}` | {r['neg_per_pos']} | {r['train_rows']:,} | {r['best_iter']} | {r['inner_val']:.5f} | **{r['val_s5k_ndcg@10']:.5f}** |")
    lines.append("")
    Path("reports/gap_fixes_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote reports/gap_fixes_report.md in %.1fs", summary["total_elapsed_s"])


if __name__ == "__main__":
    main()
