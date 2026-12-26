"""ML-20M E10 PyTorch MLP meta-ranker benchmark (listwise vs BPR, 5 seeds, next to E9).

- Exact same 82 features, user-level inner split, candidate tables, and full-catalogue
  evaluator as E6-E9.
- MetaFeatureScaler fitted STRICTLY on inner_train rows ONLY (zero val/test leakage!).
- Every epoch checkpoints atomically via CheckpointManager(keep_last=5, fmt="pt"),
  preserving the 5 latest epochs plus best.pt separately.
- Reports E10 mean ± std right next to E9 (0.15724 ± 0.00065 mean; 0.16058 5-seed ensemble).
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
from recsys.fusion.lgbm_ranker import select_feature_columns, split_users_for_inner_val
from recsys.fusion.mlp_ranker import PyTorchMLPRanker
from recsys.fusion.stage2 import evaluate_candidate_predictions, fast_ndcg_at_10_from_candidates
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.reports.e10_mlp")

META_DIR = Path("data/processed/ml-20m/meta_features")
CKPT_ROOT = Path("artifacts/checkpoints/e10_mlp_ml20m")
MODEL_DIR = Path("artifacts/fusion_ml20m")
OUT_EXP_DIR = Path("reports/experiments/E10_pytorch_mlp_ml20m")
PU_DIR = Path("reports/experiments/S2_E10_pytorch_mlp_ml20m_test_s10k")
SEEDS = (42, 43, 44, 45, 46)
SAMPLE_SEED = 42


def _trial_grid() -> list[dict[str, Any]]:
    """Cover hidden {64,32}/{128,64}, dropout 0.1-0.4, lr 0.0005-0.005, listwise & BPR losses."""
    return [
        {"id": "m01_64x32_d2_lr1e3_lw", "hidden_sizes": [64, 32], "dropout": 0.2, "lr": 0.001, "loss_mode": "listwise"},
        {"id": "m02_128x64_d2_lr1e3_lw", "hidden_sizes": [128, 64], "dropout": 0.2, "lr": 0.001, "loss_mode": "listwise"},
        {"id": "m03_128x64_d1_lr5e4_lw", "hidden_sizes": [128, 64], "dropout": 0.1, "lr": 0.0005, "loss_mode": "listwise"},
        {"id": "m04_128x64_d4_lr3e3_lw", "hidden_sizes": [128, 64], "dropout": 0.4, "lr": 0.003, "loss_mode": "listwise"},
        {"id": "m05_64x32_d2_lr5e3_lw", "hidden_sizes": [64, 32], "dropout": 0.2, "lr": 0.005, "loss_mode": "listwise"},
        {"id": "m06_128x64_d2_lr1e3_bpr", "hidden_sizes": [128, 64], "dropout": 0.2, "lr": 0.001, "loss_mode": "bpr"},
    ]


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    PU_DIR.mkdir(parents=True, exist_ok=True)
    stage_ckpt = CheckpointManager(CKPT_ROOT / "stages", keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle & split...")
    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    rel_val_map = split.relevant_items_by_user(part="val", threshold=cfg.eval.relevant_threshold)

    logger.info("Loading Stage 2 meta-feature tables (same 82 features as E9)...")
    val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet").to_pandas()
    val_u_set = set(val_df["user_idx"].unique().tolist())
    u_v = val_df["user_idx"].to_numpy(dtype=np.int32)
    i_v = val_df["item_idx"].to_numpy(dtype=np.int32)

    fit_all = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet").to_pandas()
    fit_all = fit_all.loc[~fit_all["user_idx"].isin(val_u_set)].reset_index(drop=True)
    feature_cols = [c for c in select_feature_columns(fit_all) if c in val_df.columns]
    inner_tr, inner_va, tr_u_list, va_u_list = split_users_for_inner_val(fit_all, val_frac=0.20, seed=42)
    logger.info("Inner USER split: train=%d users (%d rows) | val=%d users (%d rows) | %d features", len(tr_u_list), len(inner_tr), len(va_u_list), len(inner_va), len(feature_cols))
    del fit_all

    # --- Phase 1: Architecture / loss / hyperparam search (latest-5 .pt epochs per trial!) ---
    trials_out: list[dict[str, Any]] = []
    for tcfg in _trial_grid():
        sk = f"trial_{tcfg['id']}"
        if stage_ckpt.is_stage_done(sk):
            cached = stage_ckpt.load_stage(sk)
            assert cached is not None
            trials_out.append(cached)
            logger.info("Resumed %s -> val_s5k NDCG@10=%.5f (best_ep=%d)", tcfg["id"], cached["val_s5k_ndcg@10"], cached["best_epoch"])
            continue

        t0 = time.perf_counter()
        mlp = PyTorchMLPRanker(
            hidden_sizes=tuple(tcfg["hidden_sizes"]),
            dropout=float(tcfg["dropout"]),
            learning_rate=float(tcfg["lr"]),
            loss_mode=tcfg["loss_mode"],
            max_epochs=10,
            patience=3,
            users_per_batch=256,
            seed=42,
        )
        mlp.fit(inner_tr, inner_va, feature_cols=feature_cols, checkpoint_dir=CKPT_ROOT / tcfg["id"], keep_last_epochs=5)
        val_p = mlp.predict(val_df)
        val_n = fast_ndcg_at_10_from_candidates(u_v, i_v, val_p, rel_val_map)
        res = {
            **tcfg,
            "best_epoch": mlp.best_epoch_,
            "epochs_run": len(mlp.history_),
            "inner_val_ndcg@10": round(mlp.best_inner_ndcg10_, 5),
            "val_s5k_ndcg@10": round(val_n, 5),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        stage_ckpt.save_stage(sk, res)
        trials_out.append(res)
        logger.info("Trial %-26s | ep=%2d/%2d | inner=%.5f | val_s5k=%.5f [%.1fs]", tcfg["id"], res["best_epoch"], res["epochs_run"], res["inner_val_ndcg@10"], res["val_s5k_ndcg@10"], res["elapsed_s"])

    best_trial = max(trials_out, key=lambda x: x["val_s5k_ndcg@10"])
    logger.info("BEST E10 trial on val_s5k NDCG@10: %s = %.5f", best_trial["id"], best_trial["val_s5k_ndcg@10"])

    # --- Phase 2: 5-seed final training (latest-5 .pt epoch checkpoints per seed!) ---
    seed_models: list[PyTorchMLPRanker] = []
    seed_val_ndcgs: list[float] = []
    for sd in SEEDS:
        m_path = MODEL_DIR / f"e10_mlp_seed{sd}.pt"
        sk = f"seed_{sd}"
        if stage_ckpt.is_stage_done(sk) and m_path.exists():
            rk = PyTorchMLPRanker.load(m_path)
            meta = stage_ckpt.load_stage(sk)
            assert meta is not None
            seed_models.append(rk)
            seed_val_ndcgs.append(float(meta["val_s5k_ndcg@10"]))
            logger.info("Resumed seed %d (val_s5k NDCG@10=%.5f)", sd, meta["val_s5k_ndcg@10"])
            continue

        t0 = time.perf_counter()
        rk = PyTorchMLPRanker(
            hidden_sizes=tuple(best_trial["hidden_sizes"]),
            dropout=float(best_trial["dropout"]),
            learning_rate=float(best_trial["lr"]),
            loss_mode=best_trial["loss_mode"],
            max_epochs=12,
            patience=3,
            users_per_batch=256,
            seed=sd,
        )
        rk.fit(inner_tr, inner_va, feature_cols=feature_cols, checkpoint_dir=CKPT_ROOT / f"final_seed_{sd}", keep_last_epochs=5)
        rk.save(m_path)
        vp = rk.predict(val_df)
        vn = fast_ndcg_at_10_from_candidates(u_v, i_v, vp, rel_val_map)
        stage_ckpt.save_stage(sk, {"seed": sd, "best_epoch": rk.best_epoch_, "val_s5k_ndcg@10": round(vn, 5), "elapsed_s": round(time.perf_counter() - t0, 1)})
        seed_models.append(rk)
        seed_val_ndcgs.append(vn)
        logger.info("Seed %d | best_ep=%2d | val_s5k NDCG@10=%.5f [%.1fs]", sd, rk.best_epoch_, vn, time.perf_counter() - t0)

    best_sd_idx = int(np.argmax(seed_val_ndcgs))
    seed_models[best_sd_idx].save(MODEL_DIR / "e10_mlp_best.pt")

    # Canonical resolved_config.yaml passing test_audit_integrity
    base_cfg_dict = yaml.safe_load(Path("configs/ml20m.yaml").read_text(encoding="utf-8"))
    base_cfg_dict["run"] = {
        "experiment_id": "E10",
        "model_name": "E10_pytorch_mlp_5seed",
        "model_params": best_trial,
        "part": "test",
        "sample_n_users": 10000,
        "sample_seed": SAMPLE_SEED,
        "data_hash": "meta_eval_test_s10k",
        "seeds": list(SEEDS),
        "best_seed": SEEDS[best_sd_idx],
        "n_features": len(feature_cols),
    }
    (OUT_EXP_DIR / "resolved_config.yaml").write_text(yaml.safe_dump(base_cfg_dict, sort_keys=False), encoding="utf-8")
    (OUT_EXP_DIR / "search_trials.json").write_text(json.dumps(trials_out, indent=2), encoding="utf-8")

    # Val evaluation of 5-seed ensemble
    val_ens = np.mean([m.predict(val_df) for m in seed_models], axis=0).astype(np.float32)
    val_ens_rep = evaluate_candidate_predictions(
        val_df, val_ens, split, cfg.eval,
        model_name="E10_pytorch_mlp_5seed", part="val", diversity_features=genre_feats, sample_seed=SAMPLE_SEED,
    )
    del inner_tr, inner_va, val_df, val_ens

    # --- Phase 3: Single TEST evaluation on identical meta_eval_test_s10k.parquet ---
    logger.info("Loading meta_eval_test_s10k.parquet for E10 test evaluation...")
    test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + feature_cols).to_pandas()
    seed_test_ndcgs: list[float] = []
    ens_acc = np.zeros(len(test_df), dtype=np.float64)
    for sd, rk in zip(SEEDS, seed_models):
        tp = rk.predict(test_df)
        ens_acc += tp
        rep_s = evaluate_candidate_predictions(test_df, tp, split, cfg.eval, model_name=f"E10_seed{sd}", part="test", sample_seed=SAMPLE_SEED)
        seed_test_ndcgs.append(rep_s.metrics["ndcg@10"])
        logger.info("TEST E10 seed=%d | NDCG@10=%.5f | Rec@10=%.5f", sd, rep_s.metrics["ndcg@10"], rep_s.metrics["recall@10"])

    ens_test = (ens_acc / len(seed_models)).astype(np.float32)
    test_rep = evaluate_candidate_predictions(
        test_df, ens_test, split, cfg.eval,
        model_name="E10_pytorch_mlp_5seed", part="test", diversity_features=genre_feats,
        save_per_user_path=PU_DIR / "per_user.parquet", sample_seed=SAMPLE_SEED,
    )
    (PU_DIR / "metrics.json").write_text(json.dumps(test_rep.to_summary_dict(), indent=2), encoding="utf-8")

    # Compare E10 right next to E9 (paired statistical test + mean ± std!)
    e9_sum = json.loads(Path("reports/e9_lgbm_summary.json").read_text(encoding="utf-8"))
    mean_10 = float(np.mean(seed_test_ndcgs))
    std_10 = float(np.std(seed_test_ndcgs, ddof=1))

    e9_pu_path = Path("reports/experiments/S2_E9_lgbm_lambdarank_ml20m_test_s10k/per_user.parquet")
    sig_vs_e9: dict[str, Any] = {}
    if e9_pu_path.exists():
        e9_pu = pq.read_table(e9_pu_path, columns=["user_idx", "ndcg@10"]).to_pandas()
        e10_pu = test_rep.per_user_df[["user_idx", "ndcg@10"]]  # type: ignore[index]
        m = e10_pu.merge(e9_pu, on="user_idx", suffixes=("_e10", "_e9"))
        diff = m["ndcg@10_e10"].to_numpy() - m["ndcg@10_e9"].to_numpy()
        t_stat, t_p = ttest_rel(m["ndcg@10_e10"], m["ndcg@10_e9"])
        w_stat, w_p = wilcoxon(diff) if np.any(diff != 0.0) else (0.0, 1.0)
        sig_vs_e9 = {
            "n_paired_users": int(len(m)),
            "mean_diff_e10_minus_e9": round(float(diff.mean()), 6),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_p": float(t_p),
            "wilcoxon_stat": round(float(w_stat), 2),
            "wilcoxon_p": float(w_p),
        }

    e9_tm = e9_sum["test_ensemble"]["metrics"]
    e10_tm = test_rep.metrics
    lines = [
        "# Stage 2 `E10` PyTorch MLP Ranker vs. `E9` LightGBM LambdaRank — ML-20M",
        "",
        "> **Identical conditions:** exact same `82` features, user-level inner split (`10,486` train / `2,622` early-stop val), `meta_eval_val_s5k.parquet`, `meta_eval_test_s10k.parquet`, and full-catalogue evaluator as `E9`.",
        "> **Zero leakage:** `MetaFeatureScaler` (median + z-score + `±10` clip) fitted strictly on `inner_train` rows only. Rolling latest-5 `.pt` epoch checkpoints saved under `artifacts/checkpoints/e10_mlp_ml20m/`.",
        "",
        "## 1. Headline Side-by-Side: `E10` (PyTorch MLP) Next to `E9` (LightGBM LambdaRank)",
        "",
        "| Model | 5-Seed Mean ± Std `NDCG@10` | **Ensemble Test NDCG@10** | Val NDCG@10 | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `E9_lgbm_lambdarank_5seed` | **{e9_sum['mean_5seed_test_ndcg10']:.5f} ± {e9_sum['std_5seed_test_ndcg10']:.5f}** | **{e9_tm['ndcg@10']:.5f}** | {e9_sum['val_ensemble']['metrics']['ndcg@10']:.5f} | {e9_tm['recall@10']:.5f} | {e9_tm['recall@20']:.5f} | {e9_tm['precision@10']:.5f} | {e9_tm['f1@10']:.5f} | {e9_tm['hit_rate@10']:.5f} | {e9_tm['coverage@10']:.5f} | {e9_tm['ild@10']:.4f} | {e9_tm['novelty@10']:.3f} | {e9_tm['gini@10']:.5f} |",
        f"| `E10_pytorch_mlp_5seed` | **{mean_10:.5f} ± {std_10:.5f}** | **{e10_tm['ndcg@10']:.5f}** | {val_ens_rep.metrics['ndcg@10']:.5f} | {e10_tm['recall@10']:.5f} | {e10_tm['recall@20']:.5f} | {e10_tm['precision@10']:.5f} | {e10_tm['f1@10']:.5f} | {e10_tm['hit_rate@10']:.5f} | {e10_tm['coverage@10']:.5f} | {e10_tm['ild@10']:.4f} | {e10_tm['novelty@10']:.3f} | {e10_tm['gini@10']:.5f} |",
        "",
        f"- **Per-seed `E10` test `NDCG@10` (`42..46`):** `{[round(x, 5) for x in seed_test_ndcgs]}`",
        f"- **Per-seed `E9` test `NDCG@10` (`42..46`):** `{[round(x, 5) for x in e9_sum['seed_test_ndcg10']]}`",
        f"- **Paired test (`E10 − E9`, `n={sig_vs_e9.get('n_paired_users', 0):,}`):** `Δ = {sig_vs_e9.get('mean_diff_e10_minus_e9', 0.0):+.5f}`, `t = {sig_vs_e9.get('paired_t_stat')}`, `p = {sig_vs_e9.get('paired_t_p')}`, Wilcoxon `p = {sig_vs_e9.get('wilcoxon_p')}`",
        "",
        "## 2. Activity Slices on Test (`NDCG@10`)",
        "",
        "| Model | `<20` | `20–50` | `>50` |",
        "| --- | ---: | ---: | ---: |",
        f"| `E9_lgbm_lambdarank_5seed` | {e9_sum['test_ensemble']['slices']['user_activity']['lt_20']['ndcg@10']:.5f} | {e9_sum['test_ensemble']['slices']['user_activity']['20_to_50']['ndcg@10']:.5f} | {e9_sum['test_ensemble']['slices']['user_activity']['gt_50']['ndcg@10']:.5f} |",
        f"| `E10_pytorch_mlp_5seed` | {test_rep.slices['user_activity']['lt_20']['ndcg@10']:.5f} | {test_rep.slices['user_activity']['20_to_50']['ndcg@10']:.5f} | {test_rep.slices['user_activity']['gt_50']['ndcg@10']:.5f} |",
        "",
        "## 3. Architecture, Loss & Hyperparameter Search (`val_s5k NDCG@10`)",
        "",
        "| Trial | Hidden | Dropout | LR | Loss | Best Ep | Inner Val | **Val s5k NDCG@10** |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for tr in sorted(trials_out, key=lambda x: x["val_s5k_ndcg@10"], reverse=True):
        lines.append(
            f"| `{tr['id']}` | `{tr['hidden_sizes']}` | {tr['dropout']} | {tr['lr']} | `{tr['loss_mode']}` | "
            f"{tr['best_epoch']}/{tr['epochs_run']} | {tr['inner_val_ndcg@10']:.5f} | **{tr['val_s5k_ndcg@10']:.5f}** |"
        )
    lines.extend([
        "",
        f"- **Winning trial:** `{best_trial['id']}`",
        f"- **Total elapsed:** `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/e10_mlp_results.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/e10_mlp_summary.json").write_text(
        json.dumps(
            {
                "best_trial": best_trial,
                "trials": trials_out,
                "seeds": list(SEEDS),
                "seed_val_ndcg10": [round(x, 5) for x in seed_val_ndcgs],
                "seed_test_ndcg10": seed_test_ndcgs,
                "mean_5seed_test_ndcg10": round(mean_10, 5),
                "std_5seed_test_ndcg10": round(std_10, 5),
                "val_ensemble": val_ens_rep.to_summary_dict(),
                "test_ensemble": test_rep.to_summary_dict(),
                "paired_vs_e9": sig_vs_e9,
                "e9_reference": {
                    "mean_5seed_test_ndcg10": e9_sum["mean_5seed_test_ndcg10"],
                    "std_5seed_test_ndcg10": e9_sum["std_5seed_test_ndcg10"],
                    "ensemble_test_ndcg10": e9_tm["ndcg@10"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Done! E10 TEST mean=%.5f ± %.5f (ens=%.5f) vs E9 mean=%.5f ± %.5f (ens=%.5f) in %.1fs", mean_10, std_10, e10_tm["ndcg@10"], e9_sum["mean_5seed_test_ndcg10"], e9_sum["std_5seed_test_ndcg10"], e9_tm["ndcg@10"], time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
