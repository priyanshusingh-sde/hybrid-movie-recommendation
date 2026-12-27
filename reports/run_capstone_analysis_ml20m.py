"""Capstone analysis suite on ML-20M (LOFO ablation, SHAP cold vs heavy, RQ5 MMR/calibration, stats).

Checkpointed atomically via CheckpointManager (artifacts/checkpoints/capstone_analysis_ml20m/).
Generates:
- reports/figures/lofo_ablation.png
- reports/figures/shap_global_top20.png
- reports/figures/shap_cold_vs_heavy.png
- reports/figures/rq5_rerank_frontier.png
- reports/capstone_analysis_summary.json
- reports/capstone_analysis_results.md
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.beyond_accuracy import catalog_coverage, gini_index, intra_list_diversity, mean_novelty
from recsys.eval.protocol import user_activity_slice
from recsys.eval.ranking import ndcg_at_k, recall_at_k
from recsys.eval.runner import _load_bundle_fast
from recsys.eval.stats import run_pairwise_suite
from recsys.features.content import GenreFeatureBuilder
from recsys.fusion.features import STANDARD_GENRES
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns, split_users_for_inner_val
from recsys.fusion.rerank import (
    build_user_train_genre_dist,
    calibrated_rerank_single,
    mean_genre_kl_divergence,
    mmr_rerank_single,
)
from recsys.fusion.stage2 import evaluate_candidate_predictions
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.reports.capstone")

CKPT_DIR = Path("artifacts/checkpoints/capstone_analysis_ml20m")
META_DIR = Path("data/processed/ml-20m/meta_features")
MODEL_DIR = Path("artifacts/fusion_ml20m")
FIG_DIR = Path("reports/figures")
EXP_DIR = Path("reports/experiments")
SAMPLE_SEED = 42


def _assign_feature_group(col: str) -> str:
    if any(s in col for s in ("_ease", "_item_knn", "_user_knn", "_implicit_als", "_bpr_mf")):
        return "BASE_CF"
    if "_graph_" in col:
        return "BASE_GRAPH"
    if any(s in col for s in ("_tfidf_title_plot", "_minilm_full", "_train_tags_tfidf", "emb_cos_minilm", "max_cos_to_liked")):
        return "BASE_CONTENT"
    if "_global_pop" in col or col in {"rrf_score", "rrf_rank", "from_popular"}:
        return "BASE_POP_RRF"
    if col.startswith("u_"):
        return "USER_CTX"
    if col.startswith("i_"):
        return "ITEM_CTX"
    if col.startswith("x_"):
        return "CROSS_CTX"
    return "OTHER"


def _top_m_grouped_df(user_idxs: np.ndarray, item_idxs: np.ndarray, preds: np.ndarray, m: int = 100) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    order_u = np.argsort(user_idxs, kind="mergesort")
    u_s = user_idxs[order_u]
    i_s = item_idxs[order_u]
    p_s = preds[order_u]
    chg = np.flatnonzero(u_s[1:] != u_s[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(u_s)]))
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for s, e in zip(starts, ends):
        u = int(u_s[s])
        sub_i = i_s[s:e]
        sub_p = p_s[s:e]
        eff_m = min(m, len(sub_p))
        if len(sub_p) > eff_m:
            idx = np.argpartition(sub_p, -eff_m)[-eff_m:]
            loc = np.lexsort((sub_i[idx], -sub_p[idx]))
            out[u] = (sub_i[idx][loc].astype(np.int32), sub_p[idx][loc].astype(np.float32))
        else:
            loc = np.lexsort((sub_i, -sub_p))
            out[u] = (sub_i[loc].astype(np.int32), sub_p[loc].astype(np.float32))
    return out


def _eval_rerank_lists(
    top_m_map: dict[int, tuple[np.ndarray, np.ndarray]],
    eval_users: list[int],
    rel_map: dict[int, set[int]],
    genre_feats: Any,
    item_genre_dense_norm: np.ndarray,
    item_genre_bin: np.ndarray,
    user_genre_dists: np.ndarray,
    train_i_counts: np.ndarray,
    total_train_obs: int,
    n_items: int,
    *,
    mode: str,
    param: float,
) -> dict[str, float]:
    recs: list[list[int]] = []
    users_eval: list[int] = []
    ndcgs: list[float] = []
    recalls: list[float] = []
    for u in eval_users:
        rel = rel_map.get(u, set())
        if not rel or u not in top_m_map:
            continue
        items_u, scores_u = top_m_map[u]
        if mode == "mmr":
            top10 = mmr_rerank_single(items_u, scores_u, item_genre_dense_norm, k=10, lam=param, pool_m=100)
        else:
            top10 = calibrated_rerank_single(items_u, scores_u, item_genre_bin, user_genre_dists[u], k=10, beta=param, pool_m=100)
        recs.append(top10)
        users_eval.append(u)
        ndcgs.append(ndcg_at_k(top10, rel, 10))
        recalls.append(recall_at_k(top10, rel, 10))
    return {
        "param": round(float(param), 3),
        "ndcg@10": round(float(np.mean(ndcgs)), 5),
        "recall@10": round(float(np.mean(recalls)), 5),
        "ild@10": round(float(np.mean([intra_list_diversity(r, genre_feats) for r in recs])), 5),
        "coverage@10": round(float(catalog_coverage(recs, n_items)), 5),
        "novelty@10": round(float(mean_novelty(recs, train_i_counts, total_train_obs)), 4),
        "gini@10": round(float(gini_index(recs, n_items)), 5),
        "genre_kl": round(float(mean_genre_kl_divergence(recs, users_eval, item_genre_bin, user_genre_dists)), 5),
    }


def _plot_lofo(lofo_rows: list[dict[str, Any]], out_path: Path) -> None:
    df = pd.DataFrame(lofo_rows).sort_values("delta_overall")
    y = np.arange(len(df))
    h = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(y - h, df["delta_overall"], height=h, label="Overall", color="#2563eb")
    ax.barh(y, df["delta_lt20"], height=h, label="Cold / Light (<20)", color="#f59e0b")
    ax.barh(y + h, df["delta_gt50"], height=h, label="Heavy (>50)", color="#10b981")
    ax.axvline(0.0, color="#111827", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"- {g}" for g in df["group_dropped"]])
    ax.set_xlabel("Δ Test NDCG@10 vs. Full E9 (negative = group helped)")
    ax.set_title("Leave-One-Feature-Group-Out Ablation on E9 (ML-20M, test_s10k)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_shap(shap_res: dict[str, Any], out_global: Path, out_split: Path) -> None:
    top20 = shap_res["top20_overall"][::-1]
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    ax.barh([r["feature"] for r in top20], [r["mean_abs_shap"] for r in top20], color="#4f46e5")
    ax.set_xlabel("Mean |SHAP| value (log-odds margin contribution)")
    ax.set_title("E9 LightGBM LambdaRank — Top 20 Features by Global Mean |SHAP|")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_global, dpi=160)
    plt.close(fig)

    # Cold (<20) vs Heavy (>50) group-level SHAP share (%)
    groups = [r["group"] for r in shap_res["group_shap"]]
    c_vals = [r["cold_lt20_pct"] for r in shap_res["group_shap"]]
    h_vals = [r["heavy_gt50_pct"] for r in shap_res["group_shap"]]
    x = np.arange(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.bar(x - w / 2, c_vals, width=w, label="Cold / Light (<20 train ratings)", color="#f59e0b")
    ax.bar(x + w / 2, h_vals, width=w, label="Heavy (>50 train ratings)", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("Share of Total Mean |SHAP| (%)")
    ax.set_title("E9 Feature-Group Attribution: Cold (<20) vs. Heavy (>50) Users")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_split, dpi=160)
    plt.close(fig)


def _plot_rq5_frontier(mmr_rows: list[dict[str, Any]], cal_rows: list[dict[str, Any]], best_mmr_lam: float, best_cal_beta: float, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))
    panels = [
        ("ild@10", "Intra-List Diversity (ILD@10, ↑ higher better)"),
        ("coverage@10", "Catalogue Coverage@10 (↑ higher better)"),
        ("novelty@10", "Mean Novelty@10 (↑ higher better)"),
        ("gini@10", "Exposure Gini@10 (↓ lower = less pop bias)"),
    ]
    for ax, (metric, xlabel) in zip(axes.flat, panels):
        ax.plot([r[metric] for r in mmr_rows], [r["ndcg@10"] for r in mmr_rows], marker="o", label="MMR (λ=1.0→0.3)", color="#2563eb")
        ax.plot([r[metric] for r in cal_rows], [r["ndcg@10"] for r in cal_rows], marker="s", label="Genre Calibration (β=0.0→0.9)", color="#dc2626")
        # Highlight base E9 (λ=1.0) & val-selected points
        base = mmr_rows[0]
        ax.scatter([base[metric]], [base["ndcg@10"]], s=110, color="#111827", zorder=5, label="E9 Base")
        bm = next((r for r in mmr_rows if abs(r["param"] - best_mmr_lam) < 1e-6), None)
        bc = next((r for r in cal_rows if abs(r["param"] - best_cal_beta) < 1e-6), None)
        if bm:
            ax.scatter([bm[metric]], [bm["ndcg@10"]], s=110, marker="*", color="#1d4ed8", zorder=6)
        if bc:
            ax.scatter([bc[metric]], [bc["ndcg@10"]], s=110, marker="*", color="#b91c1c", zorder=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test NDCG@10")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("RQ5 Accuracy vs. Diversity, Coverage, Novelty & Popularity Bias (ML-20M, test_s10k)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/ml20m.yaml")
    set_seed(SAMPLE_SEED)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    # =========================================================================
    # Stage 1: Pairwise Wilcoxon + Bootstrap 95% CIs + Holm-Bonferroni
    # =========================================================================
    if ckpt.is_stage_done("stats_pairwise"):
        stats_rows = ckpt.load_stage("stats_pairwise")["rows"]  # type: ignore[index]
        logger.info("Resumed stats_pairwise (%d comparisons).", len(stats_rows))
    else:
        logger.info("Running Wilcoxon + 2,000-bootstrap 95%% CIs + Holm correction across saved per_user Parquets...")
        file_map = {
            "E9_lgbm_5seed": EXP_DIR / "S2_E9_lgbm_lambdarank_ml20m_test_s10k/per_user.parquet",
            "E10_mlp_5seed": EXP_DIR / "S2_E10_pytorch_mlp_ml20m_test_s10k/per_user.parquet",
            "E7a_linear_ndcg10": EXP_DIR / "S2_E7a_linear_ndcg10_ml20m_test_s10k/per_user.parquet",
            "E8_logreg_stacker": EXP_DIR / "S2_E8_logreg_stacker_ml20m_test_s10k/per_user.parquet",
            "RQ3_adaptive_n_kappa": EXP_DIR / "S2_RQ3_adaptive_n_kappa_ml20m_test_s10k/per_user.parquet",
            "E6a_linear_rmse_diag": EXP_DIR / "S2_E6a_linear_rmse_diag_ml20m_test_s10k/per_user.parquet",
            "E7b_rrf": EXP_DIR / "S2_E7b_rrf_ml20m_test_s10k/per_user.parquet",
            "E3_ease": EXP_DIR / "E3_ease_ml20m_test_s10k/per_user.parquet",
            "E1_global_popularity": EXP_DIR / "E1_global_popularity_ml20m_test_s10k/per_user.parquet",
            "E5_tfidf_title_plot": EXP_DIR / "E4E5_tfidf_title_plot_E5a_mean_centered_ml20m_test_s10k/per_user.parquet",
        }
        frames = {k: pq.read_table(p, columns=["user_idx", "ndcg@10"]).to_pandas() for k, p in file_map.items()}
        pairs = [
            ("E9_lgbm_5seed", "E3_ease"),
            ("E9_lgbm_5seed", "E7a_linear_ndcg10"),
            ("E9_lgbm_5seed", "E10_mlp_5seed"),
            ("E9_lgbm_5seed", "E8_logreg_stacker"),
            ("E9_lgbm_5seed", "RQ3_adaptive_n_kappa"),
            ("E9_lgbm_5seed", "E6a_linear_rmse_diag"),
            ("E10_mlp_5seed", "E7a_linear_ndcg10"),
            ("E10_mlp_5seed", "E3_ease"),
            ("E7a_linear_ndcg10", "E3_ease"),
            ("E7a_linear_ndcg10", "E6a_linear_rmse_diag"),
            ("E7a_linear_ndcg10", "E7b_rrf"),
            ("E8_logreg_stacker", "E3_ease"),
            ("E3_ease", "E1_global_popularity"),
            ("E5_tfidf_title_plot", "E1_global_popularity"),
        ]
        stats_rows = run_pairwise_suite(frames, pairs, metric_col="ndcg@10", n_bootstrap=2000, seed=42)
        ckpt.save_stage("stats_pairwise", {"rows": stats_rows})
        logger.info("Done stats_pairwise (%d pairs, Holm-corrected).", len(stats_rows))

    # Load ML-20M split only if LOFO / SHAP / RQ5 need it
    need_heavy = any(not ckpt.is_stage_done(s) for s in ("lofo_ablation", "shap_analysis", "rq5_reranking"))
    split = None
    genre_feats = None
    if need_heavy:
        bundle = _load_bundle_fast(cfg)
        split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
        genre_feats = GenreFeatureBuilder().fit_transform(split)
        del bundle
        gc.collect()

    # =========================================================================
    # Stage 2: Leave-One-Feature-Group-Out (LOFO) Ablation on E9
    # =========================================================================
    if ckpt.is_stage_done("lofo_ablation"):
        lofo_data = ckpt.load_stage("lofo_ablation")
        assert lofo_data is not None
        logger.info("Resumed lofo_ablation.")
    else:
        assert split is not None
        t0 = time.perf_counter()
        val_u_set = set(pq.read_table(META_DIR / "meta_eval_val_s5k.parquet", columns=["user_idx"]).to_pandas()["user_idx"].unique().tolist())
        fit_all = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet").to_pandas()
        fit_all = fit_all.loc[~fit_all["user_idx"].isin(val_u_set)].reset_index(drop=True)
        feature_cols = select_feature_columns(fit_all)
        in_tr, in_va, _, _ = split_users_for_inner_val(fit_all, val_frac=0.20, seed=42)
        del fit_all
        gc.collect()

        groups_map: dict[str, list[str]] = {}
        for c in feature_cols:
            groups_map.setdefault(_assign_feature_group(c), []).append(c)
        logger.info("LOFO feature groups: %s", {k: len(v) for k, v in groups_map.items()})

        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + feature_cols).to_pandas()
        # Full E9 seed 42 reference
        rk_full = joblib.load(MODEL_DIR / "e9_lgbm_seed42.joblib")
        rep_full = evaluate_candidate_predictions(test_df, rk_full.predict(test_df), split, cfg.eval, model_name="E9_full_s42", part="test", sample_seed=42)
        base_ov = rep_full.metrics["ndcg@10"]
        base_lt = rep_full.slices["user_activity"]["lt_20"]["ndcg@10"] or 0.0
        base_gt = rep_full.slices["user_activity"]["gt_50"]["ndcg@10"] or 0.0
        del rk_full

        lofo_rows: list[dict[str, Any]] = []
        for g_name, g_cols in sorted(groups_map.items()):
            keep = [c for c in feature_cols if c not in g_cols]
            rk = LGBMLambdaRanker(
                num_boost_round=600, num_leaves=31, learning_rate=0.10, min_data_in_leaf=20,
                early_stopping_rounds=40, label_col="label_bin", seed=42,
            ).fit(in_tr, in_va, feature_cols=keep)
            rp = evaluate_candidate_predictions(test_df, rk.predict(test_df), split, cfg.eval, model_name=f"E9_drop_{g_name}", part="test", sample_seed=42)
            ov = rp.metrics["ndcg@10"]
            lt = rp.slices["user_activity"]["lt_20"]["ndcg@10"] or 0.0
            gt = rp.slices["user_activity"]["gt_50"]["ndcg@10"] or 0.0
            rec = {
                "group_dropped": g_name,
                "n_cols_dropped": len(g_cols),
                "overall_ndcg@10": ov,
                "delta_overall": round(ov - base_ov, 5),
                "lt20_ndcg@10": lt,
                "delta_lt20": round(lt - base_lt, 5),
                "gt50_ndcg@10": gt,
                "delta_gt50": round(gt - base_gt, 5),
                "best_iter": rk.best_iteration_,
            }
            lofo_rows.append(rec)
            logger.info("LOFO -%-14s (%2d cols) | overall=%.5f (Δ=%+.5f) | <20=%.5f (Δ=%+.5f) | >50=%.5f (Δ=%+.5f)", g_name, len(g_cols), ov, rec["delta_overall"], lt, rec["delta_lt20"], gt, rec["delta_gt50"])

        lofo_data = {"base_full_s42": {"overall": base_ov, "lt20": base_lt, "gt50": base_gt}, "groups": groups_map, "rows": lofo_rows, "elapsed_s": round(time.perf_counter() - t0, 1)}
        ckpt.save_stage("lofo_ablation", lofo_data)
        del in_tr, in_va, test_df
        gc.collect()
    _plot_lofo(lofo_data["rows"], FIG_DIR / "lofo_ablation.png")

    # =========================================================================
    # Stage 3: SHAP TreeExplainer Attribution (Overall, Cold <20, Heavy >50)
    # =========================================================================
    if ckpt.is_stage_done("shap_analysis"):
        shap_data = ckpt.load_stage("shap_analysis")
        assert shap_data is not None
        logger.info("Resumed shap_analysis.")
    else:
        assert split is not None
        import shap

        t0 = time.perf_counter()
        rk_best = joblib.load(MODEL_DIR / "e9_lgbm_seed42.joblib")
        f_cols = list(rk_best.feature_cols_)
        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=f_cols).to_pandas()
        u_hist = test_df["u_history_len"].to_numpy(dtype=np.float32)

        rng = np.random.default_rng(42)
        idx_cold = np.flatnonzero(u_hist < 20)
        idx_heavy = np.flatnonzero(u_hist > 50)
        sel_cold = rng.choice(idx_cold, size=min(3000, len(idx_cold)), replace=False)
        sel_heavy = rng.choice(idx_heavy, size=min(3000, len(idx_heavy)), replace=False)

        x_cold = test_df.iloc[sel_cold].to_numpy(dtype=np.float32)
        x_heavy = test_df.iloc[sel_heavy].to_numpy(dtype=np.float32)
        del test_df
        gc.collect()

        explainer = shap.TreeExplainer(rk_best.booster_)
        sv_cold = np.abs(np.asarray(explainer.shap_values(x_cold), dtype=np.float64))
        sv_heavy = np.abs(np.asarray(explainer.shap_values(x_heavy), dtype=np.float64))
        sv_all = np.vstack([sv_cold, sv_heavy])

        m_all = sv_all.mean(axis=0)
        m_cold = sv_cold.mean(axis=0)
        m_heavy = sv_heavy.mean(axis=0)

        top_idx = np.argsort(-m_all)[:20]
        top20 = [
            {
                "feature": f_cols[int(j)],
                "group": _assign_feature_group(f_cols[int(j)]),
                "mean_abs_shap": round(float(m_all[j]), 5),
                "cold_lt20": round(float(m_cold[j]), 5),
                "heavy_gt50": round(float(m_heavy[j]), 5),
            }
            for j in top_idx
        ]

        # Group-level shares (%)
        g_all: dict[str, float] = {}
        g_cold: dict[str, float] = {}
        g_heavy: dict[str, float] = {}
        for j, c in enumerate(f_cols):
            g = _assign_feature_group(c)
            g_all[g] = g_all.get(g, 0.0) + float(m_all[j])
            g_cold[g] = g_cold.get(g, 0.0) + float(m_cold[j])
            g_heavy[g] = g_heavy.get(g, 0.0) + float(m_heavy[j])
        tot_a, tot_c, tot_h = sum(g_all.values()), sum(g_cold.values()), sum(g_heavy.values())
        g_rows = sorted(
            [
                {
                    "group": g,
                    "overall_pct": round(100.0 * g_all[g] / max(tot_a, 1e-12), 2),
                    "cold_lt20_pct": round(100.0 * g_cold[g] / max(tot_c, 1e-12), 2),
                    "heavy_gt50_pct": round(100.0 * g_heavy[g] / max(tot_h, 1e-12), 2),
                }
                for g in g_all
            ],
            key=lambda x: x["overall_pct"],
            reverse=True,
        )
        shap_data = {"n_cold_rows": int(len(sel_cold)), "n_heavy_rows": int(len(sel_heavy)), "top20_overall": top20, "group_shap": g_rows, "elapsed_s": round(time.perf_counter() - t0, 1)}
        ckpt.save_stage("shap_analysis", shap_data)
        logger.info("Done SHAP analysis in %.1fs | top1=%s (%.4f)", shap_data["elapsed_s"], top20[0]["feature"], top20[0]["mean_abs_shap"])
    _plot_shap(shap_data, FIG_DIR / "shap_global_top20.png", FIG_DIR / "shap_cold_vs_heavy.png")

    # =========================================================================
    # Stage 4: RQ5 MMR & Genre Calibration Frontiers (tune on val, plot on test)
    # =========================================================================
    if ckpt.is_stage_done("rq5_reranking"):
        rq5_data = ckpt.load_stage("rq5_reranking")
        assert rq5_data is not None
        logger.info("Resumed rq5_reranking.")
    else:
        assert split is not None and genre_feats is not None
        t0 = time.perf_counter()
        seeds = (42, 43, 44, 45, 46)
        seed_models = [joblib.load(MODEL_DIR / f"e9_lgbm_seed{sd}.joblib") for sd in seeds]
        f_cols = list(seed_models[0].feature_cols_)

        # Build dense genre binary & L2-normalized arrays (27278 x 19 -> tiny 2 MB!)
        g_to_col = {g: idx for idx, g in enumerate(STANDARD_GENRES)}
        item_g_bin = np.zeros((split.n_items, len(STANDARD_GENRES)), dtype=np.int8)
        for r in split.items.sort_values("item_idx").itertuples(index=False):
            it = int(r.item_idx)
            for tok in str(getattr(r, "genres", "")).split("|"):
                col = g_to_col.get(tok.strip())
                if col is not None:
                    item_g_bin[it, col] = 1
        item_g_norm = normalize(item_g_bin.astype(np.float32), norm="l2", axis=1).astype(np.float32)

        tr = split.train
        u_g_dists = build_user_train_genre_dist(
            tr["user_idx"].to_numpy(dtype=np.int32),
            tr["item_idx"].to_numpy(dtype=np.int32),
            tr["rating"].to_numpy(dtype=np.float32),
            item_g_bin,
            n_users=split.n_users,
            relevant_threshold=4.0,
        )
        tr_i_cnt = np.bincount(tr["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items).astype(np.int64)
        tot_tr = int(len(tr))

        # Validation tuning (strictly val_s5k -> select best balanced within 2% of base NDCG@10!)
        val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet", columns=["user_idx", "item_idx"] + f_cols).to_pandas()
        val_preds = np.mean([m.predict(val_df) for m in seed_models], axis=0).astype(np.float32)
        val_topm = _top_m_grouped_df(val_df["user_idx"].to_numpy(dtype=np.int32), val_df["item_idx"].to_numpy(dtype=np.int32), val_preds, m=100)
        val_users = sorted(val_topm.keys())
        rel_val = split.relevant_items_by_user("val", threshold=4.0)
        del val_df, val_preds
        gc.collect()

        mmr_grid = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
        cal_grid = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)

        val_mmr = [_eval_rerank_lists(val_topm, val_users, rel_val, genre_feats, item_g_norm, item_g_bin, u_g_dists, tr_i_cnt, tot_tr, split.n_items, mode="mmr", param=lam) for lam in mmr_grid]
        val_cal = [_eval_rerank_lists(val_topm, val_users, rel_val, genre_feats, item_g_norm, item_g_bin, u_g_dists, tr_i_cnt, tot_tr, split.n_items, mode="cal", param=b) for b in cal_grid]
        del val_topm

        # Select val operating point: maximize ILD@10 (MMR) / minimize KL (Cal) within <= 2% val NDCG@10 drop
        base_val_n = val_mmr[0]["ndcg@10"]
        mmr_ok = [r for r in val_mmr if r["ndcg@10"] >= base_val_n * 0.98]
        best_mmr_lam = max(mmr_ok, key=lambda r: r["ild@10"])["param"]
        cal_ok = [r for r in val_cal if r["ndcg@10"] >= base_val_n * 0.98]
        best_cal_beta = min(cal_ok, key=lambda r: r["genre_kl"])["param"]
        logger.info("Val-selected (<=2%% NDCG drop): MMR λ=%.2f | Genre Cal β=%.2f", best_mmr_lam, best_cal_beta)

        # Evaluate full frontiers ONCE on test_s10k (n=9,801 eval users)
        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet", columns=["user_idx", "item_idx"] + f_cols).to_pandas()
        test_preds = np.mean([m.predict(test_df) for m in seed_models], axis=0).astype(np.float32)
        test_topm = _top_m_grouped_df(test_df["user_idx"].to_numpy(dtype=np.int32), test_df["item_idx"].to_numpy(dtype=np.int32), test_preds, m=100)
        test_users = sorted(test_topm.keys())
        rel_test = split.relevant_items_by_user("test", threshold=4.0)
        del test_df, test_preds
        gc.collect()

        test_mmr = [_eval_rerank_lists(test_topm, test_users, rel_test, genre_feats, item_g_norm, item_g_bin, u_g_dists, tr_i_cnt, tot_tr, split.n_items, mode="mmr", param=lam) for lam in mmr_grid]
        test_cal = [_eval_rerank_lists(test_topm, test_users, rel_test, genre_feats, item_g_norm, item_g_bin, u_g_dists, tr_i_cnt, tot_tr, split.n_items, mode="cal", param=b) for b in cal_grid]

        rq5_data = {
            "val_selected_mmr_lambda": best_mmr_lam,
            "val_selected_cal_beta": best_cal_beta,
            "val_mmr": val_mmr,
            "val_cal": val_cal,
            "test_mmr": test_mmr,
            "test_cal": test_cal,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        ckpt.save_stage("rq5_reranking", rq5_data)
        logger.info("Done RQ5 MMR & Genre Calibration frontiers in %.1fs", rq5_data["elapsed_s"])
    _plot_rq5_frontier(rq5_data["test_mmr"], rq5_data["test_cal"], rq5_data["val_selected_mmr_lambda"], rq5_data["val_selected_cal_beta"], FIG_DIR / "rq5_rerank_frontier.png")

    # =========================================================================
    # Write detailed capstone analysis report + JSON summary
    # =========================================================================
    summary = {"pairwise_stats": stats_rows, "lofo_ablation": lofo_data, "shap_analysis": shap_data, "rq5_reranking": rq5_data, "total_elapsed_s": round(time.perf_counter() - t_all, 1)}
    Path("reports/capstone_analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Capstone Analysis: LOFO Ablation, SHAP, RQ5 Re-Ranking & Statistical Tests (`ML-20M`)",
        "",
        "## 1. Pairwise Statistical Tests (`test_s10k`, `n=9,801`, Two-Sided Wilcoxon + `2,000` Bootstrap 95% CI + Holm-Bonferroni)",
        "",
        "| Model A | Model B | `Δ NDCG@10 (A − B)` | 95% Bootstrap CI | Wilcoxon `p_raw` | **`p_holm`** | Sig? |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for r in stats_rows:
        lines.append(
            f"| `{r['model_a']}` | `{r['model_b']}` | **{r['mean_diff']:+.5f}** | `[{r['ci_95_low']:+.5f}, {r['ci_95_high']:+.5f}]` | "
            f"`{r['p_raw']:.3g}` | **`{r['p_holm']:.3g}`** | {'Yes' if r['significant_0_05'] else 'No'} |"
        )

    lines.extend([
        "",
        "## 2. Leave-One-Feature-Group-Out (LOFO) Ablation on `E9` (`seed=42`)",
        "",
        f"> Reference full `E9` (`82` feats, `seed=42`): overall **`{lofo_data['base_full_s42']['overall']:.5f}`** | `<20`: `{lofo_data['base_full_s42']['lt20']:.5f}` | `>50`: `{lofo_data['base_full_s42']['gt50']:.5f}`.",
        "> Figure: ![LOFO Ablation](figures/lofo_ablation.png)",
        "",
        "| Group Dropped | # Cols | Overall `NDCG@10` | **`Δ Overall`** | `<20` `Δ` | `>50` `Δ` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in sorted(lofo_data["rows"], key=lambda x: x["delta_overall"]):
        lines.append(
            f"| `{r['group_dropped']}` | {r['n_cols_dropped']} | {r['overall_ndcg@10']:.5f} | **{r['delta_overall']:+.5f}** | `{r['delta_lt20']:+.5f}` | `{r['delta_gt50']:+.5f}` |"
        )

    lines.extend([
        "",
        f"## 3. SHAP `TreeExplainer` Attribution on `E9` (`{shap_data['n_cold_rows']:,}` Cold `<20` + `{shap_data['n_heavy_rows']:,}` Heavy `>50` Rows)",
        "",
        "> Figures: ![Global SHAP Top 20](figures/shap_global_top20.png) | ![SHAP Cold vs Heavy](figures/shap_cold_vs_heavy.png)",
        "",
        "| Feature Group | Overall Share % | Cold / Light (`<20`) % | Heavy (`>50`) % |",
        "| --- | ---: | ---: | ---: |",
    ])
    for g in shap_data["group_shap"]:
        lines.append(f"| `{g['group']}` | {g['overall_pct']:.2f}% | {g['cold_lt20_pct']:.2f}% | {g['heavy_gt50_pct']:.2f}% |")

    lines.extend([
        "",
        "## 4. `RQ5` Re-Ranking Frontiers: MMR & Genre Calibration (`test_s10k`, Top-100 `E9` 5-Seed Pool)",
        "",
        f"> Validation-selected operating points (`≤2%` val `NDCG@10` drop): **MMR `λ = {rq5_data['val_selected_mmr_lambda']}`** | **Genre Calibration `β = {rq5_data['val_selected_cal_beta']}`**.",
        "> Figure: ![RQ5 Frontier](figures/rq5_rerank_frontier.png)",
        "",
        "### MMR Frontier (`λ` = relevance weight)",
        "| `λ` | `NDCG@10` | `Recall@10` | `ILD@10` | `Coverage@10` | `Novelty@10` | `Gini@10` | `Genre KL` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in rq5_data["test_mmr"]:
        mark = " *(val)*" if abs(r["param"] - rq5_data["val_selected_mmr_lambda"]) < 1e-6 else ""
        lines.append(f"| `{r['param']}`{mark} | **{r['ndcg@10']:.5f}** | {r['recall@10']:.5f} | {r['ild@10']:.4f} | {r['coverage@10']:.5f} | {r['novelty@10']:.3f} | {r['gini@10']:.5f} | {r['genre_kl']:.4f} |")

    lines.extend([
        "",
        "### Genre Calibration Frontier (`β` = calibration weight)",
        "| `β` | `NDCG@10` | `Recall@10` | `ILD@10` | `Coverage@10` | `Novelty@10` | `Gini@10` | `Genre KL` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in rq5_data["test_cal"]:
        mark = " *(val)*" if abs(r["param"] - rq5_data["val_selected_cal_beta"]) < 1e-6 else ""
        lines.append(f"| `{r['param']}`{mark} | **{r['ndcg@10']:.5f}** | {r['recall@10']:.5f} | {r['ild@10']:.4f} | {r['coverage@10']:.5f} | {r['novelty@10']:.3f} | {r['gini@10']:.5f} | {r['genre_kl']:.4f} |")

    lines.append("")
    Path("reports/capstone_analysis_results.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("DONE! Wrote reports/capstone_analysis_results.md + 4 figures in %.1fs", summary["total_elapsed_s"])


if __name__ == "__main__":
    main()
