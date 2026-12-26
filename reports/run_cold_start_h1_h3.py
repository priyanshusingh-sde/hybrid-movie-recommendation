"""Cold-start (K=5/10/20 users, cold items H1) & confidence-gated fusion (H3) benchmark.

Covers:
1. ML-100K cold users (K=5, 10, 20) with REAL age/gender demographics from u.user.
2. ML-20M cold users (K=5, 10, 20) comparing pop, content, genre, HMM-inspired neighbor, and EASE CF.
3. ML-20M cold items (H1) on global_time split (27.5% cold test targets!) comparing pop, CF,
   genre, TF-IDF, MiniLM, and HMM-inspired nearest-warm-neighbor cold-item strategy.
4. ML-20M confidence features + ConfidenceGatedFusion + E9_plus_confidence (H3) on the exact
   same meta_eval_val_s5k.parquet / meta_eval_test_s10k.parquet (9,801 paired users!).

Checkpointed atomically via CheckpointManager (artifacts/checkpoints/cold_start_h1_h3/).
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
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import SplitBundle
from recsys.data.split_protocols import canonical_order, cold_user_split, global_time_split
from recsys.eval.protocol import FullCatalogEvaluator, sample_eval_users
from recsys.eval.ranking import hit_rate_at_k, ndcg_at_k, recall_at_k
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import ContentFeatures, GenreFeatureBuilder
from recsys.fusion.confidence import (
    ConfidenceGatedFusion,
    HMMColdItemNeighborScorer,
    HMMColdUserRecentNeighborScorer,
    add_confidence_features,
)
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns, split_users_for_inner_val
from recsys.fusion.stage2 import DEFAULT_STAGE1_SCORERS, evaluate_candidate_predictions, fast_ndcg_at_10_from_candidates
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.cf import EASEScorer
from recsys.models.content_profiles import ProfileMeanCenteredScorer
from recsys.models.extra_signals import DemographicSimilarityScorer, GenreJaccardScorer
from recsys.models.non_personalized import GlobalPopularityScorer
from recsys.prototype import _build_tfidf_content
from recsys.seed import set_seed

logger = get_logger("recsys.reports.cold_start")

CKPT_DIR = Path("artifacts/checkpoints/cold_start_h1_h3")
META_DIR = Path("data/processed/ml-20m/meta_features")
EMB_DIR = Path("data/processed/ml-20m/embeddings")
MODEL_DIR = Path("artifacts/fusion_ml20m")
SAMPLE_SEED = 42


def _make_split_bundle_from_masks(bundle: Any, ordered: pd.DataFrame, res: Any, *, thr: float = 4.0) -> SplitBundle:
    tr = ordered.loc[res.train_mask].reset_index(drop=True)
    va = ordered.loc[res.val_mask].reset_index(drop=True)
    te = ordered.loc[res.test_mask].reset_index(drop=True)
    cut = tr.groupby("user_idx")["timestamp"].max().astype(int).to_dict() if not tr.empty else {}
    return SplitBundle(
        name=bundle.name,
        strategy=res.protocol,
        is_diagnostic_e6=False,
        train=tr,
        val=va,
        test=te,
        items=bundle.items,
        n_users=bundle.n_users,
        n_items=bundle.n_items,
        relevant_threshold=thr,
        user_train_cutoff=cut,
    )


def _eval_cold_item_only(scorer: BaseScorer, split: SplitBundle, users: list[int]) -> dict[str, Any]:
    """Evaluate strictly against COLD test targets (items with ZERO train ratings)."""
    tr_cnt = np.bincount(split.train["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items)
    cold_set = set(np.flatnonzero(tr_cnt == 0).tolist())
    seen_map = split.seen_items_by_user(include_val=True)
    rel_map = split.relevant_items_by_user(part="test", threshold=split.relevant_threshold)

    ndcgs, recs, hrs = [], [], []
    ndcgs_all = []
    for start in range(0, len(users), 128):
        bu = np.asarray(users[start : start + 128], dtype=np.int32)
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
            ord_l = np.lexsort((idx, -row[idx]))
            top10 = idx[ord_l].astype(np.int32).tolist()
            ndcgs_all.append(ndcg_at_k(top10, rel, 10))
            rel_cold = rel & cold_set
            if rel_cold:
                ndcgs.append(ndcg_at_k(top10, rel_cold, 10))
                recs.append(recall_at_k(top10, rel_cold, 10))
                hrs.append(hit_rate_at_k(top10, rel_cold, 10))
    return {
        "n_cold_items_in_catalog": len(cold_set),
        "n_users_with_cold_targets": len(ndcgs),
        "cold_ndcg@10": round(float(np.mean(ndcgs)), 5) if ndcgs else 0.0,
        "cold_recall@10": round(float(np.mean(recs)), 5) if recs else 0.0,
        "cold_hit_rate@10": round(float(np.mean(hrs)), 5) if hrs else 0.0,
        "overall_ndcg@10": round(float(np.mean(ndcgs_all)), 5) if ndcgs_all else 0.0,
    }


def _load_ml100k_demographics(raw_dir: Path, user_id_to_idx: dict[int, int]) -> pd.DataFrame:
    rows = []
    with (raw_dir / "u.user").open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.strip().split("|")
            if len(parts) >= 3:
                uid = int(parts[0])
                if uid in user_id_to_idx:
                    rows.append({"user_idx": user_id_to_idx[uid], "age": float(parts[1]), "gender": parts[2]})
    return pd.DataFrame(rows)


def main() -> None:
    t_all = time.perf_counter()
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    # =========================================================================
    # 1. ML-100K Cold Users (K = 5, 10, 20) + real demographics (u.user)
    # =========================================================================
    if ckpt.is_stage_done("ml100k_cold_users"):
        ml100k_cu = ckpt.load_stage("ml100k_cold_users")
        assert ml100k_cu is not None
        logger.info("Resumed ml100k_cold_users from checkpoint.")
    else:
        cfg_100 = load_config("configs/ml100k.yaml")
        set_seed(42)
        b100 = load_dataset(cfg_100.dataset)
        ord100 = canonical_order(b100.interactions)
        demo100 = _load_ml100k_demographics(cfg_100.dataset.data_dir, b100.user_id_to_idx)
        ml100k_cu = {}
        for k_exp in (5, 10, 20):
            ord_k, res_k = cold_user_split(ord100, expose_k=k_exp, already_sorted=True)
            sp_k = _make_split_bundle_from_masks(b100, ord_k, res_k, thr=4.0)
            tf_k = _build_tfidf_content(sp_k)
            gf_k = GenreFeatureBuilder().fit_transform(sp_k)
            ev = FullCatalogEvaluator(cfg_100.eval, diversity_features=gf_k, batch_size=256)
            models = {
                "global_popularity": GlobalPopularityScorer().fit(sp_k),
                "genre_jaccard": GenreJaccardScorer().fit(sp_k),
                "content_tfidf": ProfileMeanCenteredScorer(tf_k, name="content_tfidf").fit(sp_k),
                "demographic_age_gender": DemographicSimilarityScorer(demo100, dataset_name="ml-100k").fit(sp_k),
                "hmm_cold_user_neighbor": HMMColdUserRecentNeighborScorer(k_neighbors=30).fit(sp_k),
                "ease_cf": EASEScorer(l2_reg=250.0, max_items=min(1500, sp_k.n_items)).fit(sp_k),
            }
            ml100k_cu[f"K={k_exp}"] = {}
            for mn, sc in models.items():
                rp = ev.evaluate(sc, sp_k, part="test")
                ml100k_cu[f"K={k_exp}"][mn] = {"ndcg@10": rp.metrics["ndcg@10"], "recall@10": rp.metrics["recall@10"], "hit_rate@10": rp.metrics["hit_rate@10"], "coverage@10": rp.metrics["coverage@10"]}
                logger.info("ML-100K ColdUser K=%2d | %-24s | NDCG@10=%.5f | Rec@10=%.5f", k_exp, mn, rp.metrics["ndcg@10"], rp.metrics["recall@10"])
        ckpt.save_stage("ml100k_cold_users", ml100k_cu)

    # =========================================================================
    # 2. ML-20M Cold Users (K = 5, 10, 20) & Cold Items (H1 on global_time!)
    # =========================================================================
    cfg_20m = load_config("configs/ml20m.yaml")
    bundle_20m = None

    def _get_bundle_20m() -> Any:
        nonlocal bundle_20m
        if bundle_20m is None:
            bundle_20m = _load_bundle_fast(cfg_20m)
        return bundle_20m

    if ckpt.is_stage_done("ml20m_cold_items_h1"):
        h1_res = ckpt.load_stage("ml20m_cold_items_h1")
        assert h1_res is not None
        logger.info("Resumed ml20m_cold_items_h1 from checkpoint.")
    else:
        b20 = _get_bundle_20m()
        ord20 = canonical_order(b20.interactions)
        ord_gt, res_gt = global_time_split(ord20, t1_utc="2008-01-01T00:00:00Z", t2_utc="2011-01-01T00:00:00Z", already_sorted=True)
        sp_gt = _make_split_bundle_from_masks(b20, ord_gt, res_gt, thr=4.0)
        sample_gt_u, _ = sample_eval_users(sp_gt.eval_users("test"), sample_n=1000, seed=SAMPLE_SEED)

        from scipy import sparse
        tf_mat = sparse.load_npz(EMB_DIR / "e4b_tfidf_title_plot.npz").tocsr().astype(np.float32)
        f_tf = ContentFeatures("tfidf_title_plot", tf_mat, tuple(f"tf_{i}" for i in range(tf_mat.shape[1])), np.asarray(tf_mat.getnnz(axis=1) > 0, dtype=bool))
        ml_mat = np.load(EMB_DIR / "e4d_all-MiniLM-L6-v2_full.npy").astype(np.float32)
        f_ml = ContentFeatures("minilm_full", ml_mat, tuple(f"emb_{i}" for i in range(ml_mat.shape[1])), np.linalg.norm(ml_mat, axis=1) > 1e-8)

        h1_scorers: dict[str, BaseScorer] = {
            "global_popularity": GlobalPopularityScorer().fit(sp_gt),
            "ease_cf": EASEScorer(l2_reg=500.0, max_items=3000).fit(sp_gt),
            "genre_jaccard": GenreJaccardScorer().fit(sp_gt),
            "tfidf_title_plot": ProfileMeanCenteredScorer(f_tf, name="tfidf_title_plot").fit(sp_gt),
            "minilm_full": ProfileMeanCenteredScorer(f_ml, name="minilm_full").fit(sp_gt),
            "hmm_cold_item_neighbor_minilm": HMMColdItemNeighborScorer(f_ml, k_neighbors=10, max_warm_items=5000).fit(sp_gt),
            "hmm_cold_item_neighbor_tfidf": HMMColdItemNeighborScorer(f_tf, k_neighbors=10, max_warm_items=5000).fit(sp_gt),
        }
        h1_res = {}
        for mn, sc in h1_scorers.items():
            h1_res[mn] = _eval_cold_item_only(sc, sp_gt, sample_gt_u)
            logger.info("ML-20M H1 ColdItems (global_time) | %-30s | cold_NDCG@10=%.5f | cold_Rec@10=%.5f | overall=%.5f", mn, h1_res[mn]["cold_ndcg@10"], h1_res[mn]["cold_recall@10"], h1_res[mn]["overall_ndcg@10"])
        ckpt.save_stage("ml20m_cold_items_h1", h1_res)

    if ckpt.is_stage_done("ml20m_cold_users"):
        ml20m_cu = ckpt.load_stage("ml20m_cold_users")
        assert ml20m_cu is not None
        logger.info("Resumed ml20m_cold_users from checkpoint.")
    else:
        b20 = _get_bundle_20m()
        ord20 = canonical_order(b20.interactions)
        ml_mat = np.load(EMB_DIR / "e4d_all-MiniLM-L6-v2_full.npy").astype(np.float32)
        f_ml = ContentFeatures("minilm_full", ml_mat, tuple(f"emb_{i}" for i in range(ml_mat.shape[1])), np.linalg.norm(ml_mat, axis=1) > 1e-8)
        ml20m_cu = {}
        for k_exp in (5, 10, 20):
            ord_k, res_k = cold_user_split(ord20, expose_k=k_exp, already_sorted=True)
            sp_k = _make_split_bundle_from_masks(b20, ord_k, res_k, thr=4.0)
            sample_u, _ = sample_eval_users(sp_k.eval_users("test"), sample_n=1000, seed=SAMPLE_SEED)
            ev = FullCatalogEvaluator(cfg_20m.eval, batch_size=256)
            models = {
                "global_popularity": GlobalPopularityScorer().fit(sp_k),
                "genre_jaccard": GenreJaccardScorer().fit(sp_k),
                "minilm_full": ProfileMeanCenteredScorer(f_ml, name="minilm_full").fit(sp_k),
                "hmm_cold_user_neighbor": HMMColdUserRecentNeighborScorer(k_neighbors=40, max_ref_users=3000).fit(sp_k),
                "ease_cf": EASEScorer(l2_reg=500.0, max_items=3000).fit(sp_k),
            }
            ml20m_cu[f"K={k_exp}"] = {}
            for mn, sc in models.items():
                rp = ev.evaluate(sc, sp_k, part="test", sample_n_users=1000, sample_seed=SAMPLE_SEED)
                ml20m_cu[f"K={k_exp}"][mn] = {"ndcg@10": rp.metrics["ndcg@10"], "recall@10": rp.metrics["recall@10"], "hit_rate@10": rp.metrics["hit_rate@10"], "coverage@10": rp.metrics["coverage@10"]}
                logger.info("ML-20M ColdUser K=%2d | %-24s | NDCG@10=%.5f | Rec@10=%.5f", k_exp, mn, rp.metrics["ndcg@10"], rp.metrics["recall@10"])
        ckpt.save_stage("ml20m_cold_users", ml20m_cu)

    # =========================================================================
    # 3. ML-20M Confidence Features & Confidence-Gated Fusion (H3!)
    # =========================================================================
    if ckpt.is_stage_done("ml20m_h3_confidence"):
        h3_res = ckpt.load_stage("ml20m_h3_confidence")
        assert h3_res is not None
        logger.info("Resumed ml20m_h3_confidence from checkpoint.")
    else:
        from recsys.data.splits import split_dataset
        b20 = _get_bundle_20m()
        sp_main = split_dataset(b20, cfg_20m.split, relevant_threshold=4.0)
        gf_20m = GenreFeatureBuilder().fit_transform(sp_main)
        rel_val = sp_main.relevant_items_by_user("val", threshold=4.0)

        val_df = pq.read_table(META_DIR / "meta_eval_val_s5k.parquet").to_pandas()
        val_df = add_confidence_features(val_df, scorer_names=DEFAULT_STAGE1_SCORERS)
        val_u_set = set(val_df["user_idx"].unique().tolist())

        fit_all = pq.read_table(META_DIR / "meta_train_val_s20k_neg50.parquet").to_pandas()
        fit_all = fit_all.loc[~fit_all["user_idx"].isin(val_u_set)].reset_index(drop=True)
        fit_all = add_confidence_features(fit_all, scorer_names=DEFAULT_STAGE1_SCORERS)

        base_cols = [c for c in select_feature_columns(fit_all) if c in val_df.columns and not c.startswith("conf_")]
        conf_cols = ["conf_scorer_disagreement", "conf_scorer_coverage", "conf_neighbor_count", "conf_history_overlap"]
        plus_cols = base_cols + conf_cols

        in_tr, in_va, _, _ = split_users_for_inner_val(fit_all, val_frac=0.20, seed=42)
        del fit_all

        # Baseline E9 (82 base features, seed=42) vs E9_plus_confidence (86 features, seed=42)
        rk_base = joblib.load(MODEL_DIR / "e9_lgbm_seed42.joblib")
        rk_conf = LGBMLambdaRanker(
            num_boost_round=600, num_leaves=31, learning_rate=0.10, min_data_in_leaf=20,
            early_stopping_rounds=40, label_col="label_bin", seed=42,
        ).fit(in_tr, in_va, feature_cols=plus_cols)
        del in_tr, in_va

        # Tune ConfidenceGatedFusion gate weights cleanly on val_s5k (E9 + safe content/pop fallback)
        def _fallback(df_: pd.DataFrame) -> np.ndarray:
            return (
                0.5 * np.nan_to_num(df_["norm_score_train_tags_tfidf"].to_numpy(dtype=np.float32), nan=0.0)
                + 0.3 * np.nan_to_num(df_["norm_score_minilm_full"].to_numpy(dtype=np.float32), nan=0.0)
                + 0.2 * np.nan_to_num(df_["norm_score_global_pop"].to_numpy(dtype=np.float32), nan=0.0)
            ).astype(np.float32)

        e9_val_p = rk_base.predict(val_df)
        fb_val_p = _fallback(val_df)
        u_v = val_df["user_idx"].to_numpy(dtype=np.int32)
        i_v = val_df["item_idx"].to_numpy(dtype=np.int32)
        best_bias, best_g_s = 1.0, -1.0
        for b_try in (0.5, 1.0, 1.5, 2.0, 3.0):
            cg_t = ConfidenceGatedFusion(bias=b_try, w_cov=1.0, w_nb=0.3, w_ov=0.5, w_dis=0.5)
            sc = fast_ndcg_at_10_from_candidates(u_v, i_v, cg_t.predict(val_df, e9_val_p, fb_val_p), rel_val)
            if sc > best_g_s:
                best_g_s, best_bias = sc, b_try
        cg = ConfidenceGatedFusion(bias=best_bias, w_cov=1.0, w_nb=0.3, w_ov=0.5, w_dis=0.5)
        del val_df, e9_val_p, fb_val_p

        # Free large 20M rating DataFrame before loading 8.1M test candidate rows (8 GB RAM safe!)
        import gc
        del b20, bundle_20m
        bundle_20m = None
        gc.collect()

        # Single TEST evaluation on identical meta_eval_test_s10k.parquet (9,801 paired users!)
        test_df = pq.read_table(META_DIR / "meta_eval_test_s10k.parquet").to_pandas()
        test_df = add_confidence_features(test_df, scorer_names=DEFAULT_STAGE1_SCORERS)
        p_base = rk_base.predict(test_df)
        p_conf = rk_conf.predict(test_df)
        p_gate = cg.predict(test_df, p_base, _fallback(test_df))

        rep_base = evaluate_candidate_predictions(test_df, p_base, sp_main, cfg_20m.eval, model_name="E9_seed42", part="test", diversity_features=gf_20m, sample_seed=SAMPLE_SEED)
        rep_conf = evaluate_candidate_predictions(test_df, p_conf, sp_main, cfg_20m.eval, model_name="E9_plus_confidence_seed42", part="test", diversity_features=gf_20m, sample_seed=SAMPLE_SEED)
        rep_gate = evaluate_candidate_predictions(test_df, p_gate, sp_main, cfg_20m.eval, model_name="ConfidenceGated_E9_fallback", part="test", diversity_features=gf_20m, sample_seed=SAMPLE_SEED)

        def _paired(rep_a: Any, rep_b: Any) -> dict[str, Any]:
            m = rep_a.per_user_df[["user_idx", "ndcg@10"]].merge(rep_b.per_user_df[["user_idx", "ndcg@10"]], on="user_idx", suffixes=("_a", "_b"))
            d = m["ndcg@10_a"].to_numpy() - m["ndcg@10_b"].to_numpy()
            ts, tp = ttest_rel(m["ndcg@10_a"], m["ndcg@10_b"])
            _, wp = wilcoxon(d) if np.any(d != 0.0) else (0.0, 1.0)
            return {"mean_diff": round(float(d.mean()), 6), "t": round(float(ts), 4), "p_t": float(tp), "p_wilcoxon": float(wp)}

        imp_conf = rk_conf.feature_importances()
        conf_imp = imp_conf.loc[imp_conf["feature"].isin(conf_cols)].to_dict(orient="records")
        h3_res = {
            "best_gate_bias": best_bias,
            "E9_seed42": rep_base.to_summary_dict(),
            "E9_plus_confidence_seed42": rep_conf.to_summary_dict(),
            "ConfidenceGated_E9_fallback": rep_gate.to_summary_dict(),
            "paired_e9_plus_conf_vs_e9": _paired(rep_conf, rep_base),
            "paired_gate_vs_e9": _paired(rep_gate, rep_base),
            "confidence_feature_importances": conf_imp,
        }
        ckpt.save_stage("ml20m_h3_confidence", h3_res)
        logger.info(
            "H3 ML-20M | E9_s42=%.5f | E9+conf=%.5f (Δ=%+.5f, p=%.3g) | Gated=%.5f (Δ=%+.5f)",
            rep_base.metrics["ndcg@10"], rep_conf.metrics["ndcg@10"], h3_res["paired_e9_plus_conf_vs_e9"]["mean_diff"],
            h3_res["paired_e9_plus_conf_vs_e9"]["p_t"], rep_gate.metrics["ndcg@10"], h3_res["paired_gate_vs_e9"]["mean_diff"],
        )

    # =========================================================================
    # Write report with explicit H1 and H3 verdicts
    # =========================================================================
    lines = [
        "# Cold-Start (`K=5/10/20`, Cold Items) & Confidence-Gated Fusion (`H1`, `H3`)",
        "",
        "> **Honesty note:** HMM-inspired strategies (`hmm_cold_user_recent_neighbor`, `hmm_cold_item_neighbor_recent`) adapt the cold-start neighbor/recency mechanisms from Chiasseup Keudjeu et al. (2025) without full EM/Baum-Welch HMM sequence training.",
        "",
        "## 1. Cold Users — `ML-100K` (with Real `u.user` Age & Gender Demographics)",
        "",
        "| Model | `K=5` NDCG@10 | `K=10` NDCG@10 | `K=20` NDCG@10 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mn in ("ease_cf", "global_popularity", "hmm_cold_user_neighbor", "demographic_age_gender", "genre_jaccard", "content_tfidf"):
        lines.append(f"| `{mn}` | {ml100k_cu['K=5'][mn]['ndcg@10']:.5f} | {ml100k_cu['K=10'][mn]['ndcg@10']:.5f} | {ml100k_cu['K=20'][mn]['ndcg@10']:.5f} |")

    lines.extend([
        "",
        "## 2. Cold Users — `ML-20M` (`sampled n=1,000, seed=42`, first `K` interactions exposed)",
        "",
        "| Model | `K=5` NDCG@10 | `K=10` NDCG@10 | `K=20` NDCG@10 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for mn in ("ease_cf", "global_popularity", "hmm_cold_user_neighbor", "minilm_full", "genre_jaccard"):
        lines.append(f"| `{mn}` | {ml20m_cu['K=5'][mn]['ndcg@10']:.5f} | {ml20m_cu['K=10'][mn]['ndcg@10']:.5f} | {ml20m_cu['K=20'][mn]['ndcg@10']:.5f} |")

    lines.extend([
        "",
        "## 3. Cold Items (`H1`) — `ML-20M` Global-Time Split (`train < 2008Z`, `test >= 2011Z`, `n=1,000` users)",
        "",
        "| Model | **Cold-Only `NDCG@10`** | Cold Recall@10 | Cold HR@10 | Overall `NDCG@10` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for mn, info in sorted(h1_res.items(), key=lambda kv: kv[1]["cold_ndcg@10"], reverse=True):
        lines.append(f"| `{mn}` | **{info['cold_ndcg@10']:.5f}** | {info['cold_recall@10']:.5f} | {info['cold_hit_rate@10']:.5f} | {info['overall_ndcg@10']:.5f} |")

    rb = h3_res["E9_seed42"]["metrics"]
    rc = h3_res["E9_plus_confidence_seed42"]["metrics"]
    rg = h3_res["ConfidenceGated_E9_fallback"]["metrics"]
    pc = h3_res["paired_e9_plus_conf_vs_e9"]
    pg = h3_res["paired_gate_vs_e9"]
    lines.extend([
        "",
        "## 4. Confidence Features & Confidence-Gated Fusion (`H3`, `ML-20M` `test_s10k`, `n=9,801` paired users)",
        "",
        "| Model | **Test NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | `<20` | `20–50` | `>50` | `Δ vs E9_s42` (`p`) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `E9_seed42` (82 feats) | **{rb['ndcg@10']:.5f}** | {rb['recall@10']:.5f} | {rb['recall@20']:.5f} | {rb['coverage@10']:.5f} | {h3_res['E9_seed42']['slices']['user_activity']['lt_20']['ndcg@10']:.5f} | {h3_res['E9_seed42']['slices']['user_activity']['20_to_50']['ndcg@10']:.5f} | {h3_res['E9_seed42']['slices']['user_activity']['gt_50']['ndcg@10']:.5f} | — |",
        f"| `E9_plus_confidence_seed42` (86 feats) | **{rc['ndcg@10']:.5f}** | {rc['recall@10']:.5f} | {rc['recall@20']:.5f} | {rc['coverage@10']:.5f} | {h3_res['E9_plus_confidence_seed42']['slices']['user_activity']['lt_20']['ndcg@10']:.5f} | {h3_res['E9_plus_confidence_seed42']['slices']['user_activity']['20_to_50']['ndcg@10']:.5f} | {h3_res['E9_plus_confidence_seed42']['slices']['user_activity']['gt_50']['ndcg@10']:.5f} | `{pc['mean_diff']:+.5f}` (`{pc['p_t']:.3g}`) |",
        f"| `ConfidenceGated_E9_fallback` | **{rg['ndcg@10']:.5f}** | {rg['recall@10']:.5f} | {rg['recall@20']:.5f} | {rg['coverage@10']:.5f} | {h3_res['ConfidenceGated_E9_fallback']['slices']['user_activity']['lt_20']['ndcg@10']:.5f} | {h3_res['ConfidenceGated_E9_fallback']['slices']['user_activity']['20_to_50']['ndcg@10']:.5f} | {h3_res['ConfidenceGated_E9_fallback']['slices']['user_activity']['gt_50']['ndcg@10']:.5f} | `{pg['mean_diff']:+.5f}` (`{pg['p_t']:.3g}`) |",
        "",
        "### Gain Importances of the 4 Added Confidence Features (`E9_plus_confidence`)",
        "",
        "| Feature | Gain | Splits |",
        "| --- | ---: | ---: |",
    ])
    for ci in h3_res["confidence_feature_importances"]:
        lines.append(f"| `{ci['feature']}` | {ci['gain']:,.1f} | {int(ci['split']):,} |")

    # Explicit data-driven H1 & H3 verdicts
    best_h1 = max(h1_res.items(), key=lambda kv: kv[1]["cold_ndcg@10"])
    h1_verdict = "SUPPORTED" if best_h1[1]["cold_ndcg@10"] > max(h1_res["global_popularity"]["cold_ndcg@10"], h1_res["ease_cf"]["cold_ndcg@10"]) else "NOT SUPPORTED"
    h3_verdict = (
        "SUPPORTED" if (pc["mean_diff"] > 0 and pc["p_t"] < 0.05)
        else ("PARTIALLY SUPPORTED" if rc["ndcg@10"] >= rb["ndcg@10"] else "NOT SUPPORTED (sigmoid gate & extra conf cols vs already-context-rich E9)")
    )
    lines.extend([
        "",
        "## 5. Hypothesis Verdicts (`H1` & `H3`)",
        "",
        f"- **`H1` (Cold items — content / HMM-neighbor > popularity & CF):** **{h1_verdict}** — best cold-item scorer is **`{best_h1[0]}`** (`cold_NDCG@10 = {best_h1[1]['cold_ndcg@10']:.5f}`, `HR@10 = {best_h1[1]['cold_hit_rate@10']:.5f}`) vs. `global_popularity` (`{h1_res['global_popularity']['cold_ndcg@10']:.5f}`) and `ease_cf` (`{h1_res['ease_cf']['cold_ndcg@10']:.5f}`).",
        f"- **`H3` (Confidence-gated fusion / confidence features > `E9`):** **{h3_verdict}** — `E9_plus_confidence` Δ = `{pc['mean_diff']:+.5f}` (`p = {pc['p_t']:.3g}`); `ConfidenceGated_E9_fallback` Δ = `{pg['mean_diff']:+.5f}` (`p = {pg['p_t']:.3g}`). Note that `E9` itself already massively outperforms static/fixed blends (`E7a`) on `<20` users (`+28.0%`).",
        f"- Total elapsed: `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/cold_start_h1_h3.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/cold_start_h1_h3.json").write_text(
        json.dumps({"ml100k_cold_users": ml100k_cu, "ml20m_cold_users": ml20m_cu, "ml20m_cold_items_h1": h1_res, "ml20m_h3_confidence": h3_res, "h1_verdict": h1_verdict, "h3_verdict": h3_verdict}, indent=2),
        encoding="utf-8",
    )
    logger.info("Done! H1=%s | H3=%s | Wrote reports/cold_start_h1_h3.md in %.1fs", h1_verdict, h3_verdict, time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
