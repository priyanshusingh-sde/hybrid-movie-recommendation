"""Verify post-refactor outputs match the immutable pre-refactor baseline within tolerance."""

from __future__ import annotations

import json
import sys

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scripts.capture_refactor_baseline import (
    CF_DIR,
    FUSION_DIR,
    OUT_DIR,
    REPO_ROOT,
    SERVE_DIR,
    VAL_META_PATH,
    _per_user_ranking_metrics,
    _score_checksum,
)

from recsys.fusion.mlp_ranker import PyTorchMLPRanker
from recsys.fusion.stage2 import DEFAULT_STAGE1_SCORERS
from recsys.serve import OnlineRecommender, RecommendationFilters, load_serving_bundle

METRIC_TOL = 1e-6
SCORE_TOL = 1e-5


def verify_stage2() -> bool:
    """Compare every saved Stage 2 model on the exact 1,000-user validation slice."""
    base_metrics = json.loads((OUT_DIR / "stage2_val_metrics.json").read_text(encoding="utf-8"))
    fixed_users = np.load(OUT_DIR / "fixed_val_users.npy")
    full_val = pd.read_parquet(VAL_META_PATH)
    val_df = full_val[full_val["user_idx"].isin(fixed_users)].sort_values(["user_idx", "item_idx"]).reset_index(drop=True)
    del full_val

    norm_path = REPO_ROOT / "artifacts" / "meta_ml20m" / "score_normalizer.joblib"
    if norm_path.exists():
        normalizer = joblib.load(norm_path)
        for s in DEFAULT_STAGE1_SCORERS:
            raw_col = f"score_{s}"
            norm_col = f"norm_score_{s}"
            if raw_col in val_df.columns and norm_col not in val_df.columns and hasattr(normalizer, "stats_") and s in normalizer.stats_:
                mu, sd = normalizer.stats_[s]
                vals = val_df[raw_col].to_numpy(dtype=np.float32)
                val_df[norm_col] = np.where(np.isfinite(vals), (vals - mu) / max(sd, 1e-6), np.nan).astype(np.float32)
        if hasattr(normalizer, "transform") and not any(c.startswith("norm_score_") for c in val_df.columns):
            val_df = normalizer.transform(val_df)

    ok = True
    print("=== Stage 2 Verification (tol=1e-6) ===")
    models = {
        "e6_linear_rmse": lambda: np.asarray(joblib.load(FUSION_DIR / "e6_linear_rmse.joblib").predict(val_df), dtype=np.float32),
        "e6_yang_style": lambda: np.asarray(joblib.load(FUSION_DIR / "e6_yang_style.joblib").predict(val_df), dtype=np.float32),
        "e7_linear_ndcg10": lambda: np.asarray(joblib.load(FUSION_DIR / "e7_linear_ndcg10.joblib").predict(val_df), dtype=np.float32),
        "e7_rrf": lambda: np.asarray(joblib.load(FUSION_DIR / "e7_rrf.joblib").predict(val_df), dtype=np.float32),
        "e8_logreg_stacker": lambda: np.asarray(joblib.load(FUSION_DIR / "e8_logreg_stacker.joblib").predict(val_df), dtype=np.float32),
        "rq3_adaptive_n_kappa": lambda: np.asarray(joblib.load(FUSION_DIR / "rq3_adaptive_n_kappa.joblib").predict(val_df), dtype=np.float32),
        "e9_lgbm_best": lambda: lgb.Booster(model_file=str(FUSION_DIR / "e9_lgbm_best.txt")).predict(
            val_df[json.loads((FUSION_DIR / "e9_lgbm_best.meta.json").read_text(encoding="utf-8"))["feature_cols"]].to_numpy(dtype=np.float32, copy=False)
        ).astype(np.float32),
        "e10_mlp_best": lambda: PyTorchMLPRanker.load(FUSION_DIR / "e10_mlp_best.pt").predict(val_df).astype(np.float32),
    }

    for name, fn in models.items():
        ref = base_metrics["models"].get(name)
        if ref is None:
            continue
        scores = fn()
        _, agg = _per_user_ranking_metrics(val_df, scores)
        d_ndcg = abs(agg["ndcg@10"] - ref["ndcg@10"])
        d_rec = abs(agg["recall@10"] - ref["recall@10"])
        d_hr = abs(agg["hr@10"] - ref["hr@10"])
        sha = _score_checksum(scores)
        passed = d_ndcg <= METRIC_TOL and d_rec <= METRIC_TOL and d_hr <= METRIC_TOL and sha == ref["score_sha256_16"]
        ok = ok and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:22s} dNDCG={d_ndcg:.2e} dRec={d_rec:.2e} dHR={d_hr:.2e} sha_eq={sha == ref['score_sha256_16']}")
    return ok


def verify_cf() -> bool:
    """Compare every saved Stage 1 CF joblib model over the 50 x 27,278 baseline matrix."""
    data = np.load(OUT_DIR / "cf_scores_baseline.npz")
    cf_users = data["user_idxs"]
    ok = True
    print("=== Stage 1 CF Verification (atol=1e-5) ===")
    for name in ["ease", "implicit_als", "item_knn_adj_cosine", "user_knn_pearson", "biased_mf_sgd", "bpr_mf"]:
        if name not in data:
            continue
        ref = data[name]
        scorer = joblib.load(CF_DIR / f"{name}.joblib")
        cur = np.vstack([np.asarray(scorer.score_all(int(u)), dtype=np.float32) for u in cf_users])
        max_diff = float(np.nanmax(np.abs(cur - ref)))
        passed = bool(np.allclose(cur, ref, atol=SCORE_TOL, equal_nan=True))
        ok = ok and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:22s} max_abs_diff={max_diff:.2e}")
    return ok


def verify_serve() -> bool:
    """Compare OnlineRecommender top-10 IDs and scores on 3 fixed synthetic profiles."""
    base = json.loads((OUT_DIR / "serve_baseline.json").read_text(encoding="utf-8"))
    bundle = load_serving_bundle(SERVE_DIR, require_no_demographics=True, verify_hashes=False)
    rec = OnlineRecommender(bundle)
    profiles = {
        "empty_scifi": ({}, RecommendationFilters(genres=("Sci-Fi",))),
        "matrix_fan": ({2571: 5.0, 296: 4.5, 318: 5.0, 589: 4.5, 1196: 5.0}, RecommendationFilters()),
        "drama_lover": ({318: 5.0, 527: 5.0, 593: 4.5, 858: 5.0, 1213: 4.0}, RecommendationFilters()),
    }
    ok = True
    print("=== Serving Verification (exact top-10 IDs, score tol=1e-5) ===")
    for key, (ratings, flt) in profiles.items():
        items = rec.recommend(ratings, filters=flt, n=10)
        cur_ids = [it.movie_id for it in items]
        ref_ids = [x["movie_id"] for x in base[key]["items"]]
        max_ds = max(abs(round(float(it.score), 6) - x["score"]) for it, x in zip(items, base[key]["items"], strict=True))
        passed = cur_ids == ref_ids and max_ds <= SCORE_TOL
        ok = ok and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] serve:{key:14s} exact_ids={cur_ids == ref_ids} max_dScore={max_ds:.2e}")
    return ok


def main() -> None:
    s2 = verify_stage2()
    cf = verify_cf()
    sv = verify_serve()
    if s2 and cf and sv:
        print("\nALL BASELINE CHECKS PASSED.")
        sys.exit(0)
    print("\nBASELINE CHECK FAILED.")
    sys.exit(1)


if __name__ == "__main__":
    main()
