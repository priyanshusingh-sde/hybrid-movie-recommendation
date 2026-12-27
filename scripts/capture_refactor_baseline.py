"""Capture a deterministic pre-refactor baseline of all saved models on fixed validation users.

Saves (under gitignored ``artifacts/refactor_baseline/``):
- ``stage2_val_metrics.json``: aggregate metrics and score checksums for every saved Stage 2 model
  on the first 1,000 validation users (sorted ``user_idx``) with >= 1 relevant validation item.
- ``stage2_per_user_val.parquet``: per-user NDCG@10, Recall@10, HR@10, and top-10 item IDs.
- ``cf_scores_baseline.npz``: raw ``score_all()`` outputs on the first 50 fixed validation users
  for every saved Stage 1 CF joblib model (with mean/std/checksum in ``cf_summary.json``).
- ``serve_baseline.json``: deterministic ``OnlineRecommender.recommend()`` outputs for 3 fixed
  synthetic user profiles against ``artifacts/serve/ml-20m_v1.0.0``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from recsys.fusion.mlp_ranker import PyTorchMLPRanker
from recsys.fusion.stage2 import DEFAULT_STAGE1_SCORERS
from recsys.serve import OnlineRecommender, RecommendationFilters, load_serving_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts" / "refactor_baseline"
VAL_META_PATH = REPO_ROOT / "data" / "processed" / "ml-20m" / "meta_features" / "meta_eval_val_s5k.parquet"
FUSION_DIR = REPO_ROOT / "artifacts" / "fusion_ml20m"
CF_DIR = REPO_ROOT / "artifacts" / "cf_ml20m"
SERVE_DIR = REPO_ROOT / "artifacts" / "serve" / "ml-20m_v1.0.0"

N_VAL_USERS = 1000
N_CF_USERS = 50
K = 10


def _score_checksum(arr: np.ndarray) -> str:
    """Short SHA-256 over float32 scores rounded to 5 decimals for drift detection."""
    rounded = np.round(np.nan_to_num(arr.astype(np.float32), nan=0.0), 5)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


def _per_user_ranking_metrics(
    df: pd.DataFrame,
    scores: np.ndarray,
    k: int = K,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute per-user NDCG@k, Recall@k, HR@k from candidate rows & predicted scores."""
    work = pd.DataFrame(
        {
            "user_idx": df["user_idx"].to_numpy(dtype=np.int32),
            "item_idx": df["item_idx"].to_numpy(dtype=np.int32),
            "label": df["label"].to_numpy(dtype=np.int32),
            "score": scores.astype(np.float32),
        }
    )
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    rows: list[dict[str, Any]] = []
    for uid, grp in work.groupby("user_idx", sort=True):
        s = grp["score"].to_numpy(dtype=np.float64)
        it = grp["item_idx"].to_numpy(dtype=np.int32)
        y = (grp["label"].to_numpy(dtype=np.int32) > 0).astype(np.int32)
        n_rel = int(y.sum())
        if n_rel == 0:
            continue
        order = np.lexsort((it, -s))[:k]
        hits = y[order]
        dcg = float(np.sum(hits * discounts[: len(hits)]))
        idcg = float(np.sum(discounts[: min(k, n_rel)]))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        rec = float(hits.sum()) / float(n_rel)
        hr = 1.0 if hits.sum() > 0 else 0.0
        rows.append(
            {
                "user_idx": int(uid),
                "n_rel_in_pool": n_rel,
                "ndcg10": ndcg,
                "recall10": rec,
                "hr10": hr,
                "top10_items": ",".join(str(int(x)) for x in it[order]),
            }
        )
    pu = pd.DataFrame(rows)
    agg = {
        "n_eval_users": int(len(pu)),
        f"ndcg@{k}": float(pu["ndcg10"].mean()),
        f"recall@{k}": float(pu["recall10"].mean()),
        f"hr@{k}": float(pu["hr10"].mean()),
    }
    return pu, agg


def _capture_stage2_baseline() -> dict[str, Any]:
    """Evaluate every saved Stage 2 model on the fixed 1,000-user validation slice."""
    print(f"[baseline] Loading validation meta-features from {VAL_META_PATH}...")
    full_val = pd.read_parquet(VAL_META_PATH)
    # Pick first N_VAL_USERS unique users with >= 1 positive in candidate pool
    pos_users = np.sort(full_val.loc[full_val["label"] > 0, "user_idx"].unique())
    fixed_users = pos_users[:N_VAL_USERS]
    val_df = full_val[full_val["user_idx"].isin(fixed_users)].sort_values(["user_idx", "item_idx"]).reset_index(drop=True)
    del full_val
    print(f"[baseline] Fixed validation slice: {len(fixed_users)} users, {len(val_df):,} candidate rows.")

    # Normalize Stage 1 columns using saved non-test normalizer for E6/E7/E8/RQ3 models
    norm_path = REPO_ROOT / "artifacts" / "meta_ml20m" / "score_normalizer.joblib"
    if norm_path.exists():
        normalizer = joblib.load(norm_path)
        for s in DEFAULT_STAGE1_SCORERS:
            raw_col = f"score_{s}"
            norm_col = f"norm_score_{s}"
            if raw_col in val_df.columns and norm_col not in val_df.columns:
                vals = val_df[raw_col].to_numpy(dtype=np.float32)
                if hasattr(normalizer, "stats_") and s in normalizer.stats_:
                    mu, sd = normalizer.stats_[s]
                    val_df[norm_col] = np.where(np.isfinite(vals), (vals - mu) / max(sd, 1e-6), np.nan).astype(np.float32)
                elif hasattr(normalizer, "transform"):
                    pass
        if hasattr(normalizer, "transform") and not any(c.startswith("norm_score_") for c in val_df.columns):
            val_df = normalizer.transform(val_df)

    summary: dict[str, Any] = {
        "n_fixed_users": int(len(fixed_users)),
        "n_candidate_rows": int(len(val_df)),
        "first_user_idx": int(fixed_users[0]),
        "last_user_idx": int(fixed_users[-1]),
        "models": {},
    }
    per_user_frames: list[pd.DataFrame] = []

    joblib_models = [
        ("e6_linear_rmse", FUSION_DIR / "e6_linear_rmse.joblib"),
        ("e6_yang_style", FUSION_DIR / "e6_yang_style.joblib"),
        ("e7_linear_ndcg10", FUSION_DIR / "e7_linear_ndcg10.joblib"),
        ("e7_rrf", FUSION_DIR / "e7_rrf.joblib"),
        ("e8_logreg_stacker", FUSION_DIR / "e8_logreg_stacker.joblib"),
        ("rq3_adaptive_n_kappa", FUSION_DIR / "rq3_adaptive_n_kappa.joblib"),
    ]
    for model_name, path in joblib_models:
        if not path.exists():
            continue
        obj = joblib.load(path)
        scores = np.asarray(obj.predict(val_df), dtype=np.float32)
        pu, agg = _per_user_ranking_metrics(val_df, scores)
        pu.insert(0, "model", model_name)
        per_user_frames.append(pu)
        summary["models"][model_name] = {
            **agg,
            "score_mean": float(np.nanmean(scores)),
            "score_std": float(np.nanstd(scores)),
            "score_sha256_16": _score_checksum(scores),
        }
        print(f"  {model_name:24s} NDCG@10={agg['ndcg@10']:.5f}  R@10={agg['recall@10']:.5f}  HR@10={agg['hr@10']:.5f}")

    # LightGBM E9 best model
    lgbm_txt = FUSION_DIR / "e9_lgbm_best.txt"
    lgbm_meta = FUSION_DIR / "e9_lgbm_best.meta.json"
    if lgbm_txt.exists() and lgbm_meta.exists():
        meta = json.loads(lgbm_meta.read_text(encoding="utf-8"))
        feat_cols = list(meta["feature_cols"])
        booster = lgb.Booster(model_file=str(lgbm_txt))
        x = val_df[feat_cols].to_numpy(dtype=np.float32, copy=False)
        scores = booster.predict(x).astype(np.float32)
        pu, agg = _per_user_ranking_metrics(val_df, scores)
        pu.insert(0, "model", "e9_lgbm_best")
        per_user_frames.append(pu)
        summary["models"]["e9_lgbm_best"] = {
            **agg,
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_sha256_16": _score_checksum(scores),
        }
        print(f"  {'e9_lgbm_best':24s} NDCG@10={agg['ndcg@10']:.5f}  R@10={agg['recall@10']:.5f}  HR@10={agg['hr@10']:.5f}")

    # PyTorch MLP E10 best model
    mlp_pt = FUSION_DIR / "e10_mlp_best.pt"
    if mlp_pt.exists():
        mlp = PyTorchMLPRanker.load(mlp_pt)
        scores = mlp.predict(val_df).astype(np.float32)
        pu, agg = _per_user_ranking_metrics(val_df, scores)
        pu.insert(0, "model", "e10_mlp_best")
        per_user_frames.append(pu)
        summary["models"]["e10_mlp_best"] = {
            **agg,
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_sha256_16": _score_checksum(scores),
        }
        print(f"  {'e10_mlp_best':24s} NDCG@10={agg['ndcg@10']:.5f}  R@10={agg['recall@10']:.5f}  HR@10={agg['hr@10']:.5f}")

    np.save(OUT_DIR / "fixed_val_users.npy", fixed_users.astype(np.int32))
    (OUT_DIR / "stage2_val_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if per_user_frames:
        pd.concat(per_user_frames, ignore_index=True).to_parquet(OUT_DIR / "stage2_per_user_val.parquet", index=False)
    return {"fixed_users": fixed_users[:N_CF_USERS]}


def _capture_cf_baseline(cf_users: np.ndarray) -> None:
    """Load each saved Stage 1 CF joblib model and save exact score_all() vectors."""
    print(f"[baseline] Capturing Stage 1 CF score vectors for {len(cf_users)} fixed users...")
    cf_summary: dict[str, Any] = {"n_users": int(len(cf_users)), "models": {}}
    arrays: dict[str, np.ndarray] = {"user_idxs": cf_users.astype(np.int32)}

    for name in ["ease", "implicit_als", "item_knn_adj_cosine", "user_knn_pearson", "biased_mf_sgd", "bpr_mf"]:
        path = CF_DIR / f"{name}.joblib"
        if not path.exists():
            continue
        scorer = joblib.load(path)
        mat = np.vstack([np.asarray(scorer.score_all(int(u)), dtype=np.float32) for u in cf_users])
        arrays[name] = mat
        cf_summary["models"][name] = {
            "class": type(scorer).__name__,
            "shape": list(mat.shape),
            "mean": float(np.nanmean(mat)),
            "std": float(np.nanstd(mat)),
            "sha256_16": _score_checksum(mat),
        }
        print(f"  {name:22s} shape={list(mat.shape)} mean={cf_summary['models'][name]['mean']:.5f} std={cf_summary['models'][name]['std']:.5f}")

    np.savez_compressed(OUT_DIR / "cf_scores_baseline.npz", **arrays)
    (OUT_DIR / "cf_summary.json").write_text(json.dumps(cf_summary, indent=2), encoding="utf-8")


def _capture_serve_baseline() -> None:
    """Snapshot OnlineRecommender outputs on 3 deterministic synthetic profiles."""
    if not SERVE_DIR.exists():
        return
    print("[baseline] Capturing OnlineRecommender serving baseline...")
    bundle = load_serving_bundle(SERVE_DIR, require_no_demographics=True, verify_hashes=False)
    rec = OnlineRecommender(bundle)
    profiles = {
        "empty_scifi": ({}, RecommendationFilters(genres=("Sci-Fi",))),
        "matrix_fan": ({2571: 5.0, 296: 4.5, 318: 5.0, 589: 4.5, 1196: 5.0}, RecommendationFilters()),
        "drama_lover": ({318: 5.0, 527: 5.0, 593: 4.5, 858: 5.0, 1213: 4.0}, RecommendationFilters()),
    }
    out: dict[str, Any] = {}
    for key, (ratings, flt) in profiles.items():
        items = rec.recommend(ratings, filters=flt, n=10)
        is_fb = any(r.kind == "popular_fallback" for r in items[0].reasons) if items else False
        out[key] = {
            "count": len(items),
            "fallback_used": is_fb,
            "items": [
                {"rank": it.rank, "movie_id": it.movie_id, "score": round(float(it.score), 6)}
                for it in items
            ],
        }
        print(f"  serve:{key:14s} count={len(items)} fallback={is_fb} top3={[x.movie_id for x in items[:3]]}")
    (OUT_DIR / "serve_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = _capture_stage2_baseline()
    _capture_cf_baseline(ctx["fixed_users"])
    _capture_serve_baseline()
    print(f"[baseline] Done. Saved under {OUT_DIR}")


if __name__ == "__main__":
    main()
