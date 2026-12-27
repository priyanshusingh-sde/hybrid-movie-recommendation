"""Stage 2 fusion models (E6, E7, E8, RQ3 adaptive baseline) and shared candidate evaluator.

All Stage 2 models — including future E9 (LightGBM LambdaRank / neural meta-ranker) —
consume the exact same candidate Parquet tables and are scored through
``evaluate_candidate_predictions`` using true FULL-CATALOGUE denominators (never
pool-restricted), ensuring strict apples-to-apples comparisons.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from recsys.config import EvalConfig
from recsys.data.schema import SplitBundle
from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    mean_novelty,
)
from recsys.eval.protocol import EvalReport, user_activity_slice
from recsys.eval.ranking import (
    arhr_at_k,
    f1_at_k,
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.features.content import ContentFeatures

DEFAULT_STAGE1_SCORERS: tuple[str, ...] = (
    "ease",
    "item_knn",
    "user_knn",
    "implicit_als",
    "bpr_mf",
    "graph_L30_h1",
    "tfidf_title_plot",
    "minilm_full",
    "train_tags_tfidf",
    "global_pop",
)

CF_FAMILY_SCORERS: tuple[str, ...] = (
    "ease",
    "item_knn",
    "user_knn",
    "implicit_als",
    "bpr_mf",
    "graph_L30_h1",
)

CONTENT_POP_SCORERS: tuple[str, ...] = (
    "train_tags_tfidf",
    "minilm_full",
    "tfidf_title_plot",
    "global_pop",
)


def _extract_norm_score_matrix(
    df: pd.DataFrame,
    scorer_names: Sequence[str],
    *,
    prefix: str = "norm_score_",
) -> np.ndarray:
    """Return float32 matrix (n_rows, n_scorers) preserving NaN for missing scorers."""
    cols = [f"{prefix}{s}" if f"{prefix}{s}" in df.columns else f"score_{s}" for s in scorer_names]
    return df[cols].to_numpy(dtype=np.float32, copy=True)


def _weighted_nan_safe_sum(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted sum over non-NaN scorers per row, renormalizing available weights (Rule 4)."""
    w = np.asarray(weights, dtype=np.float32)
    valid = np.isfinite(mat)
    clean = np.where(valid, mat, 0.0)
    num = clean @ w
    den = valid.astype(np.float32) @ np.abs(w)
    return np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0).astype(np.float32)


def _top_k_indices_grouped(
    user_idxs: np.ndarray,
    item_idxs: np.ndarray,
    preds: np.ndarray,
    k: int = 20,
) -> dict[int, list[int]]:
    """Fast grouped top-k item extraction per user ordered descending by ``preds``."""
    order_u = np.argsort(user_idxs, kind="mergesort")
    u_s = user_idxs[order_u]
    i_s = item_idxs[order_u]
    p_s = preds[order_u]
    chg = np.flatnonzero(u_s[1:] != u_s[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(u_s)]))

    recs: dict[int, list[int]] = {}
    for s, e in zip(starts, ends, strict=True):
        u = int(u_s[s])
        sub_i = i_s[s:e]
        sub_p = p_s[s:e]
        eff_k = min(k, len(sub_p))
        if eff_k == 0:
            recs[u] = []
            continue
        if len(sub_p) > eff_k:
            idx = np.argpartition(sub_p, -eff_k)[-eff_k:]
            loc_ord = np.lexsort((sub_i[idx], -sub_p[idx]))
            recs[u] = sub_i[idx][loc_ord].astype(np.int32).tolist()
        else:
            loc_ord = np.lexsort((sub_i, -sub_p))
            recs[u] = sub_i[loc_ord].astype(np.int32).tolist()
    return recs


def fast_ndcg_at_10_from_candidates(
    user_idxs: np.ndarray,
    item_idxs: np.ndarray,
    preds: np.ndarray,
    rel_map: dict[int, set[int]],
) -> float:
    """Fast mean NDCG@10 across users with >=1 relevant item (full relevant denominator)."""
    recs = _top_k_indices_grouped(user_idxs, item_idxs, preds, k=10)
    vals: list[float] = []
    for u, top10 in recs.items():
        rel = rel_map.get(u, set())
        if not rel:
            continue
        vals.append(ndcg_at_k(top10, rel, 10))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_candidate_predictions(
    eval_df: pd.DataFrame,
    preds: np.ndarray,
    split: SplitBundle,
    eval_cfg: EvalConfig,
    *,
    model_name: str,
    part: str = "test",
    diversity_features: ContentFeatures | None = None,
    save_per_user_path: str | Path | None = None,
    sample_seed: int = 42,
    head_fraction: float = 0.20,
    is_diagnostic_e6: bool = False,
) -> EvalReport:
    """Unified Stage 2 evaluator using exact same metrics & FULL-CATALOGUE denominators as E1-E5."""
    u_arr = eval_df["user_idx"].to_numpy(dtype=np.int32)
    i_arr = eval_df["item_idx"].to_numpy(dtype=np.int32)
    p_arr = np.asarray(preds, dtype=np.float32)

    all_users = sorted(int(u) for u in np.unique(u_arr))
    rel_map = split.relevant_items_by_user(part=part, threshold=eval_cfg.relevant_threshold)
    recs_by_user = _top_k_indices_grouped(u_arr, i_arr, p_arr, k=20)

    train_u_counts = np.bincount(
        split.train["user_idx"].to_numpy(dtype=np.int32), minlength=split.n_users
    )
    train_i_counts = np.bincount(
        split.train["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items
    ).astype(np.int64)
    total_train_obs = int(len(split.train))
    rated_items = np.flatnonzero(train_i_counts > 0)
    head_k = max(1, int(round(len(rated_items) * head_fraction))) if rated_items.size else 0
    head_items = (
        set(rated_items[np.argsort(train_i_counts[rated_items])[::-1][:head_k]].tolist())
        if head_k > 0
        else set()
    )

    per_user_rows: list[dict[str, Any]] = []
    all_top10: list[list[int]] = []
    warm_ndcg: list[float] = []
    cold_ndcg: list[float] = []
    head_ndcg: list[float] = []
    tail_ndcg: list[float] = []
    n_skipped = 0

    for u in all_users:
        rel = rel_map.get(u, set())
        if not rel:
            n_skipped += 1
            if eval_cfg.exclude_no_relevant_users:
                continue
        top20 = recs_by_user.get(u, [])
        top10 = top20[:10]
        all_top10.append(top10)

        u_cnt = int(train_u_counts[u])
        row: dict[str, Any] = {
            "user_idx": u,
            "n_train": u_cnt,
            "user_slice": user_activity_slice(u_cnt),
            "n_relevant": len(rel),
            "ndcg@10": ndcg_at_k(top10, rel, 10),
            "recall@10": recall_at_k(top10, rel, 10),
            "recall@20": recall_at_k(top20, rel, 20),
            "map@10": map_at_k(top10, rel, 10),
            "mrr@10": mrr_at_k(top10, rel, 10),
            "precision@10": precision_at_k(top10, rel, 10),
            "f1@10": f1_at_k(top10, rel, 10),
            "hit_rate@10": hit_rate_at_k(top10, rel, 10),
            "arhr@10": arhr_at_k(top10, rel, 10),
        }
        per_user_rows.append(row)

        rel_warm = {it for it in rel if int(train_i_counts[it]) > 0}
        rel_cold = rel - rel_warm
        if rel_warm:
            warm_ndcg.append(ndcg_at_k(top10, rel_warm, 10))
        if rel_cold:
            cold_ndcg.append(ndcg_at_k(top10, rel_cold, 10))
        rel_head = rel & head_items
        rel_tail = rel - head_items
        if rel_head:
            head_ndcg.append(ndcg_at_k(top10, rel_head, 10))
        if rel_tail:
            tail_ndcg.append(ndcg_at_k(top10, rel_tail, 10))

    pu_df = pd.DataFrame(per_user_rows)
    if save_per_user_path is not None:
        out_p = Path(save_per_user_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pu_df.to_parquet(out_p, index=False, compression="zstd")

    metric_cols = (
        "ndcg@10", "recall@10", "recall@20", "map@10", "mrr@10",
        "precision@10", "f1@10", "hit_rate@10", "arhr@10",
    )
    metrics: dict[str, float] = {
        c: round(float(pu_df[c].mean()), 6) if not pu_df.empty else 0.0 for c in metric_cols
    }
    metrics["coverage@10"] = round(float(catalog_coverage(all_top10, split.n_items)), 6)
    metrics["novelty@10"] = round(float(mean_novelty(all_top10, train_i_counts, total_train_obs)), 6)
    metrics["gini@10"] = round(float(gini_index(all_top10, split.n_items)), 6)
    if diversity_features is not None and all_top10:
        metrics["ild@10"] = round(
            float(np.mean([intra_list_diversity(top10, diversity_features) for top10 in all_top10])), 6
        )
    else:
        metrics["ild@10"] = 0.0

    act_slices: dict[str, dict[str, Any]] = {}
    for b_name in ("lt_20", "20_to_50", "gt_50"):
        sub = pu_df.loc[pu_df["user_slice"] == b_name] if not pu_df.empty else pu_df
        act_slices[b_name] = {
            "n_users": int(len(sub)),
            "ndcg@10": round(float(sub["ndcg@10"].mean()), 6) if len(sub) else None,
            "recall@10": round(float(sub["recall@10"].mean()), 6) if len(sub) else None,
        }

    n_total_part = len(split.eval_users(part))
    is_sampled = len(all_users) < n_total_part
    label = f"sampled users (n={len(all_users):,}, seed={sample_seed})" if is_sampled else "full users"
    return EvalReport(
        model_name=model_name,
        dataset_name=split.name,
        split_strategy=split.strategy,
        part=part,  # type: ignore[arg-type]
        is_diagnostic_e6=is_diagnostic_e6 or split.is_diagnostic_e6,
        is_sampled_users=is_sampled,
        evaluation_label=label,
        n_users_total_in_part=n_total_part,
        n_users_evaluated=len(per_user_rows),
        n_users_skipped_no_relevant=n_skipped,
        pct_users_skipped_no_relevant=round(100.0 * n_skipped / max(1, len(all_users)), 3),
        metrics=metrics,
        slices={
            "user_activity": act_slices,
            "item_warmth": {
                "warm": {"n_users_with_targets": len(warm_ndcg), "ndcg@10": round(float(np.mean(warm_ndcg)), 6) if warm_ndcg else None},
                "cold": {"n_users_with_targets": len(cold_ndcg), "ndcg@10": round(float(np.mean(cold_ndcg)), 6) if cold_ndcg else None},
            },
            "popularity_head_tail": {
                "head": {"n_users_with_targets": len(head_ndcg), "ndcg@10": round(float(np.mean(head_ndcg)), 6) if head_ndcg else None},
                "long_tail": {"n_users_with_targets": len(tail_ndcg), "ndcg@10": round(float(np.mean(tail_ndcg)), 6) if tail_ndcg else None},
            },
        },
        per_user_df=pu_df,
    )


# ---------------------------------------------------------------------------
# E6: Linear blend tuned on RMSE (old design, comparison only) & Yang et al.
# ---------------------------------------------------------------------------
@dataclass
class LinearBlendFusion:
    weights: dict[str, float]
    scorer_names: tuple[str, ...]
    name: str
    is_diagnostic_e6: bool = False

    def predict(self, df: pd.DataFrame, *, prefix: str = "norm_score_") -> np.ndarray:
        mat = _extract_norm_score_matrix(df, self.scorer_names, prefix=prefix)
        w = np.array([self.weights.get(s, 0.0) for s in self.scorer_names], dtype=np.float32)
        return _weighted_nan_safe_sum(mat, w)


def fit_linear_blend_rmse(
    fit_df: pd.DataFrame,
    target_ratings: np.ndarray,
    scorer_names: Sequence[str] = DEFAULT_STAGE1_SCORERS,
    *,
    prefix: str = "norm_score_",
) -> tuple[LinearBlendFusion, dict[str, Any]]:
    """E6 diagnostic ONLY (Rule 3): fit linear blend weights minimizing rating RMSE."""
    valid_y = np.isfinite(target_ratings)
    sub_df = fit_df.loc[valid_y]
    y = target_ratings[valid_y].astype(np.float64)
    mat = _extract_norm_score_matrix(sub_df, scorer_names, prefix=prefix).astype(np.float64)
    valid_m = np.isfinite(mat)
    clean_m = np.where(valid_m, mat, 0.0)
    k = len(scorer_names)
    if len(y) == 0:
        w_eq = np.full(k, 1.0 / max(1, k))
        return LinearBlendFusion(dict(zip(scorer_names, w_eq.tolist(), strict=True)), tuple(scorer_names), "E6_linear_rmse", True), {"rmse": None, "n_rated": 0}

    # Affine calibration (a * blend + b) so normalized scores map cleanly to rating scale
    def _loss(params: np.ndarray) -> float:
        w = params[:k]
        a = params[k]
        b = params[k + 1]
        num = clean_m @ w
        den = valid_m.astype(np.float64) @ w
        blend = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)
        pred = a * blend + b
        return float(np.mean((pred - y) ** 2))

    x0 = np.concatenate([np.full(k, 1.0 / k), [0.5, float(y.mean())]])
    bounds = [(0.0, 1.0)] * k + [(0.0, 5.0), (0.5, 5.0)]
    cons = {"type": "eq", "fun": lambda p: float(np.sum(p[:k]) - 1.0)}
    res = minimize(_loss, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 100})
    w_opt = np.clip(res.x[:k], 0.0, 1.0)
    w_opt = w_opt / max(float(w_opt.sum()), 1e-12)
    rmse = float(math.sqrt(max(0.0, float(res.fun))))
    w_dict = {s: round(float(wv), 6) for s, wv in zip(scorer_names, w_opt.tolist(), strict=True)}
    return (
        LinearBlendFusion(w_dict, tuple(scorer_names), "E6_linear_rmse_diag", is_diagnostic_e6=True),
        {"fit_rmse": round(rmse, 5), "n_rated_rows": int(len(y)), "scale_a": round(float(res.x[k]), 5), "bias_b": round(float(res.x[k + 1]), 5)},
    )


def yang_et_al_style_blend(
    scorer_names: Sequence[str] = DEFAULT_STAGE1_SCORERS,
    *,
    has_demographics: bool = False,
) -> tuple[LinearBlendFusion, dict[str, Any]]:
    """E6 reproduction of Yang et al. (2025) style multi-signal linear blend (comparison only).

    Honestly documents which components cannot be reproduced when demographics are absent.
    """
    # Canonical family shares inspired by Yang et al. (2025): CF + content/LLR + graph + demographics
    raw_weights: dict[str, float] = {
        "ease": 0.15,
        "item_knn": 0.15,
        "user_knn": 0.15,
        "implicit_als": 0.10,
        "bpr_mf": 0.05,
        "graph_L30_h1": 0.10,
        "train_tags_tfidf": 0.12,
        "minilm_full": 0.05,
        "tfidf_title_plot": 0.03,
        "global_pop": 0.05,
    }
    cannot_reproduce: list[str] = []
    if has_demographics:
        raw_weights["demographic_age_gender"] = 0.05
    else:
        cannot_reproduce.append(
            "User demographics (age, gender) similarity term omitted: ML-20M does not provide age/gender metadata (only ML-100K/ML-1M do)."
        )
    cannot_reproduce.append(
        "Full-corpus Wikipedia plot LLR-Word2Vec weighting currently uses 195/27,278 collected Wikipedia plots (rest fallback to title+year+genres); substituted here with train-period tag TF-IDF + MiniLM + title+plot TF-IDF."
    )

    present = {s: raw_weights.get(s, 0.0) for s in scorer_names}
    total = sum(present.values())
    norm_w = {s: round(v / max(total, 1e-12), 6) for s, v in present.items()}
    return (
        LinearBlendFusion(norm_w, tuple(scorer_names), "E6_yang_style_blend_diag", is_diagnostic_e6=True),
        {"has_demographics": has_demographics, "cannot_reproduce": cannot_reproduce, "weights": norm_w},
    )


# ---------------------------------------------------------------------------
# E7: Linear blend tuned on NDCG@10 & Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
def fit_linear_blend_ndcg(
    val_df: pd.DataFrame,
    rel_map: dict[int, set[int]],
    scorer_names: Sequence[str] = DEFAULT_STAGE1_SCORERS,
    *,
    n_random_trials: int = 40,
    seed: int = 42,
    prefix: str = "norm_score_",
) -> tuple[LinearBlendFusion, dict[str, Any]]:
    """E7a: Simplex linear blend tuned strictly on validation NDCG@10 (never test!)."""
    u_arr = val_df["user_idx"].to_numpy(dtype=np.int32)
    i_arr = val_df["item_idx"].to_numpy(dtype=np.int32)
    mat = _extract_norm_score_matrix(val_df, scorer_names, prefix=prefix)
    k = len(scorer_names)
    rng = np.random.default_rng(seed)

    # Seed with strong candidates (uniform, CF-heavy, EASE+ALS+tags) + Dirichlet draws
    cand_ws: list[np.ndarray] = [
        np.full(k, 1.0 / k, dtype=np.float32),
    ]
    for focus_idx in range(k):
        w_f = np.full(k, 0.2 / max(1, k - 1), dtype=np.float32)
        w_f[focus_idx] = 0.8
        cand_ws.append(w_f)
    for _ in range(n_random_trials):
        cand_ws.append(rng.dirichlet(np.ones(k)).astype(np.float32))

    best_w = cand_ws[0]
    best_ndcg = -1.0
    for w in cand_ws:
        preds = _weighted_nan_safe_sum(mat, w)
        sc = fast_ndcg_at_10_from_candidates(u_arr, i_arr, preds, rel_map)
        if sc > best_ndcg:
            best_ndcg = sc
            best_w = w.copy()

    # Coordinate refinement pass (greedy simplex tweaks)
    for step in (0.15, 0.05):
        improved = True
        while improved:
            improved = False
            for j in range(k):
                for delta in (step, -step):
                    w_try = best_w.copy()
                    w_try[j] = max(0.0, w_try[j] + delta)
                    if float(w_try.sum()) <= 1e-8:
                        continue
                    w_try = w_try / float(w_try.sum())
                    sc = fast_ndcg_at_10_from_candidates(u_arr, i_arr, _weighted_nan_safe_sum(mat, w_try), rel_map)
                    if sc > best_ndcg + 1e-6:
                        best_ndcg = sc
                        best_w = w_try
                        improved = True

    w_dict = {s: round(float(wv), 6) for s, wv in zip(scorer_names, best_w.tolist(), strict=True)}
    return (
        LinearBlendFusion(w_dict, tuple(scorer_names), "E7a_linear_ndcg10", is_diagnostic_e6=False),
        {"val_ndcg@10": round(best_ndcg, 5), "n_random_trials": n_random_trials, "weights": w_dict},
    )


@dataclass
class RRFFusion:
    k_rrf: float = 60.0
    scorer_names: tuple[str, ...] = DEFAULT_STAGE1_SCORERS
    name: str = "E7b_rrf"

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        acc = np.zeros(n, dtype=np.float32)
        k_val = np.float32(self.k_rrf)
        for s in self.scorer_names:
            r_col = f"rank_{s}"
            if r_col not in df.columns:
                continue
            rk = df[r_col].to_numpy(dtype=np.float32)
            valid = rk > 0.0
            acc[valid] += np.float32(1.0) / (k_val + rk[valid])
        return acc


# ---------------------------------------------------------------------------
# E8: Logistic Regression stacker
# ---------------------------------------------------------------------------
class LogisticStacker:
    """E8 binary LogisticRegression meta-stacker over normalized base scores + missing flags."""

    def __init__(
        self,
        scorer_names: Sequence[str] = DEFAULT_STAGE1_SCORERS,
        *,
        c_reg: float = 1.0,
        include_missing: bool = True,
        include_ranks: bool = True,
        name: str = "E8_logreg_stacker",
    ) -> None:
        self.scorer_names = tuple(scorer_names)
        self.c_reg = float(c_reg)
        self.include_missing = bool(include_missing)
        self.include_ranks = bool(include_ranks)
        self.name = name
        self.feature_cols_: list[str] = []
        self.medians_: np.ndarray = np.empty(0, dtype=np.float32)
        self.scaler_: StandardScaler = StandardScaler()
        self.clf_: LogisticRegression = LogisticRegression(C=self.c_reg, max_iter=500, solver="lbfgs")

    def _build_matrix(self, df: pd.DataFrame, *, fit_medians: bool) -> np.ndarray:
        if fit_medians:
            cols: list[str] = []
            for s in self.scorer_names:
                c = f"norm_score_{s}" if f"norm_score_{s}" in df.columns else f"score_{s}"
                if c in df.columns:
                    cols.append(c)
                if self.include_missing and f"missing_{s}" in df.columns:
                    cols.append(f"missing_{s}")
                if self.include_ranks and f"rank_{s}" in df.columns:
                    cols.append(f"rank_{s}")
            self.feature_cols_ = cols

        mat = df[self.feature_cols_].to_numpy(dtype=np.float32, copy=True)
        # Convert sentinel -1 ranks to NaN so median imputation + missing indicator handles cleanly
        for j, cname in enumerate(self.feature_cols_):
            if cname.startswith("rank_"):
                col_v = mat[:, j]
                bad = col_v <= 0.0
                col_v[bad] = np.nan
                col_v[~bad] = np.log1p(col_v[~bad])
                mat[:, j] = col_v

        if fit_medians:
            meds = np.nanmedian(mat, axis=0)
            self.medians_ = np.where(np.isfinite(meds), meds, 0.0).astype(np.float32)
        nan_mask = ~np.isfinite(mat)
        if np.any(nan_mask):
            rr, cc = np.where(nan_mask)
            mat[rr, cc] = self.medians_[cc]
        return mat

    def fit(self, fit_df: pd.DataFrame, *, label_col: str = "label_bin") -> LogisticStacker:
        x_raw = self._build_matrix(fit_df, fit_medians=True)
        y = fit_df[label_col].to_numpy(dtype=np.int32)
        x_sc = self.scaler_.fit_transform(x_raw)
        self.clf_.fit(x_sc, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x_raw = self._build_matrix(df, fit_medians=False)
        x_sc = self.scaler_.transform(x_raw)
        return self.clf_.predict_proba(x_sc)[:, 1].astype(np.float32)


# ---------------------------------------------------------------------------
# RQ3 baseline: Adaptive history-length weight n / (n + kappa)
# ---------------------------------------------------------------------------
@dataclass
class AdaptiveHistoryWeightFusion:
    kappa: float = 20.0
    cf_scorers: tuple[str, ...] = CF_FAMILY_SCORERS
    content_pop_scorers: tuple[str, ...] = CONTENT_POP_SCORERS
    name: str = "RQ3_adaptive_n_kappa"

    def predict(self, df: pd.DataFrame, *, prefix: str = "norm_score_") -> np.ndarray:
        n_hist = np.maximum(0.0, df["u_history_len"].to_numpy(dtype=np.float32))
        alpha_cf = n_hist / (n_hist + np.float32(self.kappa))
        cf_mat = _extract_norm_score_matrix(df, self.cf_scorers, prefix=prefix)
        cp_mat = _extract_norm_score_matrix(df, self.content_pop_scorers, prefix=prefix)
        cf_sc = _weighted_nan_safe_sum(cf_mat, np.full(len(self.cf_scorers), 1.0 / len(self.cf_scorers), dtype=np.float32))
        cp_sc = _weighted_nan_safe_sum(cp_mat, np.full(len(self.content_pop_scorers), 1.0 / len(self.content_pop_scorers), dtype=np.float32))
        return (alpha_cf * cf_sc + (1.0 - alpha_cf) * cp_sc).astype(np.float32)
