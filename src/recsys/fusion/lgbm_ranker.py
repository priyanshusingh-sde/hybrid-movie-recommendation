"""Stage 2 E9 LightGBM LambdaRank meta-ranker with strict user-level inner validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

EXCLUDED_FEATURE_COLS: frozenset[str] = frozenset({
    "user_idx",
    "item_idx",
    "label",
    "label_bin",
    "label_graded",
    "rating",
})


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return deterministic list of model feature columns (strictly excluding IDs & labels)."""
    cols = [c for c in df.columns if c not in EXCLUDED_FEATURE_COLS]
    for bad in EXCLUDED_FEATURE_COLS:
        if bad in cols:
            raise AssertionError(f"Forbidden column '{bad}' leaked into feature list!")
    return cols


def split_users_for_inner_val(
    df: pd.DataFrame,
    *,
    val_frac: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """Split UNIQUE USERS (never rows!) into disjoint inner-train and inner-val frames."""
    if not (0.0 < val_frac < 1.0):
        raise ValueError("val_frac must be strictly between 0 and 1.")
    users = np.sort(df["user_idx"].unique().astype(np.int32))
    if len(users) < 2:
        raise ValueError("Need at least 2 unique users to split inner train/val.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(users)
    n_val = max(1, int(round(len(users) * val_frac)))
    n_val = min(n_val, len(users) - 1)
    val_users = np.sort(perm[:n_val])
    tr_users = np.sort(perm[n_val:])

    val_set = set(val_users.tolist())
    mask_val = df["user_idx"].isin(val_set).to_numpy()
    tr_df = df.loc[~mask_val].sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)
    va_df = df.loc[mask_val].sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)
    return tr_df, va_df, tr_users.tolist(), val_users.tolist()


def compute_query_groups(df_sorted_by_user: pd.DataFrame) -> np.ndarray:
    """Return exact contiguous query group sizes for LightGBM LambdaRank (one group per user)."""
    u_arr = df_sorted_by_user["user_idx"].to_numpy(dtype=np.int32)
    if u_arr.size == 0:
        return np.empty(0, dtype=np.int32)
    if np.any(u_arr[1:] < u_arr[:-1]):
        raise ValueError("DataFrame must be sorted ascending by user_idx before computing groups.")
    change = np.flatnonzero(u_arr[1:] != u_arr[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [u_arr.size]))
    return (ends - starts).astype(np.int32)


class LGBMLambdaRanker:
    """LightGBM LambdaRank wrapper preserving NaN missingness and saving exact provenance."""

    def __init__(
        self,
        *,
        num_boost_round: int = 400,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        min_data_in_leaf: int = 40,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 1,
        lambda_l2: float = 1.0,
        early_stopping_rounds: int = 40,
        label_col: str = "label_bin",
        seed: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.num_boost_round = int(num_boost_round)
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.min_data_in_leaf = int(min_data_in_leaf)
        self.feature_fraction = float(feature_fraction)
        self.bagging_fraction = float(bagging_fraction)
        self.bagging_freq = int(bagging_freq)
        self.lambda_l2 = float(lambda_l2)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.label_col = label_col
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)

        self.feature_cols_: list[str] = []
        self.booster_: Any = None
        self.best_iteration_: int = 0
        self.best_val_ndcg10_: float = 0.0

    def params(self) -> dict[str, Any]:
        return {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [10],
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l2": self.lambda_l2,
            "seed": self.seed,
            "feature_fraction_seed": self.seed,
            "bagging_seed": self.seed,
            "deterministic": True,
            "num_threads": self.n_jobs if self.n_jobs > 0 else 0,
            "verbosity": -1,
        }

    def fit(
        self,
        train_df: pd.DataFrame,
        inner_val_df: pd.DataFrame,
        *,
        feature_cols: list[str] | None = None,
    ) -> LGBMLambdaRanker:
        import lightgbm as lgb

        self.feature_cols_ = list(feature_cols) if feature_cols is not None else select_feature_columns(train_df)
        tr_s = train_df.sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)
        va_s = inner_val_df.sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)

        g_tr = compute_query_groups(tr_s)
        g_va = compute_query_groups(va_s)

        x_tr = tr_s[self.feature_cols_].to_numpy(dtype=np.float32, copy=False)
        y_tr = tr_s[self.label_col].to_numpy(dtype=np.int32, copy=False)
        x_va = va_s[self.feature_cols_].to_numpy(dtype=np.float32, copy=False)
        y_va = va_s[self.label_col].to_numpy(dtype=np.int32, copy=False)

        ds_tr = lgb.Dataset(x_tr, label=y_tr, group=g_tr, feature_name=self.feature_cols_, free_raw_data=True)
        ds_va = lgb.Dataset(x_va, label=y_va, group=g_va, reference=ds_tr, feature_name=self.feature_cols_, free_raw_data=True)

        callbacks = [lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False)]
        self.booster_ = lgb.train(
            self.params(),
            ds_tr,
            num_boost_round=self.num_boost_round,
            valid_sets=[ds_va],
            valid_names=["inner_val"],
            callbacks=callbacks,
        )
        self.best_iteration_ = int(self.booster_.best_iteration or self.num_boost_round)
        best_scores = self.booster_.best_score.get("inner_val", {})
        self.best_val_ndcg10_ = float(best_scores.get("ndcg@10", 0.0))
        return self

    def predict(self, df: pd.DataFrame, *, batch_size: int = 500_000) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("LGBMLambdaRanker must be fitted first.")
        n = len(df)
        if n <= batch_size:
            x = df[self.feature_cols_].to_numpy(dtype=np.float32, copy=False)
            return self.booster_.predict(x, num_iteration=self.best_iteration_).astype(np.float32)
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            xb = df.iloc[s:e][self.feature_cols_].to_numpy(dtype=np.float32, copy=False)
            out[s:e] = self.booster_.predict(xb, num_iteration=self.best_iteration_).astype(np.float32)
        return out

    def feature_importances(self) -> pd.DataFrame:
        if self.booster_ is None:
            raise RuntimeError("LGBMLambdaRanker must be fitted first.")
        gain = self.booster_.feature_importance(importance_type="gain")
        split_c = self.booster_.feature_importance(importance_type="split")
        df = pd.DataFrame({
            "feature": self.feature_cols_,
            "gain": gain.astype(np.float64),
            "split": split_c.astype(np.int64),
        }).sort_values("gain", ascending=False).reset_index(drop=True)
        return df

    def save(self, model_path: str | Path) -> Path:
        p = Path(model_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".txt":
            self.booster_.save_model(str(p))
            meta_p = p.with_suffix(".meta.json")
            meta_p.write_text(
                json.dumps(
                    {
                        "feature_cols": self.feature_cols_,
                        "params": self.params(),
                        "best_iteration": self.best_iteration_,
                        "best_val_ndcg10": self.best_val_ndcg10_,
                        "label_col": self.label_col,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            joblib.dump(self, p)
        return p
