"""Tests for E9 LightGBM LambdaRanker (user-level split, query groups, no label leakage, importances)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.fusion.lgbm_ranker import (
    LGBMLambdaRanker,
    compute_query_groups,
    select_feature_columns,
    split_users_for_inner_val,
)


def _make_ranking_df(n_users: int = 30, items_per_user: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows_u, rows_i, rows_s1, rows_s2, rows_y = [], [], [], [], []
    for u in range(n_users):
        for it in range(items_per_user):
            y = 1 if it < 2 else 0
            s1 = (1.5 if y == 1 else 0.0) + float(rng.normal(0.0, 0.5))
            s2 = np.nan if (it % 7 == 0) else (0.5 if y == 1 else -0.2) + float(rng.normal(0.0, 0.4))
            rows_u.append(u); rows_i.append(it); rows_s1.append(s1); rows_s2.append(s2); rows_y.append(y)
    return pd.DataFrame({
        "user_idx": np.array(rows_u, dtype=np.int32),
        "item_idx": np.array(rows_i, dtype=np.int32),
        "norm_score_ease": np.array(rows_s1, dtype=np.float32),
        "norm_score_tags": np.array(rows_s2, dtype=np.float32),
        "missing_tags": np.isnan(np.array(rows_s2)).astype(np.int8),
        "u_history_len": np.full(len(rows_u), 25.0, dtype=np.float32),
        "label_bin": np.array(rows_y, dtype=np.int8),
        "label_graded": np.array(rows_y, dtype=np.int8) * 6,
    })


class TestE9LGBMLambdaRanker(unittest.TestCase):
    def test_user_split_disjoint_and_feature_guard(self) -> None:
        df = _make_ranking_df()
        cols = select_feature_columns(df)
        self.assertNotIn("user_idx", cols)
        self.assertNotIn("item_idx", cols)
        self.assertNotIn("label_bin", cols)
        self.assertNotIn("label_graded", cols)

        tr, va, tr_u, va_u = split_users_for_inner_val(df, val_frac=0.2, seed=42)
        self.assertEqual(set(tr_u) & set(va_u), set())
        self.assertEqual(set(tr["user_idx"].unique()) & set(va["user_idx"].unique()), set())
        g_tr = compute_query_groups(tr)
        self.assertEqual(int(g_tr.sum()), len(tr))
        self.assertEqual(len(g_tr), len(tr_u))

    def test_fit_predict_save_and_importances(self) -> None:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("lightgbm not installed")
        df = _make_ranking_df(n_users=30, items_per_user=20)
        tr, va, _, _ = split_users_for_inner_val(df, val_frac=0.2, seed=42)
        model = LGBMLambdaRanker(num_boost_round=100, num_leaves=15, learning_rate=0.05, min_data_in_leaf=20, seed=42)
        model.fit(tr, va)
        preds = model.predict(va)
        self.assertEqual(preds.shape, (len(va),))
        self.assertTrue(np.all(np.isfinite(preds)))
        imp = model.feature_importances()
        self.assertEqual(len(imp), 4)
        self.assertEqual(imp.iloc[0]["feature"], "norm_score_ease")

        with tempfile.TemporaryDirectory() as tmp:
            p = model.save(Path(tmp) / "e9.txt")
            self.assertTrue(p.exists())
            self.assertTrue(p.with_suffix(".meta.json").exists())


if __name__ == "__main__":
    unittest.main()
