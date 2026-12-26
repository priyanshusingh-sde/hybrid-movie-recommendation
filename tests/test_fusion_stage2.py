"""Unit tests for Stage 2 fusion models (E6, E7, E8, RQ3 adaptive baseline) and shared evaluator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import EvalConfig
from recsys.data.schema import SplitBundle
from recsys.fusion.stage2 import (
    AdaptiveHistoryWeightFusion,
    LinearBlendFusion,
    LogisticStacker,
    RRFFusion,
    evaluate_candidate_predictions,
    fit_linear_blend_ndcg,
    fit_linear_blend_rmse,
    yang_et_al_style_blend,
)


def _make_fixture() -> tuple[pd.DataFrame, SplitBundle]:
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4],
        "item_idx": [0, 1, 2, 3],
        "title": ["A", "B", "C", "D"],
        "genres": ["Action", "Drama", "Sci-Fi", "Comedy"],
        "year": pd.array([2000, 2001, 2002, 2003], dtype="Int32"),
    })
    train = pd.DataFrame({
        "user_idx": np.array([0, 0, 1], dtype=np.int32),
        "item_idx": np.array([0, 1, 0], dtype=np.int32),
        "rating": np.array([5.0, 4.0, 4.0], dtype=np.float32),
        "timestamp": np.array([100, 200, 150], dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([0, 1], dtype=np.int32),
        "item_idx": np.array([2, 3], dtype=np.int32),
        "rating": np.array([5.0, 4.0], dtype=np.float32),
        "timestamp": np.array([500, 600], dtype=np.int64),
    })
    test = val.copy()
    split = SplitBundle(
        name="fusion-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=2,
        n_items=4,
        relevant_threshold=4.0,
        user_train_cutoff={0: 200, 1: 150},
    )
    df = pd.DataFrame({
        "user_idx": np.array([0, 0, 1, 1], dtype=np.int32),
        "item_idx": np.array([2, 3, 2, 3], dtype=np.int32),
        "norm_score_ease": np.array([1.2, np.nan, 0.2, 0.9], dtype=np.float32),
        "rank_ease": np.array([1, -1, 2, 1], dtype=np.int32),
        "missing_ease": np.array([0, 1, 0, 0], dtype=np.int8),
        "norm_score_train_tags_tfidf": np.array([0.8, -0.5, -0.4, 0.7], dtype=np.float32),
        "rank_train_tags_tfidf": np.array([1, 3, 4, 1], dtype=np.int32),
        "missing_train_tags_tfidf": np.array([0, 0, 0, 0], dtype=np.int8),
        "u_history_len": np.array([20.0, 20.0, 2.0, 2.0], dtype=np.float32),
        "label_bin": np.array([1, 0, 0, 1], dtype=np.int8),
        "rating": np.array([5.0, 2.0, 1.5, 4.5], dtype=np.float32),
    })
    return df, split


class TestFusionStage2(unittest.TestCase):
    def test_linear_nan_safe_and_rmse_and_yang(self) -> None:
        df, _ = _make_fixture()
        scorers = ("ease", "train_tags_tfidf")

        # Missing scorer renormalizes cleanly (row 1 only has tags=-0.5 -> result must be -0.5, NOT -0.25!)
        lin = LinearBlendFusion({"ease": 0.5, "train_tags_tfidf": 0.5}, scorers, "test")
        preds = lin.predict(df)
        self.assertAlmostEqual(float(preds[1]), -0.5, places=5)

        e6_rmse, info_r = fit_linear_blend_rmse(df, df["rating"].to_numpy(dtype=np.float32), scorers)
        self.assertTrue(e6_rmse.is_diagnostic_e6)
        self.assertIsNotNone(info_r["fit_rmse"])

        e6_yang, info_y = yang_et_al_style_blend(scorers, has_demographics=False)
        self.assertTrue(e6_yang.is_diagnostic_e6)
        self.assertTrue(any("demographics" in note.lower() for note in info_y["cannot_reproduce"]))
        self.assertAlmostEqual(sum(e6_yang.weights.values()), 1.0, places=5)

    def test_e7_ndcg_rrf_e8_logreg_and_rq3_adaptive(self) -> None:
        df, split = _make_fixture()
        scorers = ("ease", "train_tags_tfidf")
        rel_map = split.relevant_items_by_user("val")

        e7a, info7 = fit_linear_blend_ndcg(df, rel_map, scorers, n_random_trials=10, seed=42)
        self.assertAlmostEqual(info7["val_ndcg@10"], 1.0, places=5)
        self.assertEqual(e7a.predict(df).shape, (4,))

        rrf = RRFFusion(k_rrf=60.0, scorer_names=scorers)
        p_rrf = rrf.predict(df)
        # Row 0: 1/61 + 1/61; Row 1: missing ease (-1 skipped!) + 1/63
        self.assertAlmostEqual(float(p_rrf[0]), 2.0 / 61.0, places=6)
        self.assertAlmostEqual(float(p_rrf[1]), 1.0 / 63.0, places=6)

        e8 = LogisticStacker(scorers).fit(df)
        p_lr = e8.predict(df)
        self.assertEqual(p_lr.shape, (4,))
        self.assertTrue(np.all((p_lr >= 0.0) & (p_lr <= 1.0)))

        # RQ3 adaptive n/(n+kappa): user 0 n=20, kappa=20 -> alpha=0.5; user 1 n=2, kappa=20 -> 2/22
        rq3 = AdaptiveHistoryWeightFusion(kappa=20.0, cf_scorers=("ease",), content_pop_scorers=("train_tags_tfidf",))
        p_rq3 = rq3.predict(df)
        # Row 0: 0.5*1.2 + 0.5*0.8 = 1.0
        self.assertAlmostEqual(float(p_rq3[0]), 1.0, places=5)
        # Row 2: (2/22)*0.2 + (20/22)*(-0.4)
        exp_r2 = (2.0 / 22.0) * 0.2 + (20.0 / 22.0) * (-0.4)
        self.assertAlmostEqual(float(p_rq3[2]), exp_r2, places=5)

    def test_shared_evaluator_matches_full_catalog_denominator(self) -> None:
        df, split = _make_fixture()
        preds = np.array([0.9, 0.1, 0.1, 0.9], dtype=np.float32)
        rep = evaluate_candidate_predictions(df, preds, split, EvalConfig(), model_name="perfect", part="val")
        self.assertAlmostEqual(rep.metrics["ndcg@10"], 1.0, places=6)
        self.assertAlmostEqual(rep.metrics["recall@10"], 1.0, places=6)
        self.assertEqual(rep.n_users_evaluated, 2)


if __name__ == "__main__":
    unittest.main()
