"""Leakage & hand-worked tests for Stage 2 meta-features (BASE, USER, ITEM, CROSS, labels, sampling, norm)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.fusion.features import (
    ScoreNormalizer,
    build_train_stats,
    enrich_candidates_with_features,
    graded_label_from_rating,
    sample_meta_negatives,
)


def _make_split(*, val_rating: float = 2.0, test_rating: float = 1.0, val_ts_shift: int = 0) -> SplitBundle:
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4],
        "item_idx": [0, 1, 2, 3],
        "title": ["M0", "M1", "M2", "M3"],
        "genres": ["Action|Sci-Fi", "Action", "Comedy|Drama", "Sci-Fi"],
        "year": pd.array([2000, 2005, 2010, None], dtype="Int32"),
    })
    day = 86_400
    base_ts = 1_420_070_400  # 2015-01-01 UTC
    train = pd.DataFrame({
        "user_idx": np.array([0, 0, 1, 1, 2], dtype=np.int32),
        "item_idx": np.array([0, 1, 0, 2, 1], dtype=np.int32),
        "rating": np.array([5.0, 3.0, 4.0, 2.0, 4.5], dtype=np.float32),
        "timestamp": np.array([base_ts - 10 * day, base_ts, base_ts - 5 * day, base_ts - 2 * day, base_ts - 1 * day], dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([0, 1], dtype=np.int32),
        "item_idx": np.array([3, 1], dtype=np.int32),
        "rating": np.array([val_rating, 4.5], dtype=np.float32),
        "timestamp": np.array([base_ts + 20 * day + val_ts_shift, base_ts + 30 * day + val_ts_shift], dtype=np.int64),
    })
    test = pd.DataFrame({
        "user_idx": np.array([0, 2], dtype=np.int32),
        "item_idx": np.array([2, 3], dtype=np.int32),
        "rating": np.array([test_rating, 5.0], dtype=np.float32),
        "timestamp": np.array([base_ts + 100 * day, base_ts + 120 * day], dtype=np.int64),
    })
    return SplitBundle(
        name="meta-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=3,
        n_items=4,
        relevant_threshold=4.0,
        user_train_cutoff={0: base_ts, 1: base_ts - 2 * day, 2: base_ts - 1 * day},
    )


class TestMetaFeatures(unittest.TestCase):
    def test_every_feature_invariant_to_val_and_test_mutation(self) -> None:
        """CORE LEAKAGE PROOF: wildly mutating val & test MUST NOT change any feature column."""
        s1 = _make_split(val_rating=1.0, test_rating=0.5, val_ts_shift=0)
        s2 = _make_split(val_rating=5.0, test_rating=5.0, val_ts_shift=365 * 86_400)
        ov = pd.DataFrame({"movie_idx": [0, 3], "has_overview": [True, True]})
        emb = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.8, 0.6, 0.0],
            ],
            dtype=np.float32,
        )
        cands = pd.DataFrame({
            "user_idx": np.array([0, 0, 1, 1, 2], dtype=np.int32),
            "item_idx": np.array([2, 3, 1, 3, 0], dtype=np.int32),
            "score_ease": np.array([0.8, np.nan, 0.5, np.nan, 0.9], dtype=np.float32),
            "rank_ease": np.array([1, -1, 2, -1, 1], dtype=np.int32),
            "missing_ease": np.array([0, 1, 0, 1, 0], dtype=np.int8),
            "score_minilm_full": np.array([0.1, 0.8, 0.2, 0.7, 0.9], dtype=np.float32),
        })

        st1 = build_train_stats(s1, overviews_df=ov, dataset_name="ml-20m", shrunk_m=10.0)
        st2 = build_train_stats(s2, overviews_df=ov, dataset_name="ml-20m", shrunk_m=10.0)

        f1 = enrich_candidates_with_features(cands, st1, emb_matrix=emb)
        f2 = enrich_candidates_with_features(cands, st2, emb_matrix=emb)

        self.assertEqual(list(f1.columns), list(f2.columns))
        self.assertNotIn("u_age", f1.columns)  # ML-20M has no demographics!
        for col in f1.columns:
            np.testing.assert_allclose(
                f1[col].to_numpy(dtype=np.float64),
                f2[col].to_numpy(dtype=np.float64),
                equal_nan=True,
                err_msg=f"Leakage detected in feature column '{col}'!",
            )

        # Verify hand-worked feature values for row (user=0, item=3)
        r03 = f1.loc[(f1["user_idx"] == 0) & (f1["item_idx"] == 3)].iloc[0]
        self.assertAlmostEqual(float(r03["u_history_len"]), 2.0, places=5)
        self.assertAlmostEqual(float(r03["u_rating_mean"]), 4.0, places=5)
        self.assertAlmostEqual(float(r03["u_rating_std"]), 1.0, places=5)
        self.assertAlmostEqual(float(r03["u_time_since_last_days"]), 0.0, places=5)
        # User 0 liked item 0 ([1,0,0]); item 3 is [0.8, 0.6, 0] -> max_cos_to_liked = 0.8
        self.assertAlmostEqual(float(r03["max_cos_to_liked"]), 0.8, places=5)
        # User 0 liked genres {Action, Sci-Fi}, item 3 has {Sci-Fi} -> Jaccard = 0.5
        self.assertAlmostEqual(float(r03["x_genre_overlap"]), 0.5, places=5)
        self.assertEqual(int(r03["i_has_overview"]), 1)
        self.assertTrue(math.isnan(float(r03["i_age_at_pred"])))  # missing year -> NaN
        # Item 3 has 0 train ratings, user 0 usual pop = (pop(0)=2 + pop(1)=2)/2 = 2.0 -> 0 - 2 = -2.0
        self.assertAlmostEqual(float(r03["x_pop_minus_user_usual"]), -2.0, places=5)

    def test_graded_label_and_negative_sampling(self) -> None:
        self.assertEqual(graded_label_from_rating(0.5), 0)
        self.assertEqual(graded_label_from_rating(1.0), 0)
        self.assertEqual(graded_label_from_rating(1.5), 1)
        self.assertEqual(graded_label_from_rating(4.0), 6)
        self.assertEqual(graded_label_from_rating(4.5), 7)
        self.assertEqual(graded_label_from_rating(5.0), 8)
        self.assertEqual(graded_label_from_rating(float("nan")), 0)

        rows = pd.DataFrame({
            "user_idx": [0] * 102 + [1] * 10,
            "item_idx": list(range(102)) + list(range(10)),
            "label_bin": [1, 1] + [0] * 100 + [0] * 10,
            "i_train_pop": [float(i + 1) for i in range(102)] + [1.0] * 10,
        })
        s_u = sample_meta_negatives(rows, neg_per_pos=20, strategy="uniform", seed=42)
        # User 0 has 2 positives -> 2 + 40 = 42 rows; user 1 has 0 positives -> skipped
        self.assertEqual(len(s_u), 42)
        self.assertEqual(int(s_u["label_bin"].sum()), 2)
        s_p = sample_meta_negatives(rows, neg_per_pos=20, strategy="popularity", seed=42)
        self.assertEqual(len(s_p), 42)

    def test_normalizer_rejects_test_and_preserves_nan(self) -> None:
        df = pd.DataFrame({"score_ease": [1.0, 3.0, np.nan]})
        with self.assertRaises(ValueError):
            ScoreNormalizer().fit(df, part_label="test")
        norm = ScoreNormalizer().fit(df, part_label="val_meta_train")
        tr = norm.transform(df)
        self.assertAlmostEqual(float(tr["norm_score_ease"].iloc[0]), -1.0, places=5)
        self.assertAlmostEqual(float(tr["norm_score_ease"].iloc[1]), 1.0, places=5)
        self.assertTrue(pd.isna(tr["norm_score_ease"].iloc[2]))

    def test_demographics_only_on_ml100k_ml1m(self) -> None:
        s = _make_split()
        demo = pd.DataFrame({"user_idx": [0, 1, 2], "age": [25, 40, 30], "gender": ["M", "F", "M"]})
        st_1m = build_train_stats(s, user_demographics=demo, dataset_name="ml-1m")
        self.assertIsNotNone(st_1m.u_age)
        st_20m = build_train_stats(s, user_demographics=demo, dataset_name="ml-20m")
        self.assertIsNone(st_20m.u_age)


if __name__ == "__main__":
    unittest.main()
