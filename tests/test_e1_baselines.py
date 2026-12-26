"""Tests for E1 scorers: unified interface (fit, score, save, load), math, and Rule 1 leakage."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.models.non_personalized import (
    GlobalPopularityScorer,
    RecentPopularityScorer,
    ShrunkMeanRatingScorer,
    UserItemBiasScorer,
)


def _make_split(*, val_rating: float = 5.0, test_ts_offset: int = 0) -> SplitBundle:
    day = 86_400
    # 3 users, 4 items (item 3 unseen in train -> cold item!)
    train = pd.DataFrame({
        "user_idx": np.array([0, 0, 1, 1, 2], dtype=np.int32),
        "item_idx": np.array([0, 1, 0, 2, 1], dtype=np.int32),
        "rating": np.array([5.0, 2.0, 4.0, 5.0, 4.0], dtype=np.float32),
        # item 0 rated old (day 0, 1), item 1 rated recent (day 100, 101), item 2 rated recent (day 100)
        "timestamp": np.array([0, 100 * day, 1 * day, 100 * day, 101 * day], dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([0], dtype=np.int32),
        "item_idx": np.array([2], dtype=np.int32),
        "rating": np.array([val_rating], dtype=np.float32),
        "timestamp": np.array([500 * day + test_ts_offset], dtype=np.int64),
    })
    test = pd.DataFrame({
        "user_idx": np.array([1], dtype=np.int32),
        "item_idx": np.array([3], dtype=np.int32),
        "rating": np.array([4.0], dtype=np.float32),
        "timestamp": np.array([999 * day + test_ts_offset], dtype=np.int64),
    })
    items = pd.DataFrame({
        "item_id": [10, 20, 30, 40],
        "item_idx": [0, 1, 2, 3],
        "title": ["A", "B", "C", "D"],
        "genres": ["Drama"] * 4,
        "year": pd.array([2000] * 4, dtype="Int32"),
    })
    return SplitBundle(
        name="e1-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=3,
        n_items=4,
        relevant_threshold=4.0,
        user_train_cutoff={0: 100 * day, 1: 100 * day, 2: 101 * day},
    )


class TestE1Baselines(unittest.TestCase):
    def test_global_and_recent_popularity_math(self) -> None:
        split = _make_split()
        gp = GlobalPopularityScorer(mode="positive_count").fit(split)
        # Positive ratings (>=4.0): item 0 -> 2, item 1 -> 1, item 2 -> 1, item 3 -> 0
        np.testing.assert_allclose(gp.score_all(0), [2.0, 1.0, 1.0, 0.0])

        # Window = 10 days relative to train_max (day 101) -> cutoff day 91 -> excludes item 0!
        rp = RecentPopularityScorer(window_days=10, mode="positive_count").fit(split)
        self.assertEqual(rp.cutoff_ts_, 91 * 86_400)
        np.testing.assert_allclose(rp.score_all(0), [0.0, 1.0, 1.0, 0.0])

    def test_shrunk_mean_math(self) -> None:
        split = _make_split()
        # global mean = (5+2+4+5+4)/5 = 4.0
        # item 0: sum=9, count=2; prior=2 -> (9 + 8) / 4 = 4.25
        # item 3 (cold): (0 + 8) / 2 = 4.0
        sm = ShrunkMeanRatingScorer(prior_strength=2.0).fit(split)
        self.assertAlmostEqual(sm.global_mean_, 4.0, places=6)
        self.assertAlmostEqual(float(sm.score([0], [0])[0]), 4.25, places=6)
        self.assertAlmostEqual(float(sm.score([0], [3])[0]), 4.0, places=6)

    def test_unified_interface_save_load_and_leakage_invariance(self) -> None:
        s1 = _make_split(val_rating=1.0, test_ts_offset=0)
        s2 = _make_split(val_rating=5.0, test_ts_offset=100_000_000)

        u_q = np.array([0, 1, 2], dtype=np.int32)
        i_q = np.array([0, 2, 3], dtype=np.int32)

        models = [
            (GlobalPopularityScorer, {"mode": "interaction_count"}),
            (RecentPopularityScorer, {"window_days": 30, "mode": "positive_count"}),
            (ShrunkMeanRatingScorer, {"prior_strength": 10.0}),
            (UserItemBiasScorer, {"reg_item": 5.0, "reg_user": 5.0, "n_iters": 8}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for cls, kwargs in models:
                m1 = cls(**kwargs).fit(s1)
                m2 = cls(**kwargs).fit(s2)
                p1 = m1.score(u_q, i_q)
                p2 = m2.score(u_q, i_q)
                # Strict Rule 1: val/test ratings and timestamps CANNOT alter fitted scores
                np.testing.assert_allclose(p1, p2)

                # Save & load round-trip
                ckpt = Path(tmp) / f"{cls.__name__}.joblib"
                m1.save(ckpt)
                loaded = cls.load(ckpt)
                np.testing.assert_allclose(loaded.score(u_q, i_q), p1)
                np.testing.assert_allclose(loaded.score_batch(np.array([0, 2])), m1.score_batch(np.array([0, 2])))


if __name__ == "__main__":
    unittest.main()
