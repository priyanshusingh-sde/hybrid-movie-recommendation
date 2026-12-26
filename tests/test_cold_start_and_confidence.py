"""Tests for HMM-inspired cold-start strategies, confidence features, and confidence-gated fusion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures
from recsys.fusion.confidence import (
    ConfidenceGatedFusion,
    HMMColdItemNeighborScorer,
    HMMColdUserRecentNeighborScorer,
    add_confidence_features,
)


def _make_split(*, val_rating: float = 2.0) -> SplitBundle:
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4],
        "item_idx": [0, 1, 2, 3],
        "title": ["A", "B", "C", "ColdA"],
        "genres": ["Sci-Fi", "Sci-Fi", "Romance", "Sci-Fi"],
        "year": pd.array([2000, 2001, 2002, 2015], dtype="Int32"),
    })
    day = 86_400
    # Item 3 is strictly COLD (zero train ratings!)
    train = pd.DataFrame({
        "user_idx": np.array([0, 0, 1, 1, 2], dtype=np.int32),
        "item_idx": np.array([0, 1, 0, 2, 0], dtype=np.int32),
        "rating": np.array([5.0, 5.0, 4.0, 2.0, 5.0], dtype=np.float32),
        "timestamp": np.array([10 * day, 20 * day, 15 * day, 18 * day, 25 * day], dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([2], dtype=np.int32),
        "item_idx": np.array([3], dtype=np.int32),
        "rating": np.array([val_rating], dtype=np.float32),
        "timestamp": np.array([100 * day], dtype=np.int64),
    })
    test = val.copy()
    return SplitBundle(
        name="cold-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=3,
        n_items=4,
        relevant_threshold=4.0,
        user_train_cutoff={0: 20 * day, 1: 18 * day, 2: 25 * day},
    )


class TestColdStartAndConfidence(unittest.TestCase):
    def test_hmm_cold_user_and_cold_item_leak_free(self) -> None:
        s1 = _make_split(val_rating=1.0)
        s2 = _make_split(val_rating=5.0)
        mat = sparse.csr_matrix(
            np.array(
                [
                    [1.0, 0.0],  # item 0: Sci-Fi
                    [1.0, 0.0],  # item 1: Sci-Fi
                    [0.0, 1.0],  # item 2: Romance
                    [1.0, 0.0],  # item 3: COLD Sci-Fi
                ],
                dtype=np.float32,
            )
        )
        feats = ContentFeatures("g", mat, ("Sci-Fi", "Romance"), np.ones(4, dtype=bool))

        hu1 = HMMColdUserRecentNeighborScorer(k_neighbors=2).fit(s1)
        hu2 = HMMColdUserRecentNeighborScorer(k_neighbors=2).fit(s2)
        np.testing.assert_allclose(hu1.score_all(2), hu2.score_all(2), atol=1e-6)
        # User 2 liked item 0 -> neighbor 0 liked item 1 -> item 1 > item 2!
        self.assertGreater(hu1.score_all(2)[1], hu1.score_all(2)[2])

        hi1 = HMMColdItemNeighborScorer(feats, k_neighbors=2).fit(s1)
        hi2 = HMMColdItemNeighborScorer(feats, k_neighbors=2).fit(s2)
        sc_hi = hi1.score_all(2)
        np.testing.assert_allclose(sc_hi, hi2.score_all(2), atol=1e-6)
        # Cold Sci-Fi item 3 MUST score strictly > 0 and > Romance item 2!
        self.assertGreater(sc_hi[3], 0.0)
        self.assertGreater(sc_hi[3], sc_hi[2])

    def test_confidence_features_and_gating_behavior(self) -> None:
        df = pd.DataFrame({
            "user_idx": [0, 0],
            "item_idx": [0, 1],
            "norm_score_ease": [1.0, 1.0],
            "norm_score_als": [1.0, -1.0],
            "missing_ease": [0, 0],
            "missing_als": [0, 1],
            "i_train_pop": [100.0, 0.0],
            "u_history_len": [50.0, 2.0],
            "x_genre_overlap": [0.8, 0.0],
        })
        out = add_confidence_features(df, scorer_names=("ease", "als"))
        # Row 0: perfect agreement (std=0), full coverage (1.0), high pop -> HIGHER confidence than row 1!
        self.assertAlmostEqual(float(out["conf_scorer_disagreement"].iloc[0]), 0.0, places=5)
        self.assertGreater(float(out["conf_scorer_disagreement"].iloc[1]), 0.0)
        self.assertAlmostEqual(float(out["conf_scorer_coverage"].iloc[0]), 1.0, places=5)
        self.assertAlmostEqual(float(out["conf_scorer_coverage"].iloc[1]), 0.5, places=5)

        cg = ConfidenceGatedFusion()
        gates = cg.gate_values(out)
        self.assertGreater(float(gates[0]), float(gates[1]))
        blended = cg.predict(out, np.array([1.0, -1.0], dtype=np.float32), np.array([-1.0, 1.0], dtype=np.float32))
        self.assertEqual(blended.shape, (2,))
        self.assertTrue(np.all(np.isfinite(blended)))


if __name__ == "__main__":
    unittest.main()
