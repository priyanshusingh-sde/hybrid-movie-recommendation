"""Tests for co-rating graph, genre Jaccard, demographics guard, global-cutoff tags, and genome ablation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.models.extra_signals import (
    CoRatingGraphScorer,
    DemographicSimilarityScorer,
    GenreJaccardScorer,
    GenomeAblationScorer,
    TrainTagTFIDFScorer,
    check_vader_review_availability,
    filter_tags_before_global_cutoff,
)


def _make_split(*, val_rating: float = 2.0) -> SplitBundle:
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4],
        "item_idx": [0, 1, 2, 3],
        "title": ["A", "B", "C", "D"],
        "genres": ["Action|Sci-Fi", "Action|Drama", "Comedy", "Sci-Fi"],
        "year": pd.array([2000, 2001, 2002, 2003], dtype="Int32"),
    })
    # 4 users co-rate items (0,1), 4 users co-rate (1,3), 1 user co-rates (0,2)
    rows_u: list[int] = []
    rows_i: list[int] = []
    rows_r: list[float] = []
    rows_t: list[int] = []
    ts = 1_000_000
    for u in range(4):
        for it, rt in ((0, 5.0), (1, 4.0)):
            rows_u.append(u); rows_i.append(it); rows_r.append(rt); rows_t.append(ts + u)
    for u in range(4, 8):
        for it, rt in ((1, 5.0), (3, 5.0)):
            rows_u.append(u); rows_i.append(it); rows_r.append(rt); rows_t.append(ts + u)
    # User 8 only likes item 0 -> 2-hop walk should reach item 3 via item 1!
    rows_u.append(8); rows_i.append(0); rows_r.append(5.0); rows_t.append(ts + 10)
    # Single co-rating (0,2) by user 9 -> below L=2 threshold
    rows_u.extend([9, 9]); rows_i.extend([0, 2]); rows_r.extend([4.0, 4.0]); rows_t.extend([ts + 11, ts + 12])

    train = pd.DataFrame({
        "user_idx": np.array(rows_u, dtype=np.int32),
        "item_idx": np.array(rows_i, dtype=np.int32),
        "rating": np.array(rows_r, dtype=np.float32),
        "timestamp": np.array(rows_t, dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([8], dtype=np.int32),
        "item_idx": np.array([2], dtype=np.int32),
        "rating": np.array([val_rating], dtype=np.float32),
        "timestamp": np.array([ts + 1000], dtype=np.int64),
    })
    test = pd.DataFrame({
        "user_idx": np.array([8], dtype=np.int32),
        "item_idx": np.array([3], dtype=np.int32),
        "rating": np.array([5.0], dtype=np.float32),
        "timestamp": np.array([ts + 2000], dtype=np.int64),
    })
    gs = pd.DataFrame({
        "item_idx": np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
        "tag_id": np.array([1, 2, 1, 2, 1, 2], dtype=np.int32),
        "relevance": np.array([0.9, 0.1, 0.85, 0.15, 0.1, 0.9], dtype=np.float32),
    })
    return SplitBundle(
        name="unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=10,
        n_items=4,
        relevant_threshold=4.0,
        user_train_cutoff={u: ts + 50 for u in range(10)},
        genome_scores=gs,
    )


class TestExtraSignals(unittest.TestCase):
    def test_corating_graph_threshold_and_multihop_walk(self) -> None:
        s1 = _make_split(val_rating=2.0)
        s2 = _make_split(val_rating=5.0)
        # Edge (0,1) has 4 co-ratings, (1,3) has 4, (0,2) has 1 -> with L=2, only (0,1) and (1,3) exist!
        g1 = CoRatingGraphScorer(min_coratings=2, max_hops=1).fit(s1)
        g2 = CoRatingGraphScorer(min_coratings=2, max_hops=2, hop_decay=0.5).fit(s1)
        g2_b = CoRatingGraphScorer(min_coratings=2, max_hops=2, hop_decay=0.5).fit(s2)

        np.testing.assert_allclose(g2.score_all(8), g2_b.score_all(8), atol=1e-6)
        self.assertEqual(g1.graph_stats_["n_edges"], 4)  # (0<->1) and (1<->3)

        sc1 = g1.score_all(8)  # user 8 liked item 0 only
        self.assertGreater(sc1[1], 0.0)
        self.assertEqual(sc1[2], 0.0)  # edge (0,2) filtered out (1 <= L=2)
        self.assertEqual(sc1[3], 0.0)  # 1-hop cannot reach item 3

        sc2 = g2.score_all(8)  # 2-hop reaches item 3 via item 1!
        self.assertGreater(sc2[3], 0.0)
        self.assertEqual(sc2[2], 0.0)

    def test_genre_jaccard_hand_worked_and_leak_free(self) -> None:
        s1 = _make_split(val_rating=1.0)
        s2 = _make_split(val_rating=5.0)
        sc = GenreJaccardScorer().fit(s1)
        sc_b = GenreJaccardScorer().fit(s2)
        np.testing.assert_allclose(sc.score_all(8), sc_b.score_all(8), atol=1e-6)

        # User 8 liked item 0: {Action, Sci-Fi}
        # Item 0: {Action, Sci-Fi} -> 2/2 = 1.0
        # Item 1: {Action, Drama} -> 1/3
        # Item 2: {Comedy} -> 0/3 = 0.0
        # Item 3: {Sci-Fi} -> 1/2 = 0.5
        np.testing.assert_allclose(sc.score_all(8), [1.0, 1.0 / 3.0, 0.0, 0.5], atol=1e-6)

    def test_demographics_allowed_only_ml100k_ml1m(self) -> None:
        demo = pd.DataFrame({
            "user_idx": list(range(10)),
            "age": [20, 22, 50, 52, 21, 55, 23, 51, 21, 49],
            "gender": ["M", "M", "F", "F", "M", "F", "M", "F", "M", "F"],
        })
        with self.assertRaises(ValueError):
            DemographicSimilarityScorer(demo, dataset_name="ml-20m")

        s = _make_split()
        d_sc = DemographicSimilarityScorer(demo, dataset_name="ml-1m").fit(s)
        vals = d_sc.score_all(8)  # 21M -> closer to users 0,1,4,6 who like items 0,1
        self.assertGreater(vals[1], vals[2])

    def test_tags_strictly_before_global_cutoff(self) -> None:
        s = _make_split()
        tags = pd.DataFrame({
            "user_idx": [0, 1, 8],
            "item_idx": [0, 1, 3],
            "tag": ["scifi epic", "scifi epic", "future leak"],
            "timestamp": [500, 600, 2_000_000],
        })
        kept, stats = filter_tags_before_global_cutoff(tags, 1_000_000)
        self.assertEqual(stats["n_before"], 3)
        self.assertEqual(stats["n_after"], 2)
        self.assertEqual(stats["n_dropped_future"], 1)
        self.assertNotIn("future leak", kept["tag"].tolist())

        t_sc = TrainTagTFIDFScorer(tags, global_cutoff=1_000_000, min_df=1).fit(s)
        self.assertNotIn("future leak", t_sc.features_.feature_names)  # type: ignore[union-attr]
        self.assertEqual(t_sc.score_all(8).shape, (4,))

    def test_genome_is_flagged_ablation_only(self) -> None:
        s = _make_split()
        g = GenomeAblationScorer().fit(s)
        self.assertTrue(g.is_leaky_ablation)
        self.assertFalse(g.ALLOW_IN_HEADLINE)
        self.assertEqual(g.n_genome_items_, 3)  # item 3 has no genome vector
        sc = g.score_all(8)  # user 8 likes item 0 -> item 1 > item 2
        self.assertGreater(sc[1], sc[2])
        self.assertAlmostEqual(float(sc[3]), 0.0, places=6)

    def test_vader_availability_honest_skip(self) -> None:
        status = check_vader_review_availability()
        self.assertFalse(status["enabled"])
        self.assertIn("no licensed movie review", status["reason"].lower())


if __name__ == "__main__":
    unittest.main()
