"""Tests for chronological 70/10/20 split and strict Rule 1/2/3 leakage guards."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import SplitConfig
from recsys.data.schema import DatasetBundle
from recsys.data.splits import split_dataset
from recsys.features.content import (
    GenomeFeatureBuilder,
    LogLikelihoodFeatureBuilder,
    TfidfContentBuilder,
)
from recsys.models.baselines import ItemKNNBaseline, PopularityScorer


def _make_synthetic_bundle(*, future_tag_text: str = "future_leak_token") -> DatasetBundle:
    n_users, n_items = 4, 24
    rows = []
    for u in range(n_users):
        for t in range(20):
            item_id = (u * 3 + t) % n_items + 100
            rating = 4.5 if (t + u) % 2 == 0 else 2.0
            ts = 1_000_000 + u * 100 + t * 10
            rows.append((u + 1, item_id, rating, ts, u, item_id - 100))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp", "user_idx", "item_idx"])

    genres_cycle = ["Action|Sci-Fi", "Drama|Romance", "Comedy", "Horror|Thriller"]
    items = pd.DataFrame({
        "item_id": [100 + i for i in range(n_items)],
        "item_idx": list(range(n_items)),
        "title": [f"Movie {i} (200{i % 10})" for i in range(n_items)],
        "genres": [genres_cycle[i % len(genres_cycle)] for i in range(n_items)],
        "year": pd.array([2000 + (i % 10) for i in range(n_items)], dtype="Int32"),
    })

    # User 0 max train timestamp = 1_000_000 + 13*10 = 1_000_130
    tags = pd.DataFrame([
        {"user_id": 1, "item_id": 100, "user_idx": 0, "item_idx": 0, "tag": "classic_scifi", "timestamp": 1_000_020},
        {"user_id": 1, "item_id": 115, "user_idx": 0, "item_idx": 15, "tag": future_tag_text, "timestamp": 1_000_180},
        {"user_id": 2, "item_id": 103, "user_idx": 1, "item_idx": 3, "tag": "dark_drama", "timestamp": 1_000_110},
    ])

    gs_rows = []
    rng = np.random.default_rng(7)
    for i in range(18):  # leave 6 items without genome to test fallback mask
        for tid in range(1, 9):
            gs_rows.append({"item_idx": i, "tag_id": tid, "relevance": float(rng.random())})
    genome_scores = pd.DataFrame(gs_rows)
    genome_tags = pd.DataFrame({"tag_id": list(range(1, 9)), "tag": [f"gtag_{t}" for t in range(1, 9)]})

    return DatasetBundle(
        name="synthetic",
        interactions=inter,
        items=items,
        user_id_to_idx={u + 1: u for u in range(n_users)},
        item_id_to_idx={100 + i: i for i in range(n_items)},
        tags=tags,
        genome_scores=genome_scores,
        genome_tags=genome_tags,
    )


class TestSplitsAndLeakage(unittest.TestCase):
    def test_chronological_70_10_20_exact_and_monotonic(self) -> None:
        bundle = _make_synthetic_bundle()
        split = split_dataset(bundle, SplitConfig(strategy="chronological_user"))

        # Each user has 20 ratings -> exact 14 / 2 / 4
        self.assertEqual(len(split.train), 4 * 14)
        self.assertEqual(len(split.val), 4 * 2)
        self.assertEqual(len(split.test), 4 * 4)

        for u in range(4):
            tr_ts = split.train.loc[split.train["user_idx"] == u, "timestamp"]
            va_ts = split.val.loc[split.val["user_idx"] == u, "timestamp"]
            te_ts = split.test.loc[split.test["user_idx"] == u, "timestamp"]
            self.assertLessEqual(int(tr_ts.max()), int(va_ts.min()))
            self.assertLessEqual(int(va_ts.max()), int(te_ts.min()))

            tr_items = set(split.train.loc[split.train["user_idx"] == u, "item_idx"])
            va_items = set(split.val.loc[split.val["user_idx"] == u, "item_idx"])
            te_items = set(split.test.loc[split.test["user_idx"] == u, "item_idx"])
            self.assertTrue(tr_items.isdisjoint(va_items))
            self.assertTrue(tr_items.isdisjoint(te_items))
            self.assertTrue(va_items.isdisjoint(te_items))

        # Future tag after user 0's train cutoff must be excluded (Rule 1)
        assert split.train_tags is not None
        self.assertIn("classic_scifi", set(split.train_tags["tag"]))
        self.assertNotIn("future_leak_token", set(split.train_tags["tag"]))

    def test_random_e6_split_reproducible_and_flagged(self) -> None:
        bundle = _make_synthetic_bundle()
        cfg = SplitConfig(strategy="random_user_e6", is_diagnostic_e6=True, seed=99)
        s1 = split_dataset(bundle, cfg)
        s2 = split_dataset(bundle, cfg)
        self.assertTrue(s1.is_diagnostic_e6)
        pd.testing.assert_frame_equal(s1.train, s2.train)
        pd.testing.assert_frame_equal(s1.val, s2.val)
        pd.testing.assert_frame_equal(s1.test, s2.test)

    def test_features_and_models_invariant_to_val_test_mutation(self) -> None:
        b1 = _make_synthetic_bundle(future_tag_text="future_token_alpha")
        b2 = _make_synthetic_bundle(future_tag_text="future_token_beta")
        s1 = split_dataset(b1, SplitConfig())
        s2 = split_dataset(b2, SplitConfig())

        # Flip all val/test ratings in s2 to opposite extremes
        s2.val = s2.val.assign(rating=1.0)
        s2.test = s2.test.assign(rating=5.0)

        tf1 = TfidfContentBuilder(min_df=1).fit_transform(s1)
        tf2 = TfidfContentBuilder(min_df=1).fit_transform(s2)
        self.assertEqual(tf1.feature_names, tf2.feature_names)
        np.testing.assert_allclose(tf1.matrix.toarray(), tf2.matrix.toarray())

        llr1 = LogLikelihoodFeatureBuilder(top_k_tokens=50, min_df=1).fit_transform(s1)
        llr2 = LogLikelihoodFeatureBuilder(top_k_tokens=50, min_df=1).fit_transform(s2)
        self.assertEqual(llr1.feature_names, llr2.feature_names)
        np.testing.assert_allclose(llr1.matrix.toarray(), llr2.matrix.toarray())

        g1 = GenomeFeatureBuilder(center=True, zscore=True).fit_transform(s1)
        g2 = GenomeFeatureBuilder(center=True, zscore=True).fit_transform(s2)
        np.testing.assert_array_equal(g1.has_content_mask, g2.has_content_mask)
        np.testing.assert_allclose(g1.matrix, g2.matrix)
        self.assertEqual(int(g1.has_content_mask.sum()), 18)

        pop1 = PopularityScorer().fit(s1)
        pop2 = PopularityScorer().fit(s2)
        np.testing.assert_allclose(pop1.score_all(0), pop2.score_all(0))

        knn1 = ItemKNNBaseline(k_neighbors=10, shrinkage=5.0).fit(s1)
        knn2 = ItemKNNBaseline(k_neighbors=10, shrinkage=5.0).fit(s2)
        np.testing.assert_allclose(knn1.score_all(0), knn2.score_all(0))


if __name__ == "__main__":
    unittest.main()
