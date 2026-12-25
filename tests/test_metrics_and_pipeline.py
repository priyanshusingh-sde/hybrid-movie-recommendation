"""Tests for ranking metrics, RQ5 beyond-accuracy metrics, and Stage 1 pipeline."""

from __future__ import annotations

import math
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import EvalConfig, SplitConfig
from recsys.data.splits import split_dataset
from recsys.features.content import ContentFeatures, GenreFeatureBuilder, TfidfContentBuilder
from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    long_tail_share,
    mean_novelty,
)
from recsys.eval.protocol import FullCatalogEvaluator
from recsys.eval.ranking import (
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.models.baselines import ContentCosineScorer, ItemKNNBaseline, PopularityScorer
from recsys.models.candidates import CandidateGenerator
from test_splits_and_leakage import _make_synthetic_bundle


class TestMetricsAndPipeline(unittest.TestCase):
    def test_ranking_metrics_hand_computed(self) -> None:
        recs = [5, 1, 3, 2, 4]
        rel = {1, 2}
        # Hits at 1-indexed ranks 2 and 4
        expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
        expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(recs, rel, 5), expected_dcg / expected_idcg, places=8)
        self.assertAlmostEqual(recall_at_k(recs, rel, 3), 0.5, places=8)
        self.assertAlmostEqual(precision_at_k(recs, rel, 4), 0.5, places=8)
        self.assertEqual(hit_rate_at_k(recs, rel, 1), 0.0)
        self.assertEqual(hit_rate_at_k(recs, rel, 2), 1.0)
        self.assertAlmostEqual(mrr_at_k(recs, rel, 5), 0.5, places=8)
        # AP@5: (1/2 + 2/4) / 2 = 0.5
        self.assertAlmostEqual(map_at_k(recs, rel, 5), 0.5, places=8)

    def test_beyond_accuracy_metrics(self) -> None:
        recs = [[0, 1], [1, 2]]
        self.assertAlmostEqual(catalog_coverage(recs, 4), 0.75, places=8)
        self.assertGreater(gini_index([[0, 0], [0, 0]], 10), gini_index([[0, 1], [2, 3]], 10))
        counts = np.array([100, 10, 1, 1], dtype=np.float64)
        self.assertGreater(mean_novelty([[2, 3]], counts, 112), mean_novelty([[0, 1]], counts, 112))
        self.assertAlmostEqual(long_tail_share([[0, 2]], counts, head_fraction=0.25), 0.5, places=8)

        eye = ContentFeatures(
            kind="test",
            matrix=sparse.eye(3, format="csr", dtype=np.float32),
            feature_names=("a", "b", "c"),
            has_content_mask=np.ones(3, dtype=bool),
        )
        # Orthogonal items -> ILD = 1.0
        self.assertAlmostEqual(intra_list_diversity([0, 1, 2], eye), 1.0, places=6)

    def test_end_to_end_stage1_and_candidate_generation(self) -> None:
        bundle = _make_synthetic_bundle()
        split = split_dataset(bundle, SplitConfig())

        genres = GenreFeatureBuilder().fit_transform(split)
        tfidf = TfidfContentBuilder(min_df=1).fit_transform(split)

        pop = PopularityScorer().fit(split)
        knn = ItemKNNBaseline(k_neighbors=10, shrinkage=5.0).fit(split)
        cbf = ContentCosineScorer(tfidf).fit(split)

        evaluator = FullCatalogEvaluator(
            EvalConfig(ks=(5, 10), relevant_threshold=4.0),
            diversity_features=genres,
        )
        report = evaluator.evaluate(knn, split, part="val")
        self.assertEqual(report.split_strategy, "chronological_user")
        self.assertIn("ndcg@10", report.metrics)
        self.assertIn("ild@10", report.metrics)
        self.assertIn("coverage@10", report.metrics)
        self.assertIn("long_tail_share@10", report.metrics)

        # Rule 2 warning when evaluating test split more than once
        _ = evaluator.evaluate(knn, split, part="test")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = evaluator.evaluate(knn, split, part="test")
            self.assertTrue(any("Rule 2" in str(w.message) for w in caught))

        # Candidate generation never includes seen items and includes all scorer features
        seen = split.seen_items_by_user(include_val=False)[0]
        gen = CandidateGenerator([pop, knn, cbf], per_scorer_k=5, max_candidates=10)
        cand_df = gen.generate_for_user(0, exclude_items=seen)
        self.assertFalse(cand_df.empty)
        self.assertLessEqual(len(cand_df), 10)
        self.assertTrue(seen.isdisjoint(set(cand_df["item_idx"].tolist())))
        for col in ("score_popularity", "score_item_knn", "score_content_tfidf"):
            self.assertIn(col, cand_df.columns)


if __name__ == "__main__":
    unittest.main()
