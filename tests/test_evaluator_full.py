"""Hand-worked metric tests, slice checks, batching, sampling labels, and per-user export."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import EvalConfig
from recsys.data.schema import SplitBundle
from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    mean_novelty,
)
from recsys.eval.protocol import FullCatalogEvaluator, sample_eval_users, user_activity_slice
from recsys.eval.ranking import (
    arhr_at_k,
    evaluate_rating_predictions,
    f1_at_k,
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.features.content import ContentFeatures
from recsys.models.base import BaseScorer


class _FixedScorer(BaseScorer):
    name = "fixed_dummy"

    def __init__(self, scores_by_user: dict[int, np.ndarray]) -> None:
        self._scores = scores_by_user

    def fit(self, split: SplitBundle) -> _FixedScorer:
        del split
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        return self._scores[user_idx]


class TestEvaluatorFull(unittest.TestCase):
    def test_hand_worked_ranking_metrics_including_f1_and_arhr(self) -> None:
        # Recommended top-5: [10, 2, 30, 4, 5], Relevant: {2, 4, 99}
        # Hits at 1-indexed ranks: 2 (item 2) and 4 (item 4). Item 99 missed.
        recs = [10, 2, 30, 4, 5]
        rel = {2, 4, 99}

        expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
        expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
        self.assertAlmostEqual(ndcg_at_k(recs, rel, 5), expected_dcg / expected_idcg, places=9)
        self.assertAlmostEqual(precision_at_k(recs, rel, 5), 2.0 / 5.0, places=9)
        self.assertAlmostEqual(recall_at_k(recs, rel, 5), 2.0 / 3.0, places=9)
        self.assertAlmostEqual(f1_at_k(recs, rel, 5), 2.0 * (0.4 * (2 / 3)) / (0.4 + 2 / 3), places=9)
        self.assertEqual(hit_rate_at_k(recs, rel, 5), 1.0)
        self.assertEqual(hit_rate_at_k(recs, rel, 1), 0.0)
        # MRR counts FIRST hit only (rank 2 -> 0.5)
        self.assertAlmostEqual(mrr_at_k(recs, rel, 5), 0.5, places=9)
        # ARHR sums ALL hit reciprocal ranks (1/2 + 1/4 = 0.75)
        self.assertAlmostEqual(arhr_at_k(recs, rel, 5), 0.75, places=9)
        # AP@5: (1/2 + 2/4) / min(3, 5) = 1.0 / 3.0
        self.assertAlmostEqual(map_at_k(recs, rel, 5), 1.0 / 3.0, places=9)

    def test_hand_worked_beyond_accuracy_and_rating_metrics(self) -> None:
        # Coverage: 3 distinct items out of 6 = 0.5
        self.assertAlmostEqual(catalog_coverage([[0, 1], [1, 2]], 6), 0.5, places=9)
        # Gini on completely equal counts [1, 1, 1, 1] == 0.0
        self.assertAlmostEqual(gini_index([[0, 1], [2, 3]], 4), 0.0, places=9)
        # Gini on [0, 0, 0, 4]: ((2*4 - 4 - 1)*4)/(4*4) = 12/16 = 0.75
        self.assertAlmostEqual(gini_index([[3, 3], [3, 3]], 4), 0.75, places=9)
        # Novelty: item 0 count=3 in total=3 -> p = 3 / 4 -> -log2(0.75)
        self.assertAlmostEqual(mean_novelty([[0]], np.array([3.0, 0.0]), 3), -math.log2(3.0 / 4.0), places=9)
        # ILD: two orthogonal unit vectors -> 1.0; two identical -> 0.0
        eye = ContentFeatures(
            kind="id",
            matrix=sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            feature_names=("f0", "f1"),
            has_content_mask=np.ones(3, dtype=bool),
        )
        self.assertAlmostEqual(intra_list_diversity([0, 1], eye), 1.0, places=9)
        self.assertAlmostEqual(intra_list_diversity([0, 2], eye), 0.0, places=9)

        # Rating-only error metrics: errors [1, -1, 0] -> MAE = 2/3, RMSE = sqrt(2/3)
        rm = evaluate_rating_predictions([3.0, 5.0, 4.0], [4.0, 4.0, 4.0])
        self.assertAlmostEqual(rm["mae"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(rm["rmse"], math.sqrt(2.0 / 3.0), places=9)

    def test_full_catalog_masking_slices_no_relevant_and_export(self) -> None:
        # 3 users, 6 items (item 5 has ZERO train ratings -> cold item!)
        # User 0: 1 train interaction (lt_20), relevant test items: {3 (warm), 5 (cold)}
        # User 1: 25 train interactions (20_to_50), NO relevant test items -> MUST be skipped & counted!
        # User 2: 51 train rows (gt_50), relevant test item: {4 (warm)}
        train_rows = [(0, 0, 5.0, 1)]
        train_rows += [(1, i % 5, 4.0, 1 + i) for i in range(25)]
        train_rows += [(2, i % 4, 4.0, 1 + i) for i in range(51)]
        val_rows = [(0, 1, 4.0, 100)]  # item 1 MUST be masked on test!
        test_rows = [
            (0, 3, 5.0, 200),  # warm relevant
            (0, 5, 4.0, 201),  # cold relevant
            (1, 2, 2.0, 202),  # non-relevant only -> user 1 skipped!
            (2, 4, 4.5, 203),  # warm relevant
        ]
        cols = ["user_idx", "item_idx", "rating", "timestamp"]
        tr_df = pd.DataFrame(train_rows, columns=cols)
        va_df = pd.DataFrame(val_rows, columns=cols)
        te_df = pd.DataFrame(test_rows, columns=cols)
        items_df = pd.DataFrame({
            "item_id": list(range(6)),
            "item_idx": list(range(6)),
            "title": [f"M{i}" for i in range(6)],
            "genres": ["Drama"] * 6,
            "year": pd.array([2000] * 6, dtype="Int32"),
        })
        split = SplitBundle(
            name="eval-unit",
            strategy="chronological_user",
            is_diagnostic_e6=False,
            train=tr_df,
            val=va_df,
            test=te_df,
            items=items_df,
            n_users=3,
            n_items=6,
            relevant_threshold=4.0,
            user_train_cutoff={0: 1, 1: 25, 2: 51},
        )

        # User 0 highest score is item 1 (val item -> MUST be masked!), then 5 (cold), then 3 (warm)
        scorer = _FixedScorer({
            0: np.array([10.0, 9.0, 1.0, 7.0, 0.5, 8.0], dtype=np.float32),
            1: np.zeros(6, dtype=np.float32),
            2: np.array([0.0, 0.0, 0.0, 0.0, 9.0, 0.0], dtype=np.float32),
        })
        ev = FullCatalogEvaluator(
            EvalConfig(ks=(10, 20), relevant_threshold=4.0, mask_val_in_test=True),
            batch_size=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            pu_path = Path(tmp) / "per_user.parquet"
            sum_path = Path(tmp) / "summary.json"
            report = ev.evaluate(scorer, split, part="test", save_per_user_path=pu_path, save_summary_path=sum_path)

            self.assertEqual(report.n_users_total_in_part, 3)
            self.assertEqual(report.n_users_evaluated, 2)
            self.assertEqual(report.n_users_skipped_no_relevant, 1)
            self.assertAlmostEqual(report.pct_users_skipped_no_relevant, 33.333, places=2)
            self.assertFalse(report.is_sampled_users)
            self.assertIn("recall@20", report.metrics)
            self.assertIn("f1@10", report.metrics)
            self.assertIn("arhr@10", report.metrics)
            # Item 0 (train) and item 1 (val) masked for user 0 -> both item 5 & 3 hit at ranks 1 and 2!
            self.assertEqual(report.metrics["ndcg@10"], 1.0)
            self.assertEqual(report.metrics["recall@10"], 1.0)
            # Slices populated
            self.assertEqual(report.slices["user_activity"]["lt_20"]["n_users"], 1)
            self.assertEqual(report.slices["user_activity"]["20_to_50"]["n_users"], 0)
            self.assertEqual(report.slices["user_activity"]["gt_50"]["n_users"], 1)
            self.assertEqual(report.slices["item_warmth"]["cold"]["n_users_with_targets"], 1)
            self.assertEqual(report.slices["item_warmth"]["warm"]["n_users_with_targets"], 2)
            # Per-user parquet exported cleanly
            pu_df = pq.read_table(pu_path).to_pandas()
            self.assertEqual(len(pu_df), 2)
            self.assertIn("arhr@10", pu_df.columns)
            self.assertTrue(sum_path.exists())

    def test_sample_users_label_and_activity_bins(self) -> None:
        self.assertEqual(user_activity_slice(19), "lt_20")
        self.assertEqual(user_activity_slice(20), "20_to_50")
        self.assertEqual(user_activity_slice(50), "20_to_50")
        self.assertEqual(user_activity_slice(51), "gt_50")

        u1, flag1 = sample_eval_users(list(range(100)), sample_n=10, seed=42)
        u2, flag2 = sample_eval_users(list(range(100)), sample_n=10, seed=42)
        self.assertTrue(flag1 and flag2)
        self.assertEqual(u1, u2)
        self.assertEqual(len(u1), 10)

        u_all, flag_all = sample_eval_users(list(range(10)), sample_n=100, seed=42)
        self.assertFalse(flag_all)
        self.assertEqual(len(u_all), 10)


if __name__ == "__main__":
    unittest.main()
