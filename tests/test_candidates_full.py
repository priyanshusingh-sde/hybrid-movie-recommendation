"""Tests for Stage 1 -> Stage 2 CandidateGenerator (union, popular share, ranks, missing flags, no injection)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.models.base import BaseScorer
from recsys.models.candidates import CandidateGenerator


class _FixedScorer(BaseScorer):
    def __init__(self, name: str, scores: np.ndarray, *, allow_headline: bool = True) -> None:
        self.name = name
        self._scores = scores.astype(np.float32)
        self.ALLOW_IN_HEADLINE = allow_headline

    def fit(self, split):  # type: ignore[override]
        return self

    def score_all(self, user_idx: int) -> np.ndarray:
        return self._scores[user_idx].copy()

    def score_batch(self, user_idxs: np.ndarray) -> np.ndarray:
        return self._scores[np.asarray(user_idxs, dtype=np.int32)].copy()


class TestCandidateGeneratorFull(unittest.TestCase):
    def test_union_popular_share_ranks_missing_and_no_injection(self) -> None:
        # 1 user, 6 items (0..5); item 0 is already seen in train
        # Scorer A scores items 1,2,3 high, CANNOT score items 4,5 (masked out!)
        # Scorer B scores items 3,4 high (item 5 is NaN!)
        # Popular share adds item 5 (even if A cannot score it!)
        sc_a = _FixedScorer("cf_a", np.array([[10.0, 5.0, 4.0, 3.0, 0.0, 0.0]]))
        sc_b = _FixedScorer("content_b", np.array([[9.0, 1.0, 2.0, 6.0, 5.0, np.nan]]))
        sc_pop = _FixedScorer("pop", np.array([[100.0, 1.0, 2.0, 3.0, 4.0, 50.0]]))

        masks = {
            "cf_a": np.array([True, True, True, True, False, False]),
            "content_b": np.array([True, True, True, True, True, True]),
            "pop": np.array([True, True, True, True, True, True]),
        }

        gen = CandidateGenerator(
            [sc_a, sc_b],
            per_scorer_k=2,
            max_candidates=None,
            popular_scorer=sc_pop,
            popular_k=1,
            scorable_masks=masks,
        )

        # User's relevant val item is 2 (NOT in top-2 of cf_a={1,2}? Wait: use item 4? Put rel={2, 10?} — use 2!)
        # Test NO INJECTION: make relevant set {2} with per_scorer_k=1 -> A takes {1}, B takes {3}, pop takes {5} -> item 2 MUST NOT be injected!
        gen_strict = CandidateGenerator(
            [sc_a, sc_b],
            per_scorer_k=1,
            max_candidates=None,
            popular_scorer=sc_pop,
            popular_k=1,
            scorable_masks=masks,
        )
        df_strict, st_strict = gen_strict.generate_batch(
            [0],
            seen_map={0: {0}},
            rel_map={0: {2}},
            part="val",
            inject_positives=False,
            recall_k=2,
        )
        # Union MUST be exactly {1 (from A), 3 (from B), 5 (from pop)} — NO item 0 (seen), NO item 2 (not injected!)
        self.assertEqual(set(df_strict["item_idx"].tolist()), {1, 3, 5})
        self.assertEqual(st_strict["union_recalls"], [0.0])  # item 2 not in pool!
        # But per-scorer recall@2: cf_a top-2 unseen is {1, 2} -> recall@2 = 1.0!
        self.assertEqual(st_strict["per_scorer_recalls"]["cf_a"], [1.0])
        self.assertEqual(st_strict["per_scorer_recalls"]["content_b"], [0.0])

        # Verify missing flags, NaN scores (never filled with 0!), and exact -1 ranks
        row_5 = df_strict.loc[df_strict["item_idx"] == 5].iloc[0]
        self.assertEqual(int(row_5["missing_cf_a"]), 1)
        self.assertTrue(pd.isna(row_5["score_cf_a"]))
        self.assertEqual(int(row_5["rank_cf_a"]), -1)
        self.assertEqual(int(row_5["missing_content_b"]), 1)
        self.assertTrue(pd.isna(row_5["score_content_b"]))
        self.assertEqual(int(row_5["rank_content_b"]), -1)
        self.assertEqual(int(row_5["missing_pop"]), 0)
        self.assertEqual(int(row_5["rank_pop"]), 1)
        self.assertEqual(int(row_5["from_popular"]), 1)

        # Verify valid rank for item 1 in cf_a (unseen top item -> rank 1!)
        row_1 = df_strict.loc[df_strict["item_idx"] == 1].iloc[0]
        self.assertEqual(int(row_1["rank_cf_a"]), 1)
        self.assertEqual(int(row_1["missing_cf_a"]), 0)

        # Larger pool test
        df_l, _ = gen.generate_batch([0], seen_map={0: {0}}, rel_map={0: {2, 3}}, part="test", inject_positives=False)
        self.assertNotIn(0, df_l["item_idx"].tolist())
        self.assertEqual(set(df_l["item_idx"].tolist()), {1, 2, 3, 4, 5})

    def test_blocks_positive_injection_on_eval_splits(self) -> None:
        sc = _FixedScorer("cf_a", np.array([[1.0, 2.0, 3.0]]))
        gen = CandidateGenerator([sc], per_scorer_k=2)
        for part in ("val", "test"):
            with self.assertRaises(ValueError):
                gen.generate_batch([0], seen_map={0: set()}, rel_map={0: {0}}, part=part, inject_positives=True)

    def test_blocks_leaky_ablation_scorer(self) -> None:
        leaky = _FixedScorer("genome_ablation_ONLY", np.array([[1.0, 2.0]]), allow_headline=False)
        with self.assertRaises(ValueError):
            CandidateGenerator([leaky], per_scorer_k=2)


if __name__ == "__main__":
    unittest.main()
