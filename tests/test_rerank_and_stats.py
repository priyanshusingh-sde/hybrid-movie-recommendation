"""Tests for MMR, Steck genre calibration, Wilcoxon, bootstrap 95% CIs, and Holm correction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.eval.stats import holm_bonferroni, paired_wilcoxon_and_bootstrap
from recsys.fusion.rerank import (
    build_user_train_genre_dist,
    calibrated_rerank_single,
    mean_genre_kl_divergence,
    mmr_rerank_single,
)


class TestRerankAndStats(unittest.TestCase):
    def test_mmr_increases_diversity_and_lambda1_matches_relevance(self) -> None:
        # Items 0, 1, 2 are identical Action; item 3 is Comedy
        vecs = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        items = np.array([0, 1, 2, 3], dtype=np.int32)
        scores = np.array([1.0, 0.99, 0.98, 0.90], dtype=np.float32)

        pure = mmr_rerank_single(items, scores, vecs, k=2, lam=1.0)
        self.assertEqual(pure, [0, 1])  # pure relevance picks two identical Action items

        diverse = mmr_rerank_single(items, scores, vecs, k=2, lam=0.5)
        self.assertEqual(diverse, [0, 3])  # MMR promotes orthogonal Comedy item 3!

    def test_genre_calibration_reduces_kl(self) -> None:
        # 2 genres: Action (col 0), Comedy (col 1)
        g_mat = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.int8)
        u_dist = build_user_train_genre_dist(
            user_idxs=np.array([0, 0], dtype=np.int32),
            item_idxs=np.array([0, 3], dtype=np.int32),
            ratings=np.array([5.0, 5.0], dtype=np.float32),
            item_genre_multihot=g_mat,
            n_users=1,
        )
        np.testing.assert_allclose(u_dist[0], [0.5, 0.5], atol=1e-6)

        items = np.array([0, 1, 2, 3], dtype=np.int32)
        scores = np.array([1.0, 0.95, 0.90, 0.85], dtype=np.float32)
        raw = calibrated_rerank_single(items, scores, g_mat, u_dist[0], k=2, beta=0.0)
        cal = calibrated_rerank_single(items, scores, g_mat, u_dist[0], k=2, beta=0.7)
        self.assertEqual(raw, [0, 1])
        self.assertEqual(cal, [0, 3])

        kl_raw = mean_genre_kl_divergence([raw], [0], g_mat, u_dist)
        kl_cal = mean_genre_kl_divergence([cal], [0], g_mat, u_dist)
        self.assertLess(kl_cal, kl_raw)

    def test_holm_bonferroni_and_paired_bootstrap(self) -> None:
        # Hand-worked Holm example: p = [0.01, 0.04, 0.03, 0.005]
        # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone max: [0.02, 0.03, 0.06, 0.06]
        adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-9)

        rng = np.random.default_rng(0)
        b = rng.normal(0.10, 0.05, size=200)
        a = b + 0.05 + rng.normal(0.0, 0.01, size=200)
        res = paired_wilcoxon_and_bootstrap(a, b, n_bootstrap=500, seed=42)
        self.assertGreater(res["ci_95_low"], 0.04)
        self.assertLess(res["ci_95_high"], 0.06)
        self.assertLess(res["p_raw"], 1e-10)


if __name__ == "__main__":
    unittest.main()
