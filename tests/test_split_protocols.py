"""Pytest suite for all 5 split protocols, invariants, leakage, and hash stability."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.data.split_protocols import (
    cold_user_split,
    compute_cold_item_stats,
    compute_split_counts,
    generate_all_split_manifests,
    global_time_split,
    hash_split_part,
    primary_chronological_user_split,
    random_80_10_10_split,
)
from recsys.models.baselines import ItemKNNBaseline, PopularityScorer


def _make_df() -> tuple[pd.DataFrame, int]:
    """Synthetic fixture with short histories, timestamp ties, and cold items."""
    rows = []
    # Users 0..4 have 25 ratings each; user 5 has 2; user 6 has 1; items 28 & 29 are cold/unseen in train
    base = 1_200_000_000
    for u in range(5):
        for t in range(25):
            # Intentional timestamp tie every 5 steps to verify deterministic item_idx tie-breaking
            ts = base + (t // 2) * 86_400 + u * 100
            item = (u * 5 + t) % 28
            rating = 4.5 if (u + t) % 2 == 0 else 2.0
            rows.append((u, item, rating, ts))
    # Put item 28 strictly in user 0's latest timestamp (cold item in test!)
    rows.append((0, 28, 5.0, base + 40 * 86_400))
    # Short histories
    rows.append((5, 1, 4.0, base + 10))
    rows.append((5, 2, 3.0, base + 20))
    rows.append((6, 3, 5.0, base + 30))

    df = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"])
    return df, 30  # item 29 unrated everywhere, item 28 test-only


class TestSplitProtocols(unittest.TestCase):
    def test_short_history_rounding_policy(self) -> None:
        self.assertEqual(compute_split_counts(1, 0.70, 0.10), (1, 0, 0))
        self.assertEqual(compute_split_counts(2, 0.70, 0.10), (1, 0, 1))
        self.assertEqual(compute_split_counts(3, 0.70, 0.10), (1, 1, 1))
        self.assertEqual(compute_split_counts(4, 0.70, 0.10), (2, 1, 1))
        self.assertEqual(compute_split_counts(20, 0.70, 0.10), (14, 2, 4))

    def test_primary_no_overlap_time_order_and_tie_break(self) -> None:
        df, n_items = _make_df()
        ordered, res = primary_chronological_user_split(df)

        # Disjoint & exhaustive partition
        self.assertTrue(np.all((res.train_mask.astype(int) + res.val_mask.astype(int) + res.test_mask.astype(int)) == 1))
        tr = ordered.loc[res.train_mask]
        va = ordered.loc[res.val_mask]
        te = ordered.loc[res.test_mask]

        # Per-user chronological order (max train <= min val <= max val <= min test)
        for u in range(5):
            utr = tr[tr["user_idx"] == u]
            uva = va[va["user_idx"] == u]
            ute = te[te["user_idx"] == u]
            self.assertLessEqual(int(utr["timestamp"].max()), int(uva["timestamp"].min()))
            self.assertLessEqual(int(uva["timestamp"].max()), int(ute["timestamp"].min()))
            # Zero item overlap across splits per user
            s_tr = set(utr["item_idx"])
            s_va = set(uva["item_idx"])
            s_te = set(ute["item_idx"])
            self.assertTrue(s_tr.isdisjoint(s_va))
            self.assertTrue(s_tr.isdisjoint(s_te))
            self.assertTrue(s_va.isdisjoint(s_te))

        # Cold items reported separately: item 28 (test only) and item 29 (never rated)
        cold = compute_cold_item_stats(ordered, res.train_mask, res.val_mask, res.test_mask, n_items)
        self.assertGreaterEqual(cold.n_cold_items, 2)
        self.assertGreaterEqual(cold.test_rows_on_cold_items, 1)

        # Stable hash across shuffled input row order!
        shuffled = df.sample(frac=1.0, random_state=777).reset_index(drop=True)
        ord2, res2 = primary_chronological_user_split(shuffled)
        self.assertEqual(hash_split_part(tr), hash_split_part(ord2.loc[res2.train_mask]))
        self.assertEqual(hash_split_part(va), hash_split_part(ord2.loc[res2.val_mask]))
        self.assertEqual(hash_split_part(te), hash_split_part(ord2.loc[res2.test_mask]))

    def test_global_time_boundaries(self) -> None:
        df, _ = _make_df()
        t1 = "2008-01-15T00:00:00Z"
        t2 = "2008-01-20T00:00:00Z"
        ordered, res = global_time_split(df, t1_utc=t1, t2_utc=t2)
        t1_s = res.params["t1_unix"]
        t2_s = res.params["t2_unix"]

        self.assertTrue(np.all(ordered.loc[res.train_mask, "timestamp"] < t1_s))
        self.assertTrue(np.all(ordered.loc[res.val_mask, "timestamp"] >= t1_s))
        self.assertTrue(np.all(ordered.loc[res.val_mask, "timestamp"] < t2_s))
        self.assertTrue(np.all(ordered.loc[res.test_mask, "timestamp"] >= t2_s))
        self.assertTrue(np.all((res.train_mask.astype(int) + res.val_mask.astype(int) + res.test_mask.astype(int)) == 1))

    def test_random_80_10_10_five_seeds_and_e6_guard(self) -> None:
        df, _ = _make_df()
        with self.assertRaises(ValueError):
            random_80_10_10_split(df, seed=42, is_diagnostic_e6=False)

        hashes = set()
        for seed in (42, 43, 44, 45, 46):
            ordered, res = random_80_10_10_split(df, seed=seed, is_diagnostic_e6=True)
            self.assertTrue(res.is_diagnostic_e6)
            self.assertTrue(np.all((res.train_mask.astype(int) + res.val_mask.astype(int) + res.test_mask.astype(int)) == 1))
            hashes.add(hash_split_part(ordered.loc[res.train_mask]))
            # Reproducible with same seed
            ord_again, res_again = random_80_10_10_split(df, seed=seed, is_diagnostic_e6=True)
            self.assertEqual(hash_split_part(ordered.loc[res.train_mask]), hash_split_part(ord_again.loc[res_again.train_mask]))
        self.assertEqual(len(hashes), 5)

    def test_cold_user_expose_k_5_10_20(self) -> None:
        df, _ = _make_df()
        for k in (5, 10, 20):
            ordered, res = cold_user_split(df, expose_k=k)
            tr = ordered.loc[res.train_mask]
            te = ordered.loc[res.test_mask]
            for u in range(5):
                self.assertEqual(int((tr["user_idx"] == u).sum()), k)
                self.assertEqual(int((te["user_idx"] == u).sum()), 25 - k + (1 if u == 0 else 0))
                self.assertLessEqual(
                    int(tr.loc[tr["user_idx"] == u, "timestamp"].max()),
                    int(te.loc[te["user_idx"] == u, "timestamp"].min()),
                )

    def test_no_val_or_test_rows_in_fitted_statistics(self) -> None:
        df, n_items = _make_df()
        ordered, res = primary_chronological_user_split(df)
        items_df = pd.DataFrame({
            "item_id": list(range(n_items)),
            "item_idx": list(range(n_items)),
            "title": [f"M{i}" for i in range(n_items)],
            "genres": ["Drama"] * n_items,
            "year": pd.array([2000] * n_items, dtype="Int32"),
        })

        def _bundle(val_rating: float, test_rating: float) -> SplitBundle:
            tr = ordered.loc[res.train_mask].copy()
            va = ordered.loc[res.val_mask].assign(rating=val_rating)
            te = ordered.loc[res.test_mask].assign(rating=test_rating)
            return SplitBundle(
                name="leak-check",
                strategy=res.protocol,
                is_diagnostic_e6=False,
                train=tr,
                val=va,
                test=te,
                items=items_df,
                n_users=7,
                n_items=n_items,
                relevant_threshold=4.0,
                user_train_cutoff=tr.groupby("user_idx")["timestamp"].max().astype(int).to_dict(),
            )

        b1 = _bundle(1.0, 1.0)
        b2 = _bundle(5.0, 5.0)
        np.testing.assert_allclose(PopularityScorer().fit(b1).score_all(0), PopularityScorer().fit(b2).score_all(0))
        np.testing.assert_allclose(ItemKNNBaseline(k_neighbors=5).fit(b1).score_all(0), ItemKNNBaseline(k_neighbors=5).fit(b2).score_all(0))

    def test_generate_all_manifests_stable_across_runs(self) -> None:
        df, n_items = _make_df()
        with tempfile.TemporaryDirectory() as tmp:
            m1 = generate_all_split_manifests(
                "tiny", df, n_items,
                global_t1="2008-01-15T00:00:00Z",
                global_t2="2008-01-20T00:00:00Z",
                manifest_dir=Path(tmp) / "run1",
            )
            m2 = generate_all_split_manifests(
                "tiny", df, n_items,
                global_t1="2008-01-15T00:00:00Z",
                global_t2="2008-01-20T00:00:00Z",
                manifest_dir=Path(tmp) / "run2",
            )
            # 1 primary + 1 global + 5 random E6 + 3 cold-user = 10 manifests
            self.assertEqual(len(m1), 10)
            self.assertEqual(json.dumps(m1, sort_keys=True), json.dumps(m2, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
