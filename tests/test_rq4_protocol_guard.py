"""Tests for RQ4 split-protocol guards and final-refit (train+val only, zero test leakage)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import load_config
from recsys.data.schema import SplitBundle
from recsys.data.split_protocols import global_time_split, random_80_10_10_split


def _make_inter_df() -> pd.DataFrame:
    rows = []
    base = 1_000_000_000
    for u in range(5):
        for k in range(10):
            rows.append({"user_idx": u, "item_idx": k, "rating": 4.0 if k % 2 == 0 else 2.0, "timestamp": base + k * 86_400 * 100})
    return pd.DataFrame(rows)


class TestRQ4ProtocolGuard(unittest.TestCase):
    def test_both_ml1m_and_ml20m_configs_load_cleanly(self) -> None:
        c1 = load_config(ROOT / "configs/ml1m.yaml")
        c2 = load_config(ROOT / "configs/ml20m.yaml")
        self.assertEqual(c1.dataset.name, "ml-1m")
        self.assertEqual(c2.dataset.name, "ml-20m")
        self.assertTrue(bool(c1.split.global_t1) and bool(c1.split.global_t2))
        self.assertTrue(bool(c2.split.global_t1) and bool(c2.split.global_t2))

    def test_random_e6_is_flagged_diagnostic_and_global_time_strict(self) -> None:
        df = _make_inter_df()
        _, r_res = random_80_10_10_split(df, seed=42)
        self.assertTrue(r_res.is_diagnostic_e6)
        self.assertEqual(int(r_res.train_mask.sum() + r_res.val_mask.sum() + r_res.test_mask.sum()), len(df))

        ord_g, g_res = global_time_split(df, t1_utc="2002-05-01T00:00:00Z", t2_utc="2003-03-01T00:00:00Z")
        tr_max = int(ord_g.loc[g_res.train_mask, "timestamp"].max())
        va_min = int(ord_g.loc[g_res.val_mask, "timestamp"].min())
        va_max = int(ord_g.loc[g_res.val_mask, "timestamp"].max())
        te_min = int(ord_g.loc[g_res.test_mask, "timestamp"].min())
        self.assertLess(tr_max, va_min)
        self.assertLess(va_max, te_min)

    def test_final_refit_contains_train_plus_val_and_zero_test(self) -> None:
        df = _make_inter_df()
        ord_g, g_res = global_time_split(df, t1_utc="2002-05-01T00:00:00Z", t2_utc="2003-03-01T00:00:00Z")
        tr = ord_g.loc[g_res.train_mask]
        va = ord_g.loc[g_res.val_mask]
        te = ord_g.loc[g_res.test_mask]
        refit_tr = pd.concat([tr, va], ignore_index=True)
        self.assertEqual(len(refit_tr), len(tr) + len(va))
        self.assertLess(int(refit_tr["timestamp"].max()), int(te["timestamp"].min()))


if __name__ == "__main__":
    unittest.main()
