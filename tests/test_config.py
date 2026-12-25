"""Tests for TOML configuration loading and rule guards (Rules 3 & 5)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import EvalConfig, SplitConfig, load_config


class TestConfig(unittest.TestCase):
    def test_all_dataset_configs_load_cleanly(self) -> None:
        for name in ("ml100k.yaml", "ml1m.yaml", "ml20m.yaml"):
            cfg = load_config(ROOT / "configs" / name)
            self.assertEqual(cfg.split.strategy, "chronological_user")
            self.assertFalse(cfg.split.is_diagnostic_e6)
            self.assertAlmostEqual(
                cfg.split.train_ratio + cfg.split.val_ratio + cfg.split.test_ratio,
                1.0,
                places=6,
            )
            self.assertEqual(cfg.eval.relevant_threshold, 4.0)
            self.assertEqual(cfg.eval.primary_metric, "ndcg@10")

    def test_rejects_rmse_primary_metric(self) -> None:
        with self.assertRaises(ValueError):
            EvalConfig(primary_metric="rmse")

    def test_rejects_random_split_without_e6_flag(self) -> None:
        with self.assertRaises(ValueError):
            SplitConfig(strategy="random_user_e6", is_diagnostic_e6=False)

    def test_rejects_bad_split_ratios(self) -> None:
        with self.assertRaises(ValueError):
            SplitConfig(train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)


if __name__ == "__main__":
    unittest.main()
