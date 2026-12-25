"""Tests for logger, seed helper, YAML error handling, and backend health."""

from __future__ import annotations

import logging
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from recsys.config import load_config
from recsys.logger import get_logger
from recsys.seed import set_seed


class TestUtils(unittest.TestCase):
    def test_logger_no_duplicate_handlers(self) -> None:
        log1 = get_logger("recsys.test_dup", level="DEBUG")
        log2 = get_logger("recsys.test_dup", level="INFO")
        self.assertIs(log1, log2)
        self.assertEqual(len(log1.handlers), 1)
        self.assertEqual(log1.level, logging.INFO)

    def test_set_seed_is_deterministic(self) -> None:
        rng1 = set_seed(123)
        a_py, a_np, a_rng = random.random(), float(np.random.rand()), float(rng1.random())

        rng2 = set_seed(123)
        b_py, b_np, b_rng = random.random(), float(np.random.rand()), float(rng2.random())

        self.assertEqual(a_py, b_py)
        self.assertEqual(a_np, b_np)
        self.assertEqual(a_rng, b_rng)

    def test_invalid_yaml_config_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text("foo: bar\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad)

    def test_backend_health_endpoint(self) -> None:
        from app.backend.main import health

        self.assertEqual(health()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
