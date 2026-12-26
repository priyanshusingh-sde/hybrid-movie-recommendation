"""Tests for atomic checkpointing, latest-5 epoch retention, and stage resume."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager


class TestCheckpointManager(unittest.TestCase):
    def test_keeps_only_five_latest_epochs_and_preserves_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(Path(tmp) / "run_a", keep_last=5, fmt="joblib")
            for ep in range(1, 9):
                weights = np.array([float(ep), float(ep) * 2.0], dtype=np.float32)
                mgr.save_epoch(
                    ep,
                    {"weights": weights, "step": ep * 100},
                    metrics={"val_ndcg@10": 0.1 + 0.01 * ep},
                    is_best=(ep == 3),
                )

            self.assertEqual(mgr.saved_epochs(), [4, 5, 6, 7, 8])
            resumed = mgr.load_latest_epoch()
            self.assertIsNotNone(resumed)
            ep, state, metrics = resumed  # type: ignore[misc]
            self.assertEqual(ep, 8)
            self.assertEqual(state["step"], 800)
            np.testing.assert_allclose(state["weights"], [8.0, 16.0])
            self.assertAlmostEqual(metrics["val_ndcg@10"], 0.18, places=6)

            # Best checkpoint from epoch 3 is kept separately even after pruning epochs 1-3
            best = mgr.load_best()
            self.assertIsNotNone(best)
            b_ep, b_state, _ = best  # type: ignore[misc]
            self.assertEqual(b_ep, 3)
            self.assertEqual(b_state["step"], 300)

    def test_recovers_when_latest_pointer_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(Path(tmp) / "run_b", keep_last=5, fmt="joblib")
            for ep in range(1, 4):
                mgr.save_epoch(ep, {"ep": ep})
            mgr.latest_path.unlink()

            resumed = mgr.load_latest_epoch()
            self.assertIsNotNone(resumed)
            ep, state, _ = resumed  # type: ignore[misc]
            self.assertEqual(ep, 3)
            self.assertEqual(state["ep"], 3)

    def test_stage_resume_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "pipeline"
            mgr = CheckpointManager(cdir)
            self.assertFalse(mgr.is_stage_done("e8_genome"))
            mgr.save_stage("e8_genome", {"val_ndcg@10": 0.042, "path": "x.npy"})
            mgr2 = CheckpointManager(cdir)
            self.assertTrue(mgr2.is_stage_done("e8_genome"))
            self.assertEqual(mgr2.completed_stages(), ["e8_genome"])
            self.assertEqual(mgr2.load_stage("e8_genome")["path"], "x.npy")  # type: ignore[index]

    def test_pt_format_roundtrip_if_torch_available(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(Path(tmp) / "pt_run", keep_last=5, fmt="pt")
            for ep in range(1, 7):
                mgr.save_epoch(ep, {"tensor": torch.tensor([ep, ep + 1], dtype=torch.float32)})
            self.assertEqual(mgr.saved_epochs(), [2, 3, 4, 5, 6])
            ep, state, _ = mgr.load_latest_epoch()  # type: ignore[misc]
            self.assertEqual(ep, 6)
            self.assertEqual(state["tensor"].tolist(), [6.0, 7.0])


if __name__ == "__main__":
    unittest.main()
