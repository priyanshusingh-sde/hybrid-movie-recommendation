"""Tests for E10 PyTorch MLP ranker (scaler guard, listwise/BPR losses, latest-5 .pt checkpoint & resume)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.fusion.lgbm_ranker import split_users_for_inner_val
from recsys.fusion.mlp_ranker import MetaFeatureScaler, PyTorchMLPRanker


def _make_df(n_users: int = 24, items_per_user: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ru, ri, rs1, rs2, ry = [], [], [], [], []
    for u in range(n_users):
        for it in range(items_per_user):
            y = 1 if it < 2 else 0
            s1 = (2.0 if y == 1 else -0.2) + float(rng.normal(0.0, 0.4))
            s2 = np.nan if (it % 5 == 0) else (0.7 if y == 1 else -0.3) + float(rng.normal(0.0, 0.4))
            ru.append(u); ri.append(it); rs1.append(s1); rs2.append(s2); ry.append(y)
    return pd.DataFrame({
        "user_idx": np.array(ru, dtype=np.int32),
        "item_idx": np.array(ri, dtype=np.int32),
        "norm_score_ease": np.array(rs1, dtype=np.float32),
        "norm_score_tags": np.array(rs2, dtype=np.float32),
        "missing_tags": np.isnan(np.array(rs2)).astype(np.int8),
        "u_history_len": np.full(len(ru), 20.0, dtype=np.float32),
        "label_bin": np.array(ry, dtype=np.int8),
    })


class TestE10MLPRanker(unittest.TestCase):
    def test_scaler_blocks_test_and_imputes_nan_with_train_median(self) -> None:
        df = _make_df()
        cols = ["norm_score_ease", "norm_score_tags"]
        with self.assertRaises(ValueError):
            MetaFeatureScaler(cols).fit(df, part_label="test")
        sc = MetaFeatureScaler(cols).fit(df, part_label="inner_train")
        z = sc.transform(df)
        self.assertEqual(z.shape, (len(df), 2))
        self.assertTrue(np.all(np.isfinite(z)))

    def test_listwise_and_bpr_plus_latest5_pt_checkpoint_resume(self) -> None:
        df = _make_df()
        tr, va, _, _ = split_users_for_inner_val(df, val_frac=0.25, seed=42)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "mlp_lw"
            m_lw = PyTorchMLPRanker(
                hidden_sizes=(64, 32), dropout=0.2, learning_rate=0.005,
                loss_mode="listwise", max_epochs=7, patience=10, users_per_batch=8, seed=42,
            ).fit(tr, va, checkpoint_dir=ckpt_dir, keep_last_epochs=5)

            # Verify strictly 5 latest .pt epoch checkpoints retained!
            cm = CheckpointManager(ckpt_dir, keep_last=5, fmt="pt")
            self.assertEqual(cm.saved_epochs(), [3, 4, 5, 6, 7])
            self.assertTrue((ckpt_dir / "best.pt").exists())

            preds = m_lw.predict(va)
            self.assertEqual(preds.shape, (len(va),))
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertGreater(m_lw.best_inner_ndcg10_, 0.5)

            # Save + reload roundtrip
            out_pt = Path(tmp) / "final.pt"
            m_lw.save(out_pt)
            m_loaded = PyTorchMLPRanker.load(out_pt)
            np.testing.assert_allclose(m_loaded.predict(va), preds, atol=1e-6)

            # BPR loss variant
            m_bpr = PyTorchMLPRanker(
                hidden_sizes=(128, 64), dropout=0.1, learning_rate=0.003,
                loss_mode="bpr", max_epochs=5, patience=10, users_per_batch=8, seed=42,
            ).fit(tr, va)
            self.assertTrue(np.all(np.isfinite(m_bpr.predict(va))))
            self.assertGreater(m_bpr.best_inner_ndcg10_, 0.5)


if __name__ == "__main__":
    unittest.main()
