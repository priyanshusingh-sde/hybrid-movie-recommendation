"""Unit, save/load, and Rule 1 leakage tests for all 6 CF models (E2/E3 + EASE)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.models.cf import (
    BPRMFScorer,
    BiasedMFSGD,
    EASEScorer,
    ImplicitALSScorer,
    ItemKNNAdjustedCosine,
    UserKNNPearson,
)


def _make_cf_split(*, val_rating: float = 1.0) -> SplitBundle:
    rng = np.random.default_rng(7)
    n_users, n_items = 20, 16
    tr_rows = []
    for u in range(n_users):
        # Two taste clusters so CF models learn genuine structure!
        fav = range(0, 8) if u < 10 else range(8, 16)
        dis = range(8, 16) if u < 10 else range(0, 8)
        for i in fav:
            if rng.random() < 0.75:
                tr_rows.append((u, i, 4.5, 100 + i))
        for i in dis:
            if rng.random() < 0.45:
                tr_rows.append((u, i, 1.5, 200 + i))
    va_rows = [(u, u % n_items, val_rating, 900) for u in range(5)]
    te_rows = [(u, (u + 3) % n_items, 5.0, 950) for u in range(5)]
    cols = ["user_idx", "item_idx", "rating", "timestamp"]
    items = pd.DataFrame({
        "item_id": list(range(n_items)),
        "item_idx": list(range(n_items)),
        "title": [f"M{i}" for i in range(n_items)],
        "genres": ["Drama"] * n_items,
        "year": pd.array([2000] * n_items, dtype="Int32"),
    })
    return SplitBundle(
        name="cf-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=pd.DataFrame(tr_rows, columns=cols),
        val=pd.DataFrame(va_rows, columns=cols),
        test=pd.DataFrame(te_rows, columns=cols),
        items=items,
        n_users=n_users,
        n_items=n_items,
        relevant_threshold=4.0,
        user_train_cutoff={u: 500 for u in range(n_users)},
    )


class TestCFModels(unittest.TestCase):
    def test_all_six_cf_models_fit_score_save_load_and_no_leakage(self) -> None:
        s1 = _make_cf_split(val_rating=1.0)
        s2 = _make_cf_split(val_rating=5.0)
        u_q = np.array([0, 1, 12], dtype=np.int32)
        i_q = np.array([2, 10, 14], dtype=np.int32)

        specs = [
            (ItemKNNAdjustedCosine, {"k_neighbors": 10, "shrinkage": 5.0, "min_overlap": 2}),
            (UserKNNPearson, {"k_neighbors": 10, "shrinkage": 5.0, "min_overlap": 2, "max_ref_users": 15, "seed": 42}),
            (BiasedMFSGD, {"factors": 8, "lr": 0.01, "reg": 0.05, "epochs": 5, "seed": 42}),
            (BPRMFScorer, {"factors": 8, "lr": 0.01, "reg": 0.01, "epochs": 5, "seed": 42}),
            (ImplicitALSScorer, {"factors": 8, "alpha": 10.0, "reg": 5.0, "iterations": 4, "seed": 42}),
            (EASEScorer, {"l2_reg": 10.0, "max_items": 16}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for cls, kwargs in specs:
                m1 = cls(**kwargs).fit(s1)
                m2 = cls(**kwargs).fit(s2)
                b1 = m1.score_batch(np.array([0, 12], dtype=np.int32))
                b2 = m2.score_batch(np.array([0, 12], dtype=np.int32))
                self.assertEqual(b1.shape, (2, s1.n_items))
                self.assertTrue(np.all(np.isfinite(b1)))
                # Rule 1: val/test mutation cannot alter fitted scores
                np.testing.assert_allclose(b1, b2, atol=1e-6)
                np.testing.assert_allclose(m1.score(u_q, i_q), m2.score(u_q, i_q), atol=1e-6)

                # Save/load round-trip
                ckpt = Path(tmp) / f"{cls.__name__}.joblib"
                m1.save(ckpt)
                loaded = cls.load(ckpt)
                np.testing.assert_allclose(loaded.score_batch(np.array([0, 12], dtype=np.int32)), b1, atol=1e-6)

    def test_ease_zero_diagonal_and_positive_ranking_signal(self) -> None:
        s = _make_cf_split()
        ease = EASEScorer(l2_reg=5.0, max_items=16).fit(s)
        assert ease._B is not None
        np.testing.assert_allclose(np.diag(ease._B), 0.0, atol=1e-7)
        # Cluster-0 user should score cluster-0 items higher than cluster-1 items on average
        sc = ease.score_all(0)
        self.assertGreater(float(sc[:8].mean()), float(sc[8:].mean()))


if __name__ == "__main__":
    unittest.main()
