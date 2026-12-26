"""Audit regression tests: reproducible configs, CLI entrypoints, lazy data import, CSR sort."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import load_config
from recsys.data.schema import SplitBundle
from recsys.eval.tables import build_e1_e15_tables
from recsys.models.cf import ItemKNNAdjustedCosine


class TestAuditIntegrity(unittest.TestCase):
    def test_all_saved_experiment_resolved_configs_are_reproducible(self) -> None:
        exp_root = ROOT / "reports" / "experiments"
        cfgs = sorted(exp_root.glob("*/resolved_config.yaml"))
        self.assertGreaterEqual(len(cfgs), 10)
        import yaml

        for p in cfgs:
            loaded = load_config(p)
            self.assertEqual(loaded.dataset.name, "ml-20m")
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertIn("run", raw, f"Missing 'run' section in {p}")
            for key in ("experiment_id", "model_name", "model_params", "part", "data_hash"):
                self.assertIn(key, raw["run"], f"Missing run.{key} in {p}")

    def test_tables_pick_best_valid_run_and_exclude_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "runs.csv"
            with ledger.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["run_id", "experiment_id", "model_name", "ndcg@10", "dataset", "part", "eval_label"])
                w.writeheader()
                w.writerow({"run_id": "E1_best", "experiment_id": "E1", "model_name": "global_popularity", "ndcg@10": "0.08025", "dataset": "ml-20m", "part": "test", "eval_label": "s10k"})
                w.writerow({"run_id": "E1_worse", "experiment_id": "E1", "model_name": "user_item_bias", "ndcg@10": "0.04790", "dataset": "ml-20m", "part": "test", "eval_label": "s10k"})
                w.writerow({"run_id": "E2_item_knn_adj_cosine_ml20m_test_s10k", "experiment_id": "E2", "model_name": "item_knn_adj_cosine", "ndcg@10": "0.99999", "dataset": "ml-20m", "part": "test", "eval_label": "s10k"})
                w.writerow({"run_id": "E2_item_knn_adj_cosine_ml20m_test_s10k_fixed", "experiment_id": "E2", "model_name": "item_knn_adj_cosine", "ndcg@10": "0.10307", "dataset": "ml-20m", "part": "test", "eval_label": "s10k"})

            rows = build_e1_e15_tables(ledger_csv=ledger, out_csv=Path(tmp) / "t.csv", out_md=Path(tmp) / "t.md")
            by_id = {r["experiment_id"]: r for r in rows}
            self.assertEqual(by_id["E1"]["model_name"], "global_popularity")
            self.assertEqual(by_id["E2"]["run_id"], "E2_item_knn_adj_cosine_ml20m_test_s10k_fixed")

    def test_itemknn_handles_shuffled_input_order_nonzero_sim(self) -> None:
        rng = np.random.default_rng(123)
        n_users, n_items = 25, 20
        rows = []
        for u in range(n_users):
            for i in range(n_items):
                if rng.random() < 0.6:
                    rating = 4.5 if (i < 10) == (u < 12) else 1.5
                    rows.append((u, i, rating, 100 + i))
        # Deliberately shuffle input rows to stress unsorted CSR construction
        df = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"]).sample(frac=1.0, random_state=7)
        items = pd.DataFrame({
            "item_id": list(range(n_items)),
            "item_idx": list(range(n_items)),
            "title": [f"M{i}" for i in range(n_items)],
            "genres": ["Drama"] * n_items,
            "year": pd.array([2000] * n_items, dtype="Int32"),
        })
        split = SplitBundle(
            name="csr-test", strategy="chronological_user", is_diagnostic_e6=False,
            train=df, val=df.iloc[:1], test=df.iloc[:1], items=items,
            n_users=n_users, n_items=n_items, relevant_threshold=4.0,
            user_train_cutoff={u: 200 for u in range(n_users)},
        )
        m = ItemKNNAdjustedCosine(k_neighbors=10, shrinkage=2.0, min_overlap=2).fit(split)
        assert m._sim_mat is not None
        self.assertGreater(m._sim_mat.nnz, 50)

    def test_cli_modules_import_without_runtime_warning(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        for mod in ("recsys.data", "recsys.data.split_protocols", "recsys.models", "recsys.eval"):
            res = subprocess.run(
                [sys.executable, "-m", mod, "--help"],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
            )
            self.assertEqual(res.returncode, 0, f"{mod} --help failed: {res.stderr}")
            self.assertNotIn("RuntimeWarning", res.stderr, f"Unexpected RuntimeWarning in {mod}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
