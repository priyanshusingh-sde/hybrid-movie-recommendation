"""Tests for unified experiment runner, Optuna equal-budget tuning, E1-E15 tables, and reproduction."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import DatasetConfig, EvalConfig, PipelineConfig, SplitConfig, TuningConfig
from recsys.data.schema import DatasetBundle
from recsys.eval.runner import reproduce_from_config, run_experiment
from recsys.eval.tables import build_e1_e15_tables


def _make_bundle() -> DatasetBundle:
    n_users, n_items = 12, 24
    rows = []
    for u in range(n_users):
        for t in range(20):
            item_id = (u * 3 + t) % n_items + 100
            rating = 4.5 if (u + t) % 2 == 0 else 2.0
            ts = 1_500_000_000 + u * 1000 + t * 100
            rows.append((u + 1, item_id, rating, ts, u, item_id - 100))
    inter = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp", "user_idx", "item_idx"])
    genres = ["Action|Sci-Fi", "Drama|Romance", "Comedy", "Thriller|Mystery"]
    items = pd.DataFrame({
        "item_id": [100 + i for i in range(n_items)],
        "item_idx": list(range(n_items)),
        "title": [f"Film {i} (200{i % 10})" for i in range(n_items)],
        "genres": [genres[i % len(genres)] for i in range(n_items)],
        "year": pd.array([2000 + (i % 10) for i in range(n_items)], dtype="Int32"),
    })
    return DatasetBundle(
        name="synthetic-runner",
        interactions=inter,
        items=items,
        user_id_to_idx={u + 1: u for u in range(n_users)},
        item_id_to_idx={100 + i: i for i in range(n_items)},
    )


class TestRunnerAndOptuna(unittest.TestCase):
    def test_empty_e1_e15_tables_leave_unrun_cells_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_csv = Path(tmp) / "results.csv"
            t_md = Path(tmp) / "results.md"
            rows = build_e1_e15_tables(
                ledger_csv=Path(tmp) / "missing.csv",
                out_csv=t_csv,
                out_md=t_md,
            )
            self.assertEqual(len(rows), 15)
            self.assertEqual([r["experiment_id"] for r in rows], [f"E{i}" for i in range(1, 16)])
            for r in rows:
                self.assertEqual(r["status"], "unrun")
                self.assertEqual(r["ndcg@10"], "")
            md_text = t_md.read_text(encoding="utf-8")
            self.assertIn("E6", md_text)
            self.assertIn("diagnostic ONLY", md_text)

    def test_tune_on_test_blocked_rule2(self) -> None:
        cfg = PipelineConfig(dataset=DatasetConfig(name="syn", format="ml-100k", data_dir=Path("data/raw/syn")))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_experiment(
                    cfg,
                    experiment_id="E2",
                    model_name="item_knn",
                    part="test",
                    tune=True,
                    bundle=_make_bundle(),
                    experiments_dir=Path(tmp) / "exp",
                    ledger_csv=Path(tmp) / "ledger.csv",
                    table_csv=Path(tmp) / "t.csv",
                    table_md=Path(tmp) / "t.md",
                )

    def test_optuna_tuning_provenance_and_exact_reproduction(self) -> None:
        bundle = _make_bundle()
        cfg = PipelineConfig(
            dataset=DatasetConfig(name="synthetic-runner", format="ml-100k", data_dir=Path("data/raw/syn")),
            split=SplitConfig(strategy="chronological_user", seed=42),
            eval=EvalConfig(ks=(10, 20), relevant_threshold=4.0, seed=42),
            tuning=TuningConfig(
                budget_mode="prototype",
                prototype_trials=20,
                final_trials=50,
                tune_sample_users=6,
                tune_sample_seed=42,
                seed=42,
                item_knn_k_range=(2, 10),
                item_knn_shrinkage_range=(0.0, 20.0),
            ),
        )
        # Verify equal budget constants
        self.assertEqual(cfg.tuning.active_trial_budget, 20)
        final_cfg = TuningConfig(budget_mode="final", prototype_trials=20, final_trials=50)
        self.assertEqual(final_cfg.active_trial_budget, 50)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp_dir = root / "exp"
            ledger = root / "ledger.csv"
            t_csv = root / "e1_e15.csv"
            t_md = root / "e1_e15.md"

            res1 = run_experiment(
                cfg,
                experiment_id="E2",
                model_name="item_knn",
                part="val",
                tune=True,
                budget_override=5,  # fast unit test; default config enforces 20 / 50
                sample_n_users=6,
                bundle=bundle,
                experiments_dir=exp_dir,
                ledger_csv=ledger,
                table_csv=t_csv,
                table_md=t_md,
                run_id="run_orig",
            )
            # Provenance checks
            for key in ("seed", "data_hash", "git_commit", "runtime_seconds", "peak_memory_mb"):
                self.assertIn(key, res1)
            self.assertEqual(res1["tuning_budget"], 5)
            self.assertEqual(res1["tune_sample_users"], 6)
            self.assertTrue(res1["is_sampled_users"])
            self.assertIn("sampled users", res1["evaluation_label"])

            trials_csv = exp_dir / "run_orig" / "optuna_trials.csv"
            self.assertTrue(trials_csv.exists())
            with trials_csv.open("r", encoding="utf-8") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 5)

            pu_df = pq.read_table(exp_dir / "run_orig" / "per_user.parquet").to_pandas()
            self.assertEqual(len(pu_df), res1["n_users_evaluated"])

            # Reproduce verbatim from saved resolved_config.yaml
            saved_yaml = Path(res1["resolved_config_path"])
            res2 = reproduce_from_config(
                saved_yaml,
                bundle=bundle,
                experiments_dir=exp_dir,
                ledger_csv=ledger,
                table_csv=t_csv,
                table_md=t_md,
            )
            self.assertEqual(res1["data_hash"], res2["data_hash"])
            self.assertEqual(res1["model_params"], res2["model_params"])
            for k in ("ndcg@10", "recall@10", "recall@20", "map@10", "mrr@10", "coverage@10"):
                self.assertAlmostEqual(res1["metrics"][k], res2["metrics"][k], places=9)

            # E1..E15 table populated E2 ONLY; all other 14 experiments remain blank!
            with t_csv.open("r", encoding="utf-8") as fh:
                rows = {r["experiment_id"]: r for r in csv.DictReader(fh)}
            self.assertEqual(rows["E2"]["status"], "done")
            self.assertNotEqual(rows["E2"]["ndcg@10"], "")
            self.assertEqual(rows["E1"]["status"], "unrun")
            self.assertEqual(rows["E1"]["ndcg@10"], "")
            self.assertEqual(rows["E15"]["status"], "unrun")
            self.assertEqual(rows["E15"]["ndcg@10"], "")


if __name__ == "__main__":
    unittest.main()
