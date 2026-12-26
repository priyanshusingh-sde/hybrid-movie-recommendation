"""WBS 8.2 tests: leakage, reproducibility, candidate recall, and seed determinism on ML-100K fixture."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import CleaningConfig, DatasetConfig, EvalConfig, PipelineConfig, SplitConfig
from recsys.data.loaders import load_dataset
from recsys.data.splits import split_dataset
from recsys.fusion.features import build_train_stats
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.models.cf import EASEScorer
from recsys.prototype import run_prototype_pipeline


def _write_synthetic_ml100k(root: Path, *, seed: int = 42, n_users: int = 45, n_items: int = 60) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    # Write u.item (pipe-delimited, 5 header cols + 19 genre flags)
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
        "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    with (root / "u.item").open("w", encoding="latin-1") as fh:
        for i in range(1, n_items + 1):
            flags = np.zeros(19, dtype=int)
            chosen = rng.choice(np.arange(1, 19), size=2, replace=False)
            flags[chosen] = 1
            row = [str(i), f"Movie {i} (2000)", "01-Jan-2000", "", f"http://example.com/{i}"] + flags.astype(str).tolist()
            fh.write("|".join(row) + "\n")

    # Write u.data (tab-delimited: user, item, rating, ts)
    base_ts = 880_000_000
    with (root / "u.data").open("w", encoding="utf-8") as fh:
        for u in range(1, n_users + 1):
            picked = rng.choice(np.arange(1, n_items + 1), size=24, replace=False)
            for idx, it in enumerate(picked.tolist()):
                rt = int(rng.choice([2, 3, 4, 5], p=[0.2, 0.2, 0.3, 0.3]))
                fh.write(f"{u}\t{it}\t{rt}\t{base_ts + u * 100 + idx * 86400}\n")

    # Write u.genre (optional)
    with (root / "u.genre").open("w", encoding="utf-8") as fh:
        for idx, g in enumerate(genre_names):
            fh.write(f"{g}|{idx}\n")
    return root


def _make_cfg(data_dir: Path, *, seed: int = 42) -> PipelineConfig:
    return PipelineConfig(
        dataset=DatasetConfig(name="ml-100k", format="ml-100k", data_dir=data_dir),
        cleaning=CleaningConfig(),
        split=SplitConfig(strategy="chronological_user", train_ratio=0.70, val_ratio=0.10, test_ratio=0.20, seed=seed),
        eval=EvalConfig(primary_metric="ndcg@10", relevant_threshold=4.0, ks=(5, 10, 20), seed=seed),
    )


class TestWBS8Prototype(unittest.TestCase):
    def test_reproducibility_and_seed_stability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d_dir = _write_synthetic_ml100k(Path(tmp) / "ml100k")
            cfg = _make_cfg(d_dir, seed=42)
            r1 = run_prototype_pipeline(
                cfg, out_artifacts_dir=Path(tmp) / "a1", out_reports_dir=Path(tmp) / "r1",
                per_scorer_k=15, popular_k=5, seed=42, run_mlp=False, save_outputs=False,
            )
            r2 = run_prototype_pipeline(
                cfg, out_artifacts_dir=Path(tmp) / "a2", out_reports_dir=Path(tmp) / "r2",
                per_scorer_k=15, popular_k=5, seed=42, run_mlp=False, save_outputs=False,
            )
            # Bit-for-bit identical NDCG@10 & top-10 ranked lists on repeated seed=42 run!
            self.assertEqual(
                r1["summary"]["best_stage2_test_ndcg@10"],
                r2["summary"]["best_stage2_test_ndcg@10"],
            )
            self.assertEqual(
                r1["top10_df"][["user_idx", "rank", "item_idx"]].to_dict(orient="records"),
                r2["top10_df"][["user_idx", "rank", "item_idx"]].to_dict(orient="records"),
            )
            # Different seed runs cleanly with finite metrics & no crash
            r3 = run_prototype_pipeline(
                _make_cfg(d_dir, seed=99), out_artifacts_dir=Path(tmp) / "a3", out_reports_dir=Path(tmp) / "r3",
                per_scorer_k=15, popular_k=5, seed=99, run_mlp=False, save_outputs=False,
            )
            self.assertTrue(np.isfinite(r3["summary"]["best_stage2_test_ndcg@10"]))

    def test_leakage_and_candidate_recall_no_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d_dir = _write_synthetic_ml100k(Path(tmp) / "ml100k")
            cfg = _make_cfg(d_dir, seed=42)
            bundle = load_dataset(cfg.dataset)
            s1 = split_dataset(bundle, cfg.split, relevant_threshold=4.0)
            s2 = split_dataset(bundle, cfg.split, relevant_threshold=4.0)
            # Wildly mutate val & test in s2
            s2.val["rating"] = 5.0 - s2.val["rating"]
            s2.test["rating"] = 1.0

            st1 = build_train_stats(s1, dataset_name="ml-100k")
            st2 = build_train_stats(s2, dataset_name="ml-100k")
            np.testing.assert_allclose(st1.i_train_pop, st2.i_train_pop)
            np.testing.assert_allclose(st1.i_shrunk_mean, st2.i_shrunk_mean)
            np.testing.assert_allclose(st1.u_rating_mean, st2.u_rating_mean, equal_nan=True)

            e1 = EASEScorer(l2_reg=50.0, max_items=60).fit(s1)
            e2 = EASEScorer(l2_reg=50.0, max_items=60).fit(s2)
            np.testing.assert_allclose(e1.score_all(0), e2.score_all(0), atol=1e-6)

            # Candidate pool masks all seen train+val items and NEVER injects test positives
            gen = CandidateGenerator(
                [e1], per_scorer_k=5, max_candidates=None, scorable_masks={e1.name: infer_scorable_item_mask(e1, s1)}
            )
            seen_map = s1.seen_items_by_user(include_val=True)
            cand_df, st_c = gen.generate_batch(
                s1.eval_users("test"), seen_map=seen_map, rel_map=s1.relevant_items_by_user("test"),
                part="test", inject_positives=False, recall_k=200,
            )
            for u, grp in cand_df.groupby("user_idx"):
                self.assertEqual(set(grp["item_idx"].tolist()) & seen_map[int(u)], set())
                self.assertLessEqual(len(grp), 5)  # proves zero positive injection!
            self.assertGreater(float(np.mean(st_c["union_recalls"])), 0.0)


if __name__ == "__main__":
    unittest.main()
