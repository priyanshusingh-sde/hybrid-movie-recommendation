"""One unified experiment runner: config in; metrics, per-user scores, provenance out.

Usage:
  python -m recsys.eval.runner --config configs/ml100k.yaml --experiment-id E2 --model item_knn --tune
  python -m recsys.eval.runner --reproduce-from reports/experiments/<run_id>/resolved_config.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
import tracemalloc
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from recsys.config import PipelineConfig, load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import DatasetBundle, SplitBundle
from recsys.data.split_protocols import hash_split_part
from recsys.data.splits import split_dataset
from recsys.eval.protocol import FullCatalogEvaluator
from recsys.eval.tables import build_e1_e15_tables
from recsys.eval.tuner import SUPPORTED_MODELS, build_model_from_params, tune_model_optuna
from recsys.features.content import GenreFeatureBuilder
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.eval.runner")

LEDGER_COLUMNS: tuple[str, ...] = (
    "run_id",
    "timestamp_utc",
    "experiment_id",
    "dataset",
    "split_strategy",
    "is_diagnostic_e6",
    "part",
    "model_name",
    "eval_label",
    "is_sampled_users",
    "n_users_evaluated",
    "n_users_skipped_no_relevant",
    "ndcg@10",
    "recall@10",
    "recall@20",
    "map@10",
    "mrr@10",
    "f1@10",
    "arhr@10",
    "precision@10",
    "hit_rate@10",
    "coverage@10",
    "ild@10",
    "novelty@10",
    "gini@10",
    "tuning_budget",
    "budget_mode",
    "tune_sample_users",
    "seed",
    "data_hash",
    "git_commit",
    "git_dirty",
    "runtime_s",
    "peak_mem_mb",
    "peak_rss_mb",
    "resolved_config_path",
)


def _get_git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return commit, bool(dirty_out)
    except Exception:  # noqa: BLE001
        return "unknown", False


def _get_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None


def _compute_split_data_hash(split: SplitBundle) -> str:
    """Combined SHA-256 fingerprint of train/val/test parts."""
    h = hashlib.sha256()
    for part_name in ("train", "val", "test"):
        df = split.get_part(part_name)
        norm = df[["user_idx", "item_idx", "timestamp", "rating"]]
        h.update(part_name.encode("utf-8"))
        h.update(hash_split_part(norm).encode("utf-8"))
    return h.hexdigest()


def _load_bundle_fast(cfg: PipelineConfig, processed_dir: Path | None = None) -> DatasetBundle:
    """Prefer cleaned Parquet from ``data/processed/{name}/``; else load raw."""
    proc = processed_dir or (Path("data/processed") / cfg.dataset.name)
    if (proc / "ratings.parquet").exists() and (proc / "movies.parquet").exists():
        ratings = pq.read_table(
            proc / "ratings.parquet",
            columns=["user_id", "user_idx", "movie_id", "movie_idx", "rating", "timestamp"],
        ).to_pandas()
        ratings = ratings.rename(columns={"movie_id": "item_id", "movie_idx": "item_idx"})
        ratings["timestamp"] = (
            ratings["timestamp"].astype("datetime64[ms, UTC]").astype("int64") // 1000
        )

        movies = pq.read_table(proc / "movies.parquet").to_pandas()
        items = pd.DataFrame({
            "item_id": movies["movie_id"].astype("int64"),
            "item_idx": movies["movie_idx"].astype("int32"),
            "title": movies["clean_title"].astype(str) if "clean_title" in movies.columns else movies["title"].astype(str),
            "genres": movies["genres"].astype(str),
            "year": movies["year"].astype("Int32"),
        })

        u_map_df = pq.read_table(proc / "user_mapping.parquet").to_pandas()
        m_map_df = pq.read_table(proc / "movie_mapping.parquet").to_pandas()
        user_id_to_idx = dict(zip(u_map_df["user_id"].astype(int), u_map_df["user_idx"].astype(int), strict=True))
        item_id_to_idx = dict(zip(m_map_df["movie_id"].astype(int), m_map_df["movie_idx"].astype(int), strict=True))

        tags_df = None
        if cfg.dataset.has_tags and (proc / "tags.parquet").exists():
            tags_df = pq.read_table(proc / "tags.parquet").to_pandas().rename(
                columns={"movie_id": "item_id", "movie_idx": "item_idx"}
            )
            tags_df["timestamp"] = (
                tags_df["timestamp"].astype("datetime64[ms, UTC]").astype("int64") // 1000
            )

        gs_df = gt_df = None
        if cfg.dataset.has_genome and (proc / "genome_scores.parquet").exists() and (proc / "genome_tags.parquet").exists():
            gs_df = pq.read_table(proc / "genome_scores.parquet", columns=["movie_idx", "tag_id", "relevance"]).to_pandas().rename(
                columns={"movie_idx": "item_idx"}
            )
            gt_df = pq.read_table(proc / "genome_tags.parquet").to_pandas()

        return DatasetBundle(
            name=cfg.dataset.name,
            interactions=ratings[["user_id", "item_id", "rating", "timestamp", "user_idx", "item_idx"]],
            items=items,
            user_id_to_idx=user_id_to_idx,
            item_id_to_idx=item_id_to_idx,
            tags=tags_df,
            genome_scores=gs_df,
            genome_tags=gt_df,
        )

    return load_dataset(cfg.dataset)


def _serialize_config(
    cfg: PipelineConfig,
    *,
    experiment_id: str,
    model_name: str,
    model_params: dict[str, Any],
    part: str,
    sample_n_users: int | None,
    sample_seed: int,
    tuned: bool,
    tuning_budget: int | None,
    tune_sample_users: int | None,
    data_hash: str,
    git_commit: str,
) -> dict[str, Any]:
    raw_cfg = asdict(cfg)
    raw_cfg["dataset"]["data_dir"] = str(cfg.dataset.data_dir)
    raw_cfg["eval"]["ks"] = list(cfg.eval.ks)
    raw_cfg["split"]["e6_random_seeds"] = list(cfg.split.e6_random_seeds)
    raw_cfg["split"]["cold_user_ks"] = list(cfg.split.cold_user_ks)
    raw_cfg["tuning"]["item_knn_k_range"] = list(cfg.tuning.item_knn_k_range)
    raw_cfg["tuning"]["item_knn_shrinkage_range"] = list(cfg.tuning.item_knn_shrinkage_range)
    raw_cfg["tuning"]["popularity_prior_range"] = list(cfg.tuning.popularity_prior_range)
    raw_cfg["tuning"]["tfidf_max_features_choices"] = list(cfg.tuning.tfidf_max_features_choices)
    raw_cfg["tuning"]["tfidf_min_df_range"] = list(cfg.tuning.tfidf_min_df_range)
    raw_cfg["tuning"]["llr_top_k_range"] = list(cfg.tuning.llr_top_k_range)
    raw_cfg["tuning"]["lgbm_num_leaves_range"] = list(cfg.tuning.lgbm_num_leaves_range)
    raw_cfg["tuning"]["lgbm_learning_rate_range"] = list(cfg.tuning.lgbm_learning_rate_range)
    raw_cfg["run"] = {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "model_params": model_params,
        "part": part,
        "sample_n_users": sample_n_users,
        "sample_seed": sample_seed,
        "tuned": tuned,
        "tuning_budget": tuning_budget,
        "tune_sample_users": tune_sample_users,
        "data_hash": data_hash,
        "git_commit": git_commit,
    }
    return raw_cfg


def _append_ledger(ledger_csv: Path, row: dict[str, Any]) -> None:
    ledger_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = ledger_csv.exists() and ledger_csv.stat().st_size > 0
    with ledger_csv.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(LEDGER_COLUMNS))
        if not exists:
            w.writeheader()
        w.writerow({col: row.get(col, "") for col in LEDGER_COLUMNS})


def run_experiment(
    cfg: PipelineConfig,
    *,
    experiment_id: str,
    model_name: str,
    model_params: dict[str, Any] | None = None,
    part: str = "val",
    tune: bool = False,
    budget_override: int | None = None,
    tune_sample_users_override: int | None = None,
    sample_n_users: int | None = None,
    sample_seed: int | None = None,
    bundle: DatasetBundle | None = None,
    processed_dir: Path | None = None,
    experiments_dir: Path = Path("reports/experiments"),
    ledger_csv: Path = Path("reports/experiment_runs.csv"),
    table_csv: Path = Path("reports/results_e1_e15.csv"),
    table_md: Path = Path("reports/results_e1_e15.md"),
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute one reproducible experiment run with provenance, per-user export, and table update."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")
    if part not in ("val", "test"):
        raise ValueError(f"part must be 'val' or 'test', got '{part}'.")
    if tune and part == "test":
        raise ValueError("Rule 2 violation: Optuna tuning must run on validation only, not test.")

    set_seed(cfg.split.seed)
    t0 = time.perf_counter()
    tracemalloc.start()

    ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rid = run_id or f"{experiment_id}_{model_name}_{cfg.dataset.name}_{part}_{ts_tag}"
    run_dir = experiments_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    git_commit, git_dirty = _get_git_info()
    ds_bundle = bundle if bundle is not None else _load_bundle_fast(cfg, processed_dir=processed_dir)
    split = split_dataset(ds_bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    data_hash = _compute_split_data_hash(split)

    genre_feats = GenreFeatureBuilder().fit_transform(split)
    evaluator = FullCatalogEvaluator(cfg.eval, diversity_features=genre_feats)

    chosen_params = dict(model_params or {})
    tuning_budget: int | None = None
    tune_sample_used: int | None = None
    budget_mode = cfg.tuning.budget_mode

    if tune:
        t_res = tune_model_optuna(
            model_name,
            cfg,
            split,
            evaluator,
            budget_override=budget_override,
            tune_sample_users_override=tune_sample_users_override,
            trials_csv_path=run_dir / "optuna_trials.csv",
        )
        chosen_params = t_res.best_params
        tuning_budget = t_res.n_trials_completed
        tune_sample_used = t_res.tune_sample_users
        budget_mode = t_res.budget_mode

    scorer = build_model_from_params(model_name, chosen_params, split, seed=cfg.split.seed)
    eff_sample_seed = cfg.eval.seed if sample_seed is None else int(sample_seed)
    per_user_path = run_dir / "per_user.parquet"
    eval_report = evaluator.evaluate(
        scorer,
        split,
        part=part,  # type: ignore[arg-type]
        sample_n_users=sample_n_users,
        sample_seed=eff_sample_seed,
        save_per_user_path=per_user_path,
    )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mem_mb = round(peak_bytes / (1024 * 1024), 2)
    peak_rss_mb = _get_rss_mb()
    runtime_s = round(time.perf_counter() - t0, 3)

    resolved_cfg_path = run_dir / "resolved_config.yaml"
    resolved_payload = _serialize_config(
        cfg,
        experiment_id=experiment_id,
        model_name=model_name,
        model_params=chosen_params,
        part=part,
        sample_n_users=sample_n_users,
        sample_seed=eff_sample_seed,
        tuned=tune,
        tuning_budget=tuning_budget,
        tune_sample_users=tune_sample_used,
        data_hash=data_hash,
        git_commit=git_commit,
    )
    resolved_cfg_path.write_text(yaml.safe_dump(resolved_payload, sort_keys=False), encoding="utf-8")

    result_payload: dict[str, Any] = {
        "run_id": rid,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "experiment_id": experiment_id,
        "model_name": model_name,
        "model_params": chosen_params,
        "seed": cfg.split.seed,
        "data_hash": data_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "runtime_seconds": runtime_s,
        "peak_memory_mb": peak_mem_mb,
        "peak_rss_mb": peak_rss_mb,
        "tuned": tune,
        "budget_mode": budget_mode if tune else "",
        "tuning_budget": tuning_budget,
        "tune_sample_users": tune_sample_used,
        "resolved_config_path": str(resolved_cfg_path),
        "per_user_path": str(per_user_path),
        **eval_report.to_summary_dict(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    m = eval_report.metrics
    ledger_row = {
        "run_id": rid,
        "timestamp_utc": result_payload["timestamp_utc"],
        "experiment_id": experiment_id,
        "dataset": cfg.dataset.name,
        "split_strategy": split.strategy,
        "is_diagnostic_e6": split.is_diagnostic_e6,
        "part": part,
        "model_name": model_name,
        "eval_label": eval_report.evaluation_label,
        "is_sampled_users": eval_report.is_sampled_users,
        "n_users_evaluated": eval_report.n_users_evaluated,
        "n_users_skipped_no_relevant": eval_report.n_users_skipped_no_relevant,
        **{k: round(v, 6) for k, v in m.items()},
        "tuning_budget": tuning_budget if tuning_budget is not None else "",
        "budget_mode": budget_mode if tune else "",
        "tune_sample_users": tune_sample_used if tune_sample_used is not None else "",
        "seed": cfg.split.seed,
        "data_hash": data_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "runtime_s": runtime_s,
        "peak_mem_mb": peak_mem_mb,
        "peak_rss_mb": peak_rss_mb if peak_rss_mb is not None else "",
        "resolved_config_path": str(resolved_cfg_path),
    }
    _append_ledger(ledger_csv, ledger_row)
    build_e1_e15_tables(ledger_csv=ledger_csv, out_csv=table_csv, out_md=table_md)

    logger.info(
        "Run %s (%s | %s) %s NDCG@10=%.5f | Recall@10=%.5f | runtime=%.2fs | peak=%.1fMB",
        rid,
        experiment_id,
        model_name,
        eval_report.evaluation_label,
        m.get("ndcg@10", 0.0),
        m.get("recall@10", 0.0),
        runtime_s,
        peak_mem_mb,
    )
    return result_payload


def reproduce_from_config(
    saved_config_yaml: Path,
    *,
    bundle: DatasetBundle | None = None,
    experiments_dir: Path = Path("reports/experiments"),
    ledger_csv: Path = Path("reports/experiment_runs.csv"),
    table_csv: Path = Path("reports/results_e1_e15.csv"),
    table_md: Path = Path("reports/results_e1_e15.md"),
) -> dict[str, Any]:
    """Reproduce any prior experiment verbatim from its saved ``resolved_config.yaml``."""
    cfg = load_config(saved_config_yaml)
    raw = yaml.safe_load(saved_config_yaml.read_text(encoding="utf-8"))
    run_meta = raw["run"]
    return run_experiment(
        cfg,
        experiment_id=str(run_meta["experiment_id"]),
        model_name=str(run_meta["model_name"]),
        model_params=dict(run_meta.get("model_params") or {}),
        part=str(run_meta["part"]),
        tune=False,  # replay exact saved best_params without re-searching
        sample_n_users=run_meta.get("sample_n_users"),
        sample_seed=int(run_meta.get("sample_seed", cfg.eval.seed)),
        bundle=bundle,
        experiments_dir=experiments_dir,
        ledger_csv=ledger_csv,
        table_csv=table_csv,
        table_md=table_md,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified HMR experiment runner with Optuna tuning.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--reproduce-from", type=Path, default=None, help="Path to saved resolved_config.yaml.")
    parser.add_argument("--experiment-id", type=str, default="E1", help="Experiment ID (E1..E15).")
    parser.add_argument("--model", type=str, default="popularity", choices=list(SUPPORTED_MODELS))
    parser.add_argument("--part", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--tune", action="store_true", help="Run equal-budget Optuna tuning on val NDCG@10.")
    parser.add_argument("--budget-mode", type=str, choices=["prototype", "final"], default=None)
    parser.add_argument("--sample-n-users", type=int, default=None, help="Fixed seeded eval user sample (e.g. 10000 for ML-20M dev).")
    parser.add_argument("--tune-sample-users", type=int, default=None, help="Override Optuna tuning user sample size.")
    args = parser.parse_args()

    if args.reproduce_from is not None:
        reproduce_from_config(args.reproduce_from)
        return 0
    if args.config is None:
        parser.error("Provide either --config or --reproduce-from.")

    cfg = load_config(args.config)
    if args.budget_mode is not None:
        # Override budget_mode cleanly without mutating file
        from dataclasses import replace

        cfg = replace(cfg, tuning=replace(cfg.tuning, budget_mode=args.budget_mode))

    run_experiment(
        cfg,
        experiment_id=args.experiment_id,
        model_name=args.model,
        part=args.part,
        tune=args.tune,
        tune_sample_users_override=args.tune_sample_users,
        sample_n_users=args.sample_n_users,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
