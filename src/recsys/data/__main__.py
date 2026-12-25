"""CLI entrypoint for `python -m recsys.data --config configs/ml20m.yaml [--stage clean]`."""

from __future__ import annotations

import argparse
from pathlib import Path

from recsys.config import load_config
from recsys.data.adapter import ingest_to_parquet
from recsys.data.cleaning import clean_dataset
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.data")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest, validate, and clean MovieLens datasets.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--stage",
        choices=("ingest", "clean", "all"),
        default="ingest",
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional interim Parquet directory.")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Optional processed output directory.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/data_validation.md"),
        help="Output path for Markdown validation report.",
    )
    parser.add_argument("--chunksize", type=int, default=500_000, help="CSV chunk size for 8 GB RAM safety.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.split.seed)

    if args.stage in ("ingest", "all"):
        report = ingest_to_parquet(
            cfg.dataset,
            output_dir=args.output_dir,
            report_path=args.report,
            chunksize=args.chunksize,
        )
        logger.info(
            "Ingest completed for %s in %.2fs — %d/%d checks passed.",
            cfg.dataset.name,
            report.elapsed_seconds,
            sum(c.passed for c in report.checks),
            len(report.checks),
        )
        if not report.all_passed:
            return 1

    if args.stage in ("clean", "all"):
        summary = clean_dataset(
            cfg.dataset,
            cfg.cleaning,
            interim_dir=args.output_dir,
            processed_dir=args.processed_dir,
        )
        logger.info(
            "Clean completed for %s in %.2fs (%d users, %d movies, %d ratings).",
            cfg.dataset.name,
            summary["elapsed_seconds"],
            summary["n_users"],
            summary["n_movies"],
            summary["n_ratings"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
