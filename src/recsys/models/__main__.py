"""CLI entrypoint for `make train` -> `python -m recsys.models --config ... --model ...`."""

from __future__ import annotations

import argparse
import time
import tracemalloc
from pathlib import Path

from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.runner import _load_bundle_fast
from recsys.eval.tuner import SUPPORTED_MODELS, build_model_from_params
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.models")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Stage 1 recommender on the train window only.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--model",
        type=str,
        default="ease",
        choices=list(SUPPORTED_MODELS),
        help="Model name to train on split.train.",
    )
    parser.add_argument("--save-path", type=Path, default=None, help="Optional joblib output path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.split.seed)
    t0 = time.perf_counter()
    tracemalloc.start()

    bundle = _load_bundle_fast(cfg)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    params = dict(cfg.best_params.get(args.model, {})) if isinstance(cfg.best_params, dict) else {}
    model = build_model_from_params(args.model, params, split, seed=cfg.split.seed)

    out_path = args.save_path or (Path("artifacts/models") / cfg.dataset.name / f"{args.model}.joblib")
    model.save(out_path)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    logger.info(
        "Trained %s on %s train split in %.2fs (peak=%.1f MB) -> %s",
        args.model,
        cfg.dataset.name,
        time.perf_counter() - t0,
        peak_bytes / (1024 * 1024),
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
