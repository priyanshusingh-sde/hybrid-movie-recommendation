"""Resumable ML-20M Stage 2 feature table builder (BASE, USER, ITEM, CROSS, labels, norm).

Outputs (gitignored zstd Parquet under data/processed/ml-20m/meta_features/):
1. meta_train_val_s20k_neg50.parquet — 20,000 seeded val users, neg_per_pos=50 (uniform),
   both binary (rating >= 4) and graded half-star labels (max(0, int(2*r) - 2)).
2. meta_eval_val_s5k.parquet — full unsampled enriched val candidates (5,000 users).
3. meta_eval_test_s10k.parquet — full unsampled enriched test candidates (10,000 users),
   normalized using ScoreNormalizer fitted ONLY on meta_train_val_s20k (NEVER test!).

All shards checkpoint atomically via CheckpointManager (artifacts/checkpoints/meta_features_ml20m/).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import sample_eval_users
from recsys.eval.runner import _load_bundle_fast
from recsys.fusion.features import (
    ScoreNormalizer,
    build_train_stats,
    enrich_candidates_with_features,
    sample_meta_negatives,
)
from recsys.logger import get_logger
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.seed import set_seed
from reports.run_candidates_ml20m import PER_SCORER_K, POPULAR_K, _load_stage1_scorers

logger = get_logger("recsys.reports.meta_features")

META_TRAIN_USERS = 20_000
SAMPLE_SEED = 42
NEG_PER_POS = 50
NEG_STRATEGY = "uniform"
SHARD_SIZE = 1_000
BATCH_SIZE = 250

CAND_DIR = Path("data/processed/ml-20m/candidates")
EMB_PATH = Path("data/processed/ml-20m/embeddings/e4d_all-MiniLM-L6-v2_full.npy")
OV_PATH = Path("data/processed/ml-20m/movie_overviews.parquet")
OUT_DIR = Path("data/processed/ml-20m/meta_features")
NORM_PATH = Path("artifacts/meta_ml20m/score_normalizer.joblib")
CKPT_DIR = Path("artifacts/checkpoints/meta_features_ml20m")


def _build_ratings_lookup(df: pd.DataFrame, user_filter: set[int] | None = None) -> dict[tuple[int, int], float]:
    if user_filter is not None:
        df = df.loc[df["user_idx"].isin(user_filter)]
    u = df["user_idx"].to_numpy(dtype=np.int32).tolist()
    i = df["item_idx"].to_numpy(dtype=np.int32).tolist()
    r = df["rating"].to_numpy(dtype=np.float32).tolist()
    return {(uu, ii): rr for uu, ii, rr in zip(u, i, r)}


def _merge_parquet_shards(shard_files: list[Path], out_path: Path) -> int:
    tmp_out = out_path.with_suffix(".parquet.tmp")
    writer: pq.ParquetWriter | None = None
    total = 0
    try:
        for sf in shard_files:
            tbl = pq.read_table(sf)
            total += tbl.num_rows
            if writer is None:
                writer = pq.ParquetWriter(tmp_out, tbl.schema, compression="zstd")
            writer.write_table(tbl)
    finally:
        if writer is not None:
            writer.close()
    tmp_out.replace(out_path)
    return total


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle, overviews, and MiniLM embeddings...")
    bundle = _load_bundle_fast(cfg)
    raw_tags = bundle.tags
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    overviews_df = pq.read_table(OV_PATH).to_pandas() if OV_PATH.exists() else None
    emb_mat = np.load(EMB_PATH).astype(np.float32) if EMB_PATH.exists() else None

    logger.info("Computing strictly train-only USER and ITEM stats (Rule 1)...")
    stats = build_train_stats(
        split,
        overviews_df=overviews_df,
        user_demographics=None,  # ML-20M has no demographics
        dataset_name=cfg.dataset.name,
        shrunk_m=20.0,
    )
    logger.info("Train stats ready: ref_pred_year=%d, n_with_overview=%d", stats.pred_year, int(stats.i_has_overview.sum()))

    # Sample 20,000 val users for meta-training (same seed=42)
    val_all = split.eval_users("val")
    meta_users, _ = sample_eval_users(val_all, sample_n=META_TRAIN_USERS, seed=SAMPLE_SEED)
    meta_user_set = set(meta_users)
    val_lookup = _build_ratings_lookup(split.val, user_filter=meta_user_set)

    # Check if we already have all 20 meta-train raw shards
    shard_dir = OUT_DIR / "shards_meta_train"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(meta_users) + SHARD_SIZE - 1) // SHARD_SIZE
    meta_shards: list[Path] = []
    need_gen = any(
        not (ckpt.is_stage_done(f"mt_shard_{si:03d}") and (shard_dir / f"shard_{si:03d}.parquet").exists())
        for si in range(n_shards)
    )

    gen: CandidateGenerator | None = None
    if need_gen:
        global_t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"
        scorers, pop_sc = _load_stage1_scorers(split, raw_tags, global_t1)
        masks = {s.name: infer_scorable_item_mask(s, split) for s in scorers + [pop_sc]}
        gen = CandidateGenerator(
            scorers,
            per_scorer_k=PER_SCORER_K,
            max_candidates=None,
            popular_scorer=pop_sc,
            popular_k=POPULAR_K,
            scorable_masks=masks,
        )
        seen_val_map = split.seen_items_by_user(include_val=False)
        rel_val_map = split.relevant_items_by_user(part="val", threshold=split.relevant_threshold)

    for si in range(n_shards):
        stage_key = f"mt_shard_{si:03d}"
        s_path = shard_dir / f"shard_{si:03d}.parquet"
        meta_shards.append(s_path)
        if ckpt.is_stage_done(stage_key) and s_path.exists():
            logger.info("Resumed %s (%d/%d)", stage_key, si + 1, n_shards)
            continue

        assert gen is not None
        ts = time.perf_counter()
        s_users = meta_users[si * SHARD_SIZE : (si + 1) * SHARD_SIZE]
        parts: list[pd.DataFrame] = []
        for bs in range(0, len(s_users), BATCH_SIZE):
            bu = s_users[bs : bs + BATCH_SIZE]
            df_c, _ = gen.generate_batch(
                bu,
                seen_map=seen_val_map,
                rel_map=rel_val_map,
                part="val",
                inject_positives=False,
                recall_k=200,
            )
            if df_c.empty:
                continue
            df_e = enrich_candidates_with_features(
                df_c, stats, emb_matrix=emb_mat, val_ratings_lookup=val_lookup, relevant_threshold=cfg.eval.relevant_threshold
            )
            # Negative sampling for meta-training ONLY (all positives kept + 50 neg/pos)
            df_s = sample_meta_negatives(
                df_e, neg_per_pos=NEG_PER_POS, strategy=NEG_STRATEGY, label_col="label_bin", seed=SAMPLE_SEED + si * 100 + bs
            )
            if not df_s.empty:
                parts.append(df_s)

        sh_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        tmp_p = s_path.with_suffix(".parquet.tmp")
        sh_df.to_parquet(tmp_p, index=False, compression="zstd")
        tmp_p.replace(s_path)
        ckpt.save_stage(stage_key, {"rows": int(len(sh_df)), "pos": int(sh_df["label_bin"].sum()) if not sh_df.empty else 0})
        logger.info("Saved %s (%d/%d): rows=%d, pos=%d [%.1fs]", stage_key, si + 1, n_shards, len(sh_df), int(sh_df["label_bin"].sum()) if not sh_df.empty else 0, time.perf_counter() - ts)

    # Fit ScoreNormalizer STRICTLY on meta_train_val_s20k (NEVER touches test!)
    mt_raw_path = OUT_DIR / "_tmp_meta_train_raw.parquet"
    mt_rows_raw = _merge_parquet_shards(meta_shards, mt_raw_path)
    mt_df = pq.read_table(mt_raw_path).to_pandas()
    norm = ScoreNormalizer().fit(mt_df, part_label="val_meta_train_s20k")
    norm.save(NORM_PATH)
    logger.info("Fitted ScoreNormalizer on %d meta-train rows (%d score cols); saved to %s", len(mt_df), len(norm.columns), NORM_PATH)

    mt_out_path = OUT_DIR / "meta_train_val_s20k_neg50.parquet"
    mt_norm = norm.transform(mt_df)
    mt_norm.to_parquet(mt_out_path, index=False, compression="zstd")
    mt_raw_path.unlink(missing_ok=True)
    n_mt_users = int(mt_norm["user_idx"].nunique())
    n_mt_pos = int(mt_norm["label_bin"].sum())
    n_mt_graded_pos = int((mt_norm["label_graded"] > 0).sum())
    n_cols = len(mt_norm.columns)
    feature_cols = list(mt_norm.columns)
    graded_dist = mt_norm["label_graded"].value_counts().sort_index().to_dict()
    del mt_df, mt_norm

    # Enrich & normalize FULL unsampled eval tables from saved candidate Parquets (streaming row groups!)
    def _enrich_eval_parquet(src_path: Path, dst_path: Path, *, is_val: bool, stage_key: str) -> dict[str, Any]:
        if ckpt.is_stage_done(stage_key) and dst_path.exists():
            cached = ckpt.load_stage(stage_key)
            assert cached is not None
            logger.info("Resumed %s from checkpoint (%d rows)", stage_key, cached["rows"])
            return cached
        ts = time.perf_counter()
        pf = pq.ParquetFile(src_path)
        tmp_dst = dst_path.with_suffix(".parquet.tmp")
        writer: pq.ParquetWriter | None = None
        total = 0
        lookup = val_lookup if is_val else None
        if is_val:
            # Make sure all 5k val users are in lookup
            v_users = set(pq.read_table(src_path, columns=["user_idx"]).to_pandas()["user_idx"].unique().tolist())
            lookup = _build_ratings_lookup(split.val, user_filter=v_users)
        try:
            for rg_idx in range(pf.num_row_groups):
                chunk = pf.read_row_group(rg_idx).to_pandas()
                enr = enrich_candidates_with_features(
                    chunk, stats, emb_matrix=emb_mat, val_ratings_lookup=lookup, relevant_threshold=cfg.eval.relevant_threshold
                )
                enr = norm.transform(enr)
                import pyarrow as pa
                tbl = pa.Table.from_pandas(enr, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_dst, tbl.schema, compression="zstd")
                writer.write_table(tbl)
                total += len(enr)
        finally:
            if writer is not None:
                writer.close()
        tmp_dst.replace(dst_path)
        info = {
            "path": str(dst_path),
            "parquet_mb": round(dst_path.stat().st_size / (1024 * 1024), 2),
            "rows": int(total),
            "elapsed_s": round(time.perf_counter() - ts, 1),
        }
        ckpt.save_stage(stage_key, info)
        logger.info("Enriched %s -> %s (%d rows, %.1f MB, %.1fs)", src_path.name, dst_path.name, total, info["parquet_mb"], info["elapsed_s"])
        return info

    val_eval_info = _enrich_eval_parquet(CAND_DIR / "candidates_val_s5k.parquet", OUT_DIR / "meta_eval_val_s5k.parquet", is_val=True, stage_key="enrich_eval_val_s5k")
    test_eval_info = _enrich_eval_parquet(CAND_DIR / "candidates_test_s10k.parquet", OUT_DIR / "meta_eval_test_s10k.parquet", is_val=False, stage_key="enrich_eval_test_s10k")

    summary = {
        "meta_train": {
            "path": str(mt_out_path),
            "parquet_mb": round(mt_out_path.stat().st_size / (1024 * 1024), 2),
            "n_users_sampled": META_TRAIN_USERS,
            "n_users_with_positives": n_mt_users,
            "rows": int(mt_rows_raw),
            "n_cols": n_cols,
            "neg_per_pos": NEG_PER_POS,
            "neg_strategy": NEG_STRATEGY,
            "n_binary_positives": n_mt_pos,
            "n_graded_nonzero": n_mt_graded_pos,
            "graded_label_counts": {str(k): int(v) for k, v in graded_dist.items()},
        },
        "eval_val_s5k": val_eval_info,
        "eval_test_s10k": test_eval_info,
        "normalizer": {
            "path": str(NORM_PATH),
            "fitted_on": norm.fitted_on_part_,
            "n_score_cols": len(norm.columns),
            "columns": norm.columns,
        },
        "train_stats": {
            "pred_year": stats.pred_year,
            "global_mean_rating": round(stats.global_mean_rating, 5),
            "n_with_overview": int(stats.i_has_overview.sum()),
            "demographics_included": stats.u_age is not None,
        },
        "feature_columns": feature_cols,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    lines = [
        "# Stage 2 Meta-Feature Tables Report — ML-20M",
        "",
        "> **Leakage controls:** Every `USER`, `ITEM`, `CROSS`, `max_cos_to_liked`, and `ScoreNormalizer` statistic is fitted **without `test` data** (and verified by `test_every_feature_invariant_to_val_and_test_mutation`).",
        "> **Demographics:** excluded on ML-20M (`demographics_included=False`; ML-100K/1M only).",
        "",
        "## Saved Parquet Tables (gitignored)",
        "",
        "| Table | Path | Size (MB) | Rows | Notes |",
        "| --- | --- | ---: | ---: | --- |",
        f"| Meta-train (`val`, neg-sampled) | `{mt_out_path}` | {summary['meta_train']['parquet_mb']} | {mt_rows_raw:,} | `{n_mt_users:,}` users w/ pos, `neg_per_pos={NEG_PER_POS}` ({NEG_STRATEGY}), `{n_mt_pos:,}` bin pos, `{n_cols}` cols |",
        f"| Eval `val` (full unsampled) | `{val_eval_info['path']}` | {val_eval_info['parquet_mb']} | {val_eval_info['rows']:,} | Enriched `candidates_val_s5k.parquet` |",
        f"| Eval `test` (full unsampled) | `{test_eval_info['path']}` | {test_eval_info['parquet_mb']} | {test_eval_info['rows']:,} | Enriched `candidates_test_s10k.parquet` (normalized w/ val-fitted scaler) |",
        "",
        "## Graded Label Distribution (`max(0, int(2*rating) - 2)` on meta-train)",
        "",
        "| Graded Label | Count |",
        "| ---: | ---: |",
    ]
    for k, v in sorted(graded_dist.items()):
        lines.append(f"| `{k}` | {int(v):,} |")
    lines.extend([
        "",
        f"- **Normalizer:** `{NORM_PATH}` (fitted strictly on `{norm.fitted_on_part_}`, `{len(norm.columns)}` score cols; preserves `NaN` missingness).",
        f"- **Total columns:** `{n_cols}` (`BASE` raw+rank+missing+norm+`emb_cos_minilm`+`max_cos_to_liked`, `USER`, `ITEM` + 19 genres + `has_overview`, `CROSS`).",
        f"- **Total elapsed:** `{summary['elapsed_s']}s`",
        "",
    ])
    Path("reports/meta_features_summary.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/meta_features_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Done! Wrote reports/meta_features_summary.md in %.1fs", summary["elapsed_s"])


if __name__ == "__main__":
    main()
