"""Resumable ML-20M Stage 1 -> Stage 2 candidate table builder & recall@200 report.

For each user in val (n=5,000, seed=42) and test (n=10,000, seed=42):
- Union of top-150 unseen items from 9 diverse headline-safe base scorers + top-50 popular share.
- Keeps every base score, exact 1-based unseen rank, and missing_{s} flag (NaN/-1/1 when unscorable).
- Never injects validation or test positives (hard guard).
- Never includes Genome (ALLOW_IN_HEADLINE=False hard guard).
- Writes sharded Parquet tables under data/processed/ml-20m/candidates/ with atomic
  CheckpointManager resume per 500-user shard.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import sample_eval_users
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import ContentFeatures
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.models.cf import BPRMFScorer, EASEScorer, ImplicitALSScorer, ItemKNNAdjustedCosine, UserKNNPearson
from recsys.models.content_profiles import ProfileMeanCenteredScorer
from recsys.models.extra_signals import CoRatingGraphScorer, TrainTagTFIDFScorer
from recsys.models.non_personalized import GlobalPopularityScorer
from recsys.seed import set_seed

logger = get_logger("recsys.reports.candidates")

VAL_SAMPLE_N = 5_000
TEST_SAMPLE_N = 10_000
SAMPLE_SEED = 42
PER_SCORER_K = 150
POPULAR_K = 50
RECALL_K = 200
SHARD_SIZE = 500
BATCH_SIZE = 250

OUT_DIR = Path("data/processed/ml-20m/candidates")
CKPT_DIR = Path("artifacts/checkpoints/candidates_ml20m")
EMB_DIR = Path("data/processed/ml-20m/embeddings")
CF_DIR = Path("artifacts/cf_ml20m")


def _load_stage1_scorers(split: Any, raw_tags: pd.DataFrame | None, global_t1: str) -> tuple[list[BaseScorer], BaseScorer]:
    """Load/fit all 9 headline-safe diverse Stage 1 scorers + GlobalPopularity share."""
    scorers: list[BaseScorer] = []

    def _load_or_fit(path: Path, cls: Any, name: str, fallback: Any) -> BaseScorer:
        if path.exists():
            sc = cls.load(path)
            sc.name = name
            logger.info("Loaded cached %s from %s", name, path)
            return sc
        logger.info("Fitting %s (cache missing)...", name)
        return fallback().fit(split)

    scorers.append(_load_or_fit(CF_DIR / "ease.joblib", EASEScorer, "ease", lambda: EASEScorer(l2_reg=500.0, max_items=3000)))
    scorers.append(_load_or_fit(CF_DIR / "item_knn_adj_cosine.joblib", ItemKNNAdjustedCosine, "item_knn", lambda: ItemKNNAdjustedCosine(k_neighbors=10)))
    scorers.append(_load_or_fit(CF_DIR / "user_knn_pearson.joblib", UserKNNPearson, "user_knn", lambda: UserKNNPearson(k_neighbors=80)))
    scorers.append(_load_or_fit(CF_DIR / "implicit_als.joblib", ImplicitALSScorer, "implicit_als", lambda: ImplicitALSScorer(factors=32)))
    scorers.append(_load_or_fit(CF_DIR / "bpr_mf.joblib", BPRMFScorer, "bpr_mf", lambda: BPRMFScorer(factors=64, epochs=10)))

    logger.info("Fitting graph_L30_h1...")
    g_sc = CoRatingGraphScorer(min_coratings=30, max_hops=1, top_k_neighbors=100, max_active_items=4000, chunk_size=512, name="graph_L30_h1").fit(split)
    scorers.append(g_sc)

    # Cached RQ1 content matrices
    tfidf_npz = EMB_DIR / "e4b_tfidf_title_plot.npz"
    if tfidf_npz.exists():
        mat = sparse.load_npz(tfidf_npz).tocsr().astype(np.float32)
        has_c = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
        feats_tf = ContentFeatures("tfidf_title_plot", mat, tuple(f"tf_{i}" for i in range(mat.shape[1])), has_c)
        scorers.append(ProfileMeanCenteredScorer(feats_tf, name="tfidf_title_plot").fit(split))
        logger.info("Loaded cached tfidf_title_plot (%s)", mat.shape)

    minilm_npy = EMB_DIR / "e4d_all-MiniLM-L6-v2_full.npy"
    if minilm_npy.exists():
        mat_m = np.load(minilm_npy).astype(np.float32)
        has_m = np.linalg.norm(mat_m, axis=1) > 1e-8
        feats_m = ContentFeatures("minilm_full", mat_m, tuple(f"emb_{i}" for i in range(mat_m.shape[1])), has_m)
        scorers.append(ProfileMeanCenteredScorer(feats_m, name="minilm_full").fit(split))
        logger.info("Loaded cached minilm_full (%s)", mat_m.shape)

    logger.info("Fitting train_tags_tfidf (strictly < %s)...", global_t1)
    t_sc = TrainTagTFIDFScorer(raw_tags, global_cutoff=global_t1, max_features=20_000, min_df=2, enforce_user_cutoff=True, name="train_tags_tfidf").fit(split)
    scorers.append(t_sc)

    pop_sc = GlobalPopularityScorer().fit(split)
    pop_sc.name = "global_pop"
    return scorers, pop_sc


def _run_split_candidates(
    part: str,
    users: list[int],
    gen: CandidateGenerator,
    split: Any,
    ckpt: CheckpointManager,
    out_path: Path,
) -> dict[str, Any]:
    """Build sharded candidate table for ``part`` with atomic per-shard resume."""
    t0 = time.perf_counter()
    shard_dir = OUT_DIR / f"shards_{part}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    seen_map = split.seen_items_by_user(include_val=(part == "test"))
    rel_map = split.relevant_items_by_user(part=part, threshold=split.relevant_threshold)

    n_shards = (len(users) + SHARD_SIZE - 1) // SHARD_SIZE
    shard_files: list[Path] = []
    agg_pool: list[int] = []
    agg_per_scorer: dict[str, list[float]] = {sl.name: [] for sl in gen.slots}
    agg_union_r: list[float] = []
    agg_union_hr: list[float] = []
    agg_rrf_r200: list[float] = []
    agg_rrf_hr200: list[float] = []
    agg_missing: dict[str, int] = {sl.name: 0 for sl in gen.slots}
    total_rows = 0
    total_skipped = 0

    for si in range(n_shards):
        stage_key = f"{part}_shard_{si:03d}"
        s_path = shard_dir / f"shard_{si:03d}.parquet"
        shard_files.append(s_path)

        if ckpt.is_stage_done(stage_key) and s_path.exists():
            meta = ckpt.load_stage(stage_key)
            assert meta is not None
            agg_pool.extend(meta["pool_sizes"])
            for k, vals in meta["per_scorer_recalls"].items():
                agg_per_scorer[k].extend(vals)
            agg_union_r.extend(meta["union_recalls"])
            agg_union_hr.extend(meta["union_hrs"])
            agg_rrf_r200.extend(meta["rrf_recalls_k"])
            agg_rrf_hr200.extend(meta["rrf_hrs_k"])
            for k, cnt in meta["missing_counts"].items():
                agg_missing[k] += int(cnt)
            total_rows += int(meta["total_cand_rows"])
            total_skipped += int(meta["n_users_skipped_no_relevant"])
            logger.info("Resumed %s (%d/%d shards)", stage_key, si + 1, n_shards)
            continue

        ts = time.perf_counter()
        s_users = users[si * SHARD_SIZE : (si + 1) * SHARD_SIZE]
        frames: list[pd.DataFrame] = []
        sh_meta: dict[str, Any] = {
            "pool_sizes": [],
            "per_scorer_recalls": {sl.name: [] for sl in gen.slots},
            "union_recalls": [],
            "union_hrs": [],
            "rrf_recalls_k": [],
            "rrf_hrs_k": [],
            "missing_counts": {sl.name: 0 for sl in gen.slots},
            "total_cand_rows": 0,
            "n_users_skipped_no_relevant": 0,
        }
        for bs in range(0, len(s_users), BATCH_SIZE):
            bu = s_users[bs : bs + BATCH_SIZE]
            df_b, st_b = gen.generate_batch(
                bu,
                seen_map=seen_map,
                rel_map=rel_map,
                part=part,
                inject_positives=False,
                recall_k=RECALL_K,
            )
            if not df_b.empty:
                frames.append(df_b)
            sh_meta["pool_sizes"].extend(st_b["pool_sizes"])
            for k, vals in st_b["per_scorer_recalls"].items():
                sh_meta["per_scorer_recalls"][k].extend(vals)
            sh_meta["union_recalls"].extend(st_b["union_recalls"])
            sh_meta["union_hrs"].extend(st_b["union_hrs"])
            sh_meta["rrf_recalls_k"].extend(st_b["rrf_recalls_k"])
            sh_meta["rrf_hrs_k"].extend(st_b["rrf_hrs_k"])
            for k, cnt in st_b["missing_counts"].items():
                sh_meta["missing_counts"][k] += int(cnt)
            sh_meta["total_cand_rows"] += int(st_b["total_cand_rows"])
            sh_meta["n_users_skipped_no_relevant"] += int(st_b["n_users_skipped_no_relevant"])

        shard_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        tmp_p = s_path.with_suffix(".parquet.tmp")
        shard_df.to_parquet(tmp_p, index=False, compression="zstd")
        tmp_p.replace(s_path)
        ckpt.save_stage(stage_key, sh_meta)

        agg_pool.extend(sh_meta["pool_sizes"])
        for k, vals in sh_meta["per_scorer_recalls"].items():
            agg_per_scorer[k].extend(vals)
        agg_union_r.extend(sh_meta["union_recalls"])
        agg_union_hr.extend(sh_meta["union_hrs"])
        agg_rrf_r200.extend(sh_meta["rrf_recalls_k"])
        agg_rrf_hr200.extend(sh_meta["rrf_hrs_k"])
        for k, cnt in sh_meta["missing_counts"].items():
            agg_missing[k] += int(cnt)
        total_rows += int(sh_meta["total_cand_rows"])
        total_skipped += int(sh_meta["n_users_skipped_no_relevant"])
        logger.info(
            "Saved %s (%d/%d): rows=%d | union_rec=%.4f | rrf@200=%.4f | mean_pool=%.1f [%.1fs]",
            stage_key, si + 1, n_shards, sh_meta["total_cand_rows"],
            float(np.mean(sh_meta["union_recalls"])) if sh_meta["union_recalls"] else 0.0,
            float(np.mean(sh_meta["rrf_recalls_k"])) if sh_meta["rrf_recalls_k"] else 0.0,
            float(np.mean(sh_meta["pool_sizes"])) if sh_meta["pool_sizes"] else 0.0,
            time.perf_counter() - ts,
        )

    # Concatenate shards into one single Parquet table using streaming ParquetWriter (low RAM!)
    logger.info("Merging %d shards into %s...", len(shard_files), out_path)
    tmp_out = out_path.with_suffix(".parquet.tmp")
    writer: pq.ParquetWriter | None = None
    try:
        for sf in shard_files:
            tbl = pq.read_table(sf)
            if writer is None:
                writer = pq.ParquetWriter(tmp_out, tbl.schema, compression="zstd")
            writer.write_table(tbl)
    finally:
        if writer is not None:
            writer.close()
    tmp_out.replace(out_path)

    pool_arr = np.asarray(agg_pool, dtype=np.float64)
    per_scorer_summary = {
        k: {
            "recall@200": round(float(np.mean(vals)), 5) if vals else 0.0,
            "missing_rate": round(float(agg_missing[k] / max(1, total_rows)), 5),
        }
        for k, vals in agg_per_scorer.items()
    }
    return {
        "part": part,
        "output_parquet": str(out_path),
        "parquet_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "n_users_requested": len(users),
        "n_users_evaluated": len(agg_union_r),
        "n_users_skipped_no_relevant": total_skipped,
        "total_candidate_rows": total_rows,
        "pool_size_mean": round(float(pool_arr.mean()), 2),
        "pool_size_median": round(float(np.median(pool_arr)), 1),
        "pool_size_p95": round(float(np.percentile(pool_arr, 95)), 1),
        "pool_size_max": int(pool_arr.max()),
        "union_recall": round(float(np.mean(agg_union_r)), 5),
        "union_hr": round(float(np.mean(agg_union_hr)), 5),
        "rrf_combined_recall@200": round(float(np.mean(agg_rrf_r200)), 5),
        "rrf_combined_hr@200": round(float(np.mean(agg_rrf_hr200)), 5),
        "per_scorer": per_scorer_summary,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle...")
    bundle = _load_bundle_fast(cfg)
    raw_tags = bundle.tags
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    global_t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"

    scorers, pop_sc = _load_stage1_scorers(split, raw_tags, global_t1)
    masks: dict[str, np.ndarray] = {}
    for s in scorers + [pop_sc]:
        m = infer_scorable_item_mask(s, split)
        masks[s.name] = m
        logger.info("Scorable items %-18s: %6d / %d", s.name, int(m.sum()), split.n_items)

    gen = CandidateGenerator(
        scorers,
        per_scorer_k=PER_SCORER_K,
        max_candidates=None,  # keep FULL union pool (no forced truncation!)
        popular_scorer=pop_sc,
        popular_k=POPULAR_K,
        scorable_masks=masks,
    )

    val_users, _ = sample_eval_users(split.eval_users("val"), sample_n=VAL_SAMPLE_N, seed=SAMPLE_SEED)
    test_users, _ = sample_eval_users(split.eval_users("test"), sample_n=TEST_SAMPLE_N, seed=SAMPLE_SEED)

    val_sum = _run_split_candidates("val", val_users, gen, split, ckpt, OUT_DIR / "candidates_val_s5k.parquet")
    test_sum = _run_split_candidates("test", test_users, gen, split, ckpt, OUT_DIR / "candidates_test_s10k.parquet")

    # Write markdown + JSON report
    lines = [
        "# Stage 1 → Stage 2 Candidate Generation & `Recall@200` Report — ML-20M",
        "",
        f"> **Candidate recipe:** Union of top-`{PER_SCORER_K}` unseen items from each of `{len(scorers)}` headline-safe base scorers + top-`{POPULAR_K}` popular share (`global_pop`).",
        "> **No positive injection:** `inject_positives=False` enforced by hard guard on `val` and `test`.",
        "> **No leaky Genome:** `ALLOW_IN_HEADLINE=False` enforced by hard guard.",
        "> **Missing values (Rule 4):** unscorable entries keep `score=NaN`, `rank=-1`, `missing=1` (never filled with `0`).",
        "",
    ]
    for s in (val_sum, test_sum):
        lines.extend([
            f"## `{s['part']}` Split (`sampled users n={s['n_users_requested']:,}, seed={SAMPLE_SEED}`)",
            "",
            f"- **Saved table:** `{s['output_parquet']}` (`{s['parquet_mb']} MB`, `{s['total_candidate_rows']:,}` candidate rows)",
            f"- **Users evaluated:** `{s['n_users_evaluated']:,}` (`{s['n_users_skipped_no_relevant']:,}` skipped with zero relevant items)",
            f"- **Union pool size:** mean **`{s['pool_size_mean']}`**, median `{s['pool_size_median']}`, p95 `{s['pool_size_p95']}`, max `{s['pool_size_max']}`",
            f"- **Combined FULL union pool recall:** **`{s['union_recall']:.5f}`** (HR: `{s['union_hr']:.5f}`)",
            f"- **Combined RRF top-200 `Recall@200`:** **`{s['rrf_combined_recall@200']:.5f}`** (HR@200: `{s['rrf_combined_hr@200']:.5f}`)",
            "",
            "| Base Scorer | Scorable Items | `Recall@200` | Missing Rate in Pool |",
            "| --- | ---: | ---: | ---: |",
        ])
        for name, info in sorted(s["per_scorer"].items(), key=lambda kv: kv[1]["recall@200"], reverse=True):
            n_sc = int(masks[name].sum())
            lines.append(f"| `{name}` | {n_sc:,} | **{info['recall@200']:.5f}** | {info['missing_rate']:.4f} |")
        lines.append("")

    lines.append(f"- Total elapsed: `{time.perf_counter() - t_all:.1f}s`")
    lines.append("")
    Path("reports/candidates_recall200.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/candidates_recall200.json").write_text(
        json.dumps({"config": {"per_scorer_k": PER_SCORER_K, "popular_k": POPULAR_K, "recall_k": RECALL_K}, "val": val_sum, "test": test_sum}, indent=2),
        encoding="utf-8",
    )
    logger.info("Done! Wrote reports/candidates_recall200.md in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
