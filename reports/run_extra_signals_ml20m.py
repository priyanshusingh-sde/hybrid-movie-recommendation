"""ML-20M benchmark for extra signals with atomic checkpointing & ON/OFF ablations.

Checkpoint directory: artifacts/checkpoints/extra_signals_ml20m/
Every completed signal saves atomically via CheckpointManager so any interrupted run
resumes directly from the last completed signal instead of starting over.

Strict Rules:
- Validation split ONLY for all comparisons & ON/OFF blend weights (Rule 2).
- Tags strictly filtered to timestamp < global_t1 (2008-01-01 UTC) AND <= user train cutoff.
- Demographics (age/gender) explicitly disabled on ML-20M (ML-100K/1M only).
- Tag Genome similarity reported in a SEPARATE ablation section (NEVER in headline model!).
- VADER sentiment explicitly reported as skipped (no licensed review text source).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.checkpoint import CheckpointManager
from recsys.config import load_config
from recsys.data.splits import split_dataset
from recsys.eval.protocol import FullCatalogEvaluator, sample_eval_users
from recsys.eval.ranking import ndcg_at_k, recall_at_k
from recsys.eval.runner import _load_bundle_fast
from recsys.features.content import GenreFeatureBuilder
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.cf import EASEScorer
from recsys.models.extra_signals import (
    CoRatingGraphScorer,
    GenreJaccardScorer,
    GenomeAblationScorer,
    TrainTagTFIDFScorer,
    check_vader_review_availability,
    demographics_supported,
)
from recsys.seed import set_seed

logger = get_logger("recsys.reports.extra_signals")

VAL_SAMPLE_N = 2_000
SAMPLE_SEED = 42
CKPT_DIR = Path("artifacts/checkpoints/extra_signals_ml20m")
BLEND_ALPHAS = (0.05, 0.10, 0.20, 0.30)


def _row_minmax_norm(mat: np.ndarray) -> np.ndarray:
    mn = mat.min(axis=1, keepdims=True)
    mx = mat.max(axis=1, keepdims=True)
    span = mx - mn
    return np.where(span > 1e-8, (mat - mn) / np.maximum(span, 1e-8), 0.0).astype(np.float32)


def _eval_blend_on_off(
    anchor_scores: list[np.ndarray],
    signal: BaseScorer,
    split: Any,
    val_users: list[int],
    *,
    seen_map: dict[int, set[int]],
    rel_map: dict[int, set[int]],
    alphas: tuple[float, ...] = BLEND_ALPHAS,
) -> dict[str, Any]:
    """Compare OFF (anchor alone) vs ON (anchor + alpha * signal) on cached validation batches."""
    batch_size = 256
    ndcg_by_a: dict[float, list[float]] = {a: [] for a in alphas}
    rec_by_a: dict[float, list[float]] = {a: [] for a in alphas}

    for bi, start in enumerate(range(0, len(val_users), batch_size)):
        bu = np.asarray(val_users[start : start + batch_size], dtype=np.int32)
        base_n = anchor_scores[bi]
        sig_n = _row_minmax_norm(signal.score_batch(bu))

        for alpha in alphas:
            blended = (1.0 - alpha) * base_n + alpha * sig_n
            for ri, u in enumerate(bu.tolist()):
                rel = rel_map.get(u, set())
                if not rel:
                    continue
                row = blended[ri].copy()
                exc = seen_map.get(u)
                if exc:
                    row[np.fromiter(exc, dtype=np.int64, count=len(exc))] = -np.inf
                idx = np.argpartition(row, -10)[-10:]
                order = np.lexsort((idx, -row[idx]))
                top10 = idx[order].astype(np.int32).tolist()
                ndcg_by_a[alpha].append(ndcg_at_k(top10, rel, 10))
                rec_by_a[alpha].append(recall_at_k(top10, rel, 10))

    best_a = max(alphas, key=lambda a: float(np.mean(ndcg_by_a[a])))
    return {
        "best_alpha": best_a,
        "on_ndcg@10": round(float(np.mean(ndcg_by_a[best_a])), 5),
        "on_recall@10": round(float(np.mean(rec_by_a[best_a])), 5),
        "by_alpha": {str(a): round(float(np.mean(ndcg_by_a[a])), 5) for a in alphas},
    }


def _eval_anchor_only(
    anchor_scores: list[np.ndarray],
    val_users: list[int],
    *,
    seen_map: dict[int, set[int]],
    rel_map: dict[int, set[int]],
) -> tuple[float, float]:
    ndcgs: list[float] = []
    recs: list[float] = []
    batch_size = 256
    for bi, start in enumerate(range(0, len(val_users), batch_size)):
        bu = np.asarray(val_users[start : start + batch_size], dtype=np.int32)
        base_n = anchor_scores[bi]
        for ri, u in enumerate(bu.tolist()):
            rel = rel_map.get(u, set())
            if not rel:
                continue
            row = base_n[ri].copy()
            exc = seen_map.get(u)
            if exc:
                row[np.fromiter(exc, dtype=np.int64, count=len(exc))] = -np.inf
            idx = np.argpartition(row, -10)[-10:]
            order = np.lexsort((idx, -row[idx]))
            top10 = idx[order].astype(np.int32).tolist()
            ndcgs.append(ndcg_at_k(top10, rel, 10))
            recs.append(recall_at_k(top10, rel, 10))
    return round(float(np.mean(ndcgs)), 5), round(float(np.mean(recs)), 5)


def main() -> None:
    t_all = time.perf_counter()
    cfg = load_config("configs/ml20m.yaml")
    set_seed(cfg.split.seed)
    ckpt = CheckpointManager(CKPT_DIR, keep_last=5, fmt="joblib")

    logger.info("Loading ML-20M processed bundle (tags + genome enabled)...")
    bundle = _load_bundle_fast(cfg)
    raw_tags = bundle.tags
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = GenreFeatureBuilder().fit_transform(split)
    evaluator = FullCatalogEvaluator(cfg.eval, diversity_features=genre_feats, batch_size=256)

    val_users, _ = sample_eval_users(split.eval_users("val"), sample_n=VAL_SAMPLE_N, seed=SAMPLE_SEED)
    seen_map = split.seen_items_by_user(include_val=False)
    rel_map = split.relevant_items_by_user(part="val", threshold=split.relevant_threshold)

    # --- Anchor model (EASE) for ON/OFF blend ablation ---
    ease_path = Path("artifacts/cf_ml20m/ease.joblib")
    if ease_path.exists():
        logger.info("Loading cached EASE anchor from %s", ease_path)
        anchor = EASEScorer.load(ease_path)
    else:
        logger.info("Fitting EASE anchor (l2_reg=500, max_items=3000)...")
        anchor = EASEScorer(l2_reg=500.0, max_items=3000).fit(split)

    anchor_norm_batches = [
        _row_minmax_norm(anchor.score_batch(np.asarray(val_users[s : s + 256], dtype=np.int32)))
        for s in range(0, len(val_users), 256)
    ]
    off_ndcg, off_rec = _eval_anchor_only(anchor_norm_batches, val_users, seen_map=seen_map, rel_map=rel_map)
    logger.info("Anchor OFF (EASE alone) val NDCG@10=%.5f | Recall@10=%.5f", off_ndcg, off_rec)

    def run_signal_stage(stage_key: str, builder_fn: Any, *, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        if ckpt.is_stage_done(stage_key):
            cached = ckpt.load_stage(stage_key)
            assert cached is not None
            logger.info("Resumed stage '%s' from checkpoint (val NDCG@10=%.5f)", stage_key, cached["standalone_ndcg@10"])
            return cached

        t0 = time.perf_counter()
        scorer: BaseScorer = builder_fn()
        scorer.fit(split)
        rep = evaluator.evaluate(scorer, split, part="val", sample_n_users=VAL_SAMPLE_N, sample_seed=SAMPLE_SEED)
        blend = _eval_blend_on_off(anchor_norm_batches, scorer, split, val_users, seen_map=seen_map, rel_map=rel_map)
        result: dict[str, Any] = {
            "stage": stage_key,
            "model_name": scorer.name,
            "standalone_ndcg@10": rep.metrics["ndcg@10"],
            "standalone_recall@10": rep.metrics["recall@10"],
            "standalone_recall@20": rep.metrics["recall@20"],
            "coverage@10": rep.metrics["coverage@10"],
            "novelty@10": rep.metrics["novelty@10"],
            "gini@10": rep.metrics["gini@10"],
            "cold_ndcg@10": rep.slices["item_warmth"]["cold"]["ndcg@10"],
            "off_ndcg@10": off_ndcg,
            "on_ndcg@10": blend["on_ndcg@10"],
            "on_recall@10": blend["on_recall@10"],
            "delta_ndcg@10": round(blend["on_ndcg@10"] - off_ndcg, 5),
            "best_alpha": blend["best_alpha"],
            "blend_by_alpha": blend["by_alpha"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if hasattr(scorer, "graph_stats_"):
            result["graph_stats"] = scorer.graph_stats_
        if hasattr(scorer, "filter_stats_"):
            result["tag_filter_stats"] = scorer.filter_stats_
        if hasattr(scorer, "n_genome_items_"):
            result["n_genome_items"] = scorer.n_genome_items_
        if extra_meta:
            result.update(extra_meta)
        ckpt.save_stage(stage_key, result)
        logger.info(
            "Stage %-22s | solo NDCG=%.5f | Cov=%.4f | OFF=%.5f -> ON=%.5f (Δ=%+.5f @ α=%.2f) [%.1fs]",
            stage_key, result["standalone_ndcg@10"], result["coverage@10"],
            off_ndcg, result["on_ndcg@10"], result["delta_ndcg@10"], result["best_alpha"], result["elapsed_s"],
        )
        return result

    # --- 1. Co-rating Graph sweep: L in {10, 20, 30, 40}, 2-hop normalized path products ---
    graph_rows: list[dict[str, Any]] = []
    for L in (10, 20, 30, 40):
        row = run_signal_stage(
            f"graph_L{L}_h2",
            lambda _l=L: CoRatingGraphScorer(min_coratings=_l, max_hops=2, hop_decay=0.5, top_k_neighbors=100, max_active_items=4000, chunk_size=512),
        )
        graph_rows.append(row)

    # Hop ablation (1, 2, 3 hops) on best L from val standalone NDCG@10
    best_g_row = max(graph_rows, key=lambda r: r["standalone_ndcg@10"])
    best_L = int(best_g_row["graph_stats"]["min_coratings_L"])
    hop_rows: list[dict[str, Any]] = []
    for h in (1, 2, 3):
        if h == 2:
            hop_rows.append(best_g_row)
        else:
            hop_rows.append(
                run_signal_stage(
                    f"graph_L{best_L}_h{h}",
                    lambda _l=best_L, _h=h: CoRatingGraphScorer(min_coratings=_l, max_hops=_h, hop_decay=0.5, top_k_neighbors=100, max_active_items=4000, chunk_size=512),
                )
            )

    # --- 2. Genre-preference Jaccard similarity ---
    genre_row = run_signal_stage("genre_jaccard", lambda: GenreJaccardScorer())

    # --- 3. Training-period tags ONLY (strictly before global_t1 = 2008-01-01 UTC) ---
    global_t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"
    tag_row = run_signal_stage(
        "train_tags_tfidf_pre_t1",
        lambda: TrainTagTFIDFScorer(raw_tags, global_cutoff=global_t1, max_features=20_000, min_df=2, enforce_user_cutoff=True),
    )

    # --- 4. SEPARATE ABLATION: Tag Genome (LEAKAGE WARNING — NEVER IN HEADLINE MODEL!) ---
    genome_row = run_signal_stage(
        "genome_ablation_ONLY",
        lambda: GenomeAblationScorer(center=True, zscore=True),
        extra_meta={"is_leaky_ablation": True, "allow_in_headline": False},
    )

    # --- 5. Honest status checks for ML-20M excluded optional signals ---
    demo_supported = demographics_supported(cfg.dataset.name)
    vader_status = check_vader_review_availability()

    # --- Write markdown + JSON report ---
    lines = [
        "# Extra Signals & ON/OFF Ablation Report — ML-20M",
        "",
        f"> **Evaluation protocol:** Validation split only (`sampled users n={VAL_SAMPLE_N:,}, seed={SAMPLE_SEED}`). Test window untouched (Rule 2).",
        f"> **Anchor model for ON/OFF delta:** frozen `EASE` (`l2_reg=500`, top 3k items), OFF val `NDCG@10 = {off_ndcg:.5f}`, `Recall@10 = {off_rec:.5f}`.",
        f"> **Checkpointing:** Every completed signal saved atomically under `artifacts/checkpoints/extra_signals_ml20m/`.",
        "",
        "## 1. Co-Rating Graph Sweep (`L ∈ {10, 20, 30, 40}`, 2-hop normalised path products)",
        "",
        "| Signal | Active Nodes | Directed Edges | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in graph_rows:
        gs = r.get("graph_stats", {})
        lines.append(
            f"| `{r['model_name']}` | {gs.get('n_active_nodes', 0):,} | {gs.get('n_edges', 0):,} | "
            f"{r['standalone_ndcg@10']:.5f} | {r['standalone_recall@10']:.5f} | {r['coverage@10']:.5f} | "
            f"{r['off_ndcg@10']:.5f} | {r['on_ndcg@10']:.5f} | **{r['delta_ndcg@10']:+.5f}** | {r['best_alpha']:.2f} |"
        )

    lines.extend([
        "",
        f"### Walk-Length Ablation at Best `L = {best_L}` (`max_hops ∈ {{1, 2, 3}}`, `hop_decay=0.5`)",
        "",
        "| Signal | Hops | Standalone NDCG@10 | Recall@10 | Coverage@10 | ON (EASE + sig) | **Δ NDCG@10** | Best α |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in sorted(hop_rows, key=lambda x: x["graph_stats"]["max_hops"]):
        lines.append(
            f"| `{r['model_name']}` | {r['graph_stats']['max_hops']} | {r['standalone_ndcg@10']:.5f} | "
            f"{r['standalone_recall@10']:.5f} | {r['coverage@10']:.5f} | {r['on_ndcg@10']:.5f} | "
            f"**{r['delta_ndcg@10']:+.5f}** | {r['best_alpha']:.2f} |"
        )

    tfs = tag_row.get("tag_filter_stats", {})
    lines.extend([
        "",
        "## 2. Headline-Safe Feature Signals (ON vs. OFF)",
        "",
        "| Signal | Status | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `{genre_row['model_name']}` | ON (evaluated) | {genre_row['standalone_ndcg@10']:.5f} | {genre_row['standalone_recall@10']:.5f} | {genre_row['coverage@10']:.5f} | {genre_row['off_ndcg@10']:.5f} | {genre_row['on_ndcg@10']:.5f} | **{genre_row['delta_ndcg@10']:+.5f}** | {genre_row['best_alpha']:.2f} |",
        f"| `{tag_row['model_name']}` | ON (`<{global_t1}`) | {tag_row['standalone_ndcg@10']:.5f} | {tag_row['standalone_recall@10']:.5f} | {tag_row['coverage@10']:.5f} | {tag_row['off_ndcg@10']:.5f} | {tag_row['on_ndcg@10']:.5f} | **{tag_row['delta_ndcg@10']:+.5f}** | {tag_row['best_alpha']:.2f} |",
        f"| `demographic_age_gender` | OFF (ML-20M unsupported) | — | — | — | {off_ndcg:.5f} | — | — | — |",
        f"| `vader_review_sentiment` | OFF (skipped) | — | — | — | {off_ndcg:.5f} | — | — | — |",
        "",
        f"- **Training-period tag filter (`timestamp < {global_t1}` and `<= user_train_cutoff`):** kept **`{tfs.get('n_after', 0):,} / {tfs.get('n_before', 0):,}`** tags (`{tfs.get('n_dropped_future', 0):,}` dropped as post-cutoff).",
        f"- **Demographics (`age`, `gender`):** `supported={demo_supported}` on `{cfg.dataset.name}` (enabled for `ML-100K` and `ML-1M` only, enforced by `ValueError` guard).",
        f"- **VADER review sentiment:** `{vader_status['reason']}`",
        "",
        "## 3. SEPARATE ABLATION — Tag Genome Similarity (POTENTIAL FULL-DATASET LEAKAGE!)",
        "",
        "> **WARNING:** GroupLens computed `genome_scores.csv` from the **entire** dataset (including future ratings/tags after the split cutoff). **NEVER include Genome in any headline model or Stage 2 final blend.**",
        "",
        "| Signal | Movies Covered | Headline Allowed? | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `{genome_row['model_name']}` | {genome_row.get('n_genome_items', 0):,} | **NO (`ALLOW_IN_HEADLINE=False`)** | {genome_row['standalone_ndcg@10']:.5f} | {genome_row['standalone_recall@10']:.5f} | {genome_row['coverage@10']:.5f} | {genome_row['off_ndcg@10']:.5f} | {genome_row['on_ndcg@10']:.5f} | **{genome_row['delta_ndcg@10']:+.5f}** | {genome_row['best_alpha']:.2f} |",
        "",
        f"- Total elapsed: `{time.perf_counter() - t_all:.1f}s`",
        "",
    ])
    Path("reports/extra_signals_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    Path("reports/extra_signals_summary.json").write_text(
        json.dumps(
            {
                "anchor_off": {"model": "ease", "val_ndcg@10": off_ndcg, "val_recall@10": off_rec},
                "graph_L_sweep": graph_rows,
                "graph_hop_ablation": hop_rows,
                "genre_jaccard": genre_row,
                "train_tags_tfidf": tag_row,
                "genome_ablation_ONLY": genome_row,
                "demographics_supported": demo_supported,
                "vader_sentiment": vader_status,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote reports/extra_signals_ablation.md in %.1fs", time.perf_counter() - t_all)


if __name__ == "__main__":
    main()
