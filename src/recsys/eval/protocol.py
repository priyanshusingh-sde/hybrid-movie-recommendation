"""One authoritative full-catalogue evaluator with batching, slices, and per-user export."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from recsys.config import EvalConfig
from recsys.data.schema import SplitBundle, SplitPart
from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    long_tail_share,
    mean_novelty,
    mean_popularity,
)
from recsys.eval.ranking import (
    arhr_at_k,
    f1_at_k,
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.features.content import ContentFeatures
from recsys.models.base import BaseScorer


def user_activity_slice(n_train: int) -> str:
    """Assign user slice from TRAIN interaction count only (Rule 1)."""
    if n_train < 20:
        return "lt_20"
    if n_train <= 50:
        return "20_to_50"
    return "gt_50"


def sample_eval_users(
    users: list[int],
    *,
    sample_n: int | None,
    seed: int = 42,
) -> tuple[list[int], bool]:
    """Deterministically sample eval users; returns ``(selected_users, is_sampled)``."""
    if sample_n is None or sample_n >= len(users):
        return list(users), False
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(users), size=sample_n, replace=False))
    return [users[int(i)] for i in idx], True


def _topk_from_scores_row(scores: np.ndarray, k: int, exclude: set[int] | None) -> list[int]:
    """Full-catalogue Top-K with exact seen-item masking and deterministic tie-break."""
    s = np.array(scores, dtype=np.float32, copy=True)
    if exclude:
        exc = np.fromiter(exclude, dtype=np.int64, count=len(exclude))
        s[exc] = -np.inf
    k_eff = min(k, int(np.isfinite(s).sum()))
    if k_eff <= 0:
        return []
    top_idx = np.argpartition(s, -k_eff)[-k_eff:]
    order = np.lexsort((top_idx, -s[top_idx]))
    return top_idx[order].astype(np.int32).tolist()


@dataclass(frozen=True)
class EvalReport:
    """Structured result of a single full-catalogue evaluation run."""

    model_name: str
    dataset_name: str
    split_strategy: str
    part: SplitPart
    is_diagnostic_e6: bool
    is_sampled_users: bool
    evaluation_label: str
    n_users_total_in_part: int
    n_users_evaluated: int
    n_users_skipped_no_relevant: int
    pct_users_skipped_no_relevant: float
    metrics: dict[str, float]
    slices: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_user_df: pd.DataFrame | None = field(default=None, repr=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "split_strategy": self.split_strategy,
            "part": self.part,
            "is_diagnostic_e6": self.is_diagnostic_e6,
            "is_sampled_users": self.is_sampled_users,
            "evaluation_label": self.evaluation_label,
            "n_users_total_in_part": self.n_users_total_in_part,
            "n_users_evaluated": self.n_users_evaluated,
            "n_users_skipped_no_relevant": self.n_users_skipped_no_relevant,
            "pct_users_skipped_no_relevant": self.pct_users_skipped_no_relevant,
            "metrics": self.metrics,
            "slices": self.slices,
        }


class FullCatalogEvaluator:
    """Single full-catalogue evaluator shared by every model (zero negative sampling)."""

    def __init__(
        self,
        eval_cfg: EvalConfig,
        *,
        diversity_features: ContentFeatures | None = None,
        batch_size: int = 256,
        head_fraction: float = 0.20,
    ) -> None:
        self.eval_cfg = eval_cfg
        self.diversity_features = diversity_features
        self.batch_size = max(1, int(batch_size))
        self.head_fraction = float(head_fraction)

    def evaluate(
        self,
        scorer: BaseScorer,
        split: SplitBundle,
        *,
        part: SplitPart = "val",
        sample_n_users: int | None = None,
        sample_seed: int | None = None,
        save_per_user_path: Path | None = None,
        save_summary_path: Path | None = None,
    ) -> EvalReport:
        if part == "test":
            test_count = split.mark_test_evaluated()
            if test_count > 1:
                warnings.warn(
                    f"Rule 2 notice: test split evaluated {test_count} times on SplitBundle '{split.name}'. "
                    "Ensure test is used only once per final model.",
                    stacklevel=2,
                )

        # Full-catalogue seen masking: on test, mask train + validation (when mask_val_in_test=True)
        include_val = part == "test" and self.eval_cfg.mask_val_in_test
        seen_map = split.seen_items_by_user(include_val=include_val)
        rel_map = split.relevant_items_by_user(part=part, threshold=self.eval_cfg.relevant_threshold)

        all_users = split.eval_users(part=part)
        seed = self.eval_cfg.seed if sample_seed is None else int(sample_seed)
        users, is_sampled = sample_eval_users(all_users, sample_n=sample_n_users, seed=seed)
        eval_label = (
            f"sampled users (n={len(users):,}, seed={seed})"
            if is_sampled
            else f"full {part} users (n={len(users):,})"
        )

        # Train-ONLY counts for popularity bias, novelty, activity slices, warm/cold, head/tail (Rule 1)
        train_item_counts = np.bincount(
            split.train["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items
        ).astype(np.float64)
        train_user_counts = np.bincount(
            split.train["user_idx"].to_numpy(dtype=np.int32), minlength=split.n_users
        ).astype(np.int64)
        n_train = int(len(split.train))

        warm_items = set(np.flatnonzero(train_item_counts > 0).tolist())
        rated_items = np.flatnonzero(train_item_counts > 0)
        head_k = max(1, int(round(len(rated_items) * self.head_fraction))) if rated_items.size else 0
        head_items = (
            set(rated_items[np.argsort(train_item_counts[rated_items])[::-1][:head_k]].tolist())
            if head_k > 0
            else set()
        )

        ks = tuple(sorted(set(self.eval_cfg.ks)))
        max_k = max(ks)
        primary_k = 10 if 10 in ks else max_k

        # Filter users with no relevant item upfront (explicitly counted & excluded from accuracy means)
        eval_users_active: list[int] = []
        skipped = 0
        for u in users:
            rel = rel_map.get(u, set())
            if self.eval_cfg.exclude_no_relevant_users and not rel:
                skipped += 1
            else:
                eval_users_active.append(u)

        per_user_rows: list[dict[str, Any]] = []
        recs_primary: list[list[int]] = []

        # Batched full-catalogue scoring (RAM-friendly for ML-20M)
        for start in range(0, len(eval_users_active), self.batch_size):
            batch_users = np.asarray(eval_users_active[start : start + self.batch_size], dtype=np.int32)
            score_mat = scorer.score_batch(batch_users)
            for row_i, u in enumerate(batch_users.tolist()):
                rel = rel_map.get(u, set())
                top_list = _topk_from_scores_row(score_mat[row_i], max_k, seen_map.get(u))
                sub_p = top_list[:primary_k]
                recs_primary.append(sub_p)

                n_tr_u = int(train_user_counts[u]) if u < len(train_user_counts) else 0
                rec: dict[str, Any] = {
                    "user_idx": int(u),
                    "n_train": n_tr_u,
                    "user_slice": user_activity_slice(n_tr_u),
                    "n_relevant": len(rel),
                }
                for k in ks:
                    rec[f"ndcg@{k}"] = ndcg_at_k(top_list, rel, k)
                    rec[f"recall@{k}"] = recall_at_k(top_list, rel, k)
                    rec[f"precision@{k}"] = precision_at_k(top_list, rel, k)
                    rec[f"f1@{k}"] = f1_at_k(top_list, rel, k)
                    rec[f"hit_rate@{k}"] = hit_rate_at_k(top_list, rel, k)
                    rec[f"map@{k}"] = map_at_k(top_list, rel, k)
                    rec[f"mrr@{k}"] = mrr_at_k(top_list, rel, k)
                    rec[f"arhr@{k}"] = arhr_at_k(top_list, rel, k)

                # Item-group target subsets for warm/cold and head/long-tail slices
                rel_warm = rel & warm_items
                rel_cold = rel - warm_items
                rel_head = rel & head_items
                rel_tail = rel - head_items
                rec["has_warm_rel"] = bool(rel_warm)
                rec["has_cold_rel"] = bool(rel_cold)
                rec["has_head_rel"] = bool(rel_head)
                rec["has_tail_rel"] = bool(rel_tail)
                for lbl, rset in (
                    ("warm", rel_warm),
                    ("cold", rel_cold),
                    ("head", rel_head),
                    ("tail", rel_tail),
                ):
                    rec[f"{lbl}_ndcg@{primary_k}"] = ndcg_at_k(top_list, rset, primary_k) if rset else np.nan
                    rec[f"{lbl}_recall@{primary_k}"] = recall_at_k(top_list, rset, primary_k) if rset else np.nan
                    rec[f"{lbl}_hr@{primary_k}"] = hit_rate_at_k(top_list, rset, primary_k) if rset else np.nan

                if self.diversity_features is not None:
                    rec[f"ild@{primary_k}"] = intra_list_diversity(sub_p, self.diversity_features)
                per_user_rows.append(rec)

        per_user_df = pd.DataFrame(per_user_rows)

        agg: dict[str, float] = {}
        if not per_user_df.empty:
            for k in ks:
                for m in ("ndcg", "recall", "precision", "f1", "hit_rate", "map", "mrr", "arhr"):
                    agg[f"{m}@{k}"] = float(per_user_df[f"{m}@{k}"].mean())
            if self.diversity_features is not None:
                agg[f"ild@{primary_k}"] = float(per_user_df[f"ild@{primary_k}"].mean())
        else:
            for k in ks:
                for m in ("ndcg", "recall", "precision", "f1", "hit_rate", "map", "mrr", "arhr"):
                    agg[f"{m}@{k}"] = 0.0

        agg[f"coverage@{primary_k}"] = catalog_coverage(recs_primary, split.n_items)
        agg[f"gini@{primary_k}"] = gini_index(recs_primary, split.n_items)
        agg[f"novelty@{primary_k}"] = mean_novelty(recs_primary, train_item_counts, n_train)
        agg[f"mean_popularity@{primary_k}"] = mean_popularity(recs_primary, train_item_counts)
        agg[f"long_tail_share@{primary_k}"] = long_tail_share(recs_primary, train_item_counts, head_fraction=self.head_fraction)

        # Compute structured slices
        slices: dict[str, dict[str, Any]] = {"user_activity": {}, "item_warmth": {}, "item_popularity": {}}
        if not per_user_df.empty:
            for sname in ("lt_20", "20_to_50", "gt_50"):
                sub = per_user_df[per_user_df["user_slice"] == sname]
                slices["user_activity"][sname] = {
                    "n_users": int(len(sub)),
                    f"ndcg@{primary_k}": float(sub[f"ndcg@{primary_k}"].mean()) if len(sub) else None,
                    f"recall@{primary_k}": float(sub[f"recall@{primary_k}"].mean()) if len(sub) else None,
                    f"hit_rate@{primary_k}": float(sub[f"hit_rate@{primary_k}"].mean()) if len(sub) else None,
                }
            for lbl in ("warm", "cold"):
                sub = per_user_df[per_user_df[f"has_{lbl}_rel"]]
                slices["item_warmth"][lbl] = {
                    "n_users_with_targets": int(len(sub)),
                    f"ndcg@{primary_k}": float(sub[f"{lbl}_ndcg@{primary_k}"].mean()) if len(sub) else None,
                    f"recall@{primary_k}": float(sub[f"{lbl}_recall@{primary_k}"].mean()) if len(sub) else None,
                    f"hit_rate@{primary_k}": float(sub[f"{lbl}_hr@{primary_k}"].mean()) if len(sub) else None,
                }
            for lbl in ("head", "tail"):
                sub = per_user_df[per_user_df[f"has_{lbl}_rel"]]
                slices["item_popularity"][lbl] = {
                    "n_users_with_targets": int(len(sub)),
                    f"ndcg@{primary_k}": float(sub[f"{lbl}_ndcg@{primary_k}"].mean()) if len(sub) else None,
                    f"recall@{primary_k}": float(sub[f"{lbl}_recall@{primary_k}"].mean()) if len(sub) else None,
                    f"hit_rate@{primary_k}": float(sub[f"{lbl}_hr@{primary_k}"].mean()) if len(sub) else None,
                }

        if save_per_user_path is not None:
            save_per_user_path.parent.mkdir(parents=True, exist_ok=True)
            if save_per_user_path.suffix.lower() == ".parquet":
                pq.write_table(pa.Table.from_pandas(per_user_df, preserve_index=False), save_per_user_path, compression="snappy")
            else:
                per_user_df.to_csv(save_per_user_path, index=False, encoding="utf-8")

        report = EvalReport(
            model_name=scorer.name,
            dataset_name=split.name,
            split_strategy=split.strategy,
            part=part,
            is_diagnostic_e6=split.is_diagnostic_e6,
            is_sampled_users=is_sampled,
            evaluation_label=eval_label,
            n_users_total_in_part=len(users),
            n_users_evaluated=len(eval_users_active),
            n_users_skipped_no_relevant=skipped,
            pct_users_skipped_no_relevant=round(100.0 * skipped / max(1, len(users)), 3),
            metrics=agg,
            slices=slices,
            per_user_df=per_user_df,
        )

        if save_summary_path is not None:
            save_summary_path.parent.mkdir(parents=True, exist_ok=True)
            save_summary_path.write_text(json.dumps(report.to_summary_dict(), indent=2), encoding="utf-8")

        return report
