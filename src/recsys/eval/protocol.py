"""Full-catalogue evaluation runner enforcing Rules 1, 2, 3, and 6."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from recsys.config import EvalConfig
from recsys.data.schema import SplitBundle, SplitPart
from recsys.features.content import ContentFeatures
from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    long_tail_share,
    mean_novelty,
    mean_popularity,
)
from recsys.eval.ranking import (
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recsys.models.base import BaseScorer


@dataclass(frozen=True)
class EvalReport:
    """Structured result of a single full-catalogue evaluation run."""

    model_name: str
    dataset_name: str
    split_strategy: str
    part: SplitPart
    is_diagnostic_e6: bool
    n_users_evaluated: int
    n_users_skipped_no_relevant: int
    metrics: dict[str, float]


class FullCatalogEvaluator:
    """Evaluate any BaseScorer over the entire item catalogue with seen masking."""

    def __init__(
        self,
        eval_cfg: EvalConfig,
        *,
        diversity_features: ContentFeatures | None = None,
    ) -> None:
        self.eval_cfg = eval_cfg
        self.diversity_features = diversity_features

    def evaluate(
        self,
        scorer: BaseScorer,
        split: SplitBundle,
        *,
        part: SplitPart = "val",
        max_users: int | None = None,
    ) -> EvalReport:
        if part == "test":
            test_count = split.mark_test_evaluated()
            if test_count > 1:
                warnings.warn(
                    f"Rule 2 notice: test split evaluated {test_count} times on SplitBundle '{split.name}'. "
                    "Ensure test is used only once per final model.",
                    stacklevel=2,
                )

        include_val = part == "test" and self.eval_cfg.mask_val_in_test
        seen_map = split.seen_items_by_user(include_val=include_val)
        rel_map = split.relevant_items_by_user(part=part, threshold=self.eval_cfg.relevant_threshold)
        users = split.eval_users(part=part)
        if max_users is not None:
            users = users[:max_users]

        max_k = max(self.eval_cfg.ks)
        per_metric_values: dict[str, list[float]] = {}
        for k in self.eval_cfg.ks:
            for m in ("ndcg", "recall", "precision", "hit_rate", "map", "mrr"):
                per_metric_values[f"{m}@{k}"] = []

        # Train-only popularity counts for RQ5 novelty & popularity bias (Rule 1)
        train_counts = np.bincount(
            split.train["item_idx"].to_numpy(dtype=np.int32), minlength=split.n_items
        ).astype(np.float64)
        n_train = int(len(split.train))

        recs_at_10: list[list[int]] = []
        ild_at_10: list[float] = []
        skipped = 0
        primary_k = 10 if 10 in self.eval_cfg.ks else max_k

        for u in users:
            rel = rel_map.get(u, set())
            if self.eval_cfg.exclude_no_relevant_users and not rel:
                skipped += 1
                continue
            top_items, _ = scorer.recommend(u, k=max_k, exclude_items=seen_map.get(u))
            top_list = top_items.tolist()
            for k in self.eval_cfg.ks:
                per_metric_values[f"ndcg@{k}"].append(ndcg_at_k(top_list, rel, k))
                per_metric_values[f"recall@{k}"].append(recall_at_k(top_list, rel, k))
                per_metric_values[f"precision@{k}"].append(precision_at_k(top_list, rel, k))
                per_metric_values[f"hit_rate@{k}"].append(hit_rate_at_k(top_list, rel, k))
                per_metric_values[f"map@{k}"].append(map_at_k(top_list, rel, k))
                per_metric_values[f"mrr@{k}"].append(mrr_at_k(top_list, rel, k))

            sub_p = top_list[:primary_k]
            recs_at_10.append(sub_p)
            if self.diversity_features is not None:
                ild_at_10.append(intra_list_diversity(sub_p, self.diversity_features))

        agg: dict[str, float] = {
            name: float(np.mean(vals)) if vals else 0.0
            for name, vals in per_metric_values.items()
        }
        agg[f"coverage@{primary_k}"] = catalog_coverage(recs_at_10, split.n_items)
        agg[f"gini@{primary_k}"] = gini_index(recs_at_10, split.n_items)
        agg[f"novelty@{primary_k}"] = mean_novelty(recs_at_10, train_counts, n_train)
        agg[f"mean_popularity@{primary_k}"] = mean_popularity(recs_at_10, train_counts)
        agg[f"long_tail_share@{primary_k}"] = long_tail_share(recs_at_10, train_counts)
        if self.diversity_features is not None:
            agg[f"ild@{primary_k}"] = float(np.mean(ild_at_10)) if ild_at_10 else 0.0

        return EvalReport(
            model_name=scorer.name,
            dataset_name=split.name,
            split_strategy=split.strategy,
            part=part,
            is_diagnostic_e6=split.is_diagnostic_e6,
            n_users_evaluated=len(recs_at_10),
            n_users_skipped_no_relevant=skipped,
            metrics=agg,
        )
