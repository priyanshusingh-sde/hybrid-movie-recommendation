"""Full-catalogue ranking metrics and RQ5 beyond-accuracy metrics."""

from recsys.eval.beyond_accuracy import (
    catalog_coverage,
    gini_index,
    intra_list_diversity,
    mean_novelty,
    mean_popularity,
)
from recsys.eval.protocol import EvalReport, FullCatalogEvaluator
from recsys.eval.ranking import (
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "EvalReport",
    "FullCatalogEvaluator",
    "catalog_coverage",
    "gini_index",
    "hit_rate_at_k",
    "intra_list_diversity",
    "map_at_k",
    "mean_novelty",
    "mean_popularity",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
