"""Serving interfaces, versioned bundle export/loading, and stateless online recommender."""

from recsys.serve.bundle import (
    BUNDLE_VERSION,
    DEMOGRAPHIC_FEATURES,
    ServingBundle,
    export_serving_bundle,
    load_serving_bundle,
)
from recsys.serve.recommender import (
    OnlineRecommender,
    RecommendationFilters,
    RecommendationReason,
    RecommendedItem,
)

__all__ = [
    "BUNDLE_VERSION",
    "DEMOGRAPHIC_FEATURES",
    "OnlineRecommender",
    "RecommendationFilters",
    "RecommendationReason",
    "RecommendedItem",
    "ServingBundle",
    "export_serving_bundle",
    "load_serving_bundle",
]
