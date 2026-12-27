"""Unified dataset loading, streaming Parquet adapter, schema, and leak-free splits.

Uses lazy imports (PEP 562) so running ``python -m recsys.data.split_protocols``
never emits a runpy RuntimeWarning.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "EXPECTED_SCHEMAS": ("recsys.data.adapter", "EXPECTED_SCHEMAS"),
    "GENOME_SCORES_SCHEMA": ("recsys.data.adapter", "GENOME_SCORES_SCHEMA"),
    "GENOME_TAGS_SCHEMA": ("recsys.data.adapter", "GENOME_TAGS_SCHEMA"),
    "LINKS_SCHEMA": ("recsys.data.adapter", "LINKS_SCHEMA"),
    "ML20M_PUBLISHED_REFERENCE": ("recsys.data.adapter", "ML20M_PUBLISHED_REFERENCE"),
    "MOVIES_SCHEMA": ("recsys.data.adapter", "MOVIES_SCHEMA"),
    "RATINGS_SCHEMA": ("recsys.data.adapter", "RATINGS_SCHEMA"),
    "TAGS_SCHEMA": ("recsys.data.adapter", "TAGS_SCHEMA"),
    "ValidationReport": ("recsys.data.adapter", "ValidationReport"),
    "format_imdb_id": ("recsys.data.adapter", "format_imdb_id"),
    "ingest_to_parquet": ("recsys.data.adapter", "ingest_to_parquet"),
    "parse_timestamps_utc": ("recsys.data.adapter", "parse_timestamps_utc"),
    "DataCleaner": ("recsys.data.cleaning", "DataCleaner"),
    "clean_dataset": ("recsys.data.cleaning", "clean_dataset"),
    "clean_title_and_year": ("recsys.data.cleaning", "clean_title_and_year"),
    "normalize_tag_text": ("recsys.data.cleaning", "normalize_tag_text"),
    "DatasetLoader": ("recsys.data.loaders", "DatasetLoader"),
    "load_dataset": ("recsys.data.loaders", "load_dataset"),
    "DatasetBundle": ("recsys.data.schema", "DatasetBundle"),
    "SplitBundle": ("recsys.data.schema", "SplitBundle"),
    "cold_user_split": ("recsys.data.split_protocols", "cold_user_split"),
    "compute_cold_item_stats": ("recsys.data.split_protocols", "compute_cold_item_stats"),
    "compute_split_counts": ("recsys.data.split_protocols", "compute_split_counts"),
    "generate_all_split_manifests": ("recsys.data.split_protocols", "generate_all_split_manifests"),
    "global_time_split": ("recsys.data.split_protocols", "global_time_split"),
    "primary_chronological_user_split": ("recsys.data.split_protocols", "primary_chronological_user_split"),
    "random_80_10_10_split": ("recsys.data.split_protocols", "random_80_10_10_split"),
    "DatasetSplitter": ("recsys.data.splits", "DatasetSplitter"),
    "split_dataset": ("recsys.data.splits", "split_dataset"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'recsys.data' has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value
