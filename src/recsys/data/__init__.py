"""Unified dataset loading, streaming Parquet adapter, schema, and leak-free splits."""

from recsys.data.adapter import (
    EXPECTED_SCHEMAS,
    GENOME_SCORES_SCHEMA,
    GENOME_TAGS_SCHEMA,
    LINKS_SCHEMA,
    ML20M_PUBLISHED_REFERENCE,
    MOVIES_SCHEMA,
    RATINGS_SCHEMA,
    TAGS_SCHEMA,
    ValidationReport,
    format_imdb_id,
    ingest_to_parquet,
    parse_timestamps_utc,
)
from recsys.data.cleaning import clean_dataset, clean_title_and_year, normalize_tag_text
from recsys.data.loaders import load_dataset
from recsys.data.schema import DatasetBundle, SplitBundle
from recsys.data.split_protocols import (
    cold_user_split,
    compute_cold_item_stats,
    compute_split_counts,
    generate_all_split_manifests,
    global_time_split,
    primary_chronological_user_split,
    random_80_10_10_split,
)
from recsys.data.splits import split_dataset

__all__ = [
    "EXPECTED_SCHEMAS",
    "GENOME_SCORES_SCHEMA",
    "GENOME_TAGS_SCHEMA",
    "LINKS_SCHEMA",
    "ML20M_PUBLISHED_REFERENCE",
    "MOVIES_SCHEMA",
    "RATINGS_SCHEMA",
    "TAGS_SCHEMA",
    "DatasetBundle",
    "SplitBundle",
    "ValidationReport",
    "clean_dataset",
    "clean_title_and_year",
    "cold_user_split",
    "compute_cold_item_stats",
    "compute_split_counts",
    "format_imdb_id",
    "generate_all_split_manifests",
    "global_time_split",
    "ingest_to_parquet",
    "load_dataset",
    "normalize_tag_text",
    "parse_timestamps_utc",
    "primary_chronological_user_split",
    "random_80_10_10_split",
    "split_dataset",
]
