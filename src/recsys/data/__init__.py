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
    "format_imdb_id",
    "ingest_to_parquet",
    "load_dataset",
    "normalize_tag_text",
    "parse_timestamps_utc",
    "split_dataset",
]
