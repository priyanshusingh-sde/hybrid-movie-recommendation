"""Unified dataset loading, canonical schema, and leak-free splitting."""

from recsys.data.loaders import load_dataset
from recsys.data.schema import DatasetBundle, SplitBundle
from recsys.data.splits import split_dataset

__all__ = ["DatasetBundle", "SplitBundle", "load_dataset", "split_dataset"]
