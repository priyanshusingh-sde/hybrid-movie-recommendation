"""Canonical schema containers for datasets and splits (Rules 1, 2, 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse

SplitPart = Literal["train", "val", "test"]


@dataclass
class DatasetBundle:
    """Canonical representation shared by ML-100K, ML-1M, and ML-20M.

    Missing ratings are never synthesized or filled (Rule 4). Only observed
    interactions appear in ``interactions``.
    """

    name: str
    interactions: pd.DataFrame  # user_id, item_id, rating, timestamp, user_idx, item_idx
    items: pd.DataFrame  # item_id, item_idx, title, genres, year
    user_id_to_idx: dict[int, int]
    item_id_to_idx: dict[int, int]
    tags: pd.DataFrame | None = None  # user_id, item_id, user_idx, item_idx, tag, timestamp
    genome_scores: pd.DataFrame | None = None  # item_idx, tag_id, relevance
    genome_tags: pd.DataFrame | None = None  # tag_id, tag
    links: pd.DataFrame | None = None  # item_id, item_idx, imdb_id, tmdb_id
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.interactions["rating"].isna().any():
            raise ValueError("Rule 4 violation: NaN ratings detected in interactions.")
        if self.interactions[["user_idx", "item_idx"]].isna().any().any():
            raise ValueError("Missing user_idx or item_idx in interactions.")

    @property
    def n_users(self) -> int:
        return len(self.user_id_to_idx)

    @property
    def n_items(self) -> int:
        return len(self.item_id_to_idx)


@dataclass
class SplitBundle:
    """Leak-free train/val/test split bundle.

    Statistics, vocabularies, scalers, and models must be fitted strictly on
    ``train`` and ``train_tags`` (Rule 1). Test is reserved for one final run
    per finalized model (Rule 2).
    """

    name: str
    strategy: str
    is_diagnostic_e6: bool
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    items: pd.DataFrame
    n_users: int
    n_items: int
    relevant_threshold: float
    user_train_cutoff: dict[int, int]
    train_tags: pd.DataFrame | None = None
    genome_scores: pd.DataFrame | None = None
    genome_tags: pd.DataFrame | None = None
    links: pd.DataFrame | None = None
    _test_eval_count: int = 0

    def get_part(self, part: SplitPart) -> pd.DataFrame:
        if part == "train":
            return self.train
        if part == "val":
            return self.val
        if part == "test":
            return self.test
        raise ValueError(f"Unknown split part: {part}")

    def mark_test_evaluated(self) -> int:
        """Increment and return how many times the test split has been queried."""
        self._test_eval_count += 1
        return self._test_eval_count

    def to_sparse_matrix(
        self,
        part: SplitPart = "train",
        *,
        binary_relevant: bool = False,
        dtype: type[np.floating] = np.float32,
    ) -> sparse.csr_matrix:
        """Build a (n_users, n_items) CSR matrix of observed ratings only (Rule 4)."""
        df = self.get_part(part)
        rows = df["user_idx"].to_numpy(dtype=np.int32)
        cols = df["item_idx"].to_numpy(dtype=np.int32)
        if binary_relevant:
            vals = (df["rating"].to_numpy(dtype=np.float32) >= self.relevant_threshold).astype(dtype)
            # Keep only explicit positive interactions in the sparse structure
            mask = vals > 0
            rows, cols, vals = rows[mask], cols[mask], vals[mask]
        else:
            vals = df["rating"].to_numpy(dtype=dtype)
        mat = sparse.csr_matrix((vals, (rows, cols)), shape=(self.n_users, self.n_items), dtype=dtype)
        mat.sum_duplicates()
        return mat

    def seen_items_by_user(self, *, include_val: bool = False) -> dict[int, set[int]]:
        """Map user_idx -> set of seen item_idx values to mask during ranking."""
        frames = [self.train]
        if include_val:
            frames.append(self.val)
        seen: dict[int, set[int]] = {}
        for df in frames:
            for u, i in zip(
                df["user_idx"].to_numpy(dtype=np.int64),
                df["item_idx"].to_numpy(dtype=np.int64),
            ):
                seen.setdefault(int(u), set()).add(int(i))
        return seen

    def relevant_items_by_user(
        self,
        part: SplitPart = "val",
        *,
        threshold: float | None = None,
    ) -> dict[int, set[int]]:
        """Map user_idx -> set of relevant item_idx (rating >= threshold)."""
        thr = self.relevant_threshold if threshold is None else threshold
        df = self.get_part(part)
        rel_df = df[df["rating"] >= thr]
        rel: dict[int, set[int]] = {}
        for u, i in zip(
            rel_df["user_idx"].to_numpy(dtype=np.int64),
            rel_df["item_idx"].to_numpy(dtype=np.int64),
        ):
            rel.setdefault(int(u), set()).add(int(i))
        return rel

    def eval_users(self, part: SplitPart = "val") -> list[int]:
        """Sorted list of unique user_idx values present in ``part``."""
        return sorted(int(u) for u in self.get_part(part)["user_idx"].unique())
