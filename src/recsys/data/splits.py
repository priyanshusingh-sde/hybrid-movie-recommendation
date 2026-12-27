"""Per-user chronological 70/10/20 split (headline) and random E6 diagnostic split."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from recsys.config import SplitConfig
from recsys.data.schema import DatasetBundle, SplitBundle


def _compute_split_counts(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Compute exact (n_train, n_val, n_test) for a user with ``n`` interactions.

    For n=20 and 0.70/0.10/0.20 yields exact (14, 2, 4).
    Guarantees non-empty train/val/test whenever n >= 3.
    """
    if n < 3:
        raise ValueError(f"Need at least 3 interactions per user for 3-way split, got {n}.")
    n_train = max(1, int(math.floor(n * train_ratio)))
    n_val = max(1, int(math.floor(n * val_ratio)))
    n_test = n - n_train - n_val
    if n_test < 1:
        need = 1 - n_test
        if n_train - need >= 1:
            n_train -= need
        else:
            n_val -= need
        n_test = 1
    return n_train, n_val, n_test


def _filter_train_tags(
    tags: pd.DataFrame | None,
    user_train_cutoff: dict[int, int],
    *,
    enforce_cutoff: bool,
) -> pd.DataFrame | None:
    """Keep only user tags applied on or before that user's max train timestamp (Rule 1)."""
    if tags is None:
        return None
    if not enforce_cutoff:
        return tags.copy()
    cutoffs = tags["user_idx"].map(user_train_cutoff)
    mask = cutoffs.notna() & (tags["timestamp"] <= cutoffs)
    return tags.loc[mask].reset_index(drop=True)


def _assign_splits(
    ordered_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> np.ndarray:
    """Assign 0=train, 1=val, 2=test within each contiguous user_idx block."""
    user_arr = ordered_df["user_idx"].to_numpy(dtype=np.int64)
    n_rows = len(user_arr)
    labels = np.empty(n_rows, dtype=np.int8)

    # Locate contiguous block boundaries (ordered_df must be grouped by user_idx)
    change = np.flatnonzero(user_arr[1:] != user_arr[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n_rows]))

    for s, e in zip(starts, ends, strict=True):
        n = int(e - s)
        n_train, n_val, _ = _compute_split_counts(n, train_ratio, val_ratio)
        labels[s : s + n_train] = 0
        labels[s + n_train : s + n_train + n_val] = 1
        labels[s + n_train + n_val : e] = 2
    return labels


def split_dataset(
    bundle: DatasetBundle,
    split_cfg: SplitConfig,
    *,
    relevant_threshold: float = 4.0,
) -> SplitBundle:
    """Split a DatasetBundle into train/val/test per the configured protocol."""
    inter = bundle.interactions

    if split_cfg.strategy == "chronological_user":
        ordered = inter.sort_values(
            ["user_idx", "timestamp", "item_idx"], kind="mergesort"
        ).reset_index(drop=True)
    elif split_cfg.strategy == "random_user_e6":
        if not split_cfg.is_diagnostic_e6:
            raise ValueError(
                "Rule 3 violation: random_user_e6 requires is_diagnostic_e6=True."
            )
        rng = np.random.default_rng(split_cfg.seed)
        perm_key = rng.random(len(inter))
        ordered = (
            inter.assign(_rand=perm_key)
            .sort_values(["user_idx", "_rand"], kind="mergesort")
            .drop(columns=["_rand"])
            .reset_index(drop=True)
        )
    else:
        raise ValueError(f"Unknown split strategy: {split_cfg.strategy}")

    labels = _assign_splits(ordered, split_cfg.train_ratio, split_cfg.val_ratio)
    train_df = ordered.loc[labels == 0].reset_index(drop=True)
    val_df = ordered.loc[labels == 1].reset_index(drop=True)
    test_df = ordered.loc[labels == 2].reset_index(drop=True)

    user_train_cutoff = (
        train_df.groupby("user_idx")["timestamp"].max().astype(int).to_dict()
    )

    # For E6 random split we still avoid passing future test tags if configured
    train_tags = _filter_train_tags(
        bundle.tags,
        user_train_cutoff,
        enforce_cutoff=split_cfg.enforce_tag_train_cutoff and not split_cfg.is_diagnostic_e6,
    )

    return SplitBundle(
        name=bundle.name,
        strategy=split_cfg.strategy,
        is_diagnostic_e6=split_cfg.is_diagnostic_e6,
        train=train_df,
        val=val_df,
        test=test_df,
        items=bundle.items,
        n_users=bundle.n_users,
        n_items=bundle.n_items,
        relevant_threshold=relevant_threshold,
        user_train_cutoff=user_train_cutoff,
        train_tags=train_tags,
        genome_scores=bundle.genome_scores,
        genome_tags=bundle.genome_tags,
        links=bundle.links,
    )


class DatasetSplitter:
    """Applies the configured split protocol to a :class:`DatasetBundle`.

    Enforces Rule 1 (training-window tag cutoffs) and Rule 3 (random split
    allowed only when ``split_cfg.is_diagnostic_e6=True``).
    """

    def __init__(self, split_cfg: SplitConfig, *, relevant_threshold: float = 4.0) -> None:
        self.split_cfg = split_cfg
        self.relevant_threshold = float(relevant_threshold)

    def split(self, bundle: DatasetBundle) -> SplitBundle:
        """Partition ``bundle`` into leak-free train, validation, and test frames."""
        return split_dataset(bundle, self.split_cfg, relevant_threshold=self.relevant_threshold)
