"""All five evaluation split protocols, cold-item reporting, and SHA-256 manifests.

Protocols:
  1. PRIMARY  — per-user chronological 70/10/20 (tie-break: user_idx, timestamp, item_idx).
  2. Global   — global UTC time boundaries: train < T1 <= val < T2 <= test.
  3. Random   — 80/10/10 across 5 seeds (diagnostic E6 ONLY — Rule 3).
  4. Cold usr — expose each user's oldest K in {5, 10, 20} interactions; evaluate on rest.
  5. Cold itm — isolate items with zero training ratings for separate reporting.

Short-history rounding policy (per user):
  - n >= 3: n_train = max(1, floor(n * train_ratio)),
            n_val   = max(1, floor(n * val_ratio)),
            n_test  = n - n_train - n_val (if < 1, borrow from train, else val).
            Example (n=20, 70/10/20) -> (14, 2, 4).
  - n == 2: (1, 0, 1)  [train=oldest, test=latest]
  - n == 1: (1, 0, 0)  [train only]
Deterministic tie ordering:
  - Always sort stably (mergesort) by (user_idx ASC, timestamp ASC, item_idx ASC).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.config import load_config
from recsys.logger import get_logger
from recsys.seed import set_seed

logger = get_logger("recsys.data.split_protocols")

TIE_ORDER_RULE = "stable mergesort by (user_idx ASC, timestamp ASC, item_idx ASC)"
SHORT_HISTORY_RULE = (
    "n>=3: floor(n*train), floor(n*val) min 1 each, rest test (borrow if <1); "
    "n=2: (1,0,1); n=1: (1,0,0)"
)


def compute_split_counts(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Deterministic per-user rounding policy for short and standard histories."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1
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


def canonical_order(df: pd.DataFrame) -> pd.DataFrame:
    """Sort interactions deterministically by (user_idx, timestamp, item_idx)."""
    return df.sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort").reset_index(drop=True)


def hash_split_part(df: pd.DataFrame, *, already_sorted: bool = False) -> str:
    """Stable SHA-256 hash over canonically sorted (user_idx, item_idx, timestamp, rating)."""
    h = hashlib.sha256()
    if df.empty:
        h.update(b"EMPTY")
        return h.hexdigest()
    ordered = df if already_sorted else canonical_order(df)
    for col, dtype in (
        ("user_idx", np.int32),
        ("item_idx", np.int32),
        ("timestamp", np.int64),
        ("rating", np.float32),
    ):
        arr = np.ascontiguousarray(ordered[col].to_numpy(dtype=dtype))
        h.update(col.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class SplitResult:
    """In-memory split assignment mask + compact manifest metadata."""

    split_name: str
    protocol: str
    is_diagnostic_e6: bool
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    params: dict[str, Any]


@dataclass
class ColdItemStats:
    """Cold-item summary: items with ZERO ratings in train."""

    n_catalog_items: int
    n_warm_items: int
    n_cold_items: int
    val_rows_on_cold_items: int
    test_rows_on_cold_items: int
    val_cold_row_pct: float
    test_cold_row_pct: float


def _to_unix_seconds_utc(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(series):
        ts_utc = series.dt.tz_convert("UTC") if getattr(series.dt, "tz", None) else series.dt.tz_localize("UTC")
        return (ts_utc.astype("datetime64[ms, UTC]").astype("int64") // 1000).to_numpy(dtype=np.int64)
    return series.to_numpy(dtype=np.int64)


def _iso_to_unix_seconds(iso_str: str) -> int:
    ts = pd.Timestamp(iso_str)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value // 1_000_000_000)


def _normalize_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either ``movie_idx`` (cleaned Parquet) or ``item_idx`` (DatasetBundle)."""
    out = df.copy()
    if "item_idx" not in out.columns and "movie_idx" in out.columns:
        out = out.rename(columns={"movie_idx": "item_idx"})
    out["user_idx"] = out["user_idx"].astype(np.int32)
    out["item_idx"] = out["item_idx"].astype(np.int32)
    out["rating"] = out["rating"].astype(np.float32)
    out["timestamp"] = _to_unix_seconds_utc(out["timestamp"])
    return out[["user_idx", "item_idx", "rating", "timestamp"]]


def compute_cold_item_stats(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    n_items: int,
) -> ColdItemStats:
    """Report items with zero training interactions and eval rows hitting them."""
    items = df["item_idx"].to_numpy(dtype=np.int32)
    seen_in_train = np.zeros(n_items, dtype=bool)
    seen_in_train[items[train_mask]] = True
    n_warm = int(seen_in_train.sum())
    n_cold = int(n_items - n_warm)

    val_items = items[val_mask]
    test_items = items[test_mask]
    val_cold_rows = int(np.sum(~seen_in_train[val_items])) if val_items.size else 0
    test_cold_rows = int(np.sum(~seen_in_train[test_items])) if test_items.size else 0

    return ColdItemStats(
        n_catalog_items=int(n_items),
        n_warm_items=n_warm,
        n_cold_items=n_cold,
        val_rows_on_cold_items=val_cold_rows,
        test_rows_on_cold_items=test_cold_rows,
        val_cold_row_pct=round(100.0 * val_cold_rows / max(1, val_items.size), 3),
        test_cold_row_pct=round(100.0 * test_cold_rows / max(1, test_items.size), 3),
    )


def primary_chronological_user_split(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    already_sorted: bool = False,
) -> tuple[pd.DataFrame, SplitResult]:
    """PRIMARY: per-user oldest 70% train, next 10% val, latest 20% test."""
    ordered = df if already_sorted else canonical_order(df)
    user_arr = ordered["user_idx"].to_numpy(dtype=np.int32)
    n = len(user_arr)
    labels = np.full(n, 2, dtype=np.int8)

    if n > 0:
        change = np.flatnonzero(user_arr[1:] != user_arr[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))
        counts = ends - starts
        # Vectorized per-user position index within each user block
        pos = np.arange(n, dtype=np.int64) - np.repeat(starts, counts)
        u_counts = np.repeat(counts, counts)

        n_tr = np.maximum(1, np.floor(u_counts * train_ratio).astype(np.int64))
        n_va = np.maximum(1, np.floor(u_counts * val_ratio).astype(np.int64))
        # Borrow from train (else val) when n >= 3 and n_test < 1
        n_te = u_counts - n_tr - n_va
        borrow = (u_counts >= 3) & (n_te < 1)
        need = 1 - n_te
        can_train = borrow & (n_tr - need >= 1)
        n_tr = np.where(can_train, n_tr - need, n_tr)
        n_va = np.where(borrow & ~can_train, n_va - need, n_va)

        # Short-history overrides: n==1 -> (1,0,0), n==2 -> (1,0,1)
        n_tr = np.where(u_counts <= 2, 1, n_tr)
        n_va = np.where(u_counts <= 2, 0, n_va)

        labels[pos < n_tr] = 0
        labels[(pos >= n_tr) & (pos < n_tr + n_va)] = 1

    return ordered, SplitResult(
        split_name="primary_user_chrono_70_10_20",
        protocol="chronological_user",
        is_diagnostic_e6=False,
        train_mask=labels == 0,
        val_mask=labels == 1,
        test_mask=labels == 2,
        params={
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(1.0 - train_ratio - val_ratio, 6),
            "short_history_rule": SHORT_HISTORY_RULE,
            "tie_order_rule": TIE_ORDER_RULE,
        },
    )


def global_time_split(
    df: pd.DataFrame,
    *,
    t1_utc: str,
    t2_utc: str,
    already_sorted: bool = False,
) -> tuple[pd.DataFrame, SplitResult]:
    """Global time split: train < T1 <= validation < T2 <= test."""
    t1 = _iso_to_unix_seconds(t1_utc)
    t2 = _iso_to_unix_seconds(t2_utc)
    if not (t1 < t2):
        raise ValueError(f"Global time cutoffs must satisfy T1 < T2, got {t1_utc} >= {t2_utc}")

    ordered = df if already_sorted else canonical_order(df)
    ts = ordered["timestamp"].to_numpy(dtype=np.int64)
    return ordered, SplitResult(
        split_name="global_time",
        protocol="global_time",
        is_diagnostic_e6=False,
        train_mask=ts < t1,
        val_mask=(ts >= t1) & (ts < t2),
        test_mask=ts >= t2,
        params={"t1_utc": t1_utc, "t2_utc": t2_utc, "t1_unix": t1, "t2_unix": t2, "tie_order_rule": TIE_ORDER_RULE},
    )


def random_80_10_10_split(
    df: pd.DataFrame,
    *,
    seed: int,
    is_diagnostic_e6: bool = True,
    already_sorted: bool = False,
) -> tuple[pd.DataFrame, SplitResult]:
    """Random 80/10/10 interaction split for older-paper comparison ONLY (Rule 3)."""
    if not is_diagnostic_e6:
        raise ValueError("Rule 3 violation: random 80/10/10 split requires is_diagnostic_e6=True.")
    ordered = df if already_sorted else canonical_order(df)
    n = len(ordered)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(math.floor(n * 0.80))
    n_va = int(math.floor(n * 0.10))

    labels = np.full(n, 2, dtype=np.int8)
    labels[perm[:n_tr]] = 0
    labels[perm[n_tr : n_tr + n_va]] = 1

    return ordered, SplitResult(
        split_name=f"random_e6_80_10_10_seed_{seed}",
        protocol="random_80_10_10_e6",
        is_diagnostic_e6=True,
        train_mask=labels == 0,
        val_mask=labels == 1,
        test_mask=labels == 2,
        params={"train_ratio": 0.80, "val_ratio": 0.10, "test_ratio": 0.10, "seed": seed},
    )


def cold_user_split(
    df: pd.DataFrame,
    *,
    expose_k: int,
    already_sorted: bool = False,
) -> tuple[pd.DataFrame, SplitResult]:
    """Cold-user split: expose each user's oldest K interactions; hold out the rest as test."""
    if expose_k <= 0:
        raise ValueError(f"expose_k must be positive, got {expose_k}")
    ordered = df if already_sorted else canonical_order(df)
    user_arr = ordered["user_idx"].to_numpy(dtype=np.int32)
    n = len(user_arr)
    labels = np.zeros(n, dtype=np.int8)  # 0=train(exposed), 2=test(held-out)

    if n > 0:
        change = np.flatnonzero(user_arr[1:] != user_arr[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n]))
        counts = ends - starts
        pos = np.arange(n, dtype=np.int64) - np.repeat(starts, counts)
        labels[pos >= expose_k] = 2

    return ordered, SplitResult(
        split_name=f"cold_user_k{expose_k}",
        protocol="cold_user",
        is_diagnostic_e6=False,
        train_mask=labels == 0,
        val_mask=np.zeros(n, dtype=bool),
        test_mask=labels == 2,
        params={"expose_k": expose_k, "tie_order_rule": TIE_ORDER_RULE},
    )


def _part_summary(part_df: pd.DataFrame, *, already_sorted: bool = False) -> dict[str, Any]:
    if part_df.empty:
        return {
            "rows": 0,
            "unique_users": 0,
            "unique_items": 0,
            "ts_min_utc": None,
            "ts_max_utc": None,
            "sha256": hash_split_part(part_df, already_sorted=True),
        }
    return {
        "rows": int(len(part_df)),
        "unique_users": int(part_df["user_idx"].nunique()),
        "unique_items": int(part_df["item_idx"].nunique()),
        "ts_min_utc": pd.Timestamp(int(part_df["timestamp"].min()), unit="s", tz="UTC").isoformat(),
        "ts_max_utc": pd.Timestamp(int(part_df["timestamp"].max()), unit="s", tz="UTC").isoformat(),
        "sha256": hash_split_part(part_df, already_sorted=already_sorted),
    }


def build_manifest(
    dataset_name: str,
    ordered_df: pd.DataFrame,
    result: SplitResult,
    n_items: int,
    *,
    already_sorted: bool = False,
) -> dict[str, Any]:
    """Build JSON manifest with counts, UTC bounds, cold-item stats, and SHA-256 hashes."""
    cold_stats = compute_cold_item_stats(
        ordered_df, result.train_mask, result.val_mask, result.test_mask, n_items
    )
    train_df = ordered_df.loc[result.train_mask]
    val_df = ordered_df.loc[result.val_mask]
    test_df = ordered_df.loc[result.test_mask]

    return {
        "dataset": dataset_name,
        "split_name": result.split_name,
        "protocol": result.protocol,
        "is_diagnostic_e6": result.is_diagnostic_e6,
        "params": result.params,
        "n_total_rows": int(len(ordered_df)),
        "parts": {
            "train": _part_summary(train_df, already_sorted=already_sorted),
            "val": _part_summary(val_df, already_sorted=already_sorted),
            "test": _part_summary(test_df, already_sorted=already_sorted),
        },
        "cold_items": asdict(cold_stats),
    }


def generate_all_split_manifests(
    dataset_name: str,
    interactions_df: pd.DataFrame,
    n_items: int,
    *,
    global_t1: str,
    global_t2: str,
    e6_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    cold_user_ks: tuple[int, ...] = (5, 10, 20),
    manifest_dir: Path = Path("reports/split_manifests"),
) -> dict[str, dict[str, Any]]:
    """Run all 5 split protocols and persist SHA-256 JSON manifests (single canonical sort!)."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    ordered = canonical_order(_normalize_interactions(interactions_df))
    all_manifests: dict[str, dict[str, Any]] = {}

    results: list[SplitResult] = [
        primary_chronological_user_split(ordered, already_sorted=True)[1],
        global_time_split(ordered, t1_utc=global_t1, t2_utc=global_t2, already_sorted=True)[1],
        *[random_80_10_10_split(ordered, seed=s, is_diagnostic_e6=True, already_sorted=True)[1] for s in e6_seeds],
        *[cold_user_split(ordered, expose_k=k, already_sorted=True)[1] for k in cold_user_ks],
    ]

    for res in results:
        manifest = build_manifest(dataset_name, ordered, res, n_items, already_sorted=True)
        out_path = manifest_dir / f"{dataset_name}_{res.split_name}.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        all_manifests[res.split_name] = manifest
        logger.info(
            "Saved manifest %s (train=%s, val=%s, test=%s, cold_items=%d)",
            out_path.name,
            f"{manifest['parts']['train']['rows']:,}",
            f"{manifest['parts']['val']['rows']:,}",
            f"{manifest['parts']['test']['rows']:,}",
            manifest["cold_items"]["n_cold_items"],
        )

    index_path = manifest_dir / f"{dataset_name}_summary.json"
    index_path.write_text(json.dumps(all_manifests, indent=2), encoding="utf-8")
    return all_manifests


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 5 split manifests with SHA-256 hashes.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--processed-dir", type=Path, default=None, help="Processed dataset directory.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("reports/split_manifests"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    set_seed(cfg.split.seed)
    proc_dir = args.processed_dir or (Path("data/processed") / cfg.dataset.name)

    ratings = pq.read_table(
        proc_dir / "ratings.parquet",
        columns=["user_idx", "movie_idx", "rating", "timestamp"],
    ).to_pandas()
    movies = pq.read_table(proc_dir / "movies.parquet", columns=["movie_idx"]).to_pandas()

    t1 = cfg.split.global_t1 or "2008-01-01T00:00:00Z"
    t2 = cfg.split.global_t2 or "2011-01-01T00:00:00Z"
    generate_all_split_manifests(
        cfg.dataset.name,
        ratings,
        len(movies),
        global_t1=t1,
        global_t2=t2,
        e6_seeds=cfg.split.e6_random_seeds,
        cold_user_ks=cfg.split.cold_user_ks,
        manifest_dir=args.manifest_dir,
    )
    logger.info("Generated all split manifests for %s in %.2fs.", cfg.dataset.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
