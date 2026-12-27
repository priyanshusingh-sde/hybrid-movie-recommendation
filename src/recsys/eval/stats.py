"""Statistical significance testing: paired Wilcoxon, bootstrap 95% CIs, and Holm correction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values (preserves original order)."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_arr)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p_arr[idx])
        running_max = max(running_max, scaled)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return [float(x) for x in adj]


def paired_wilcoxon_and_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired two-sided Wilcoxon test + bootstrap 95% CI for mean(A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of equal shape.")

    diff = a - b
    mean_diff = float(diff.mean())
    if np.any(diff != 0.0):
        w_stat, p_val = wilcoxon(diff, alternative="two-sided")
        w_stat_f, p_val_f = float(w_stat), float(p_val)
    else:
        w_stat_f, p_val_f = 0.0, 1.0

    # Vectorized chunked bootstrap for exact reproducible 95% percentile CI
    rng = np.random.default_rng(seed)
    n = diff.size
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk = 200
    for s in range(0, n_bootstrap, chunk):
        e = min(n_bootstrap, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diff[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    return {
        "n_paired": int(n),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff": round(mean_diff, 6),
        "ci_95_low": round(ci_lo, 6),
        "ci_95_high": round(ci_hi, 6),
        "wilcoxon_stat": round(w_stat_f, 2),
        "p_raw": p_val_f,
        "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
        "loss_rate_a_lt_b": round(float(np.mean(diff < 0.0)), 4),
    }


def run_pairwise_suite(
    per_user_frames: dict[str, pd.DataFrame],
    pairs: Sequence[tuple[str, str]],
    *,
    metric_col: str = "ndcg@10",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run paired Wilcoxon + bootstrap 95% CIs over ``pairs`` with Holm-Bonferroni correction."""
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for idx, (m_a, m_b) in enumerate(pairs):
        fa = per_user_frames[m_a][["user_idx", metric_col]]
        fb = per_user_frames[m_b][["user_idx", metric_col]]
        merged = fa.merge(fb, on="user_idx", suffixes=("_a", "_b"))
        res = paired_wilcoxon_and_bootstrap(
            merged[f"{metric_col}_a"].to_numpy(),
            merged[f"{metric_col}_b"].to_numpy(),
            n_bootstrap=n_bootstrap,
            seed=seed + idx,
        )
        rows.append({"model_a": m_a, "model_b": m_b, "metric": metric_col, **res})
        raw_ps.append(float(res["p_raw"]))

    adj_ps = holm_bonferroni(raw_ps)
    for row, p_adj in zip(rows, adj_ps, strict=True):
        row["p_holm"] = p_adj
        row["significant_0_05"] = bool(p_adj < 0.05)
    return rows
