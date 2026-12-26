"""Registry and automatic result-table generator for experiments E1..E15.

Rule 6: Unrun cells are left strictly empty (""). Zero fabricated numbers.
Rule 3: E6 is explicitly labeled as a random-split diagnostic only.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    rq: str
    description: str
    notes: str = ""


EXPERIMENTS_E1_E15: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("E1", "Baseline", "Random & Popularity sanity floors (chronological 70/10/20)"),
    ExperimentSpec("E2", "Baseline", "Sparse shrunk cosine ItemKNN collaborative filtering"),
    ExperimentSpec("E3", "Baseline", "Implicit ALS / BPR collaborative filtering"),
    ExperimentSpec("E4", "RQ1", "Content-based cosine: genres multi-hot"),
    ExperimentSpec("E5", "RQ1", "Content-based cosine: TF-IDF (title + genres + train tags)"),
    ExperimentSpec(
        "E6",
        "RQ4",
        "Random 80/10/10 split comparison (diagnostic ONLY — Rule 3)",
        notes="Diagnostic only; never used for model/weight selection",
    ),
    ExperimentSpec("E7", "RQ1", "Content-based cosine: Dunning Log-Likelihood Ratio (LLR)"),
    ExperimentSpec("E8", "RQ1", "Content-based cosine: MovieLens Genome vectors (centered/z-scored)"),
    ExperimentSpec("E9", "RQ1", "Content-based cosine: Wikipedia sentence embeddings (MiniLM)"),
    ExperimentSpec("E10", "RQ2", "Fixed linear blend of Stage 1 base scorers"),
    ExperimentSpec("E11", "RQ3", "Adaptive context-gated weight blend (by user/item activity)"),
    ExperimentSpec("E12", "RQ2/RQ3", "LightGBM LambdaRank Stage 2 meta-ranker over candidates"),
    ExperimentSpec("E13", "RQ2/RQ3", "LightGBM + context features + SHAP attribution"),
    ExperimentSpec("E14", "RQ5", "Diversity / coverage / popularity-bias re-ranking (MMR / calibration)"),
    ExperimentSpec("E15", "Robustness", "Global-time & cold-user (K=5/10/20) generalization stress test"),
)

TABLE_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "rq",
    "description",
    "status",
    "run_id",
    "dataset",
    "part",
    "model_name",
    "eval_label",
    "ndcg@10",
    "recall@10",
    "recall@20",
    "map@10",
    "mrr@10",
    "f1@10",
    "arhr@10",
    "coverage@10",
    "ild@10",
    "novelty@10",
    "gini@10",
    "tuning_budget",
    "tune_sample_users",
    "seed",
    "data_hash",
    "git_commit",
    "runtime_s",
    "peak_mem_mb",
)


def _fmt(val: Any) -> str:
    if val is None or val == "":
        return ""
    if isinstance(val, float):
        return f"{val:.5f}"
    return str(val)


def load_runs_ledger(ledger_csv: Path) -> list[dict[str, str]]:
    if not ledger_csv.exists():
        return []
    with ledger_csv.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_e1_e15_tables(
    ledger_csv: Path = Path("reports/experiment_runs.csv"),
    out_csv: Path = Path("reports/results_e1_e15.csv"),
    out_md: Path = Path("reports/results_e1_e15.md"),
) -> list[dict[str, str]]:
    """Build E1..E15 summary CSV and Markdown tables; unrun cells stay empty."""
    runs = load_runs_ledger(ledger_csv)
    # Latest run per experiment_id (preserving insertion order in ledger)
    latest_by_id: dict[str, dict[str, str]] = {}
    for row in runs:
        eid = row.get("experiment_id", "").strip().upper()
        if eid:
            latest_by_id[eid] = row

    table_rows: list[dict[str, str]] = []
    for spec in EXPERIMENTS_E1_E15:
        r = latest_by_id.get(spec.experiment_id)
        if r is None:
            empty = {col: "" for col in TABLE_COLUMNS}
            empty["experiment_id"] = spec.experiment_id
            empty["rq"] = spec.rq
            empty["description"] = spec.description
            empty["status"] = "unrun"
            table_rows.append(empty)
        else:
            row_out = {col: "" for col in TABLE_COLUMNS}
            row_out["experiment_id"] = spec.experiment_id
            row_out["rq"] = spec.rq
            row_out["description"] = spec.description
            row_out["status"] = "done"
            for col in TABLE_COLUMNS:
                if col in ("experiment_id", "rq", "description", "status"):
                    continue
                row_out[col] = _fmt(r.get(col, ""))
            table_rows.append(row_out)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(TABLE_COLUMNS))
        w.writeheader()
        w.writerows(table_rows)

    md_cols = (
        "experiment_id", "rq", "description", "status", "dataset", "part",
        "model_name", "eval_label", "ndcg@10", "recall@10", "recall@20",
        "map@10", "mrr@10", "coverage@10", "novelty@10", "gini@10",
    )
    lines = [
        "# Experiment Results Table (E1–E15)",
        "",
        "> Auto-generated from `reports/experiment_runs.csv`. **Unrun cells are intentionally left blank (Rule 6).**",
        "> `E6` is a random-split diagnostic only — never used for model or weight selection (Rule 3).",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join("---" for _ in md_cols) + " |",
    ]
    for r in table_rows:
        lines.append("| " + " | ".join(r[c] for c in md_cols) + " |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return table_rows
