"""Analyze anonymous classroom explanation survey CSV (Friedman + paired Wilcoxon + Holm)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.eval.stats import holm_bonferroni

METRICS = ["understandability", "trust", "helpfulness", "discovery", "clarity"]


def analyze_survey(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        print("No survey responses recorded yet (0 rows). Populate a copy of responses_template.csv and rerun.")
        return
    if "consent_given" in df.columns:
        df = df.loc[df["consent_given"].astype(str).str.lower().isin({"true", "1", "yes"})].copy()
    if df.empty:
        print("No consented responses found.")
        return

    n_p = int(df["participant_code"].nunique())
    print(f"Consented participants: n={n_p}")
    conditions = sorted(df["condition"].unique().tolist())

    for m in METRICS:
        print(f"\n=== Metric: {m} ===")
        for c in conditions:
            vals = df.loc[df["condition"] == c, m].dropna().to_numpy(dtype=float)
            if vals.size:
                print(f"  {c:18s} | mean={vals.mean():.2f} | median={np.median(vals):.2f} | n={vals.size}")

        piv = df.pivot_table(index="participant_code", columns="condition", values=m, aggfunc="mean").dropna()
        if len(piv) >= 5 and len(piv.columns) >= 3:
            stat, p_fr = friedmanchisquare(*[piv[c].to_numpy() for c in piv.columns])
            print(f"  Friedman chi2={stat:.3f}, p={p_fr:.4g} (complete n={len(piv)})")
        if "C0_none" in piv.columns and len(piv) >= 5:
            others = [c for c in piv.columns if c != "C0_none"]
            raw_ps = []
            for c in others:
                diff = piv[c].to_numpy() - piv["C0_none"].to_numpy()
                p = 1.0 if np.all(diff == 0) else float(wilcoxon(diff).pvalue)
                raw_ps.append(p)
            p_holmed = holm_bonferroni(raw_ps)
            for c, pr, ph in zip(others, raw_ps, p_holmed):
                print(f"  Wilcoxon {c} vs C0_none: p_raw={pr:.4g}, p_holm={ph:.4g}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze anonymous explanation survey responses.")
    parser.add_argument("csv_path", nargs="?", type=Path, default=Path("reports/survey/responses_template.csv"))
    args = parser.parse_args()
    analyze_survey(args.csv_path)


if __name__ == "__main__":
    main()
