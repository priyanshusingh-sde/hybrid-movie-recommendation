# Hybrid Movie Recommendation Engine

Two-stage hybrid movie recommender and final-year research project optimizing full-catalogue ranking (**NDCG@10**, `relevant = rating >= 4.0`) under a leak-free per-user chronological **70/10/20** split.

See **[PROJECT.md](PROJECT.md)** for the full specification, research questions (`RQ1`–`RQ5`), rules, and progress checklist.

## Verified ML-20M Results So Far (`test`, `sampled users (n=10,000, seed=42)`)
Full table & all runs: **[reports/results_e1_e15.md](reports/results_e1_e15.md)**

| Exp | Model | **NDCG@10** | Recall@10 | Recall@20 | Coverage@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| `E3` | **`ease`** (`l2_reg=500`, top 3k items) | **0.13046** | **0.10186** | **0.17267** | 0.06096 |
| `E2` | **`user_knn_pearson`** (`k=80`, 3k ref pool) | **0.11088** | 0.08678 | 0.13689 | 0.01529 |
| `E3` | **`implicit_als`** (`f=32, alpha=15, it=5`) | **0.10944** | 0.09035 | 0.15849 | 0.05261 |
| `E2` | **`item_knn_adj_cosine`** (`k=10`) | **0.10307** | 0.07374 | 0.12045 | **0.08479** |
| `E1` | `global_popularity` | 0.08025 | 0.05978 | 0.09892 | 0.00576 |
| `E3` | `bpr_mf` (`f=64, 10ep`) | 0.07624 | 0.05899 | 0.09727 | 0.00557 |
| `E1` | `recent_popularity` (`2555d`) | 0.07029 | 0.05202 | 0.08792 | 0.00499 |
| `E1` | `shrunk_mean` (`m=1000`) | 0.05687 | 0.03774 | 0.06874 | 0.00304 |
| `E1` | `user_item_bias` (`reg_item=250`) | 0.04790 | 0.03263 | 0.04333 | 0.00271 |
| `E3` | `biased_mf_sgd` (`f=100, 20ep`) | 0.03660 | 0.02549 | 0.03493 | 0.00693 |

## Key Reports
- [Data Validation (30/30 passed)](reports/data_validation.md)
- [Cleaning Log (deterministic SHA-256)](reports/cleaning_log.csv)
- [Descriptive EDA (9 plots, findings & caveats)](reports/eda.md) · [Notebook](notebooks/eda.ipynb)
- [Wikipedia Plot Collection (200-movie live smoke, 50/50 checked)](reports/wiki_collection_report.md)
- [Evaluation Specification (1-page)](reports/evaluation_spec.md)
- [E1 Baselines Report](reports/e1_baselines.md) · [E2/E3 CF & EASE Report](reports/e2_e3_cf.md)
- [E1–E15 Master Results Table](reports/results_e1_e15.md)

## Quickstart (`Makefile` Targets — All Wired)
```bash
cp .env.example .env
make setup                                   # install pinned requirements + editable package
make data CONFIG=configs/ml20m.yaml          # ingest & validate raw -> interim Parquet
make train CONFIG=configs/ml20m.yaml         # train Stage 1 model on train split only
make evaluate CONFIG=configs/ml20m.yaml      # run experiment runner (val/test + provenance)
make test                                    # run pytest suite
make demo                                    # start FastAPI health server on :8000
```
On Windows with MinGW Make, use `mingw32-make` (or run the Python module directly with `PYTHONPATH=src`).
