# Prototype Report v0.1 — Hybrid Movie Recommendation Engine (`WBS 8.1–8.6`)

> **Date:** 2026-12-27 | **Tag:** `v0.1` | **Primary Prototype:** `ML-100K` | **Large-Scale Benchmark:** `ML-20M`

## 1. What Was Built
- **One-command end-to-end pipeline (WBS 8.1):** `python -m recsys.prototype --config configs/ml100k.yaml` (also `make prototype CONFIG=configs/ml100k.yaml`). Runs raw `u.data`/`u.item` loading → deterministic cleaning → per-user chronological `70/10/20` split → Stage 1 base scorers → candidate union (zero positive injection) → leak-free Stage 2 meta-features & non-test score normalizer → Stage 2 fusion (`E6`–`E10` + `RQ3 n/(n+κ)`) → single test evaluation per final model → ranked top-10 lists with human-readable reasons (`artifacts/ml100k_v01/top10_recommendations.parquet`) in **`32.5s`**.
- **Tests (WBS 8.2):** [test_wbs8_prototype.py](file:///s:/CODING%20STUFF/AIML/HMR/tests/test_wbs8_prototype.py) verifies leakage invariance (wildly mutated `val`/`test`), bit-for-bit reproducibility (`seed=42`), candidate-recall non-injection, seen-item masking, and alternate-seed stability — part of the **`82`-test** suite passing with zero errors.
- **Demo notebook (WBS 8.4):** [demo.ipynb](file:///s:/CODING%20STUFF/AIML/HMR/notebooks/demo.ipynb) displays Top 10 unseen recommendations for any `USER_IDX` with predicted score, **closest liked training movie**, cosine similarity, and **shared genres**.
- **Checkpointing & Resume:** `src/recsys/checkpoint.py` (`CheckpointManager`) atomically saves completed stages and retains the **5 latest epoch checkpoints** (`keep_last=5`, `.pt`/`.joblib`) + `best.*` separately.
- **Mentor Package (WBS 8.6):** Git tag **`v0.1`** and clean archive `dist/hmr_mentor_package_v0.1.zip` built via `git archive` (strictly excludes raw data, secrets, `.parquet`, `.npy`, `.pt`, `.joblib`, and `.sqlite`).

## 2. Preliminary Results (Real Runs Only — Rule 6)

### A. `ML-100K` Prototype v0.1 (`test`, `943` users, full-catalogue unseen ranking, `rating >= 4.0`)
- Candidate pool: mean **`386.17`** unseen items, full union recall **`0.77057`**, RRF `Recall@200` **`0.64688`** (zero positive injection).
- Full table: [ml100k_v01_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/ml100k_v01_results.md).

| Model | Role | **Test NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | ILD@10 | Gini@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`E10_pytorch_mlp`** | headline | **0.17447** | 0.14385 | 0.23838 | 0.27170 | 0.7023 | 0.89949 |
| `E8_logreg_stacker` | headline | **0.17261** | 0.14480 | 0.23256 | 0.22295 | 0.7102 | 0.91733 |
| `E3_ease` | stage1_base | **0.16564** | 0.13719 | 0.22348 | 0.18668 | 0.7075 | 0.93026 |
| `E9_lgbm_lambdarank` | headline | **0.16160** | 0.13596 | 0.22383 | 0.28062 | 0.7101 | 0.90374 |
| `E7a_linear_ndcg10` | headline | **0.15216** | 0.11896 | 0.20309 | 0.19976 | 0.6954 | 0.93610 |
| `E6b_yang_style_diag` | diag_yang | **0.15134** | 0.12057 | 0.19149 | 0.14566 | 0.6906 | 0.95862 |
| `E7b_rrf` | headline | **0.14994** | 0.11911 | 0.19249 | 0.12188 | 0.6755 | 0.96705 |
| `RQ3_adaptive_n_kappa` | rq3_baseline | **0.14883** | 0.11529 | 0.18583 | 0.13912 | 0.6812 | 0.96529 |
| `E6a_linear_rmse_diag` | diag_rmse | **0.09544** | 0.07351 | 0.14158 | 0.17777 | 0.5978 | 0.94079 |
| `E1_global_popularity` | stage1_base | **0.09880** | 0.06979 | 0.12391 | 0.04459 | 0.6984 | 0.98751 |
| `E4_tfidf_title_genres` | stage1_base | **0.02389** | 0.02074 | 0.03636 | 0.49227 | 0.4237 | 0.83833 |

### B. `ML-20M` Large-Scale Summary (`test`, `sampled users n=10,000, seed=42`)
- Full table: [MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md).
- **`E9_lgbm_lambdarank_5seed`:** **`0.16058`** ens (`0.15724 ± 0.00065` mean; `+17.2%` vs `E7a_linear_ndcg10`, `p=2.86e-76`; `Coverage@10=0.08179`).
- **`E10_pytorch_mlp_5seed` (resumed 24ep):** **`0.14980`** ens (`0.14811 ± 0.00147` mean; `+9.4%` vs `E7a`).
- **`E7a_linear_ndcg10`:** **`0.13699`** | **`E8_logreg_stacker`:** **`0.13073`** | **`EASE`:** **`0.13046`** | **`E6a_linear_rmse_diag`:** **`0.11200`**.

### C. Key Cross-Scale Takeaway
- **Sample-size effect in Stage 2:** Smooth regularized meta-models (`E10` MLP `0.17447`, `E8` LogReg `0.17261`) win on small `ML-100K` (`~754` meta-fit users), whereas gradient-boosted trees (`E9` LambdaRank `0.16058`) win decisively on large `ML-20M` (`~10,486` meta-fit users).
- **Rule 3 holds universally:** Tuning the exact same linear blend on **RMSE** instead of **`NDCG@10`** caused severe ranking degradation on **both** `ML-100K` (`0.09544` vs `0.15216`) and `ML-20M` (`0.11200` vs `0.13699`).

## 3. Limitations
- **Wikipedia plot coverage:** Only `195 / 27,278` ML-20M movies (`0.7%`) have collected plot summaries (smoke run); `ML-100K` currently uses title+genres TF-IDF only. On the 195 movies with plots, `all-MiniLM-L6-v2` beat TF-IDF by `3.0×` (`0.01410` vs `0.00473`).
- **`ML-100K` tuning:** Uses fixed clean defaults inside `prototype.py` for 32s end-to-end reproducibility (no 20-trial Optuna sweep inside the single prototype command).
- **Demographics:** `age`/`gender` are implemented and unit-tested (`DemographicSimilarityScorer`) for `ML-100K`/`ML-1M`, omitted on `ML-20M` (absent), and not yet wired into the `ML-100K` prototype comparison run.
- **Scale & hardware:** Runs on CPU / `8 GB RAM`; `ML-20M` evaluations use fixed seeded `10,000`-user samples (explicitly labeled).
- **Cold-item targets:** Under per-user chronological splits (`0.26%` cold test rows on `ML-20M`), cold-item `NDCG@10` has low statistical power; needs global-time split evaluation (`E15`).

## 4. Next Steps
1. Run the resumable full **Wikipedia plot backfill** (`27,278` ML-20M movies) and re-evaluate `E4d`/`E9` sentence embeddings.
2. Download and run **`ML-1M`** (medium dataset + real `age`/`gender` demographic ablation).
3. Run **SHAP attribution** on `E9`, **random-split RQ4 comparison**, **diversity/MMR re-ranking (`E14`)**, and **global-time & cold-user stress test (`E15`)**.
4. Build the production demo web app (`FastAPI` + PostgreSQL/SQLite + `React + Vite + Tailwind` + `Docker`).

## 5. Planned Parts NOT Done Yet
- [ ] Full `27,278`-movie Wikipedia plot crawl
- [ ] `ML-1M` download & real demographic (`age`/`gender`) benchmark
- [ ] Optional contrastive fine-tuning of sentence encoder on train co-likes
- [ ] `SHAP` explainability plots on `E9`
- [ ] `RQ4` random-split `80/10/10` 5-seed experiment (`E6` original scaffold)
- [ ] `RQ5` MMR / calibration diversity re-ranking (`E14`)
- [ ] Global-time & cold-user (`K=5/10/20`) robustness stress test (`E15`)
- [ ] Full `FastAPI` recommendation endpoints, `React + Vite + Tailwind` UI, and `Docker` deployment (only `/health` stub exists)
