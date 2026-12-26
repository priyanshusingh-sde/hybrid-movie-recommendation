# E2 / E3 Collaborative Filtering & EASE Report — ML-20M

> **Evaluation label:** `sampled users (n=10,000, seed=42)` on `test` (primary chronological 70/10/20 split, evaluated **once** per finalized model — Rule 2).
> **Tuning:** validation `NDCG@10` on seeded `n=2,000` sample (`seed=42`). Zero test leakage.
> **Memory design:** `ItemKNN` keeps sparse top-`k` rows only (`sort_indices()` fix applied after catching unsorted CSR `@` indices on first run); `UserKNN` uses a documented `3,000`-user reference pool (no dense `138k × 138k` matrix); `EASE` fits on top `3,000` most-rated training items.

## 1. Positive Signal Definition per Model

| Exp | Model | Positive / Training Signal |
| --- | --- | --- |
| `E2` | `item_knn_adj_cosine` | explicit ratings centered per user (r_ui - mean_u), train only |
| `E2` | `user_knn_pearson` | explicit ratings centered per user (Pearson), reference-user pool |
| `E3` | `biased_mf_sgd` | explicit observed train ratings (no filling of missing entries) |
| `E3` | `bpr_mf` | implicit binary positives (rating >= relevant_threshold), train only |
| `E3` | `implicit_als` | implicit confidence c_ui = 1 + alpha * I(rating >= threshold), train only |
| `E3` | `ease` | implicit binary positives (rating >= threshold) on top-N train items |

## 2. E2 / E3 Test Results (Full-Catalogue Unseen Ranking)

| Exp | Model | Tuned Params | **NDCG@10** | Recall@10 | Recall@20 | MAP@10 | MRR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Long-Tail@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E2` | `item_knn_adj_cosine` | `k_neighbors=10, shrinkage=25.0, min_overlap=2` | **0.10307** | 0.07374 | 0.12045 | 0.05103 | 0.20795 | 0.08479 | 0.67564 | 9.6406 | 0.99209 | 0.0066 |
| `E2` | `user_knn_pearson` | `k_neighbors=80, shrinkage=25.0, min_overlap=2, max_ref_users=3000, seed=42` | **0.11088** | 0.08678 | 0.13689 | 0.05614 | 0.21163 | 0.01529 | 0.70504 | 8.8169 | 0.99791 | 0.0005 |
| `E3` | `biased_mf_sgd` | `factors=100, lr=0.005, reg=0.05, epochs=20, seed=42` | **0.03660** | 0.02549 | 0.03493 | 0.01767 | 0.09044 | 0.00693 | 0.69965 | 13.3160 | 0.99911 | 0.3148 |
| `E3` | `bpr_mf` | `factors=64, lr=0.01, reg=0.001, epochs=10, seed=42` | **0.07624** | 0.05899 | 0.09727 | 0.03642 | 0.14899 | 0.00557 | 0.74832 | 8.3782 | 0.99926 | 0.0000 |
| `E3` | `implicit_als` | `factors=32, alpha=15.0, reg=10.0, iterations=5, seed=42` | **0.10944** | 0.09035 | 0.15849 | 0.05400 | 0.20276 | 0.05261 | 0.65594 | 9.6586 | 0.98760 | 0.0006 |
| `E3` | `ease` | `l2_reg=500.0, max_items=3000` | **0.13046** | 0.10186 | 0.17267 | 0.06674 | 0.24330 | 0.06096 | 0.68535 | 9.6351 | 0.98780 | 0.0006 |

## 3. Runtime & Peak Memory Table

| Exp | Model | Fit Time (s) | Eval Time (s, 10k users) | Total (s) | Peak Traced Mem (MB) | End RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `E2` | `item_knn_adj_cosine` | 51.35 | 105.88 | 157.23 | 1795.4 | 62.78 |
| `E2` | `user_knn_pearson` | 1.89 | 147.35 | 149.24 | 1794.8 | 354.95 |
| `E3` | `biased_mf_sgd` | 1080.29 | 99.53 | 1179.82 | 1776.3 | 359.18 |
| `E3` | `bpr_mf` | 258.12 | 97.99 | 356.11 | 1726.3 | 432.5 |
| `E3` | `implicit_als` | 76.21 | 130.84 | 207.05 | 1706.5 | 85.19 |
| `E3` | `ease` | 5.40 | 134.47 | 139.87 | 1755.6 | 75.26 |

## 4. Activity & Warmth Slices (`NDCG@10` / `Recall@10`)

| Model | `<20` train | `20–50` train | `>50` train | Warm Items | Cold Items | Head Top-20% | Long-Tail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `item_knn_adj_cosine` | 0.0729/0.0928 | 0.0828/0.0872 | 0.1276/0.0578 | 0.1031/0.0738 | 0.0000/0.0000 | 0.1038/0.0764 | 0.0022/0.0028 |
| `user_knn_pearson` | 0.1037/0.1333 | 0.0928/0.1052 | 0.1260/0.0580 | 0.1109/0.0868 | 0.0000/0.0000 | 0.1119/0.0893 | 0.0000/0.0000 |
| `biased_mf_sgd` | 0.0501/0.0513 | 0.0310/0.0281 | 0.0360/0.0148 | 0.0366/0.0255 | 0.0000/0.0000 | 0.0367/0.0263 | 0.0017/0.0021 |
| `bpr_mf` | 0.0678/0.0931 | 0.0587/0.0672 | 0.0914/0.0416 | 0.0762/0.0590 | 0.0000/0.0000 | 0.0770/0.0608 | 0.0000/0.0000 |
| `implicit_als` | 0.0915/0.1318 | 0.0966/0.1121 | 0.1246/0.0610 | 0.1094/0.0904 | 0.0000/0.0000 | 0.1105/0.0934 | 0.0000/0.0000 |
| `ease` | 0.1002/0.1407 | 0.1078/0.1244 | 0.1566/0.0728 | 0.1305/0.1019 | 0.0000/0.0000 | 0.1318/0.1056 | 0.0000/0.0000 |

## 5. Exported Train-Only Artifacts (Gitignored)
- Fitted models: `artifacts/cf_ml20m/*.joblib`
- Top-100 train-only unseen candidate scores per eval user: `artifacts/cf_ml20m/train_scores_*.parquet`
- Tuned configs: `reports/cf_tuned_configs.yaml`

## 6. Bug Caught & Fixed During Audit
- Initial `ItemKNNAdjustedCosine` run scored `0.00940` (constant `0.00549` on val across all `k`) because SciPy CSR matrix products do not guarantee sorted `.indices` before `np.searchsorted()` overlap lookup (`nnz=354` instead of hundreds of thousands). Adding `dots.sort_indices()` and `ov.sort_indices()` fixed the similarity matrix completely; updated numbers are reported above.
