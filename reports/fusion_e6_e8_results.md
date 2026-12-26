# Stage 2 Fusion Results — `E6`, `E7`, `E8`, and RQ3 `n/(n+κ)` Baseline (ML-20M)

> **Shared candidates & evaluator (identical to future `E9`):**
> - Fit users: **`13,108`** (from `meta_train_val_s20k_neg50.parquet`, **disjoint** from `val_s5k` selection users).
> - Validation selection: `meta_eval_val_s5k.parquet` (`n=5,000, seed=42`, full unsampled pool).
> - Final test evaluation: `meta_eval_test_s10k.parquet` (`n=10,000, seed=42`, full unsampled pool, **full-catalogue denominators**).
> - **Rule 3 note:** `E6a_linear_rmse_diag` and `E6b_yang_style_blend_diag` are **comparison-only diagnostics** — never used for headline selection.

## 1. Test Leaderboard (`test`, `sampled users n=10,000, seed=42`)

| Model | Role | **Val NDCG@10** | **Test NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E7a_linear_ndcg10` | Headline (linear NDCG@10) | 0.12450 | **0.13699** | 0.10913 | 0.17997 | 0.10645 | 0.08781 | 0.52750 | 0.06082 | 0.6906 | 9.403 | 0.99150 |
| `E8_logreg_stacker` | Headline (LogReg C=10.0) | 0.11807 | **0.13073** | 0.10436 | 0.17810 | 0.10325 | 0.08472 | 0.51219 | 0.05591 | 0.6726 | 9.538 | 0.98925 |
| `RQ3_adaptive_n_kappa` | RQ3 baseline (κ=5) | 0.10668 | **0.12578** | 0.09651 | 0.15581 | 0.09717 | 0.07932 | 0.48240 | 0.02364 | 0.7076 | 8.792 | 0.99755 |
| `E6b_yang_style_blend_diag` | Diag (Yang et al. style) | 0.10631 | **0.12551** | 0.09619 | 0.15564 | 0.09671 | 0.07895 | 0.48424 | 0.03479 | 0.7017 | 8.883 | 0.99715 |
| `E7b_rrf` | Headline (RRF k=40) | 0.10389 | **0.12325** | 0.09513 | 0.15169 | 0.09486 | 0.07766 | 0.48291 | 0.02346 | 0.7081 | 8.734 | 0.99780 |
| `E6a_linear_rmse_diag` | Diag (RMSE old design) | 0.09327 | **0.11200** | 0.08000 | 0.11376 | 0.08437 | 0.06690 | 0.44046 | 0.15580 | 0.6884 | 11.564 | 0.98359 |

## 2. Activity Slices on Test (`NDCG@10` by train interactions)

| Model | `<20` | `20–50` | `>50` |
| --- | ---: | ---: | ---: |
| `E7a_linear_ndcg10` | 0.11707 | 0.11413 | 0.15982 |
| `E8_logreg_stacker` | 0.10363 | 0.11164 | 0.15336 |
| `RQ3_adaptive_n_kappa` | 0.11418 | 0.10234 | 0.14617 |
| `E6b_yang_style_blend_diag` | 0.11421 | 0.10218 | 0.14572 |
| `E7b_rrf` | 0.10946 | 0.10115 | 0.14344 |
| `E6a_linear_rmse_diag` | 0.09522 | 0.08855 | 0.13416 |

## 3. What Cannot Be Reproduced in Yang et al. Style Blend (ML-20M)

- User demographics (age, gender) similarity term omitted: ML-20M does not provide age/gender metadata (only ML-100K/ML-1M do).
- Full-corpus Wikipedia plot LLR-Word2Vec weighting currently uses 195/27,278 collected Wikipedia plots (rest fallback to title+year+genres); substituted here with train-period tag TF-IDF + MiniLM + title+plot TF-IDF.

## 4. Learned / Tuned Weights

- **`E6a_linear_rmse_diag` weights (fit RMSE=`0.76118`):** `{'ease': 0.198128, 'item_knn': 0.036453, 'user_knn': 0.386565, 'implicit_als': 0.0, 'bpr_mf': 0.0, 'graph_L30_h1': 0.023259, 'tfidf_title_plot': 0.046873, 'minilm_full': 0.288316, 'train_tags_tfidf': 0.020406, 'global_pop': 0.0}`
- **`E7a_linear_ndcg10` weights:** `{'ease': 0.673367, 'item_knn': 0.0, 'user_knn': 0.138315, 'implicit_als': 0.188318, 'bpr_mf': 0.0, 'graph_L30_h1': 0.0, 'tfidf_title_plot': 0.0, 'minilm_full': 0.0, 'train_tags_tfidf': 0.0, 'global_pop': 0.0}`
- **`E7b_rrf` sweep (`k -> val NDCG@10`):** `{'20': 0.10353, '40': 0.10389, '60': 0.10381, '100': 0.10339}`
- **`E8_logreg_stacker` sweep (`C -> val NDCG@10`):** `{'0.1': 0.11805, '1.0': 0.11806, '10.0': 0.11807}`
- **`RQ3_adaptive_n_kappa` sweep (`κ -> val NDCG@10`):** `{'5': 0.10668, '10': 0.10561, '20': 0.10224, '40': 0.09779, '80': 0.09137, '150': 0.08462}`
- Total elapsed: `112.9s`

## 5. Key Findings

- **Rule 3 proven directly inside Stage 2 fusion:** Tuning the **exact same linear blend architecture** on `NDCG@10` (**`E7a`: `0.13699`**) beats tuning it on RMSE (**`E6a`: `0.11200`**) by **`+0.02499` (`+22.3%` relative)**. `E6a` puts `0.288` on `minilm_full` and `0.000` on `implicit_als` (good for rating variance, terrible for top-10 ranking), while `E7a` puts `0.673` on `ease`, `0.188` on `implicit_als`, and `0.138` on `user_knn`.
- **Beats best single Stage 1 model:** `E7a_linear_ndcg10` (`0.13699`, `Recall@10=0.10913`, `Recall@20=0.17997`) beats `EASE` (`0.13046`) by **`+0.00653` (`+5.0%` relative)** across all activity slices (`<20`: `0.11707`, `20–50`: `0.11413`, `>50`: `0.15982`).
- **Ready for `E9`:** All 6 models saved per-user Parquet metrics under `reports/experiments/S2_*_ml20m_test_s10k/per_user.parquet` on the exact same candidates and full-catalogue evaluator.

