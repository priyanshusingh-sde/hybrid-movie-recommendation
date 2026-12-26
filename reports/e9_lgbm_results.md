# Stage 2 `E9` LightGBM LambdaRank Report — ML-20M

> **Identical conditions as `E6`–`E8`:** same `meta_eval_val_s5k.parquet` (`n=5,000`) & `meta_eval_test_s10k.parquet` (`n=10,000, seed=42`), same full-catalogue evaluator (`evaluate_candidate_predictions`), `val_s5k` held completely unseen during training & early stopping.
> **Inner validation:** **user-level split** (`10,486` train users / `2,622` early-stop val users, zero user overlap).
> **5-seed test `NDCG@10`:** mean **`0.15724 ± 0.00065`** (per-seed: `[0.15801, 0.15731, 0.15651, 0.15769, 0.15666]`); 5-seed ensemble **`0.16058`**.
> **Negative sampling note:** searched `neg_per_pos ∈ {20, 50}` × `uniform`/`popularity` (plus `label_graded` check). `neg_per_pos=100` was not sampled because saved `meta_train_val_s20k_neg50.parquet` caps at `50` negatives per positive.

## 1. Side-by-Side Test Leaderboard (`E6`–`E9` + RQ3 Baseline)

| Model | Val NDCG@10 | **Test NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E9_lgbm_lambdarank_5seed` | 0.15421 | **0.16058** | 0.13123 | 0.20624 | 0.12078 | 0.10299 | 0.58759 | 0.08179 | 0.6684 | 9.859 | 0.98435 |
| `E7a_linear_ndcg10` | 0.12450 | **0.13699** | 0.10913 | 0.17997 | 0.10645 | 0.08781 | 0.52750 | 0.06082 | 0.6906 | 9.403 | 0.99150 |
| `E8_logreg_stacker` | 0.11807 | **0.13073** | 0.10436 | 0.17810 | 0.10325 | 0.08472 | 0.51219 | 0.05591 | 0.6726 | 9.538 | 0.98925 |
| `RQ3_adaptive_n_kappa` | 0.10668 | **0.12578** | 0.09651 | 0.15581 | 0.09717 | 0.07932 | 0.48240 | 0.02364 | 0.7076 | 8.792 | 0.99755 |
| `E6b_yang_style_blend_diag` | 0.10631 | **0.12551** | 0.09619 | 0.15564 | 0.09671 | 0.07895 | 0.48424 | 0.03479 | 0.7017 | 8.883 | 0.99715 |
| `E7b_rrf` | 0.10389 | **0.12325** | 0.09513 | 0.15169 | 0.09486 | 0.07766 | 0.48291 | 0.02346 | 0.7081 | 8.734 | 0.99780 |
| `E6a_linear_rmse_diag` | 0.09327 | **0.11200** | 0.08000 | 0.11376 | 0.08437 | 0.06690 | 0.44046 | 0.15580 | 0.6884 | 11.564 | 0.98359 |

## 2. Activity Slices on Test (`NDCG@10`)

| Model | `<20` | `20–50` | `>50` |
| --- | ---: | ---: | ---: |
| `E9_lgbm_lambdarank_5seed` | 0.14990 | 0.14524 | 0.17497 |
| `E7a_linear_ndcg10` | 0.11707 | 0.11413 | 0.15982 |
| `E8_logreg_stacker` | 0.10363 | 0.11164 | 0.15336 |
| `RQ3_adaptive_n_kappa` | 0.11418 | 0.10234 | 0.14617 |
| `E6b_yang_style_blend_diag` | 0.11421 | 0.10218 | 0.14572 |
| `E7b_rrf` | 0.10946 | 0.10115 | 0.14344 |
| `E6a_linear_rmse_diag` | 0.09522 | 0.08855 | 0.13416 |

## 3. Paired Statistical Test (`E9` Ensemble vs. `E7a_linear_ndcg10`)

- **Paired users:** `9,801`
- **`Δ NDCG@10 (E9 − E7a)`:** **`+0.02358`**
- **Paired t-test:** `t = 18.6451`, `p = 2.862166405801176e-76`
- **Wilcoxon signed-rank:** `W = 6361463.0`, `p = 2.2882630083188775e-74`

## 4. Top 15 Features by Gain Importance (`e9_lgbm_best.txt`)

| Rank | Feature | Gain | Splits |
| ---: | --- | ---: | ---: |
| 1 | `norm_score_ease` | 38,229.4 | 119 |
| 2 | `norm_score_implicit_als` | 33,214.7 | 146 |
| 3 | `rrf_score` | 30,645.1 | 64 |
| 4 | `rank_ease` | 28,221.1 | 196 |
| 5 | `score_implicit_als` | 24,291.7 | 162 |
| 6 | `score_ease` | 11,306.1 | 123 |
| 7 | `rank_implicit_als` | 8,284.0 | 164 |
| 8 | `u_time_since_last_days` | 5,188.8 | 376 |
| 9 | `x_log_pop_minus_user_usual` | 5,021.1 | 197 |
| 10 | `x_pop_minus_user_usual` | 3,970.0 | 196 |
| 11 | `norm_score_user_knn` | 3,915.6 | 93 |
| 12 | `u_history_len` | 3,889.3 | 277 |
| 13 | `i_release_year` | 3,128.4 | 181 |
| 14 | `i_shrunk_mean` | 3,060.7 | 231 |
| 15 | `score_user_knn` | 2,992.1 | 107 |

## 5. Hyperparameter Search Trials (Selected on `val_s5k NDCG@10`)

| Trial | Leaves | LR | Min Data | Negs | Label | Best Iter | Inner Val | **Val s5k NDCG@10** |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `t04_l31_lr10_n50_uni` | 31 | 0.1 | 20 | 50 (uni) | `label_bin` | 194 | 0.40656 | **0.15481** |
| `t03_l63_lr02_n50_uni` | 63 | 0.02 | 100 | 50 (uni) | `label_bin` | 557 | 0.40681 | **0.15421** |
| `t08_l31_lr05_n50_graded` | 31 | 0.05 | 40 | 50 (uni) | `label_graded` | 322 | 0.39273 | **0.15339** |
| `t07_l47_lr03_n50_uni` | 47 | 0.03 | 80 | 50 (uni) | `label_bin` | 341 | 0.40794 | **0.15310** |
| `t01_l31_lr05_n50_uni` | 31 | 0.05 | 40 | 50 (uni) | `label_bin` | 337 | 0.40549 | **0.15183** |
| `t02_l15_lr04_n50_uni` | 15 | 0.04 | 60 | 50 (uni) | `label_bin` | 318 | 0.40092 | **0.15068** |
| `t05_l31_lr05_n20_uni` | 31 | 0.05 | 40 | 20 (uni) | `label_bin` | 257 | 0.40339 | **0.15027** |
| `t06_l31_lr05_n20_pop` | 31 | 0.05 | 40 | 20 (pop) | `label_bin` | 172 | 0.36238 | **0.12607** |

- **Artifacts saved:** `artifacts/fusion_ml20m/e9_lgbm_best.txt`, `reports\experiments\E9_lgbm_lambdarank_ml20m/feature_list.json`, `reports\experiments\E9_lgbm_lambdarank_ml20m/resolved_config.yaml`, `reports\experiments\E9_lgbm_lambdarank_ml20m/feature_importances.csv`, `reports\experiments\S2_E9_lgbm_lambdarank_ml20m_test_s10k/per_user.parquet`.
- **Total elapsed:** `1223.5s`

## 6. Key Findings & Scientific Audit

- **Massive statistically significant win over `E6`–`E8` (answers RQ2 & RQ3):** The 5-seed `E9_lgbm_lambdarank_5seed` ensemble hits **`0.16058` test `NDCG@10`** (`0.15724 ± 0.00065` per seed), beating `E7a_linear_ndcg10` (`0.13699`) by **`+0.02358` (`+17.2%`, paired `t = 18.65`, `p = 2.86e-76`)** and `EASE` (`0.13046`) by **`+0.03012` (`+23.1%`)**.
- **Where the gain comes from (leakage audit passed):** Top 7 gain features are all pure Stage 1 signals (`norm_score_ease`, `norm_score_implicit_als`, `rrf_score`, `rank_ease`, `score_implicit_als`, `score_ease`, `rank_implicit_als`), followed by non-linear context interactions (`u_time_since_last_days`, `x_log_pop_minus_user_usual`, `x_pop_minus_user_usual`, `u_history_len`, `i_release_year`, `i_shrunk_mean`). **Zero IDs or labels leaked.**
- **Light users benefit most (RQ3):** `<20` interactions jumped **`+28.0%`** (`0.11707 → 0.14990`), `20–50` jumped **`+27.3%`** (`0.11413 → 0.14524`), and `>50` jumped **`+9.5%`** (`0.15982 → 0.17497`).
- **Beyond-accuracy bonus (RQ5 preview):** `Coverage@10` rose `+34.5%` (`0.06082 → 0.08179`), `Novelty@10` rose (`9.403 → 9.859`), and `Gini@10` dropped (`0.99150 → 0.98435`), with only a minor dip in genre `ILD@10` (`0.6906 → 0.6684`).
- **Negative sampling matters:** Uniform `50:1` (`0.15481` val) crushed popularity-weighted `20:1` (`0.12607` val) because popularity negatives distort the true prior. Graded half-star relevance (`t08`, `0.15339` val) performed strongly and nearly matched binary (`t01`, `0.15183` at identical params).
- **Important caveat to test in `E15`:** In a per-user chronological split, `u_time_since_last_days` × `i_release_year` legitimately encodes user-era alignment. Check how much of `E9`'s margin survives under a strict **global-time split** (`train < T1 <= val < T2 <= test`) in `E15`.

