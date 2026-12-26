# E1 Baseline Report — ML-20M (Primary Chronological 70/10/20 Split)

> **Evaluation label:** `sampled users (n=10,000, seed=42)` on `test` (each finalized model evaluated once — Rule 2).
> Hyperparameters (`window_days`, `prior_strength`, `reg_item`) were tuned strictly on **validation `NDCG@10`** (same 10k seeded sample). Zero test leakage.

## 1. Headline & Full Ranking Metrics (Test, Full-Catalogue Unseen Ranking)

| Model | Best Params (val-tuned) | NDCG@10 | Recall@10 | Recall@20 | MAP@10 | MRR@10 | Precision@10 | F1@10 | HR@10 | ARHR@10 | Skipped (no rel) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_popularity` | `mode=positive_count` | **0.08025** | 0.05978 | 0.09892 | 0.03942 | 0.16147 | 0.06194 | 0.04970 | 0.35047 | 0.21578 | 199 (1.99%) |
| `recent_popularity` | `window_days=2555, mode=positive_count` | **0.07029** | 0.05202 | 0.08792 | 0.03306 | 0.14157 | 0.05713 | 0.04408 | 0.32629 | 0.18745 | 199 (1.99%) |
| `shrunk_mean` | `prior_strength=1000.0` | **0.05687** | 0.03774 | 0.06874 | 0.02803 | 0.12610 | 0.04150 | 0.03194 | 0.26293 | 0.15887 | 199 (1.99%) |
| `user_item_bias` | `reg_item=250.0, reg_user=10.0, n_iters=10` | **0.04790** | 0.03263 | 0.04333 | 0.02361 | 0.11166 | 0.03284 | 0.02647 | 0.21814 | 0.13551 | 199 (1.99%) |

## 2. Beyond-Accuracy Metrics (RQ5)

| Model | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Mean Pop@10 | Long-Tail Share@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_popularity` | 0.00576 | 0.72670 | 8.3899 | 0.99926 | 42432.0 | 0.0000 |
| `recent_popularity` | 0.00499 | 0.69162 | 8.7998 | 0.99938 | 34342.8 | 0.0000 |
| `shrunk_mean` | 0.00304 | 0.68067 | 9.3021 | 0.99948 | 25241.5 | 0.0000 |
| `user_item_bias` | 0.00271 | 0.67278 | 9.7269 | 0.99952 | 21009.2 | 0.0000 |

## 3. Slices (`NDCG@10` / `Recall@10`)

### 3a. User Training Activity Slices

| Model | `< 20` train (`n`) | `20–50` train (`n`) | `> 50` train (`n`) |
| --- | ---: | ---: | ---: |
| `global_popularity` | 0.07665 / 0.09519 (1,634) | 0.06170 / 0.06677 (3,367) | 0.09448 / 0.04283 (4,800) |
| `recent_popularity` | 0.06560 / 0.08471 (1,634) | 0.04967 / 0.05662 (3,367) | 0.08636 / 0.03767 (4,800) |
| `shrunk_mean` | 0.06094 / 0.06370 (1,634) | 0.04055 / 0.03988 (3,367) | 0.06692 / 0.02740 (4,800) |
| `user_item_bias` | 0.05786 / 0.06150 (1,634) | 0.03531 / 0.03508 (3,367) | 0.05333 / 0.02109 (4,800) |

### 3b. Item Warmth & Popularity Target Slices (`NDCG@10` / `Recall@10`)

| Model | Warm Items (`n_users`) | Cold Items (`n_users`) | Head Top-20% (`n_users`) | Long-Tail (`n_users`) |
| --- | ---: | ---: | ---: | ---: |
| `global_popularity` | 0.08025 / 0.05979 (9,801) | 0.00000 / 0.00000 (72) | 0.08099 / 0.06165 (9,766) | 0.00000 / 0.00000 (2,872) |
| `recent_popularity` | 0.07029 / 0.05203 (9,801) | 0.00000 / 0.00000 (72) | 0.07105 / 0.05425 (9,766) | 0.00000 / 0.00000 (2,872) |
| `shrunk_mean` | 0.05687 / 0.03774 (9,801) | 0.00000 / 0.00000 (72) | 0.05748 / 0.03927 (9,766) | 0.00000 / 0.00000 (2,872) |
| `user_item_bias` | 0.04790 / 0.03264 (9,801) | 0.00000 / 0.00000 (72) | 0.04845 / 0.03397 (9,766) | 0.00000 / 0.00000 (2,872) |

## 4. Validation Tuning Curves (Selection Metric: Val `NDCG@10`)

- **Recent popularity window_days** (best = `2555` days, val `NDCG@10` = `0.04780`): `90d`: 0.03950, `180d`: 0.04058, `365d`: 0.04199, `730d`: 0.04393, `1095d`: 0.04450, `1825d`: 0.04547, `2555d`: 0.04780
- **Shrunk mean prior_strength** (best = `1000.0`, val `NDCG@10` = `0.03784`): `m=5`: 0.03187, `m=25`: 0.03222, `m=100`: 0.03295, `m=250`: 0.03423, `m=500`: 0.03608, `m=1000`: 0.03784
- **User+item bias `reg_item`** (best = `250.0`, val `NDCG@10` = `0.03212`)

## 5. Rating-Model Error Diagnostics Only (Rule 3: NOT Used for Selection)

| Model | Test RMSE (full 4.12M rows) | Test MAE (full 4.12M rows) |
| --- | ---: | ---: |
| `shrunk_mean` | 0.96307 | 0.74520 |
| `user_item_bias` | 0.87811 | 0.67110 |

- Total elapsed: `835.70s`
