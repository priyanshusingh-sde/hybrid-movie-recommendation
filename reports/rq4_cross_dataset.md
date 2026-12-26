# RQ4 Split Comparison & Cross-Dataset Report (`ML-1M` & `ML-20M`)

> **Config-driven:** identical pipeline code (`reports/run_rq4_cross_dataset.py`), switched solely via `--config configs/ml1m.yaml` vs `--config configs/ml20m.yaml`.
> **Rule 3:** `random_e6` (`80/10/10`) and `E6_linear_rmse_diag` are comparison-only diagnostics.

## 1. RQ4 Split-Protocol Impact (`E6`, `E7a`, `E9` Test `NDCG@10`)

| Dataset | Split Protocol | Cold Test % | Users Eval | `E6` (RMSE diag) | `E7a` (linear) | **`E9` (LambdaRank)** | Union Rec | Runtime (s) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ml-1m` | `random_e6` | 0.0% | 5,947 (full) | 0.18568 | 0.27329 | **0.29693** | 0.7915 | 210.7 | 2153 |
| `ml-1m` | `user_chrono_70_10_20` | 0.0% | 6,040 (full) | 0.09026 | 0.11752 | **0.13206** | 0.6294 | 294.4 | 1089 |
| `ml-1m` | `global_time` | 0.1% | 1,769 (full) | 0.22386 | 0.29431 | **0.31060** | 0.4581 | 44.9 | 1011 |
| `ml-20m` | `random_e6` | 0.0% | 2,500 (sampled) | 0.21796 | 0.28551 | **0.30296** | 0.7713 | 409.6 | 1533 |
| `ml-20m` | `user_chrono_70_10_20` | 0.3% | 2,500 (sampled) | 0.08389 | 0.12190 | **0.14558** | 0.6176 | 707.4 | 1932 |
| `ml-20m` | `global_time` | 27.5% | 2,500 (sampled) | 0.25361 | 0.25199 | **0.31352** | 0.2606 | 295.2 | 2552 |

## 2. Accuracy Drop: Random → Per-User Chronological → Global-Time (`RQ4`)

| Dataset | Model | Random `NDCG@10` | User-Chrono (`Δ` vs Rand) | Global-Time (`Δ` vs Rand) |
| --- | --- | ---: | ---: | ---: |
| `ml-1m` | `E6_linear_rmse_diag` | 0.18568 | 0.09026 (`-0.09542`, `-51.4%`) | 0.22386 (`+0.03818`, `+20.6%`) |
| `ml-1m` | `E9_lgbm_lambdarank` | 0.29693 | 0.13206 (`-0.16487`, `-55.5%`) | 0.31060 (`+0.01367`, `+4.6%`) |
| `ml-20m` | `E6_linear_rmse_diag` | 0.21796 | 0.08389 (`-0.13407`, `-61.5%`) | 0.25361 (`+0.03565`, `+16.4%`) |
| `ml-20m` | `E9_lgbm_lambdarank` | 0.30296 | 0.14558 (`-0.15738`, `-51.9%`) | 0.31352 (`+0.01057`, `+3.5%`) |

## 3. Final-Refit Variant (Stage 1 on `train + validation`, Reported Separately)

| Dataset | Model | Standard (`train` only) | Final-Refit (`train + val`) | `Δ NDCG@10` | Refit Recall@10 | Refit Coverage@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ml-1m` | `E7a_linear_ndcg10` | 0.11752 | **0.13366** | `+0.01613` | 0.08159 | 0.20062 |
| `ml-1m` | `E9_lgbm_lambdarank` | 0.13206 | **0.15255** | `+0.02049` | 0.10472 | 0.31883 |
| `ml-20m` | `E7a_linear_ndcg10` | 0.12190 | **0.13540** | `+0.01349` | 0.09950 | 0.03692 |
| `ml-20m` | `E9_lgbm_lambdarank` | 0.14558 | **0.16730** | `+0.02172` | 0.13287 | 0.05910 |

## 4. Documented Sampling & Memory Caps (`8 GB RAM`)

### `ml-1m` (`global_t1=2000-11-22T00:00:00Z`, `global_t2=2000-12-03T00:00:00Z`)
- FULL users evaluated (zero user sampling on ML-1M)
- UserKNN reference pool capped at 4,000 users (out of ~6,040)
- Negative sampling neg_per_pos=50 (uniform) for Stage 2 meta-training

### `ml-20m` (`global_t1=2008-01-01T00:00:00Z`, `global_t2=2011-01-01T00:00:00Z`)
- val_sample_n = 2,500 users (seed=42) for Stage 2 meta-training & selection
- test_sample_n = 2,500 users (seed=42) for final per-split evaluation
- EASE restricted to top 3,000 most-rated train items (8 GB RAM)
- CoRatingGraph restricted to top 4,000 most-rated train items, top-80 neighbors (8 GB RAM)
- UserKNN reference pool sampled to 3,000 users (avoids 138k x 138k matrix)
- ALS iterations=5, BPR epochs=6 for bounded CPU runtime
- Negative sampling neg_per_pos=50 (uniform) for Stage 2 meta-training

## 5. Explanation of Cross-Split & Cross-Dataset Differences

1. **Why random splitting inflates accuracy by `2.1×–2.6×` (`RQ4`):** Going from `random_e6` (`80/10/10`) to realistic `user_chrono_70_10_20` cuts `E9` `NDCG@10` by **`-55.5%`** on `ML-1M` (`0.29693 → 0.13206`) and **`-51.9%`** on `ML-20M` (`0.30296 → 0.14558`), and cuts `E6` (RMSE diag) by **`-51.4%`** / **`-61.5%`**. Random splits leak future rating patterns and contemporary movies across the entire timeline, making the task far easier than real forward recommendation.
2. **Why `global_time` shows HIGHER `NDCG@10` despite LOWER union recall:** On `global_time`, `union_recall` actually **collapsed** (`ML-1M`: `0.7915 → 0.4581`; `ML-20M`: `0.7713 → 0.2606`, with **`27.5%` cold test items**!). Yet `NDCG@10` rose (`0.31060` / `0.31352`) because `test >= T2` evaluates **only the active survivor subset** (`1,769 / 6,040` users on `ML-1M`) who accumulate far more test interactions over a multi-year window (e.g. `2011–2015` on `ML-20M`), inflating the probability that top-10 warm classics hit at least one relevant item! **Never compare raw `NDCG@10` across different split populations without checking `union_recall` and test-set size.**
3. **Why `Final-Refit` adds `+13.7%` to `+15.5%` (`+0.020–0.022` for `E9`!):** Refitting Stage 1 base models on `train + validation` eliminates the 10% temporal gap immediately before `test`, restoring the user's most recent preferences and newly warm items right up to the prediction boundary while keeping Stage 2 weights strictly frozen (zero test leakage).
4. **Why `E9` wins all `6 / 6` `(dataset, split)` cells:** `E9` LambdaRank beat `E7a_linear_ndcg10` and `E6_linear_rmse_diag` on every split of both `ML-1M` and `ML-20M` — including **`+0.06153`** over `E7a` on `ML-20M` `global_time` (`0.31352` vs `0.25199`).
5. **Runtime & memory scaling:** Peak RSS stayed under **`2.55 GB`** on `ML-20M` (`8 GB RAM` target) and `2.15 GB` on `ML-1M`, demonstrating clean config-driven portability.

