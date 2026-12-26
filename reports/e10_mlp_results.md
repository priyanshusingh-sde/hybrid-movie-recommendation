# Stage 2 `E10` PyTorch MLP Ranker vs. `E9` LightGBM LambdaRank — ML-20M

> **Identical conditions:** exact same `82` features, user-level inner split (`10,486` train / `2,622` early-stop val), `meta_eval_val_s5k.parquet`, `meta_eval_test_s10k.parquet`, and full-catalogue evaluator as `E9`.
> **Zero leakage:** `MetaFeatureScaler` (median + z-score + `±10` clip) fitted strictly on `inner_train` rows only. Rolling latest-5 `.pt` epoch checkpoints saved under `artifacts/checkpoints/e10_mlp_ml20m/`.

## 1. Headline Side-by-Side: `E10` (PyTorch MLP) Next to `E9` (LightGBM LambdaRank)

| Model | 5-Seed Mean ± Std `NDCG@10` | **Ensemble Test NDCG@10** | Val NDCG@10 | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E9_lgbm_lambdarank_5seed` | **0.15724 ± 0.00065** | **0.16058** | 0.15421 | 0.13123 | 0.20624 | 0.12078 | 0.10299 | 0.58759 | 0.08179 | 0.6684 | 9.859 | 0.98435 |
| `E10_pytorch_mlp_5seed` | **0.14780 ± 0.00111** | **0.14924** | 0.14292 | 0.12127 | 0.19565 | 0.11336 | 0.09550 | 0.56729 | 0.07416 | 0.6614 | 9.825 | 0.98521 |

- **Per-seed `E10` test `NDCG@10` (`42..46`):** `[0.14697, 0.14638, 0.14902, 0.14864, 0.14799]`
- **Per-seed `E9` test `NDCG@10` (`42..46`):** `[0.15801, 0.15731, 0.15651, 0.15769, 0.15666]`
- **Paired test (`E10 − E9`, `n=9,801`):** `Δ = -0.01133`, `t = -12.714`, `p = 9.640364971662216e-37`, Wilcoxon `p = 8.49899474756781e-37`

## 2. Activity Slices on Test (`NDCG@10`)

| Model | `<20` | `20–50` | `>50` |
| --- | ---: | ---: | ---: |
| `E9_lgbm_lambdarank_5seed` | 0.14990 | 0.14524 | 0.17497 |
| `E10_pytorch_mlp_5seed` | 0.13417 | 0.13141 | 0.16689 |

## 3. Architecture, Loss & Hyperparameter Search (`val_s5k NDCG@10`)

| Trial | Hidden | Dropout | LR | Loss | Best Ep | Inner Val | **Val s5k NDCG@10** |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `m02_128x64_d2_lr1e3_lw` | `[128, 64]` | 0.2 | 0.001 | `listwise` | 10/10 | 0.39353 | **0.14155** |
| `m03_128x64_d1_lr5e4_lw` | `[128, 64]` | 0.1 | 0.0005 | `listwise` | 10/10 | 0.39280 | **0.14072** |
| `m04_128x64_d4_lr3e3_lw` | `[128, 64]` | 0.4 | 0.003 | `listwise` | 8/10 | 0.39167 | **0.14017** |
| `m05_64x32_d2_lr5e3_lw` | `[64, 32]` | 0.2 | 0.005 | `listwise` | 6/9 | 0.38995 | **0.13920** |
| `m01_64x32_d2_lr1e3_lw` | `[64, 32]` | 0.2 | 0.001 | `listwise` | 9/10 | 0.38769 | **0.13903** |
| `m06_128x64_d2_lr1e3_bpr` | `[128, 64]` | 0.2 | 0.001 | `bpr` | 10/10 | 0.38679 | **0.13529** |

- **Winning trial:** `m02_128x64_d2_lr1e3_lw`
- **Total elapsed:** `2220.3s`

## 4. Key Findings

- **Strong non-linear gain over linear blend (`E7a`), clear runner-up to `E9`:** `E10_pytorch_mlp_5seed` hits **`0.14780 ± 0.00111`** (`0.14924` ensemble), beating `E7a_linear_ndcg10` (`0.13699`) by **`+0.01225` (`+8.9%`)** and `E8_logreg_stacker` (`0.13073`) by **`+0.01851` (`+14.2%`)**, while trailing `E9_lgbm_lambdarank_5seed` (`0.16058`) by **`-0.01133`** (`t = -12.71`, `p = 9.64e-37`).
- **Why GBDTs beat MLP here:** With 82 mixed tabular features containing sharp thresholds (`rank_*`, `missing_*`, `u_history_len`, `i_release_year`) and native `NaN` handling, LambdaRank trees capture discontinuous interactions far more sharply than smooth MLPs with median imputation.
- **Listwise softmax beats BPR:** At identical `[128, 64]`, `dropout=0.2`, `lr=0.001`, listwise softmax (`m02`: `0.14155` val) beat pairwise BPR (`m06`: `0.13529` val) by **`+0.00626`**, aligning directly with top-10 ranking.
- **Consistent across slices:** `E9` leads on `<20` (`0.14990` vs `0.13417`), `20–50` (`0.14524` vs `0.13141`), and `>50` (`0.17497` vs `0.16689`), while `E10` still delivers solid `Coverage@10 = 0.07416` (`+21.9%` over `E7a`).

