# Gap Fixes & Scientific Sanity Checks — ML-20M

## 1. Check A: `E9` Era-Feature Ablation Sanity Check (Seed 42)

> Dropped `u_time_since_last_days`, `i_release_year`, and `i_age_at_pred` to measure how much of `E9`'s gain comes from pure Stage-1 meta-ranking vs. chronological era alignment.

| Variant | Features | Val s5k NDCG@10 | **Test s10k NDCG@10** | Recall@10 | Recall@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E9` full (seed 42) | 82 | 0.15481 | **0.15801** | 0.12848 | — |
| `E9` **no era features** (seed 42) | 79 | 0.14670 | **0.15355** | 0.12456 | 0.19889 |
| `E7a_linear_ndcg10` | 10 | 0.12450 | **0.13699** | 0.10913 | 0.17997 |

## 2. Fix B: `E10` PyTorch MLP Resumed from `epoch_0012.pt` (Seeds 45 & 46 → `max_epochs=24`)

- **Updated best epochs:** `{42: 10, 43: 8, 44: 10, 45: 23, 46: 15}`
- **Original `E10` (12ep cap):** mean `0.14780 ± 0.00111`, ensemble `0.14924`
- **Resumed `E10` (24ep cap):** mean **`0.14811 ± 0.00147`**, ensemble **`0.14980`**
- **Per-seed test `NDCG@10` (`42..46`):** `[0.14697, 0.14638, 0.14902, 0.14998, 0.14823]`

## 3. Fix C: `E9` Negative Sampling Ablation (`neg_per_pos ∈ {20, 50, 100}`, `4,000` Disjoint Users)

| Strategy | `neg_per_pos` | Train Rows | Best Iter | Inner Val | **Val s5k NDCG@10** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 20 | 422,539 | 106 | 0.39193 | **0.14146** |
| `uniform` | 50 | 955,709 | 64 | 0.39025 | **0.14246** |
| `uniform` | 100 | 1,573,415 | 54 | 0.39158 | **0.14141** |
| `popularity` | 20 | 422,539 | 76 | 0.29245 | **0.08797** |
| `popularity` | 50 | 955,709 | 68 | 0.33222 | **0.10950** |
| `popularity` | 100 | 1,573,415 | 94 | 0.36897 | **0.12731** |
