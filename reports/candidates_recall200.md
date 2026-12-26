# Stage 1 → Stage 2 Candidate Generation & `Recall@200` Report — ML-20M

> **Candidate recipe:** Union of top-`150` unseen items from each of `9` headline-safe base scorers + top-`50` popular share (`global_pop`).
> **No positive injection:** `inject_positives=False` enforced by hard guard on `val` and `test`.
> **No leaky Genome:** `ALLOW_IN_HEADLINE=False` enforced by hard guard.
> **Missing values (Rule 4):** unscorable entries keep `score=NaN`, `rank=-1`, `missing=1` (never filled with `0`).

## `val` Split (`sampled users n=5,000, seed=42`)

- **Saved table:** `data\processed\ml-20m\candidates\candidates_val_s5k.parquet` (`211.48 MB`, `4,052,372` candidate rows)
- **Users evaluated:** `4,597` (`403` skipped with zero relevant items)
- **Union pool size:** mean **`810.47`**, median `808.0`, p95 `907.0`, max `1061`
- **Combined FULL union pool recall:** **`0.77673`** (HR: `0.95258`)
- **Combined RRF top-200 `Recall@200`:** **`0.61881`** (HR@200: `0.88971`)

| Base Scorer | Scorable Items | `Recall@200` | Missing Rate in Pool |
| --- | ---: | ---: | ---: |
| `ease` | 3,000 | **0.66238** | 0.3983 |
| `implicit_als` | 20,668 | **0.66222** | 0.0770 |
| `graph_L30_h1` | 4,000 | **0.51611** | 0.3532 |
| `user_knn` | 20,668 | **0.43993** | 0.0770 |
| `global_pop` | 20,668 | **0.40673** | 0.0770 |
| `bpr_mf` | 20,668 | **0.40309** | 0.0770 |
| `item_knn` | 20,668 | **0.38313** | 0.0770 |
| `train_tags_tfidf` | 27,278 | **0.18773** | 0.0000 |
| `minilm_full` | 27,278 | **0.05019** | 0.0000 |
| `tfidf_title_plot` | 27,278 | **0.04140** | 0.0000 |

## `test` Split (`sampled users n=10,000, seed=42`)

- **Saved table:** `data\processed\ml-20m\candidates\candidates_test_s10k.parquet` (`424.07 MB`, `8,137,817` candidate rows)
- **Users evaluated:** `9,801` (`199` skipped with zero relevant items)
- **Union pool size:** mean **`813.78`**, median `812.0`, p95 `911.0`, max `1063`
- **Combined FULL union pool recall:** **`0.70471`** (HR: `0.97000`)
- **Combined RRF top-200 `Recall@200`:** **`0.52901`** (HR@200: `0.92725`)

| Base Scorer | Scorable Items | `Recall@200` | Missing Rate in Pool |
| --- | ---: | ---: | ---: |
| `implicit_als` | 20,668 | **0.56077** | 0.0769 |
| `ease` | 3,000 | **0.54627** | 0.3987 |
| `graph_L30_h1` | 4,000 | **0.45148** | 0.3532 |
| `user_knn` | 20,668 | **0.40269** | 0.0769 |
| `global_pop` | 20,668 | **0.37035** | 0.0769 |
| `bpr_mf` | 20,668 | **0.36953** | 0.0769 |
| `item_knn` | 20,668 | **0.31304** | 0.0769 |
| `train_tags_tfidf` | 27,278 | **0.16044** | 0.0000 |
| `minilm_full` | 27,278 | **0.04648** | 0.0000 |
| `tfidf_title_plot` | 27,278 | **0.03438** | 0.0000 |

- Total elapsed: `569.8s`

## Key Findings

- **Complementary Stage 1 recall:** Taking the union of top-150 unseen items from 9 diverse scorers + top-50 popular captures **`77.67%`** of validation positives (`HR=95.26%`) and **`70.47%`** of test positives (`HR=97.00%`) inside only **`~812`** candidates (`3.0%` of the 27,278-movie catalog) — **with zero positive injection**.
- **`implicit_als` edges `ease` on `Recall@200` (`test`):** `0.56077` (missing `7.69%`) vs. `0.54627` (missing `39.87%`), because ALS scores all `20,668` warm items while EASE covers its top `3,000` items.
- **Content recall hierarchy at `K=200` (`test`):** `train_tags_tfidf` (`0.16044`, zero missing) leads content by far, while `minilm_full` (`0.04648`) beats `tfidf_title_plot` (`0.03438`) by **`1.35×`**.
- **Motivation for Stage 2 learned fusion (`E10`–`E13`):** Unweighted RRF top-200 (`0.52901` test / `0.61881` val) lags `implicit_als@200` (`0.56077` test) because equal RRF weights dilute strong CF scorers with weaker content scorers.

