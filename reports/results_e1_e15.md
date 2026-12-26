# Experiment Results Table (E1–E15)

> **Note:** For the complete unified leaderboard combining `E1`–`E5` **and** Stage 2 (`E6a`, `E6b`, `E7a`, `E7b`, `E8`, `RQ3_adaptive_n_kappa`, `E9` LightGBM, `E10` PyTorch MLP) plus the ID mapping reconciliation table, see **[MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md)**.
> Auto-generated from `reports/experiment_runs.csv`. Shows **best valid run by `NDCG@10`** per experiment ID. **Unrun cells are intentionally left blank (Rule 6).**
> `E6` is a random-split diagnostic only — never used for model or weight selection (Rule 3).

## Headline Best Run per Experiment

| experiment_id | rq | description | status | dataset | part | model_name | eval_label | ndcg@10 | recall@10 | recall@20 | map@10 | mrr@10 | coverage@10 | novelty@10 | gini@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Baseline | Random & Popularity sanity floors (chronological 70/10/20) | done | ml-20m | test | global_popularity | sampled users (n=10,000, seed=42) | 0.080246 | 0.059784 | 0.098915 | 0.039419 | 0.161473 | 0.005756 | 8.389914 | 0.999256 |
| E2 | Baseline | ItemKNN (adjusted cosine) & UserKNN (Pearson) CF | done | ml-20m | test | user_knn_pearson | sampled users (n=10,000, seed=42) | 0.110884 | 0.086775 | 0.136892 | 0.056135 | 0.211627 | 0.015287 | 8.816906 | 0.99791 |
| E3 | Baseline | BiasedMF, BPR-MF, Implicit ALS & EASE CF | done | ml-20m | test | ease | sampled users (n=10,000, seed=42) | 0.130459 | 0.101856 | 0.172673 | 0.066739 | 0.243299 | 0.060965 | 9.635117 | 0.987797 |
| E4 | RQ1 | Content-based cosine: genres multi-hot | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E5 | RQ1 | Content-based cosine: TF-IDF (title + genres + train tags) | done | ml-20m | test | tfidf_title_plot_e5a | sampled users (n=10,000, seed=42) | 0.009268 | 0.00694 | 0.009444 | 0.003908 | 0.024214 | 0.285541 | 18.77745 | 0.931892 |
| E6 | RQ4 | Random 80/10/10 split comparison (diagnostic ONLY — Rule 3) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E7 | RQ1 | Content-based cosine: Dunning Log-Likelihood Ratio (LLR) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E8 | RQ1 | Content-based cosine: MovieLens Genome vectors (centered/z-scored) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E9 | RQ1 | Content-based cosine: Wikipedia sentence embeddings (MiniLM) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E10 | RQ2 | Fixed linear blend of Stage 1 base scorers | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E11 | RQ3 | Adaptive context-gated weight blend (by user/item activity) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E12 | RQ2/RQ3 | LightGBM LambdaRank Stage 2 meta-ranker over candidates | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E13 | RQ2/RQ3 | LightGBM + context features + SHAP attribution | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E14 | RQ5 | Diversity / coverage / popularity-bias re-ranking (MMR / calibration) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E15 | Robustness | Global-time & cold-user (K=5/10/20) generalization stress test | unrun |  |  |  |  |  |  |  |  |  |  |  |  |

## All Valid Completed Runs (Sorted by `NDCG@10`)

| exp | model_name | dataset | part | eval_label | **ndcg@10** | recall@10 | recall@20 | coverage@10 | novelty@10 | gini@10 | runtime_s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E3` | `ease` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.130459** | 0.101856 | 0.172673 | 0.060965 | 9.635117 | 0.987797 | 139.87 |
| `E2` | `user_knn_pearson` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.110884** | 0.086775 | 0.136892 | 0.015287 | 8.816906 | 0.99791 | 149.24 |
| `E3` | `implicit_als` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.109445** | 0.090348 | 0.158485 | 0.052606 | 9.658649 | 0.987599 | 207.05 |
| `E2` | `item_knn_adj_cosine` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.103074** | 0.073738 | 0.120454 | 0.084794 | 9.640565 | 0.992094 | 157.23 |
| `E1` | `global_popularity` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.080246** | 0.059784 | 0.098915 | 0.005756 | 8.389914 | 0.999256 | 140.019 |
| `E3` | `bpr_mf` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.076239** | 0.058985 | 0.097267 | 0.005572 | 8.378156 | 0.999259 | 356.11 |
| `E1` | `recent_popularity` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.070292** | 0.052024 | 0.087917 | 0.004986 | 8.799806 | 0.999378 | 153.98 |
| `E1` | `shrunk_mean` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.056867** | 0.037737 | 0.068742 | 0.003043 | 9.302133 | 0.999481 | 143.34 |
| `E1` | `user_item_bias` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.047897** | 0.032632 | 0.04333 | 0.002713 | 9.726882 | 0.999524 | 140.613 |
| `E3` | `biased_mf_sgd` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.036604** | 0.025485 | 0.034935 | 0.006929 | 13.316016 | 0.999114 | 1179.82 |
| `E5` | `tfidf_title_plot_e5a` | `ml-20m` | `test` | sampled users (n=10,000, seed=42) | **0.009268** | 0.00694 | 0.009444 | 0.285541 | 18.77745 | 0.931892 | 2708.44 |
