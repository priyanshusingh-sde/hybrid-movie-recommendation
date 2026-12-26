# Experiment Results Table (E1–E15)

> Auto-generated from `reports/experiment_runs.csv`. **Unrun cells are intentionally left blank (Rule 6).**
> `E6` is a random-split diagnostic only — never used for model or weight selection (Rule 3).

| experiment_id | rq | description | status | dataset | part | model_name | eval_label | ndcg@10 | recall@10 | recall@20 | map@10 | mrr@10 | coverage@10 | novelty@10 | gini@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Baseline | Random & Popularity sanity floors (chronological 70/10/20) | done | ml-20m | test | user_item_bias | sampled users (n=10,000, seed=42) | 0.047897 | 0.032632 | 0.04333 | 0.023612 | 0.111664 | 0.002713 | 9.726882 | 0.999524 |
| E2 | Baseline | Sparse shrunk cosine ItemKNN collaborative filtering | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E3 | Baseline | Implicit ALS / BPR collaborative filtering | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E4 | RQ1 | Content-based cosine: genres multi-hot | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
| E5 | RQ1 | Content-based cosine: TF-IDF (title + genres + train tags) | unrun |  |  |  |  |  |  |  |  |  |  |  |  |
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
