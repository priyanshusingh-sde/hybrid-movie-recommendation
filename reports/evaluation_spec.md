# Evaluation Specification (One-Page Reference)

Single evaluator for every model: [`src/recsys/eval/protocol.py`](../src/recsys/eval/protocol.py) (`FullCatalogEvaluator`).

## 1. Ranking Protocol
- **Split:** Per-user chronological **70% train / 10% validation / 20% test** (headline). Random 80/10/10 (5 seeds) is E6 diagnostic only — never used for selection.
- **Full-catalogue ranking:** For each evaluated user, score **every movie** in the catalog not seen in `train` (validation evaluation) or `train + validation` (test evaluation, `mask_val_in_test = true`). **Zero negative sampling** (no `1 + 100` shortcuts).
- **Binary relevance:** `relevant = (rating >= 4.0)`.
- **Tie-break:** Stable sort by `(score DESC, item_idx ASC)`.
- **Test-window rule (Rule 2):** Each final model evaluates `test` **once**; repeated calls on the same `SplitBundle` emit a `Rule 2` warning.

## 2. Users With No Relevant Test Item
- If a user has `0` items with `rating >= 4.0` in the evaluation split, `IDCG = 0` and recall denominator `= 0`.
- **Policy:** Exclude these users from mean accuracy metrics (`exclude_no_relevant_users = true`) and **explicitly report** both `n_users_skipped_no_relevant` and `pct_users_skipped_no_relevant` in every `EvalReport`.

## 3. Metrics
| Category | Metric | Formula / Definition |
| --- | --- | --- |
| **Headline** | **`NDCG@10`** | $\mathrm{DCG}@10 / \mathrm{IDCG}@10$ with binary relevance `rating >= 4.0` |
| Ranking | `Recall@10`, `Recall@20` | Hits in top-K divided by `|relevant|` |
| Ranking | `Precision@K` | Hits in top-K divided by `K` |
| Ranking | `F1@K` | $2 \cdot P@K \cdot R@K / (P@K + R@K)$ (`0` if sum `= 0`) |
| Ranking | `HR@K` | `1` if `>= 1` hit in top-K, else `0` |
| Ranking | `MAP@10` | Mean precision at each hit rank divided by `min(|relevant|, 10)` |
| Ranking | `MRR@K` | Reciprocal rank of the **first** hit in top-K |
| Ranking | `ARHR@K` | **Sum** of reciprocal ranks across **all** hits in top-K |
| Beyond-accuracy | `Coverage@10` | Fraction of full catalog recommended to `>= 1` user |
| Beyond-accuracy | `ILD@10` | Mean pairwise cosine distance `1 - cos(i, j)` within top-10 |
| Beyond-accuracy | `Novelty@10` | Mean $-\log_2(p_{\text{train}}(i))$ with smoothing `0.5 / (N_train + 1)` |
| Beyond-accuracy | `Gini@10` | Exposure inequality across full catalog (`0` uniform, `1` concentrated) |
| Beyond-accuracy | `Mean popularity`, `Long-tail share` | Train count mean & share outside top-20% train-popular items |
| Rating models **only** | `RMSE`, `MAE` | `evaluate_rating_predictions()` — **never** used to select rankers or blend weights (Rule 3) |

## 4. Required Slices (Train-Only Definitions, Rule 1)
- **User activity:** `< 20` (`lt_20`), `20–50` (`20_to_50`), `> 50` (`gt_50`) training interactions.
- **Item warmth:** `warm` (`train_count > 0`) vs. `cold` (`train_count == 0`) relevant test targets.
- **Item popularity:** `head` (top `20%` of train-rated items by train count) vs. `long_tail` (remaining `80%` + cold items).

## 5. ML-20M Batching, Dev Sampling & Statistical Testing
- **Batched scoring:** Users are scored in chunks (`batch_size = 256` default via `scorer.score_batch()`) so peak RAM stays small (~28 MB per score batch for 27,278 movies).
- **Development sampling:** During dev iteration on ML-20M, pass `sample_n_users=10_000, sample_seed=42`. Every report sets `is_sampled_users: true` and `evaluation_label: "sampled users (n=10,000, seed=42)"`. Final reported results use **all** test users.
- **Per-user export:** Pass `save_per_user_path=...parquet` to persist per-user scores (`user_idx`, `n_train`, `user_slice`, `n_relevant`, all `@K` metrics, warm/cold/head/tail columns) for paired Wilcoxon / bootstrap significance tests.
