# Extra Signals & ON/OFF Ablation Report — ML-20M

> **Evaluation protocol:** Validation split only (`sampled users n=2,000, seed=42`). Test window untouched (Rule 2).
> **Anchor model for ON/OFF delta:** frozen `EASE` (`l2_reg=500`, top 3k items), OFF val `NDCG@10 = 0.12327`, `Recall@10 = 0.15521`.
> **Checkpointing:** Every completed signal saved atomically under `artifacts/checkpoints/extra_signals_ml20m/`.

## 1. Co-Rating Graph Sweep (`L ∈ {10, 20, 30, 40}`, 2-hop normalised path products)

| Signal | Active Nodes | Directed Edges | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `graph_L10_h2` | 4,000 | 400,000 | 0.07702 | 0.09345 | 0.00510 | 0.12327 | 0.12260 | **-0.00067** | 0.05 |
| `graph_L20_h2` | 4,000 | 400,000 | 0.07699 | 0.09342 | 0.00510 | 0.12327 | 0.12260 | **-0.00067** | 0.05 |
| `graph_L30_h2` | 4,000 | 400,000 | 0.07702 | 0.09345 | 0.00510 | 0.12327 | 0.12260 | **-0.00067** | 0.05 |
| `graph_L40_h2` | 4,000 | 400,000 | 0.07702 | 0.09345 | 0.00510 | 0.12327 | 0.12260 | **-0.00067** | 0.05 |

### Walk-Length Ablation at Best `L = 30` (`max_hops ∈ {1, 2, 3}`, `hop_decay=0.5`)

| Signal | Hops | Standalone NDCG@10 | Recall@10 | Coverage@10 | ON (EASE + sig) | **Δ NDCG@10** | Best α |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `graph_L30_h1` | 1 | 0.08223 | 0.09907 | 0.00557 | 0.12298 | **-0.00029** | 0.05 |
| `graph_L30_h2` | 2 | 0.07702 | 0.09345 | 0.00510 | 0.12260 | **-0.00067** | 0.05 |
| `graph_L30_h3` | 3 | 0.07491 | 0.09158 | 0.00480 | 0.12276 | **-0.00051** | 0.05 |

## 2. Headline-Safe Feature Signals (ON vs. OFF)

| Signal | Status | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `genre_jaccard` | ON (evaluated) | 0.00085 | 0.00108 | 0.02639 | 0.12327 | 0.12335 | **+0.00008** | 0.10 |
| `train_tags_tfidf` | ON (`<2008-01-01T00:00:00Z`) | 0.02214 | 0.02279 | 0.08252 | 0.12327 | 0.12459 | **+0.00132** | 0.30 |
| `demographic_age_gender` | OFF (ML-20M unsupported) | — | — | — | 0.12327 | — | — | — |
| `vader_review_sentiment` | OFF (skipped) | — | — | — | 0.12327 | — | — | — |

- **Training-period tag filter (`timestamp < 2008-01-01T00:00:00Z` and `<= user_train_cutoff`):** kept **`36,719 / 465,052`** tags (`428,333` dropped as post-cutoff).
- **Demographics (`age`, `gender`):** `supported=False` on `ml-20m` (enabled for `ML-100K` and `ML-1M` only, enforced by `ValueError` guard).
- **VADER review sentiment:** `Skipped: no licensed movie review text source is present in this workspace. MovieLens tags are short phrases (not reviews), Wikipedia plots are neutral encyclopedic summaries (CC BY-SA 4.0), and TMDb text is disallowed by project rules.`

## 3. SEPARATE ABLATION — Tag Genome Similarity (POTENTIAL FULL-DATASET LEAKAGE!)

> **WARNING:** GroupLens computed `genome_scores.csv` from the **entire** dataset (including future ratings/tags after the split cutoff). **NEVER include Genome in any headline model or Stage 2 final blend.**

| Signal | Movies Covered | Headline Allowed? | Standalone NDCG@10 | Recall@10 | Coverage@10 | OFF (EASE) | ON (EASE + sig) | **Δ NDCG@10** | Best α |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `genome_ablation_ONLY` | 10,381 | **NO (`ALLOW_IN_HEADLINE=False`)** | 0.02801 | 0.03159 | 0.09795 | 0.12327 | 0.12385 | **+0.00058** | 0.10 |

- Total elapsed: `366.0s`

## 4. Key Findings

- **Why `L ∈ {10, 20, 30, 40}` tied on ML-20M:** On the top-4,000 active movie pool (`top_k_neighbors=100`), every node's top-100 co-rated neighbors already share `> 40` raters, so all four thresholds produced the same `400,000` directed edges (`NDCG@10 = 0.07699–0.07702`). Shorter 1-hop walks (`0.08223`) outperformed 2-hop (`0.07702`) and 3-hop (`0.07491`), and blending the graph directly onto `EASE` slightly hurt (`-0.00029` to `-0.00067`) because both derive from the same popular co-rating matrix.
- **Biggest leak-free lift (`train_tags_tfidf_pre_t1`):** Using only `36,719 / 465,052` tags strictly before `2008-01-01T00:00:00Z` and `<= user_train_cutoff` (`92.1%` dropped!), tag TF-IDF achieved `0.02214` standalone `NDCG@10` (`2.4×` `tfidf_title_plot`) and **improved `EASE` by `+0.00132` (`0.12327 → 0.12459` at `α = 0.30`, upper edge of grid)** — even more than the leaky full-dataset Genome ablation (`+0.00058`).
- **Genre Jaccard:** Weak alone (`0.00085`), slight positive blend delta (`+0.00008` at `α = 0.10`).
- **Genome ablation kept strictly isolated:** `ALLOW_IN_HEADLINE = False` prevents accidental inclusion in Stage 2 headline blends.

