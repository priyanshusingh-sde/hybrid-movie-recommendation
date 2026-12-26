# RQ1 Content Encoder & User Profile Report — ML-20M (`E4a`–`E4d`, `E5a`–`E5c`)

> **Encoder selection:** chosen strictly on **validation `NDCG@10`** (`sampled users n=2,000, seed=42`). Zero test leakage.
> **Wikipedia coverage note:** `195 / 27,278` movies currently have `has_overview=True` (from the live 200-movie smoke collection); the remaining movies use the fallback `title + year + genres` text (no TMDb text used).

## 1. E4 Encoder Comparison (Validation `NDCG@10`, E5a Mean-Centred Profile)

| Exp | Encoder | **Val NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | Cold Items (H1) NDCG@10 (`n`) | `has_overview=True` | `has_overview=False` | Encode (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E4b` | `tfidf_title_plot` | **0.00932** | 0.01090 | 0.01401 | 0.14825 | 0.00000 (4) | 0.00473 | 0.00886 | 0.803 |
| `E4d` | `all-mpnet-base-v2_full` | **0.00782** | 0.00973 | 0.01752 | 0.25786 | 0.00000 (4) | 0.01065 | 0.00644 | 1161.18 |
| `E4b` | `tfidf_title_only` | **0.00760** | 0.00870 | 0.01086 | 0.14986 | 0.00000 (4) | 0.00145 | 0.00757 | 0.427 |
| `E4d` | `bge-small-en-v1.5_full` | **0.00614** | 0.00659 | 0.01014 | 0.27513 | 0.00000 (4) | 0.01236 | 0.00442 | 346.44 |
| `E4d` | `all-MiniLM-L6-v2_full` | **0.00606** | 0.00634 | 0.01009 | 0.28734 | 0.00000 (4) | 0.01410 | 0.00398 | 174.5 |
| `E4d` | `all-MiniLM-L6-v2_title_only` | **0.00398** | 0.00387 | 0.00723 | 0.31527 | 0.00000 (4) | 0.00061 | 0.00399 | 59.25 |
| `E4a` | `genre_multihot` | **0.00193** | 0.00210 | 0.00216 | 0.27737 | 0.00000 (4) | 0.00490 | 0.00115 | 0.056 |
| `E4c` | `llr_word2vec_title_plot` | **0.00068** | 0.00068 | 0.00096 | 0.17509 | 0.00000 (4) | 0.00000 | 0.00063 | 3.65 |

**Selected winning encoder (val `NDCG@10`):** **`tfidf_title_plot`** (`E4b`, val `NDCG@10 = 0.00932`)

## 2. E5 User Profile Comparison on Winning Encoder (Validation `NDCG@10`)

| Profile | Tuned Params | **Val NDCG@10** | Recall@10 | Cold (H1) NDCG@10 | Coverage@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| `E5a_mean_centered` | `zero_centered_fallback_users=128` | **0.00932** | 0.01090 | 0.00000 | 0.14825 |
| `E5b_recency_weighted` | `half_life_days=90.0` | **0.00526** | 0.00738 | 0.00000 | 0.10012 |
| `E5c_multi_interest_kmeans` | `k_clusters=2` | **0.00402** | 0.00505 | 0.00000 | 0.15738 |

## 3. Winning Content Model Test Result (`test`, `sampled users n=10,000, seed=42`)

| Model | **NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 | Cold (H1) NDCG@10 | Warm NDCG@10 | `has_overview=True` | `has_overview=False` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf_title_plot_e5a` | **0.00927** | 0.00694 | 0.00944 | 0.28554 | 0.72569 | 18.7774 | 0.93189 | 0.00000 | 0.00927 | 0.00110 | 0.00914 |

## 4. Encoder Versions & Caching

| Encoder | Backend / Model | Shape | Version Metadata |
| --- | --- | --- | --- |
| `genre_multihot` | `genre_multihot` | `[27278, 19]` | `1.7.2` |
| `tfidf_title_only` | `tfidf_title_only` | `[27278, 11034]` | `1.7.2` |
| `tfidf_title_plot` | `tfidf_title_plot` | `[27278, 20000]` | `1.7.2` |
| `llr_word2vec_title_plot` | `gensim_word2vec` | `[27278, 128]` | `4.4.0` |
| `all-MiniLM-L6-v2_title_only` | `all-MiniLM-L6-v2` | `[27278, 384]` | `6.3.0` |
| `all-MiniLM-L6-v2_full` | `all-MiniLM-L6-v2` | `[27278, 384]` | `6.3.0` |
| `bge-small-en-v1.5_full` | `BAAI/bge-small-en-v1.5` | `[27278, 384]` | `6.3.0` |
| `all-mpnet-base-v2_full` | `all-mpnet-base-v2` | `[27278, 768]` | `6.3.0` |

- Zero-centred fallback users (all train ratings identical): `128`
- Total elapsed: `2708.5s`

## 5. Key Findings & Protocol Notes

- **Sentence embeddings vs. lexical TF-IDF (`has_overview` split):** On the `195` movies that currently have real Wikipedia plot text (`has_overview=True`), **`all-MiniLM-L6-v2_full` (`0.01410`)** beats `tfidf_title_plot` (`0.00473`) by **`3.0×`** and beats `all-MiniLM-L6-v2_title_only` (`0.00061`) by **`23.1×`**, with `bge-small-en-v1.5_full` (`0.01236`) and `all-mpnet-base-v2_full` (`0.01065`) also far ahead of TF-IDF.
- **Why TF-IDF won overall validation `NDCG@10` today:** Because `99.3%` of movies (`27,083 / 27,278`) currently lack collected Wikipedia plots (`has_overview=False`), falling back to `title + year + genres`, lexical matching of franchise/sequel titles lets `tfidf_title_plot` (`0.00886` on `has_overview=False`) edge out `all-mpnet-base-v2_full` (`0.00644`, highest `Recall@20` at `0.01752`). Completing the full resumable Wikipedia plot backfill is the highest-leverage next step before final thesis RQ1 numbers.
- **Diversity / coverage tradeoff (RQ5 preview):** `tfidf_title_plot_e5a` hits `Coverage@10 = 0.28554` (`4.7×` higher than `EASE`'s `0.06097`) and `Gini@10 = 0.93189` (vs. `0.98780` for `EASE`), making content scorers valuable candidates for Stage 2 hybridization even when standalone `NDCG@10` (`0.00927`) trails CF (`0.13046`).
- **Rule 2 compliance:** Only the winning RQ1 encoder+profile (`tfidf_title_plot_e5a` → `E5`) was evaluated once on the `test` split (`n=10,000, seed=42`). All 8 encoders and 3 profile strategies were compared strictly on validation `NDCG@10` (`n=2,000, seed=42`).
- **Cold-item slice (H1):** Reported separately (`n=4` users with cold relevant targets in the 2k validation sample; all models scored `0.00000` inside top-10 against 27,278 candidates). Re-run on the full cold-item/global-time evaluation (`E15`) where cold targets comprise `27.5%` of test ratings for stronger statistical power.
- **Optional contrastive fine-tuning:** Deferred intentionally until full Wikipedia plots are backfilled, per the task plan ("Optional, only after frozen results").

