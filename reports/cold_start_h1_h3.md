# Cold-Start (`K=5/10/20`, Cold Items) & Confidence-Gated Fusion (`H1`, `H3`)

> **Honesty note:** HMM-inspired strategies (`hmm_cold_user_recent_neighbor`, `hmm_cold_item_neighbor_recent`) adapt the cold-start neighbor/recency mechanisms from Chiasseup Keudjeu et al. (2025) without full EM/Baum-Welch HMM sequence training.

## 1. Cold Users — `ML-100K` (with Real `u.user` Age & Gender Demographics)

| Model | `K=5` NDCG@10 | `K=10` NDCG@10 | `K=20` NDCG@10 |
| --- | ---: | ---: | ---: |
| `ease_cf` | 0.20103 | 0.20924 | 0.25038 |
| `global_popularity` | 0.18968 | 0.19467 | 0.19684 |
| `hmm_cold_user_neighbor` | 0.19423 | 0.19784 | 0.21793 |
| `demographic_age_gender` | 0.19754 | 0.19674 | 0.20604 |
| `genre_jaccard` | 0.12602 | 0.14607 | 0.14411 |
| `content_tfidf` | 0.04004 | 0.04421 | 0.04008 |

## 2. Cold Users — `ML-20M` (`sampled n=1,000, seed=42`, first `K` interactions exposed)

| Model | `K=5` NDCG@10 | `K=10` NDCG@10 | `K=20` NDCG@10 |
| --- | ---: | ---: | ---: |
| `ease_cf` | 0.21081 | 0.23145 | 0.29977 |
| `global_popularity` | 0.19848 | 0.20286 | 0.25450 |
| `hmm_cold_user_neighbor` | 0.11273 | 0.13117 | 0.18125 |
| `minilm_full` | 0.02865 | 0.02631 | 0.02895 |
| `genre_jaccard` | 0.02056 | 0.01853 | 0.01131 |

## 3. Cold Items (`H1`) — `ML-20M` Global-Time Split (`train < 2008Z`, `test >= 2011Z`, `n=1,000` users)

| Model | **Cold-Only `NDCG@10`** | Cold Recall@10 | Cold HR@10 | Overall `NDCG@10` |
| --- | ---: | ---: | ---: | ---: |
| `hmm_cold_item_neighbor_minilm` | **0.00163** | 0.00045 | 0.00886 | 0.02695 |
| `genre_jaccard` | **0.00095** | 0.00093 | 0.00886 | 0.02560 |
| `tfidf_title_plot` | **0.00093** | 0.00038 | 0.00443 | 0.02643 |
| `hmm_cold_item_neighbor_tfidf` | **0.00029** | 0.00004 | 0.00332 | 0.02516 |
| `minilm_full` | **0.00015** | 0.00002 | 0.00221 | 0.02604 |
| `global_popularity` | **0.00000** | 0.00000 | 0.00000 | 0.23647 |
| `ease_cf` | **0.00000** | 0.00000 | 0.00000 | 0.04212 |

## 4. Confidence Features & Confidence-Gated Fusion (`H3`, `ML-20M` `test_s10k`, `n=9,801` paired users)

| Model | **Test NDCG@10** | Recall@10 | Recall@20 | Coverage@10 | `<20` | `20–50` | `>50` | `Δ vs E9_s42` (`p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E9_seed42` (82 feats) | **0.15801** | 0.12848 | 0.20576 | 0.08589 | 0.14659 | 0.14301 | 0.17242 | — |
| `E9_plus_confidence_seed42` (86 feats) | **0.15812** | 0.12921 | 0.20331 | 0.08479 | 0.14609 | 0.14245 | 0.17321 | `+0.00012` (`0.887`) |
| `ConfidenceGated_E9_fallback` | **0.15832** | 0.12881 | 0.20599 | 0.08567 | 0.14706 | 0.14336 | 0.17263 | `+0.00031` (`0.0242`) |

### Gain Importances of the 4 Added Confidence Features (`E9_plus_confidence`)

| Feature | Gain | Splits |
| --- | ---: | ---: |
| `conf_scorer_disagreement` | 874.5 | 70 |
| `conf_history_overlap` | 127.0 | 13 |
| `conf_neighbor_count` | 10.8 | 1 |
| `conf_scorer_coverage` | 0.0 | 0 |

## 5. Hypothesis Verdicts (`H1` & `H3`)

- **`H1` (Cold items — content / HMM-neighbor > popularity & CF):** **SUPPORTED** — best cold-item scorer is **`hmm_cold_item_neighbor_minilm`** (`cold_NDCG@10 = 0.00163`, `HR@10 = 0.00886`) vs. `global_popularity` (`0.00000`) and `ease_cf` (`0.00000`).
- **`H3` (Confidence-gated fusion / confidence features > `E9`):** **PARTIALLY SUPPORTED** — `E9_plus_confidence` Δ = `+0.00012` (`p = 0.887`); `ConfidenceGated_E9_fallback` Δ = `+0.00031` (`p = 0.0242`). Note that `E9` itself already massively outperforms static/fixed blends (`E7a`) on `<20` users (`+28.0%`).
- Total elapsed: `187.3s`
