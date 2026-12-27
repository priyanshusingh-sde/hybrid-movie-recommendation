# Research Questions (`RQ1`–`RQ5`) & Hypotheses (`H1`–`H3`) Synthesis

> **Strict evidence policy (Rules 1–7):** Every number below comes verbatim from saved experimental outputs in this repository (`reports/`). No metric is invented, no RMSE or random-split result was used for model selection, and every limitation is stated explicitly.
> **Primary protocol:** per-user chronological `70/10/20` split, **full-catalogue unseen ranking**, `relevant = rating >= 4.0`. On `ML-20M`, Stage 2 evaluation uses a fixed seeded sample of `10,000` users (`seed=42`, `9,801` with relevant test items, `199` skipped).

---

## Executive Summary Table

| ID | Question / Hypothesis | Primary Evidence | Verdict | Key Caveat |
| --- | --- | --- | --- | --- |
| **RQ1** | Sentence embeddings vs. genre, TF-IDF, LLR-Word2Vec | [rq1_e4_e5_content.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq1_e4_e5_content.md), [extra_signals_ablation.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/extra_signals_ablation.md) | **Conditional Yes (when plots exist)** | Only `195 / 27,278` (`0.7%`) movies currently have Wikipedia plots; on those `195`, MiniLM is `3.0×` TF-IDF (`0.01410` vs `0.00473`), while TF-IDF leads overall (`0.00932`) on fallback title+year+genre text |
| **RQ2** | Ranking-trained hybrid vs. linear blend | [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md), [e9_lgbm_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e9_lgbm_results.md), [e10_mlp_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e10_mlp_results.md) | **Yes (strong, Holm-significant)** | Both `E9` (`+0.02358`, `p_holm=1.60e-73`) and `E10` (`+0.01225`, `p_holm=5.94e-29`) beat `E7a` on `ML-20M`; on tiny `ML-100K` (`~754` meta-fit users), smooth `E10`/`E8` edge out `E9` |
| **RQ3** | Non-linear meta-model with context vs. fixed/adaptive weights | [lofo_ablation.png](file:///s:/CODING%20STUFF/AIML/HMR/reports/figures/lofo_ablation.png), [shap_cold_vs_heavy.png](file:///s:/CODING%20STUFF/AIML/HMR/reports/figures/shap_cold_vs_heavy.png), [gap_fixes_report.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/gap_fixes_report.md) | **Yes (largest gain for `<20` users)** | Dropping `USER_CTX` costs `-0.01005` on `<20` vs `-0.00130` on `>50` (`7.7×`). Dropping the 3 era cols drops `0.15801 → 0.15355`, so ~79% of `E9`'s gain over `E7a` is non-era context & non-linear fusion |
| **RQ4** | Random-split accuracy surviving a chronological split | [rq4_cross_dataset.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq4_cross_dataset.md) | **`~44–48%` survives (`-51.9%` to `-55.5%` drop)** | `global_time` shows *higher* raw `NDCG@10` despite collapsed `union_recall` (`0.4581` / `0.2606`) due to active-survivor evaluation bias |
| **RQ5** | Cost in diversity, coverage, novelty & popularity bias | [rq5_rerank_frontier.png](file:///s:/CODING%20STUFF/AIML/HMR/reports/figures/rq5_rerank_frontier.png), [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md) | **Mild-to-steep trade-off; light tuning is nearly free** | `E9` improves `Cov@10`/`Nov`/`Gini` over `E7a` out-of-the-box; within a top-100 `E9` pool, MMR `λ=0.9` adds `+3.4%` `ILD` (`-0.61%` NDCG) and cal `β=0.1` cuts `KL` `-11.2%` (`-0.03%` NDCG), while global `Cov`/`Gini` barely move until `β≥0.7` |
| **H1** | Cold items: content / HMM-neighbor > popularity & CF | [cold_start_h1_h3.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/cold_start_h1_h3.md) | **Supported** | Absolute scores are very small (`0.00163` vs `0.00000`) under full-catalogue `global_time` ranking with `27.5%` cold test items |
| **H2** | *(Unwritten in `PROJECT.md`; paired w/ `RQ2`/`RQ3`)* Non-linear LTR meta-model > linear & RMSE blends | [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md), [MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md) | **Supported on `ML-1M` & `ML-20M`** | Reversed rank for `E9` vs `E10`/`E8` on small `ML-100K` (`E10` `0.17447` > `E8` `0.17261` > `E3_ease` `0.16564` > `E9` `0.16160`) |
| **H3** | Confidence-gated fusion / confidence features > `E9` | [cold_start_h1_h3.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/cold_start_h1_h3.md) | **Partially supported** | `E9_plus_confidence` (`+0.00012`, `p=0.887`) is flat; `ConfidenceGated_E9_fallback` adds a tiny significant edge (`+0.00031`, `p=0.0242`) |

---

## Detailed Evidence & Cautious Answers

### RQ1 — Sentence Embeddings vs. Genre, TF-IDF, and LLR-Word2Vec
- **Tables:** [rq1_e4_e5_content.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq1_e4_e5_content.md), [extra_signals_ablation.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/extra_signals_ablation.md)
- **Validation (`n=2,000` sampled users, `E5a` mean-centred profile):**
  - Overall: `tfidf_title_plot` **`0.00932`** > `all-mpnet-base-v2_full` `0.00782` > `tfidf_title_only` `0.00760` > `bge-small-en-v1.5_full` `0.00614` > `all-MiniLM-L6-v2_full` `0.00606` > `all-MiniLM-L6-v2_title_only` `0.00398` > `genre_multihot` `0.00193` > `llr_word2vec_title_plot` `0.00068`.
  - **`has_overview=True` (`195` movies with real Wikipedia plots):** `all-MiniLM-L6-v2_full` **`0.01410`** = **`3.0×`** `tfidf_title_plot` (`0.00473`) and **`23.1×`** `all-MiniLM-L6-v2_title_only` (`0.00061`), with `bge-small-en-v1.5_full` (`0.01236`) and `all-mpnet-base-v2_full` (`0.01065`) also clearly ahead of TF-IDF.
  - **Test (`n=9,801` eval users):** winning `tfidf_title_plot_e5a` hits `NDCG@10 = 0.00927` (`-0.07098` vs `E1_global_popularity`, 95% CI `[-0.07414, -0.06803]`, `p_holm < 1e-300`), yet delivers **`Coverage@10 = 0.28554`** (`4.7×` `EASE`'s `0.06097`), **`ILD@10 = 0.7257`**, and **`Gini@10 = 0.93189`**.
  - **Pre-`2008-01-01Z` training-period tags (`36,719 / 465,052` tags):** standalone `0.02214`, adding **`+0.00132`** over `EASE` (more than isolated, potentially leaky `genome_ablation_ONLY` at `+0.00058`, `ALLOW_IN_HEADLINE=False`).
- **Cautious answer:** Dense sentence embeddings **substantially outperform** lexical TF-IDF, genres, and LLR-Word2Vec *when rich plot text is actually present*, and pre-cutoff user tags provide the strongest leak-free auxiliary text lift. However, we **cannot claim dense embeddings win overall on `ML-20M` yet** because `99.3%` (`27,083 / 27,278`) of movies currently lack Wikipedia plots and fall back to `title + year + genres`, where exact sequel/franchise token overlap favours TF-IDF. Backfilling all 27k plots is required before declaring a final RQ1 winner.

### RQ2 — Ranking-Trained Hybrid vs. Linear Blend
- **Tables:** [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md), [MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md)
- **5-seed & paired Wilcoxon + 2,000-bootstrap results (`ML-20M` `test_s10k`, `n=9,801`):**
  - `E9_lgbm_lambdarank_5seed`: **`0.16058`** ens (`0.15724 ± 0.00065` per seed).
  - `E10_pytorch_mlp_5seed`: initial 12ep **`0.14924`** ens (`0.14780 ± 0.00111` mean); resumed 24ep **`0.14980`** ens (`0.14811 ± 0.00147` mean).
  - `E9` vs `E7a_linear_ndcg10` (`0.13699`): **`+0.02358` (`+17.2%`)**, 95% CI `[+0.02120, +0.02618]`, **`p_holm = 1.60e-73`**.
  - `E10` (12ep `per_user.parquet`) vs `E7a`: **`+0.01225` (`+8.9%`)**, 95% CI `[+0.01016, +0.01432]`, **`p_holm = 5.94e-29`**.
  - `E9` vs `E10`: **`+0.01133`**, 95% CI `[+0.00955, +0.01306]`, **`p_holm = 4.25e-36`**.
  - `E9` vs `E3_ease` (`0.13046`): **`+0.03012` (`+23.1%`)**, 95% CI `[+0.02757, +0.03255]`, **`p_holm = 3.76e-118`**.
  - **Rule 3 confirmation (`E6a` RMSE diagnostic vs ranking):** `E7a` beats `E6a_linear_rmse_diag` (`0.11200`) by **`+0.02499`**, 95% CI `[+0.02271, +0.02712]`, **`p_holm = 2.91e-110`**; `E9` beats `E6a` by **`+0.04858`**, `p_holm = 6.53e-194`. Meanwhile, non-ranking pointwise `E8_logreg_stacker` (`0.13073`) does **not** significantly beat `E3_ease` (`+0.00028`, 95% CI `[-0.00136, +0.00185]`, **`p_holm = 0.60`**).
- **Cautious answer:** On `ML-20M`, directly optimizing a ranking loss (`lambdarank` or listwise softmax) over Stage-1 candidates delivers large, Holm-significant gains over fixed linear blends, RRF (`E7b`: `0.12325`), logistic stacking (`E8`), and RMSE-tuned blending (`E6a`). Tree-based `E9` outperforms neural `E10` on `ML-20M` (`82` mixed tabular features with sharp `rank_*`/`missing_*` thresholds), though on the smaller `ML-100K` prototype (`v0.1`), smoother `E10` (`0.17447`) and `E8` (`0.17261`) beat `E9` (`0.16160`).

### RQ3 — Non-Linear Meta-Model with Context vs. Fixed / Adaptive Weights
- **Figures:** ![LOFO Ablation](figures/lofo_ablation.png) | ![Global SHAP Top 20](figures/shap_global_top20.png) | ![SHAP Cold vs Heavy](figures/shap_cold_vs_heavy.png)
- **Head-to-head vs adaptive baseline:** `E9` (`0.16058`) beats `RQ3_adaptive_n_kappa` (`0.12578`) by **`+0.03480`**, 95% CI `[+0.03176, +0.03768]`, **`p_holm = 6.52e-108`**.
- **LOFO ablation on `E9` (`seed=42`, full ref = `0.15801` | `<20`: `0.14659` | `>50`: `0.17242`):**
  - `-BASE_CF` (20 cols): overall **`-0.00602`** (`<20`: `-0.00674`, `>50`: `-0.00311`)
  - `-ITEM_CTX` (26 cols): overall **`-0.00511`** (`<20`: **`-0.00936`**, `>50`: `-0.00391`)
  - `-USER_CTX` (6 cols): overall **`-0.00463`** (`<20`: **`-0.01005`**, `>50`: `-0.00130` — **`7.7×` larger drop for cold/light users**)
  - `-CROSS_CTX` (3 cols): overall **`-0.00149`** (`<20`: `-0.00123`, `>50`: `-0.00127`)
  - `-BASE_CONTENT` (16 cols): overall **`-0.00109`** (`<20`: **`-0.00528`**, `>50`: `-0.00054` — **`9.8×` larger drop for cold/light users**)
  - `-BASE_POP_RRF` (7 cols): overall **`-0.00078`** (`<20`: `-0.00457`, `>50`: **`+0.00051`** — slightly helps heavy users when dropped)
  - `-BASE_GRAPH` (4 cols): overall **`-0.00048`** (`<20`: `-0.00190`, `>50`: `-0.00048`)
- **SHAP `TreeExplainer` (`3,000` cold `<20` + `3,000` heavy `>50` candidate rows):**
  - Top 6 global features by mean `|SHAP|`: `score_implicit_als` (`0.70213`), `x_log_pop_minus_user_usual` (`0.59042`), `norm_score_implicit_als` (`0.58310`), `norm_score_ease` (`0.30732`), `u_time_since_last_days` (`0.19321`), `rank_ease` (`0.17618`). `max_cos_to_liked` also enters the global top 20 (`0.03811`).
  - Group attribution shifts from CF-heavy for `>50` users (**`BASE_CF`: `58.15%`** vs **`50.94%`** for `<20`) toward context & content for `<20` users (`CROSS_CTX`: `20.20%` vs `17.57%`; `USER_CTX`: `9.06%` vs `6.49%`; `ITEM_CTX`: `8.92%` vs `7.72%`; `BASE_CONTENT`: `4.69%` vs `4.00%`; `BASE_GRAPH`: `1.56%` vs `1.29%`).
  - **LOFO vs. SHAP collinearity note:** `CROSS_CTX` carries **`18.94%`** of SHAP attribution yet dropping it costs only `-0.00149` in LOFO because `ITEM_CTX` (`i_train_pop`, `i_log_train_pop`) and `USER_CTX` (`u_usual_pop`) remain available for trees to reconstruct the popularity mismatch.
- **Cautious answer:** Non-linear context-aware fusion substantially outperforms fixed and `n/(n+κ)` adaptive weights, and **context + content matter disproportionately for light users (`<20`)** — both in LOFO impact and SHAP share. Era-alignment features (`u_time_since_last_days`, `i_release_year`, `i_age_at_pred`) account for only `-0.00446` of `E9`'s advantage (`0.15801 → 0.15355`), confirming ~79% of the lift over `E7a` comes from non-era context and non-linear Stage-1 fusion.

### RQ4 — How Much Random-Split Accuracy Survives a Chronological Split
- **Table:** [rq4_cross_dataset.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq4_cross_dataset.md) (identical config-driven pipeline across `ML-1M` & `ML-20M`)
- **Random (`80/10/10`) → Per-User Chronological (`70/10/20`):**
  - `ML-1M` (full users): `E9` `0.29693 → 0.13206` (**`-0.16487`, `-55.5%`**); `E6` `0.18568 → 0.09026` (**`-51.4%`**).
  - `ML-20M` (`2,500` sampled): `E9` `0.30296 → 0.14558` (**`-0.15738`, `-51.9%`**); `E6` `0.21796 → 0.08389` (**`-61.5%`**).
- **Final-refit (`train + val` Stage 1, Stage 2 frozen):** `ML-1M` `E9` **`+0.02049`** (`→ 0.15255`); `ML-20M` `E9` **`+0.02172`** (`→ 0.16730`).
- **Global-time survivor caveat:** On `global_time`, raw `NDCG@10` rose (`0.31060` / `0.31352`) even though candidate `union_recall` **collapsed** (`0.4581` on `ML-1M`, `0.2606` on `ML-20M` with **`27.5%` cold test items**) because only active survivor users (`1,769 / 6,040` on `ML-1M`) appear after `T2` over multi-year windows.
- **Cautious answer:** Only **`~44–48%`** of random-split `E9` `NDCG@10` survives a realistic per-user chronological split (`2.1×–2.6×` inflation under random splitting). `E9` still wins all `6 / 6` `(dataset, split)` cells.

### RQ5 — Cost in Diversity, Coverage, Novelty & Popularity Bias
- **Figure:** ![RQ5 Frontier](figures/rq5_rerank_frontier.png) | **Tables:** [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md)
- **Built-in Stage 2 shift (`E7a → E9`):** `E9` simultaneously **raised** `Coverage@10` (`0.06082 → 0.08179`, `+34.5%`), raised `Novelty@10` (`9.403 → 9.859`), and **lowered** `Gini@10` (`0.99150 → 0.98435`), with a small dip in `ILD@10` (`0.6906 → 0.6684`).
- **Post-hoc re-ranking inside top-100 `E9` pool (`val_s5k` selected at `≤2%` NDCG drop; tested on `test_s10k`):**
  - **MMR (`λ=0.9`, val-selected):** `NDCG@10` `0.16058 → 0.15960` (**`-0.61%`**), `ILD@10` `0.6683 → 0.6909` (**`+3.4%`**), `Genre KL` `0.6382 → 0.5791` (**`-9.3%`**). Aggressive `λ=0.3` pushes `ILD@10` to **`0.8488` (`+27.0%`)** at `-19.9%` `NDCG@10` (`0.12863`), while slightly *increasing* `Gini@10` (`0.98435 → 0.98582`).
  - **Genre Calibration (`β=0.1`, val-selected):** `NDCG@10` `0.16058 → 0.16053` (**`-0.03%`**, virtually free), `Genre KL` `0.6382 → 0.5669` (**`-11.2%`**), `ILD@10` `0.6683 → 0.6756`. Strong `β=0.7` cuts `KL` **`-65.5%`** (`0.2204`) and improves all four beyond-accuracy metrics (`ILD=0.6911`, `Cov=0.08344`, `Nov=9.913`, `Gini=0.98396`) at `-17.9%` `NDCG@10` (`0.13185`). At `β=0.9`, `Cov=0.08901` (`+8.8%`) and `Gini=0.98216` cost `-31.5%` `NDCG@10`.
- **Cautious answer:** Mild post-hoc re-ranking (especially Steck genre calibration at `β=0.1` or MMR at `λ=0.9`) improves intra-list diversity and profile calibration at `<1%` `NDCG@10` cost. However, re-ranking *only* within `E9`'s top-100 pool yields modest catalogue-coverage and exposure-Gini gains; larger fairness gains require broader candidate pools or explicit Stage-1 content injection (`tfidf_title_plot`: `Cov@10 = 0.28554`, `Gini@10 = 0.93189`).

### Hypotheses `H1`–`H3`
- **`H1` (Cold items — content / HMM-neighbor > popularity & CF):** **SUPPORTED** ([cold_start_h1_h3.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/cold_start_h1_h3.md)). Under `ML-20M` `global_time` (`train < 2008Z`, `test >= 2011Z`, `n=1,000`), `hmm_cold_item_neighbor_minilm` achieves cold-only `NDCG@10 = 0.00163` (`HR@10 = 0.00886`), followed by `genre_jaccard` (`0.00095`) and `tfidf_title_plot` (`0.00093`), vs. `0.00000` for `global_popularity` and `ease_cf`.
- **`H2` *(working formulation — note: exact `H2` text was not previously committed in `PROJECT.md`)* — Non-linear ranking-trained meta-model outperforms fixed linear and RMSE blends:** **SUPPORTED on `ML-1M` and `ML-20M`** (`E9` `0.16058` > `E10` `0.14980` > `E7a` `0.13699` > `E6a` `0.11200`, all `p_holm < 1e-28` on `ML-20M`; `E9` wins `6/6` `ML-1M`/`ML-20M` RQ4 cells). Caveat: on tiny `ML-100K` (`v0.1`), smooth regularized `E10` (`0.17447`) and `E8` (`0.17261`) beat `E9` (`0.16160`).
- **`H3` (Confidence-gated fusion / confidence features > `E9`):** **PARTIALLY SUPPORTED** ([cold_start_h1_h3.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/cold_start_h1_h3.md)). Appending 4 explicit confidence features to `E9` (`E9_plus_confidence_seed42`: `0.15812` vs `0.15801`, `Δ=+0.00012, p=0.887`) gave no significant gain — `E9` already infers uncertainty from `u_history_len`, `missing_*`, and score spread. Post-hoc `ConfidenceGated_E9_fallback` delivered a small but significant lift (`0.15832`, `Δ=+0.00031, p=0.0242`).

---

## Key Consolidated Limitations
1. **Wikipedia plot coverage:** Only `195 / 27,278` (`0.7%`) `ML-20M` movies have Wikipedia plots (`CC BY-SA 4.0`); RQ1 sentence-embedding strength is proven on that subset (`3.0×` TF-IDF) but not yet across the full catalogue.
2. **Sampled `ML-20M` evaluation:** Headline `ML-20M` Stage 2 metrics evaluate `10,000` seeded users (`9,801` with relevant test items) out of `138,493`; `RQ4` used `2,500` sampled users. Full-catalogue unseen ranking (`27,278` items) is never approximated.
3. **Top-100 re-ranking pool cap (`RQ5`):** Both MMR and genre calibration operated over each user's top-100 `E9` items, bounding global `Coverage@10` and `Gini@10` movement.
4. **HMM-inspired cold-start:** Cold-start neighbor/recency scorers adapt Chiasseup Keudjeu et al. (2025) without full Baum-Welch/EM HMM sequence training.
5. **Dataset-size flip:** GBDT `E9` dominates `ML-1M` and `ML-20M` (`>6k` / `138k` users), whereas neural/linear models (`E10` / `E8`) lead on tiny `ML-100K` (`943` users).
6. **External leakage guard:** `genome_scores.csv` remains permanently isolated (`ALLOW_IN_HEADLINE=False`) because GroupLens derived it across the full timeline.
