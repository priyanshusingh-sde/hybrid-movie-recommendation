# Master Experiment Leaderboard — Hybrid Movie Recommendation Engine (ML-20M)

> **Single authoritative summary of ALL verified real runs** (`Rule 6`: zero invented numbers).
> **Headline protocol:** per-user chronological `70/10/20` split, **full-catalogue unseen ranking**, `relevant = rating >= 4.0`, `sampled users (n=10,000, seed=42)` (`9,801` eval, `199` skipped no-relevant).

## 1. Unified ML-20M Test Leaderboard (`NDCG@10`, Full-Catalogue Denominators)

| Stage / Family | Experiment Label | Model | **Test NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 2 (GBDT)** | **`E9` (5-seed ens)** | **`E9_lgbm_lambdarank_5seed`** | **0.16058** | **0.13123** | **0.20624** | **0.12078** | **0.10299** | **0.58759** | 0.08179 | 0.6684 | 9.859 | 0.98435 |
| Stage 2 (GBDT) | `E9` (5-seed mean) | `E9_lgbm_lambdarank` (seeds 42–46) | **0.15724 ± 0.00065** | — | — | — | — | — | — | — | — | — |
| Stage 2 (GBDT) | `E9` (no era, s42) | `E9_no_era_seed42` (`-3` era cols) | **0.15355** | 0.12456 | 0.19889 | — | — | — | — | — | — | — |
| **Stage 2 (Neural)** | **`E10` (resumed 24ep ens)** | **`E10_pytorch_mlp_5seed_resumed`** | **0.14980** | — | — | — | — | — | — | — | — | — |
| Stage 2 (Neural) | `E10` (resumed 24ep mean) | `E10_pytorch_mlp` (seeds 42–46) | **0.14811 ± 0.00147** | — | — | — | — | — | — | — | — | — |
| Stage 2 (Neural) | `E10` (initial 12ep ens) | `E10_pytorch_mlp_5seed` | **0.14924** | 0.12127 | 0.19565 | 0.11336 | 0.09550 | 0.56729 | 0.07416 | 0.6614 | 9.825 | 0.98521 |
| **Stage 2 (Linear)** | **`E7a`** | **`E7a_linear_ndcg10`** | **0.13699** | 0.10913 | 0.17997 | 0.10645 | 0.08781 | 0.52750 | 0.06082 | 0.6906 | 9.403 | 0.99150 |
| Stage 2 (Stacker) | `E8` | `E8_logreg_stacker` (`C=10.0`) | **0.13073** | 0.10436 | 0.17810 | 0.10325 | 0.08472 | 0.51219 | 0.05591 | 0.6726 | 9.538 | 0.98925 |
| **Stage 1 (CF)** | **`E3` (best single)** | **`ease`** (`l2_reg=500`, top 3k) | **0.13046** | 0.10186 | 0.17267 | 0.10198 | 0.08308 | 0.51495 | 0.06097 | — | 9.635 | 0.98780 |
| Stage 2 (RQ3) | `RQ3_base` | `RQ3_adaptive_n_kappa` (`κ=5`) | **0.12578** | 0.09651 | 0.15581 | 0.09717 | 0.07932 | 0.48240 | 0.02364 | 0.7076 | 8.792 | 0.99755 |
| Stage 2 (Diag) | `E6b` (no demo) | `E6b_yang_style_blend_diag` | **0.12551** | 0.09619 | 0.15564 | 0.09671 | 0.07895 | 0.48424 | 0.03479 | 0.7017 | 8.883 | 0.99715 |
| Stage 2 (RRF) | `E7b` | `E7b_rrf` (`k=40`) | **0.12325** | 0.09513 | 0.15169 | 0.09486 | 0.07766 | 0.48291 | 0.02346 | 0.7081 | 8.734 | 0.99780 |
| Stage 2 (Diag) | `E6a` (RMSE!) | `E6a_linear_rmse_diag` (Rule 3) | **0.11200** | 0.08000 | 0.11376 | 0.08437 | 0.06690 | 0.44046 | 0.15580 | 0.6884 | 11.564 | 0.98359 |
| Stage 1 (CF) | `E2` | `user_knn_pearson` (`k=80`) | **0.11088** | 0.08678 | 0.13689 | 0.08480 | 0.07017 | 0.44679 | 0.01529 | — | 8.817 | 0.99791 |
| Stage 1 (CF) | `E3` | `implicit_als` (`f=32, α=15`) | **0.10944** | 0.09035 | 0.15849 | 0.08646 | 0.07241 | 0.46046 | 0.05261 | — | 9.659 | 0.98760 |
| Stage 1 (CF) | `E2` | `item_knn_adj_cosine` (`k=10`) | **0.10307** | 0.07374 | 0.12045 | 0.08051 | 0.06332 | 0.43516 | 0.08479 | — | 9.641 | 0.99209 |
| Stage 1 (E1) | `E1` | `global_popularity` | **0.08025** | 0.05978 | 0.09892 | 0.06194 | 0.04970 | 0.35047 | 0.00576 | — | 8.390 | 0.99926 |
| Stage 1 (CF) | `E3` | `bpr_mf` (`f=64, 10ep`) | **0.07624** | 0.05899 | 0.09727 | 0.06090 | 0.04884 | 0.34762 | 0.00557 | — | 8.378 | 0.99926 |
| Stage 1 (E1) | `E1` | `recent_popularity` (`2555d`) | **0.07029** | 0.05202 | 0.08792 | 0.05713 | 0.04408 | 0.32629 | 0.00499 | — | 8.800 | 0.99938 |
| Stage 1 (E1) | `E1` | `shrunk_mean` (`m=1000`) | **0.05687** | 0.03774 | 0.06874 | 0.04150 | 0.03194 | 0.26293 | 0.00304 | — | 9.302 | 0.99948 |
| Stage 1 (E1) | `E1` | `user_item_bias` (`reg=250`) | **0.04790** | 0.03263 | 0.04333 | 0.03284 | 0.02647 | 0.21814 | 0.00271 | — | 9.727 | 0.99952 |
| Stage 1 (CF) | `E3` | `biased_mf_sgd` (`f=100, 20ep`) | **0.03660** | 0.02549 | 0.03493 | 0.02363 | 0.01992 | 0.18141 | 0.00693 | — | 13.316 | 0.99911 |
| Stage 1 (Content) | `E4b/E5a` | `tfidf_title_plot_e5a` | **0.00927** | 0.00694 | 0.00944 | — | — | — | **0.28554** | **0.7257** | **18.777** | **0.93189** |

> *Detailed tables:* [e1_baselines.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e1_baselines.md), [e2_e3_cf.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e2_e3_cf.md), [rq1_e4_e5_content.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq1_e4_e5_content.md), [extra_signals_ablation.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/extra_signals_ablation.md), [candidates_recall200.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/candidates_recall200.md), [fusion_e6_e8_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/fusion_e6_e8_results.md), [e9_lgbm_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e9_lgbm_results.md), [e10_mlp_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/e10_mlp_results.md), [gap_fixes_report.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/gap_fixes_report.md).

## 2. Experiment ID Mapping Reconciliation

The initial auto-generated scaffold (`results_e1_e15.md`) numbered experiments `E1–E15`, whereas the Stage 2 execution prompts used the streamlined numbering below:

| Streamlined Prompt ID | Original Scaffold ID | Experiment | Status |
| --- | --- | --- | --- |
| `E1` | `E1` | Non-personalized baselines (`pop`, `recent`, `shrunk`, `bias`) | Done |
| `E2` / `E3` | `E2` / `E3` | CF models (`ItemKNN`, `UserKNN`, `BiasedMF`, `BPR`, `ALS`, `EASE`) | Done |
| `E4a–E4d` / `E5a–E5c` | `E4, E5, E7, E9` | RQ1 content encoders & user profiles | Done (195/27k Wiki plots) |
| `E6a` / `E6b` | (comparison diag) | RMSE-tuned linear blend & Yang et al. style blend | Done (diag only) |
| `E7a` / `E7b` | `E10` | `NDCG@10`-tuned linear blend & RRF | Done |
| `E8` | — | Logistic-regression stacker | Done |
| `E9` | `E12` | LightGBM LambdaRank (5 seeds + no-era + neg 20/50/100) | Done |
| `E10` | — | PyTorch MLP ranker (listwise vs BPR, 5 seeds, resumed 24ep) | Done |
| Pending | `E6 (RQ4)` / `E13` / `E14` / `E15` | Random-split RQ4, SHAP, MMR/diversity, Global-time & cold-user | **Done** (`rq4_cross_dataset.md`, `cold_start_h1_h3.md`, `capstone_analysis_results.md`, `rq_h_synthesis.md`) |

## 3. Additional Completed Cross-Dataset, Cold-Start & Capstone Runs
- **ML-100K v0.1 (`test`, `943` users):** `E10_pytorch_mlp` **`0.17447`** > `E8` `0.17261` > `E3_ease` `0.16564` > `E9` `0.16160` > `E7a` `0.15216` > `E6a` `0.09544` ([ml100k_v01_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/ml100k_v01_results.md)).
- **Cold-Start & Confidence-Gated Fusion (`H1`, `H3`):** `hmm_cold_item_neighbor_minilm` **`0.00163`** (`HR@10=0.00886`) vs pop/CF `0.00000` on `global_time`; `ConfidenceGated_E9_fallback` **`0.15832`** (`Δ=+0.00031, p=0.0242`) vs `E9_s42` ([cold_start_h1_h3.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/cold_start_h1_h3.md)).
- **RQ4 Split Protocol & Final-Refit (`ML-1M` & `ML-20M`):** `random → user_chrono` cuts `E9` by **`-55.5%`** (`ML-1M`: `0.29693 → 0.13206`) and **`-51.9%`** (`ML-20M`: `0.30296 → 0.14558`). Final-refit (`train+val` Stage 1) lifts `E9` by `+0.02049` / `+0.02172` ([rq4_cross_dataset.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq4_cross_dataset.md)).
- **Capstone Analysis (Wilcoxon + 2,000-Bootstrap 95% CI + Holm, LOFO, SHAP, RQ5 MMR/Calibration):** [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md) & full cautious synthesis in [rq_h_synthesis.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq_h_synthesis.md).

## 4. Research Question Summary

- **RQ1 (content):** On `has_overview=True` (`195` movies with Wikipedia plots), `all-MiniLM-L6-v2_full` (`0.01410`) beats `tfidf_title_plot` (`0.00473`) by **`3.0×`** and `title_only` (`0.00061`) by **`23.1×`**. Overall, `tfidf_title_plot` won (`0.00932`) only because `99.3%` of movies currently lack plots. Pre-`2008-01-01Z` training-period tags (`train_tags_tfidf`) add **`+0.00132`** over `EASE` (exceeding leaky Genome's `+0.00058`).
- **RQ2 (ranking vs linear blend):** `E9` LightGBM LambdaRank (**`0.16058`**) beats `E7a_linear_ndcg10` (`0.13699`) by **`+17.2%`** (`p_holm=1.60e-73`) and `E10` PyTorch MLP (**`0.14980`** resumed 24ep; `0.14924` initial 12ep `p_holm=5.94e-29`) beats `E7a` by **`+9.4%`**. Rule 3 confirmed twice: `E6a` RMSE blend (`0.11200`) trails `E7a` (`0.13699`) by **`-22.3%`** (`p_holm=2.91e-110`).
- **RQ3 (context & non-linear meta-model):** Removing `USER_CTX` hurts cold/light (`<20`) users **`7.7×`** more than heavy (`>50`) users (`-0.01005` vs `-0.00130`); SHAP shifts from `BASE_CF` (`58.15%` heavy vs `50.94%` cold) to context/content (`CROSS_CTX` `20.20%`, `USER_CTX` `9.06%`). Removing the 3 era cols drops `E9` `0.15801 → 0.15355`, so ~79% of lift over `E7a` is non-era context & non-linear fusion.
- **RQ4 (split protocol):** Only `~44–48%` of random-split `E9` `NDCG@10` survives chronological evaluation (`-55.5%` ML-1M, `-51.9%` ML-20M).
- **RQ5 (diversity, coverage, novelty & popularity bias):** `E9` improves `Coverage@10` (`+34.5%`), `Novelty@10` (`9.403 → 9.859`), and `Gini@10` (`0.99150 → 0.98435`) over `E7a`. Post-hoc val-selected Genre Calibration (`β=0.1`) slashes `Genre KL` `-11.2%` at `-0.03%` `NDCG@10`; MMR (`λ=0.9`) boosts `ILD@10` `+3.4%` at `-0.61%` `NDCG@10`.

## 5. Remaining Open Data / Demo App Milestones
- Full resumable Wikipedia plot backfill (`195 / 27,278` collected so far; live external API crawl).
- FastAPI recommendation/explanation backend + React/Vite/Tailwind UI + Docker demo app.
- Optional future research items tracked in [BACKLOG_AND_OPTIMIZATIONS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/BACKLOG_AND_OPTIMIZATIONS.md).
