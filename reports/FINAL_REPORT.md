# Hybrid Movie Recommendation Engine: A Leakage-Controlled, Two-Stage Learning-to-Rank Study

> **Status:** Complete thesis draft grounded **strictly** in verified experimental outputs (`Rule 6`: zero invented numbers). Every reported figure traces to a logged run file listed in **Appendix A**.
> **Repository:** `https://github.com/priyanshusingh-sde/hybrid-movie-recommendation` | **Head tag:** `v0.1` prototype at `1205335`; capstone & serving at `main`.

---

## Abstract

Most student movie recommenders optimize RMSE on random splits, inflating offline accuracy and overlooking top-`K` ranking, temporal leakage, cold-start items, and diversity. This project builds and evaluates a **two-stage hybrid movie recommendation engine** across MovieLens 100K, 1M, and 20M under a strict **per-user chronological `70/10/20` split**, **full-catalogue unseen ranking**, and relevance threshold `rating >= 4.0`. Stage 1 combines 9 headline-safe base scorers (collaborative filtering, content embeddings, co-rating graph, pre-cutoff training tags) plus a popularity share into an uninjected candidate union (`val` recall `0.77673`, `test` recall `0.70471` on ML-20M). Stage 2 compares fixed linear blends, reciprocal rank fusion, logistic stacking, adaptive `n/(n+κ)` weights, a PyTorch MLP ranker, and **LightGBM LambdaRank** (`E9`).

On `ML-20M` (`test_s10k`, `n=9,801` eval users), 5-seed `E9` achieves **`NDCG@10 = 0.16058`** (`0.15724 ± 0.00065` per seed), outperforming the `NDCG@10`-tuned linear blend `E7a` (`0.13699`, `Δ = +0.02358`, 95% CI `[+0.02120, +0.02618]`, `p_holm = 1.60e-73`), `EASE` (`0.13046`, `Δ = +0.03012`, `p_holm = 3.76e-118`), `E10` PyTorch MLP (resumed 24ep `0.14980`; 12ep `0.14924`, `p_holm = 4.25e-36`), and RMSE-tuned `E6a` (`0.11200`, `Δ = +0.04858`, `p_holm = 6.53e-194`). Moving from random splitting (`80/10/10`) to per-user chronological splitting erases **`51.9%–55.5%`** of `E9` accuracy (`RQ4`). Leave-one-feature-group-out ablation and SHAP reveal that cold/light users (`<20` ratings) rely far more heavily on user context (`-0.01005` vs `-0.00130`, `7.7×`) and content (`-0.00528` vs `-0.00054`, `9.8×`). On `has_overview=True` movies (`195 / 27,278`), `all-MiniLM-L6-v2` beats TF-IDF by `3.0×` (`0.01410` vs `0.00473`), while TF-IDF leads overall (`0.00932`) pending full Wikipedia plot collection. Light post-hoc MMR (`λ=0.9`) raises `ILD@10` `+3.4%` at `-0.61%` `NDCG@10`, and Steck genre calibration (`β=0.1`) cuts genre KL `-11.2%` at `-0.03%` `NDCG@10`. Finally, we deploy a **`91.06 MB` versioned serving bundle** (`267.3 ms` mean stateless `recommend()` latency over `27,278` movies) behind a FastAPI + SQLAlchemy + Alembic backend, React + Vite + TypeScript + Tailwind frontend, Docker Compose packaging, and GitHub Actions CI.

---

## Chapter 1 — Introduction & Research Questions

### 1.1 Problem Statement
Traditional movie recommenders frequently commit three methodological errors:
1. Optimizing pointwise **RMSE/MAE** rather than top-`K` ranking (**`NDCG@10`**).
2. Evaluating on **random splits** or **sampled negatives** ("1 positive + 100 negatives") that leak future preferences (Ji et al., 2023).
3. Ignoring **cold-start items/users**, **diversity/popularity bias**, and **explainability**.

### 1.2 Goals & Research Questions
- **RQ1:** Sentence embeddings vs. genre, TF-IDF, and Log-Likelihood Word2Vec content features.
- **RQ2:** Ranking-trained hybrid (`E9`/`E10`) vs. fixed linear blend (`E7a`) and RMSE blend (`E6a`).
- **RQ3:** Non-linear meta-model with context vs. fixed / `n/(n+κ)` adaptive weights.
- **RQ4:** How much random-split accuracy survives a chronological split.
- **RQ5:** Cost in diversity (`ILD@10`), catalogue coverage (`Coverage@10`), novelty (`Novelty@10`), and popularity bias (`Gini@10`).
- **Hypotheses:** **`H1`** (cold items: content/HMM-neighbor > pop & CF), **`H2`** *(working formulation)* (non-linear LTR > linear & RMSE blends), **`H3`** (confidence features / gating > `E9`).

### 1.3 Non-Negotiable Rules
All statistics, vocabularies, scalers, and models fit on the **training window only** (Rule 1); the **test window** runs once per final model (Rule 2); RMSE/random splits are diagnostic only (`E6`, Rule 3); missing ratings are never filled (Rule 4); config-driven seeds/ranges (Rule 5); **zero invented results** (Rule 6); raw data and secrets never enter Git or Docker images (Rule 7).

---

## Chapter 2 — Related Work

Our logged literature review ([literature_search_log.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/literature_search_log.md)) verifies **14 sources** (11 from 2023–2026 + 3 foundational works):

- **Benchmark dataset:** Harper & Konstan (2015) introduced the MovieLens datasets (ACM TiiS, DOI `10.1145/2827872`).
- **Temporal leakage & splitting:** Ji et al. (2023, ACM TOIS, DOI `10.1145/3569930`) proved that non-chronological splits leak future interactions and reorder model leaderboards. Gusak et al. (2025, `arXiv:2507.16289`) systematically compared global temporal splitting vs. leave-one-out protocols, showing large sensitivity to test horizons.
- **Baseline & regression studies:** Steck (2019, WWW '19, DOI `10.1145/3308558.3313710`) introduced EASE, our strongest single collaborative scorer. Chivukula et al. (2026, `arXiv:2602.24125`, Feb 2026) compared KNN, matrix factorization, and XGBoost on Netflix data **framed as RMSE regression** — directly underscoring the gap our chronological full-catalogue `NDCG@10` ranking protocol fills.
- **Hybrid content & cold-start:** Wu et al. (2024, *World Wide Web*, `arXiv:2305.19860`) categorized discriminative LLM/embedding encoders (`DLLM4Rec`). Yang et al. (2025) explored Log-Likelihood + Word2Vec + user partitioning, while Chiasseup Keudjeu et al. (2025, *IEEE Access*, 13:192330–192357) proposed HMM-based sequential profiles for sparse/cold-start MovieLens evaluation.
- **Negative sampling:** Studies from 2023–2024 (`arXiv:2306.01348`; RecSys 2024 negative-sampling bias study; 2024 survey) document false-negative and head/tail distortion under popularity-weighted sampling — directly matching our `E9` ablation where uniform `50:1` dominated popularity `20:1`.
- **Diversity, calibration, popularity bias & explanations:** Steck (2018, RecSys '18, DOI `10.1145/3240323.3240372`) formalized KL-divergence genre calibration; Zhao et al. (2024, `arXiv:2307.04644`) and Klimashevskaia et al. (2024, `arXiv:2308.01118`) linked fairness, diversity, and popularity bias. Recent ACM XRS user studies (2022–2024) emphasize that explanations build trust only when digestible, honest, and paired with user control.

---

## Chapter 3 — Datasets, Cleaning & Evaluation Protocol

- **Unified config-driven adapters:** `ML-100K` (`configs/ml100k.yaml`), `ML-1M` (`configs/ml1m.yaml`), `ML-20M` (`configs/ml20m.yaml`).
- **ML-20M counts:** validated against published MovieLens 20M specifications (`reports/data_validation.md`, `30/30` checks passed), cleaned deterministically (`11/11` identical SHA-256 hashes, `reports/cleaning_log.csv`).
- **Wikipedia plot summaries (`CC BY-SA 4.0`):** polite Wikidata `P345` lookup (`reports/wiki_collection_report.md`). Current smoke run covers **`195 / 27,278`** (`0.7%`) movies (`98.5%` match rate on 200 sampled movies, `50/50` hand-checked); remaining movies use `title + year + genres` fallback. No TMDb text or posters are used.
- **Headline split:** per-user chronological `70% train / 10% validation / 20% test`, **full-catalogue unseen ranking**, `relevant = rating >= 4.0`. On `ML-20M` Stage 2, evaluation uses a fixed seeded sample of `10,000` users (`seed=42`, `9,801` eval, `199` skipped no-relevant).

---

## Chapter 4 — Two-Stage Methodology

1. **Stage 1 (9 Headline-Safe Base Scorers + Popular Share):** `ease` (`l2_reg=500`, top `3,000` items), `item_knn` (`k=10`), `user_knn` (`k=80`, `3,000` ref users), `implicit_als` (`f=32, α=15`), `bpr_mf` (`f=64, 10ep`), `graph_L30_h1` (`min_coratings=30, 1-hop`), `tfidf_title_plot`, `minilm_full` (`all-MiniLM-L6-v2`), pre-`2008-01-01Z` `train_tags_tfidf` (`36,719 / 465,052` tags), plus top-`50` `global_pop` share. `genome_scores.csv` is **permanently isolated** (`ALLOW_IN_HEADLINE=False`).
2. **Candidate Generation (`reports/candidates_recall200.md`):** Union of top-`150` unseen items per scorer + top-`50` popular share, **zero positive injection**:
   - `val_s5k`: mean pool `810.47`, union recall **`0.77673`**, RRF `Recall@200 = 0.61881`.
   - `test_s10k`: mean pool `813.78`, union recall **`0.70471`**, RRF `Recall@200 = 0.52901`.
3. **Stage 2 Meta-Features (`82` cols, `reports/meta_features_summary.md`):** `BASE_CF` (`20`), `BASE_CONTENT` (`16`), `BASE_POP_RRF` (`7`), `BASE_GRAPH` (`4`), `USER_CTX` (`6`), `ITEM_CTX` (`26`, incl. 19 genres & `has_overview`), `CROSS_CTX` (`3`). Missing base scores stay `NaN` (Rule 4). `ScoreNormalizer` fitted strictly on non-test data.
4. **Stage 2 Meta-Models:** `E6a` (RMSE linear diag), `E6b` (Yang-style diag), `E7a` (linear `NDCG@10`), `E7b` (RRF `k=40`), `E8` (LogReg `C=10`), `RQ3_adaptive_n_kappa` (`κ=5`), `E9` (LightGBM LambdaRank, 5 seeds `42–46`, user-level inner val), `E10` (PyTorch MLP, listwise softmax vs. BPR, 5 seeds).

---

## Chapter 5 — Experimental Results

### 5.1 Unified ML-20M Leaderboard (`test_s10k`, `n=9,801` eval users)
*(Exact copy of verified rows from [MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md):)*

| Model | Test `NDCG@10` | `Recall@10` | `Recall@20` | `Cov@10` | `ILD@10` | `Nov@10` | `Gini@10` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`E9_lgbm_lambdarank_5seed`** | **0.16058** | **0.13123** | **0.20624** | 0.08179 | 0.6684 | 9.859 | 0.98435 |
| `E9` 5-seed mean ± std | `0.15724 ± 0.00065` | — | — | — | — | — | — |
| `E9_no_era_seed42` (`-3` era cols) | 0.15355 | 0.12456 | 0.19889 | — | — | — | — |
| `E10_pytorch_mlp_5seed_resumed` (24ep) | **0.14980** | — | — | — | — | — | — |
| `E10_pytorch_mlp_5seed` (12ep) | 0.14924 | 0.12127 | 0.19565 | 0.07416 | 0.6614 | 9.825 | 0.98521 |
| `E7a_linear_ndcg10` | 0.13699 | 0.10913 | 0.17997 | 0.06082 | 0.6906 | 9.403 | 0.99150 |
| `E8_logreg_stacker` (`C=10`) | 0.13073 | 0.10436 | 0.17810 | 0.05591 | 0.6726 | 9.538 | 0.98925 |
| `E3_ease` (best single CF) | 0.13046 | 0.10186 | 0.17267 | 0.06097 | — | 9.635 | 0.98780 |
| `RQ3_adaptive_n_kappa` (`κ=5`) | 0.12578 | 0.09651 | 0.15581 | 0.02364 | 0.7076 | 8.792 | 0.99755 |
| `E6a_linear_rmse_diag` (Rule 3 diag) | 0.11200 | 0.08000 | 0.11376 | 0.15580 | 0.6884 | 11.564 | 0.98359 |
| `E1_global_popularity` | 0.08025 | 0.05978 | 0.09892 | 0.00576 | — | 8.390 | 0.99926 |
| `E5_tfidf_title_plot_e5a` | 0.00927 | 0.00694 | 0.00944 | **0.28554** | **0.7257** | **18.777** | **0.93189** |

### 5.2 Cross-Dataset & Prototype Results (`ML-100K` v0.1, `ML-1M`, `ML-20M`)
- **ML-100K v0.1 (`test`, `943` users, `32.52s`):** `E10_pytorch_mlp` **`0.17447`** > `E8` `0.17261` > `E3_ease` `0.16564` > `E9` `0.16160` > `E7a` `0.15216` > `E6a` `0.09544` ([ml100k_v01_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/ml100k_v01_results.md)).
- **RQ4 Split Drop (`random_e6 → user_chrono_70_10_20`):** `ML-1M` `E9`: `0.29693 → 0.13206` (**`-55.5%`**); `ML-20M` `E9`: `0.30296 → 0.14558` (**`-51.9%`**). Final-refit (`train+val` Stage 1): `+0.02049` (`ML-1M` → `0.15255`) / `+0.02172` (`ML-20M` → `0.16730`) ([rq4_cross_dataset.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq4_cross_dataset.md)).

---

## Chapter 6 — Statistical Tests, Ablations & Answers (`RQ1`–`RQ5`, `H1`–`H3`)

Full tables and 4 publication figures live in [capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md) and [rq_h_synthesis.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq_h_synthesis.md):

- **Wilcoxon + 2,000-bootstrap 95% CIs + Holm correction:** `13/14` pairwise comparisons significant at `p_holm < 0.05`. `E8_logreg_stacker` vs `E3_ease` (`+0.00028`, `p_holm = 0.60`) is **not** significant.
- **RQ1 (Conditional Yes):** `all-MiniLM-L6-v2_full` (`0.01410`) is `3.0×` `tfidf_title_plot` (`0.00473`) on the `195` Wikipedia-plotted movies; TF-IDF wins overall (`0.00932`) until full 27k plots are collected. Pre-`2008Z` `train_tags_tfidf` adds `+0.00132` over `EASE` (exceeding leaky Genome `+0.00058`).
- **RQ2 (Yes on ML-20M):** `E9` beats `E7a` by `+0.02358` (`p_holm = 1.60e-73`) and `E10` (12ep) beats `E7a` by `+0.01225` (`p_holm = 5.94e-29`). Rule 3 confirmed (`E7a` beats `E6a` by `+0.02499`, `p_holm = 2.91e-110`).
- **RQ3 (Yes):** Dropping `USER_CTX` costs `-0.01005` on `<20` vs `-0.00130` on `>50` (`7.7×`); dropping `BASE_CONTENT` costs `-0.00528` vs `-0.00054` (`9.8×`). SHAP shifts from `BASE_CF` (`58.15%` heavy vs `50.94%` cold) to `CROSS_CTX` (`20.20%` vs `17.57%`) and `USER_CTX` (`9.06%` vs `6.49%`).
- **RQ4 (`~44–48%` survives):** Random splits inflate `E9` `NDCG@10` by `2.1×–2.6×`. `global_time` shows higher raw `NDCG@10` despite collapsed `union_recall` (`0.4581` / `0.2606`) due to active-survivor bias.
- **RQ5:** Val-selected MMR (`λ=0.9`) boosts `ILD@10` `+3.4%` (`0.6683 → 0.6909`) at `-0.61%` `NDCG@10`; Genre Calibration (`β=0.1`) reduces `Genre KL` `-11.2%` (`0.6382 → 0.5669`) at `-0.03%` `NDCG@10`. Larger global `Coverage`/`Gini` gains require wider pools than top-100 `E9`.
- **H1 (Supported):** Cold-item `hmm_cold_item_neighbor_minilm` achieves `0.00163` (`HR@10=0.00886`) vs pop/CF `0.00000`.
- **H2 (Supported on ML-1M/20M):** Reversed order for `E9` vs `E10`/`E8` on small `ML-100K`.
- **H3 (Partially Supported):** `E9_plus_confidence` flat (`+0.00012, p=0.887`); `ConfidenceGated_E9_fallback` `+0.00031, p=0.0242`.

---

## Chapter 7 — System Architecture, Serving & Deployment

- **Versioned Serving Bundle (`src/recsys/serve/`):** `artifacts/serve/ml-20m_v1.0.0/` (**`91.06 MB`**, SHA-256 verified load in `0.57s`, zero 138k-user matrices). Stateless `recommend()` achieves **`267.3 ms` mean** (`p50=257.8 ms`, `p95=324.3 ms`, `max=340.9 ms`) across 20 brand-new users on full `27,278`-movie catalogue (`1.7 ms` empty-rating fallback).
- **Backend (`app/backend/`):** FastAPI + SQLAlchemy 2.x + Alembic (`6` tables, app users disjoint from MovieLens IDs), Argon2id + expiring JWT, rate limiting, CORS allow-list, structured JSON request logging, `DELETE /api/v1/auth/me` cascade.
- **Frontend (`app/frontend/`):** React 19 + Vite 6 + TypeScript + Tailwind v4, 8 core screens + 9 feature-flagged capabilities with `Evaluated` / `Demo-only` badges, generated SVG/CSS title cards (zero TMDb), Vitest `2/2` E2E passing, clean production build.
- **Container & CI:** Dockerfiles, `docker-compose.yml` (`db` + `api` + `web`), `.dockerignore`, GitHub Actions CI, `scripts/backup_db.py` & `restore_db.py`, `RUNBOOK.md`. Production `npm audit --omit=dev`: **`0` vulnerabilities**.

---

## Chapter 8 — Human Study Protocol & Limitations

- **Anonymous Explanation Survey (`reports/survey/`):** Prepared consent-based, PII-free within-subjects survey for `n = 10–15` classmates comparing `C0_none`, `C1_closest_liked`, `C2_genres_tags`, `C3_shap`, and `C4_combined` on 5-point Likert items (Friedman + Holm-corrected Wilcoxon). **`0` responses collected to date — zero synthetic data fabricated.**
- **Key Limitations:**
  1. `195 / 27,278` (`0.7%`) Wikipedia plot coverage limits final RQ1 dense-vs-lexical conclusion.
  2. Sampled `ML-20M` evaluation (`10,000` users headline; `2,500` in RQ4) rather than all `138,493`.
  3. Re-ranking bounded to top-100 `E9` pool (`RQ5`).
  4. HMM-inspired cold-start scorers adapt Chiasseup Keudjeu et al. (2025) without full EM sequence training.
  5. `genome_scores.csv` permanently excluded from headline models (`ALLOW_IN_HEADLINE=False`).
  6. Docker CLI was absent on the dev Windows host; live `docker compose up` validation is wired in GitHub Actions CI and documented in `RUNBOOK.md`.

---

## Chapter 9 — Future Work (Including Optional Multilingual Set)

- **Highest-leverage research step:** Complete the resumable Wikipedia plot backfill (`27,278` movies) and re-run `E4d`/`E9` + optional contrastive fine-tuning.
- **Optional Hindi/Bengali ~200-film multilingual set:** *Explicitly deferred* (time-boxed optional task). When undertaken, curate ~200 public-metadata Hindi/Bengali films (no TMDb text), encode with `paraphrase-multilingual-MiniLM-L12-v2`, collect consented anonymized class ratings, and evaluate separately as a small-scale cross-lingual pilot.
- **Additional backlog items:** tracked in [BACKLOG_AND_OPTIMIZATIONS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/BACKLOG_AND_OPTIMIZATIONS.md) (`E11` Temporal-Aware Context-Gated MoE LTR, wider `EASE` item cap, weighted RRF, full `138k` test confirmation).

---

## References
See complete logged & verified bibliography (14 sources, 11 from 2023–2026 including `arXiv:2602.24125` and Harper & Konstan 2015 DOI `10.1145/2827872`) in [literature_search_log.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/literature_search_log.md).

---

## Appendix A — Number-to-Run Traceability Table

| Reported Metric / Claim | Source Artifact on Disk |
| --- | --- |
| `ML-20M` data validation (`30/30`), cleaning hashes (`11/11`) | `reports/data_validation.md`, `reports/cleaning_log.csv`, `reports/cleaning_hashes.json` |
| Wikipedia smoke run (`195 / 27,278`, `98.5%`, `50/50`) | `reports/wiki_collection_report.md`, `reports/wiki_sample_50_review.csv` |
| `RQ1` encoders (`0.00932`, `0.01410` vs `0.00473`) | `reports/rq1_e4_e5_content.md`, `reports/rq1_e4_e5_summary.json` |
| Pre-`2008Z` tags (`+0.00132`) vs Genome (`+0.00058`) | `reports/extra_signals_ablation.md`, `reports/extra_signals_summary.json` |
| Candidate pool & recall (`0.77673` / `0.70471`) | `reports/candidates_recall200.md`, `reports/candidates_recall200.json` |
| `E6`–`E8`, `E9` (`0.16058`, `0.15724±0.00065`), `E10` (`0.14924`/`0.14980`) | `reports/MASTER_RESULTS.md`, `reports/e9_lgbm_results.md`, `reports/e10_mlp_results.md`, `reports/gap_fixes_report.md` |
| `ML-100K` v0.1 prototype (`32.52s`, `E10` `0.17447`) | `reports/ml100k_v01_results.md`, `reports/prototype_report_v01.md` |
| Cold-start & `H1`/`H3` (`0.00163`, `+0.00031, p=0.0242`) | `reports/cold_start_h1_h3.md`, `reports/cold_start_h1_h3.json` |
| `RQ4` cross-dataset (`-55.5%` / `-51.9%`, refit `+0.020–0.022`) | `reports/rq4_cross_dataset.md`, `reports/rq4_ml-1m_summary.json`, `reports/rq4_ml-20m_summary.json` |
| Wilcoxon/bootstrap/Holm, LOFO, SHAP, `RQ5` MMR/cal | `reports/capstone_analysis_results.md`, `reports/capstone_analysis_summary.json`, `reports/figures/*.png` |
| Serving bundle (`91.06 MB`, `0.57s` load, `267.3 ms` mean) | `reports/serve_bundle_report.md` |
