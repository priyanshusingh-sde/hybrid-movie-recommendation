# Hybrid Movie Recommendation Engine — PROJECT.md

> Compiled directly from the project specification and verified repository milestones so every workflow step can reference one canonical document.

## Goal
Rank movies well (**`NDCG@10`**, full-catalogue unseen ranking, `relevant = rating >= 4.0`), not just predict ratings.

## Two-Stage Architecture
1. **Stage 1 (Base Scorers & Candidate Generation):** non-personalized baselines, collaborative filtering (`ItemKNN`, `UserKNN`, `BiasedMF`, `BPR-MF`, `Implicit ALS`, `EASE`), and content scorers (`genre`, `TF-IDF`, `Log-Likelihood`, `genome`, `sentence-transformers` on Wikipedia plots) -> candidate union.
2. **Stage 2 (Learned Meta-Model):** fixed linear blend vs. context-gated adaptive weights vs. LightGBM LambdaRank with context features & SHAP attribution.

## Headline Evaluation Protocol
- **Primary split:** per-user chronological **70% train / 10% validation / 20% test**.
- **Full-catalogue ranking:** score every movie unseen in `train` (or `train + validation` on `test`). Zero negative sampling.
- **No-relevant users:** excluded from mean accuracy metrics and counted explicitly.
- **Slices:** user train activity (`<20`, `20–50`, `>50`), item warmth (`warm` vs. `cold`), popularity (`head` top 20% vs. `long_tail`).
- **ML-20M dev sample:** fixed seeded `10,000` users (`seed=42`), explicitly labeled as sampled users.

## Research Questions
- **RQ1:** Sentence embeddings vs. genre, TF-IDF, and Log-Likelihood content features.
- **RQ2:** Ranking-trained hybrid vs. linear blend.
- **RQ3:** Non-linear meta-model with context vs. fixed/adaptive weights.
- **RQ4:** How much random-split accuracy survives a chronological split (`E6` diagnostic only).
- **RQ5:** Cost in diversity, coverage, novelty, and popularity bias.

## Datasets (Single Config-Driven Interface)
- `ML-100K` (`configs/ml100k.yaml`) — prototype
- `ML-1M` (`configs/ml1m.yaml`) — medium study
- `ML-20M` (`configs/ml20m.yaml`) — large study

## Non-Negotiable Rules
1. All statistics, vocabularies, scalers, and models are fitted on the **training window only**.
2. The **test window** is used once per final model.
3. No model or weight is selected using RMSE or a random split (`E6` reproduces the old design only).
4. Missing ratings are never filled.
5. Seeds, ranges, and best values live in `configs/*.yaml`.
6. Never invent results. Report only numbers produced by real runs.
7. Raw data and secrets never go into Git.

## Checkpointing & Resume Policy
- All long-running scripts, pipelines, sweeps, and trainers **save intermediate state atomically** under gitignored `artifacts/checkpoints/<run_name>/` (using `src/recsys/checkpoint.py` → `CheckpointManager`) so any interrupted run resumes from the last completed stage/batch/trial instead of restarting.
- For **epoch-based training** (SGD, BPR-MF, neural/contrastive fine-tuning, boosting rounds, etc.), **always keep the 5 latest epoch checkpoints** (`keep_last=5`, plus `best.*` separately) and resume automatically from the newest valid checkpoint if present.

## Verified Progress
- [x] Repository layout, YAML configs, logger, seed, Makefile, pinned `requirements.txt`, GitHub repo
- [x] Chunked UTC Parquet adapter (`ml-20m`, `ml-1m`, `ml-100k`) + `reports/data_validation.md` (`30/30` checks passed)
- [x] Deterministic cleaning pipeline (`11/11` identical SHA-256 hashes on rerun) + `reports/cleaning_log.csv`
- [x] Descriptive-only EDA notebook & report (`notebooks/eda.ipynb`, `reports/eda.md`, 9 plots)
- [x] Polite cached Wikipedia plot collector (`Wikidata P345`, `CC BY-SA 4.0`, `200`-movie live smoke run `98.5%` matched, `50/50` hand-verified; full backfill resumable)
- [x] All 5 split protocols + `10` SHA-256 ML-20M manifests (`reports/split_manifests/`)
- [x] Unified full-catalogue evaluator (`NDCG@10`, `Recall@10/20`, `MAP@10`, `MRR`, `Precision`, `F1`, `HR`, `ARHR`, `Coverage`, `ILD`, `Novelty`, `Gini`, slices, batching) + `reports/evaluation_spec.md`
- [x] Experiment runner, equal-budget Optuna tuner (`20` prototype / `50` final), automatic `E1–E15` tables
- [x] **E1** baselines (`global_popularity` `0.08025` `NDCG@10` on ML-20M `10k` test sample)
- [x] **E2 / E3 + EASE** CF models (`ease` **`0.13046`**, `user_knn_pearson` `0.11088`, `implicit_als` `0.10944`, `item_knn_adj_cosine` `0.10307` after CSR `sort_indices()` fix)
- [x] **RQ1** frozen content benchmark (`E4a` genre, `E4b` TF-IDF title vs. title+plot, `E4c` LLR Word2Vec, `E4d` MiniLM/BGE/MPNet sentence embeddings, `E5a/b/c` profiles; `reports/rq1_e4_e5_content.md`; full Wikipedia plot backfill & `E8` Genome still pending)
- [x] Extra signals & ON/OFF ablations (`CoRatingGraphScorer` `L∈{10,20,30,40}`, `GenreJaccardScorer`, guarded `DemographicSimilarityScorer` ML-100K/1M only, pre-`global_t1` `TrainTagTFIDFScorer` **`+0.00132`** over EASE, isolated leaky `GenomeAblationScorer`, honest VADER skip; `reports/extra_signals_ablation.md`)
- [x] Stage 1 → Stage 2 candidate generation (`9` headline-safe scorers top-`150` + top-`50` popular share, full scores/ranks/missing flags, zero positive injection, `val` union recall **`0.77673`**, `test` **`0.70471`**, `~812` mean pool; `reports/candidates_recall200.md`)
- [x] Stage 2 meta-feature tables (`BASE`, `USER`, `ITEM`, `CROSS`, binary + graded half-star labels, negative sampling, non-test `ScoreNormalizer`, `20k` meta-train + `5k`/`10k` full eval Parquets; leakage test proven; `reports/meta_features_summary.md`)
- [x] Stage 2 fusion baselines (`E6a` RMSE `0.11200`, `E6b` Yang style `0.12551`, **`E7a` linear `NDCG@10` `0.13699` (+5.0% over EASE)**, `E7b` RRF `0.12325`, `E8` LogReg `0.13073`, `RQ3` `n/(n+κ)` `0.12578`; shared candidates & full-catalogue evaluator; `reports/fusion_e6_e8_results.md`)
- [x] **RQ2 / RQ3** `E9` LightGBM LambdaRank (`5` seeds, **test `NDCG@10 = 0.16058`** ens / `0.15724 ± 0.00065` mean; `+17.2%` vs `E7a`, `p=2.86e-76`; no-era `0.15355`; `neg=50` uniform peaks vs `20`/`100`; `reports/e9_lgbm_results.md`)
- [x] **RQ2 / RQ3** `E10` PyTorch MLP ranker (`5` seeds, listwise vs BPR, resumed `24ep` from `.pt` ckpts → **test `NDCG@10 = 0.14980`** ens / `0.14811 ± 0.00147` mean; `+9.4%` vs `E7a`; `reports/e10_mlp_results.md`)
- [x] Unified master leaderboard & gap audit (`reports/MASTER_RESULTS.md`, `reports/gap_fixes_report.md`, `pip check` clean with `fastapi==0.168.5`)
- [x] **WBS 8.1–8.6 (`v0.1`)** ML-100K one-command prototype (`32.5s`, best `E10_pytorch_mlp` **`0.17447`**, `notebooks/demo.ipynb`, `reports/prototype_report_v01.md`, git tag `v0.1`, mentor zip)
- [x] Cold-start (`K=5/10/20`, cold items) & confidence-gated fusion (`H1` **SUPPORTED**, `H3` **PARTIALLY SUPPORTED**; HMM-inspired Chiasseup Keudjeu et al. 2025 strategies, ML-100K real `u.user` demographics; `reports/cold_start_h1_h3.md`)
- [x] **RQ4** cross-dataset (`ML-1M` & `ML-20M`, config-only) 3-split comparison + final-refit (`random → user_chrono`: **`-55.5%`** ML-1M / **`-51.9%`** ML-20M; final-refit **`+0.020–0.022`** for `E9`, peak RSS `2.55 GB`; `reports/rq4_cross_dataset.md`)
- [x] **Capstone Analysis (`RQ1–RQ5`, `H1–H3`)** — 7-group LOFO ablation, SHAP `TreeExplainer` (overall + cold `<20` vs heavy `>50`), `RQ5` MMR & genre calibration frontiers (val-selected), 14-pair Wilcoxon + 2,000-bootstrap 95% CIs + Holm correction ([capstone_analysis_results.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/capstone_analysis_results.md), [rq_h_synthesis.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/rq_h_synthesis.md))
- [x] **Versioned Serving Bundle & Stateless Online Recommender** (`src/recsys/serve/`, `91.06 MB` ML-20M bundle, SHA-256 manifest, ALS/BPR fold-in, empty-rating genre fallback, ≤3 truthful reasons w/ TreeSHAP, demographics-unavailable guard, **`267.3 ms`** mean latency on full 27,278-movie catalog; [serve_bundle_report.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/serve_bundle_report.md))
- [x] **FastAPI Demo Backend** (`app/backend/`: SQLAlchemy 2.x + Alembic 6-table schema, Argon2id + expiring JWT, rate limits, CORS allow-list, structured errors, OpenAPI, startup serving-bundle load, account deletion cascade; `tests/test_api_backend.py`)
- [x] **React + Vite + TypeScript + Tailwind Demo Frontend** (`app/frontend/`: all 8 core screens + 9 feature-flagged features w/ `Evaluated` / `Demo-only` badges, generated SVG/CSS title cards w/ zero TMDb assets, half-star rating w/ auto-refresh, "Why this movie" TreeSHAP modal, loading/empty/error states, mobile menu, keyboard access & alt text, MovieLens + Wikipedia CC BY-SA 4.0 attribution; Vitest `2/2` E2E passing & clean production build)
- [ ] Remaining backlog & optimizations tracked in [BACKLOG_AND_OPTIMIZATIONS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/BACKLOG_AND_OPTIMIZATIONS.md)
- [x] **Docker, CI, Request Logging, Seed, Backups & Runbook** (`Dockerfile`s + `docker-compose.yml`, `.dockerignore` blocking raw data & artifacts, `app/backend/logging_mw.py`, `app/backend/seed.py`, `scripts/backup_db.py` & `restore_db.py`, `.github/workflows/ci.yml`, `RUNBOOK.md`, `tests/test_ops_and_security.py`)
- [x] **Final Report, Literature Log, Survey, Viva Slides, Demo Script & Offline Backup** ([FINAL_REPORT.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/FINAL_REPORT.md), [literature_search_log.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/literature_search_log.md), [explanation_survey.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/survey/explanation_survey.md), [VIVA_SLIDES.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/VIVA_SLIDES.md), [DEMO_SCRIPT.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/DEMO_SCRIPT.md), [offline_demo_backup.html](file:///s:/CODING%20STUFF/AIML/HMR/reports/offline_demo_backup.html))
