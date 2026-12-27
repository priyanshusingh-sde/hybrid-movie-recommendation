# Backlog, Missing Components & Optimization Tracker

> Living checklist of unbuilt features, data gaps, and optimization opportunities for the Hybrid Movie Recommendation Engine (HMR).

## 1. Major Unbuilt Models & Research Milestones
- [ ] **Temporal-Aware Adaptive Context-Gated LTR (`E11`):**
  - Richer train-only temporal features:
    - Short-term vs. long-term interest drift (`cos` to user's last `5`/`10` liked train movies vs. full history)
    - Item momentum / velocity (`recent_train_pop_1y / max(1, total_train_pop)`)
    - User-era alignment (`|u_active_year - i_release_year|`)
    - Multi-horizon recency-weighted profiles (`τ ∈ {30d, 180d, 730d}`)
  - End-to-end PyTorch **Context-Gated Mixture-of-Experts LTR**: `score(u,i) = Σ_s softmax(g(temporal, user, item, conf))_s · norm_score_s + residual(x)` trained with listwise softmax loss (+ rolling latest-5 `.pt` epoch checkpoints & 5 seeds)
  - Time-aware query sample weighting (`exp(-λ·age)`) inside LambdaRank / neural LTR
  - Plot dynamic gate weights `w_CF(t, n)` vs. `w_content(t, n)` vs. `w_pop(t, n)` for interpretability
- [x] **SHAP Explainability (`E13`):** global top-20 bar + cold `<20` vs heavy `>50` group attribution on `E9` (`reports/figures/shap_global_top20.png`, `shap_cold_vs_heavy.png`; optional per-user waterfall explanations for demo app remain)
- [x] **Diversity / Popularity-Bias Re-Ranking (`RQ5` / `E14`):** MMR & Steck genre calibration frontiers on top-100 `E9` 5-seed pool (`reports/figures/rq5_rerank_frontier.png`, `reports/capstone_analysis_results.md`)
- [ ] **Optional Contrastive Fine-Tuning (RQ1):** fine-tune `all-MiniLM-L6-v2` on training co-likes **only after** full Wikipedia plots are backfilled
- [ ] **Full Production Demo App:** `FastAPI` recommendation/explanation endpoints (currently `/health` stub only), `SQLite`/`PostgreSQL`, `React + Vite + Tailwind` UI, `Docker` + `docker-compose`

## 2. Data Gaps & Highest-Leverage Upgrades
- [ ] **Full Wikipedia plot backfill (`ML-20M`):** currently **`195 / 27,278`** (`0.7%`) collected from the smoke run. Resumable CLI ready (`src/recsys/features/wikipedia.py`); highest-leverage unlock for RQ1 sentence embeddings (already `3.0×` over TF-IDF on the 195 covered movies).
- [ ] **Full `ML-1M` Wikipedia plots & real demographic ablation in Stage 2:** `ML-1M` raw data is downloaded and benchmarked in `RQ4`; adding real `u_age`/`u_gender_m` into `ML-1M` Stage 2 & `ML-100K` prototype comparison is still open.
- [ ] **Re-run `E4d` / `E9` after full Wikipedia backfill:** test whether `all-MiniLM-L6-v2` / `bge-small` / `all-mpnet-base-v2` surpass `tfidf_title_plot` overall once all 27k plots exist.

## 3. Existing Code & Metric Optimizations
- [ ] **Stage 1 CF tuning headroom (`ML-20M`):**
  - `EASE` currently capped at top `3,000` items (missing `39.9%` of union pool); test `5,000`–`8,000` items if RAM permits (sparse Cholesky / chunked float32)
  - `BiasedMF-SGD` (`0.03660`) and `BPR-MF` (`0.07624`) can be strengthened (more epochs, tuned lr/reg, or PyTorch/implicit vectorized training)
  - `UserKNN` reference pool currently `3,000` users; test `10,000` or ANN (FAISS/HNSW)
  - `TrainTagTFIDFScorer` grid stopped at `α = 0.30` (upper edge of quick blend check) — already inside `E9`/`E10`, also worth full `α` sweep in standalone ablation
- [ ] **Candidate generation (`Recall@200`):** test `per_scorer_k = 200` and **weighted RRF** (vs. equal `1/(60+r)` which diluted strong CF scorers with weaker content scorers)
- [ ] **`E9` + `E10` stacking / blending:** test blending `E9` LightGBM LambdaRank (`0.16058`) + `E10` PyTorch MLP (`0.14980`) + `ConfidenceGated_E9_fallback` (`+0.00031, p=0.0242`) on `val_s5k`
- [ ] **`E10` MLP speed & tuning:** `m02` seed `45` reached `best_ep=23/24`; vectorizing user-group softmax (padded tensor batching instead of Python loop) would cut CPU epoch time `3–5×` and enable fuller Optuna tuning
- [ ] **`ML-100K` prototype Optuna option:** add optional `--tune` flag for `prototype.py` (keeps default `32.5s` fast run intact)
- [x] **Report sync:** refreshed [MASTER_RESULTS.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/MASTER_RESULTS.md) to include `ML-100K v0.1`, `cold_start_h1_h3.md`, `rq4_cross_dataset.md`, `capstone_analysis_results.md`, and `rq_h_synthesis.md`
- [ ] **Cold-start `ML-20M` `E9` evaluation:** add full cold-user (`K=5/10/20`) candidate scoring through `E9` (currently `ease_cf`, `pop`, `hmm_cold_user_neighbor`, `minilm`, `genre_jaccard` are compared directly)
- [ ] **Full-population `ML-20M` test check:** verify winning final models on `25k–50k` or all `138k` test users once architecture is frozen
