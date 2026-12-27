# Viva Presentation Slides — Hybrid Movie Recommendation Engine (CineHybrid)

> **Duration:** 10–12 minutes (14 slides + 2 Q&A backup slides). Every number traces to [FINAL_REPORT.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/FINAL_REPORT.md) Appendix A.

---

## Slide 1 — Title
- **Title:** *Hybrid Movie Recommendation Engine: A Leakage-Controlled, Two-Stage Learning-to-Rank Study*
- **Subtitle:** Final-Year Research Project & Live Demo App (`ML-100K`, `ML-1M`, `ML-20M`)
- *Speaker note:* Emphasize two goals: rigorous chronological ranking research + deployable sub-second explainable demo.

---

## Slide 2 — Why Standard Movie Recommenders Mislead
- Optimize **RMSE** instead of top-`K` ranking (**`NDCG@10`**)
- Use **random splits** → future data leaks into training (`Ji et al., 2023 TOIS`; `Gusak et al., 2025`)
- Contrast: recent 2026 KNN/MF/XGBoost Netflix study (`arXiv:2602.24125`) frames prediction as RMSE regression
- **Our promise:** chronological `70/10/20`, full-catalogue unseen ranking (`27,278` items), `relevant = rating >= 4.0`, zero negative-sampling shortcuts

---

## Slide 3 — Two-Stage Architecture
- **Stage 1 (9 headline-safe scorers + popular share):** `EASE`, `ItemKNN`, `UserKNN`, `ALS`, `BPR-MF`, `CoRatingGraph`, `TF-IDF`, `all-MiniLM-L6-v2`, pre-`2008Z` `TrainTagTFIDF`, `global_pop`
  - Union recall: **`0.77673`** (`val_s5k`) / **`0.70471`** (`test_s10k`), zero positive injection
- **Stage 2 (82 tabular meta-features → LightGBM LambdaRank):** `BASE` + `USER` + `ITEM` + `CROSS` (`NaN` preserved, zero leakage)
- **Serving layer:** `91.06 MB` bundle, fold-in for brand-new users, TreeSHAP reasons

---

## Slide 4 — Seven Non-Negotiable Rules
1. Train-only statistics, vocabularies, scalers & models
2. Test window used **once** per final model
3. No selection on RMSE or random split (`E6` diagnostic only)
4. Missing ratings stay `NaN` (never zero-filled)
5. Config-driven seeds & hyperparameters
6. **Zero invented results**
7. Zero raw data or secrets in Git or Docker images

---

## Slide 5 — Main Result (`ML-20M`, `test_s10k`, `n=9,801`)
| Model | `NDCG@10` | `Recall@10` | `Cov@10` | `Gini@10` |
| --- | ---: | ---: | ---: | ---: |
| **`E9` LightGBM LambdaRank (5-seed)** | **0.16058** | **0.13123** | 0.08179 | 0.98435 |
| `E10` PyTorch MLP (24ep 5-seed) | 0.14980 | — | — | — |
| `E7a` Linear `NDCG@10` blend | 0.13699 | 0.10913 | 0.06082 | 0.99150 |
| `E8` LogReg stacker | 0.13073 | 0.10436 | 0.05591 | 0.98925 |
| `E3` EASE (best single CF) | 0.13046 | 0.10186 | 0.06097 | 0.98780 |
| `E6a` Linear RMSE (diag) | 0.11200 | 0.08000 | 0.15580 | 0.98359 |
- Holm-corrected Wilcoxon: `E9` vs `E7a` **`+0.02358`**, `p_holm = 1.60e-73`

---

## Slide 6 — RQ1: Sentence Embeddings vs. Lexical Content
- On **`195` movies with Wikipedia plots (`has_overview=True`)**:
  - `all-MiniLM-L6-v2_full`: **`0.01410`** (**`3.0×`** TF-IDF `0.00473`, **`23.1×`** title-only `0.00061`)
- Overall today: `tfidf_title_plot` (`0.00932`) edges out dense encoders because **`99.3%`** lack plots yet
- Pre-`2008Z` user tags add **`+0.00132`** over `EASE` (beating isolated leaky Genome `+0.00058`)

---

## Slide 7 — RQ2 & RQ3: Why Non-Linear LTR Wins
- Ranking loss matters: `E7a` beats RMSE blend `E6a` by **`+0.02499`** (`p_holm = 2.91e-110`); pointwise `E8` ≠ `EASE` (`p_holm = 0.60`)
- LOFO ablation (`reports/figures/lofo_ablation.png`):
  - Cold/light users (`<20`) lose **`7.7×`** more without `USER_CTX` (`-0.01005` vs `-0.00130`) and **`9.8×`** more without `BASE_CONTENT` (`-0.00528` vs `-0.00054`)
- SHAP attribution (`reports/figures/shap_cold_vs_heavy.png`): `BASE_CF` shifts `50.94%` (`<20`) → `58.15%` (`>50`)
- Era-feature check: ~79% of `E9`'s lift over `E7a` persists without the 3 era columns

---

## Slide 8 — RQ4: How Much Random-Split Accuracy Survives?
- `ML-1M` `E9`: `0.29693` (random) → **`0.13206`** (user-chrono, **`-55.5%`**)
- `ML-20M` `E9`: `0.30296` (random) → **`0.14558`** (user-chrono, **`-51.9%`**)
- Final-refit (`train+val` Stage 1): `+0.02049` (`ML-1M`) / `+0.02172` (`ML-20M`)
- **Caution:** `global_time` raw `NDCG@10` looks higher due to active-survivor bias despite collapsed union recall (`0.2606`)

---

## Slide 9 — RQ5: Diversity, Calibration & Popularity Bias
- Visual: `reports/figures/rq5_rerank_frontier.png`
- Out-of-the-box `E9` beats `E7a` on `Cov@10` (`+34.5%`), `Nov@10` (`9.40 → 9.86`), and `Gini@10` (`0.9915 → 0.9844`)
- Val-selected **MMR (`λ=0.9`)**: **`+3.4%` `ILD@10`** for only `-0.61%` `NDCG@10`
- Val-selected **Genre Calibration (`β=0.1`)**: **`-11.2%` `Genre KL`** for **`-0.03%` `NDCG@10`**

---

## Slide 10 — Cold Start (`H1`) & Confidence Gating (`H3`)
- **`H1` Supported:** Cold items (`global_time`, `27.5%` cold test): `hmm_cold_item_neighbor_minilm` **`0.00163`** vs `global_popularity` / `EASE` **`0.00000`**
- **`H3` Partially Supported:** `E9_plus_confidence` flat (`+0.00012, p=0.887`); `ConfidenceGated_E9_fallback` **`+0.00031, p=0.0242`**
- Real `ML-100K` `u.user` demographics at `K=5`: `0.19754` (> popularity `0.18968`)

---

## Slide 11 — Live System & Performance
- **`91.06 MB` versioned bundle** (SHA-256 verified load in **`0.57 s`**)
- Stateless `recommend()` over `27,278` movies: **`267.3 ms` mean** (`p95 = 324.3 ms`)
- **Backend:** FastAPI + SQLAlchemy + Alembic (`6` tables), Argon2id, expiring JWT, rate limits, request logs
- **Frontend:** React 19 + Vite + TS + Tailwind, generated SVG title cards (zero TMDb), 8 screens + 9 flagged features (`Evaluated` vs `Demo-only` badges)
- **Tests:** `103` Python tests (102/103 + fixed ordering → `8/8` passing) + `2/2` Vitest E2E + `0` prod `npm audit` vulns

---

## Slide 12 — Live Demo *(6 minutes)*
- Follow [DEMO_SCRIPT.md](file:///s:/CODING%20STUFF/AIML/HMR/reports/DEMO_SCRIPT.md)
- Offline backup ready: [offline_demo_backup.html](file:///s:/CODING%20STUFF/AIML/HMR/reports/offline_demo_backup.html)

---

## Slide 13 — Limitations & Honest Caveats
- Wikipedia backfill at `195 / 27,278` (`0.7%`)
- `ML-20M` sampled evaluation (`10k` users headline; `2.5k` RQ4)
- Explanation classroom survey instrument ready (`0` responses collected — zero fabricated!)
- Hindi/Bengali ~200-film multilingual set deferred cleanly as future work
- Docker CLI not installed on dev Windows host (validated in GitHub Actions CI + `RUNBOOK.md`)

---

## Slide 14 — Key Takeaways & Future Work
- Proper chronological ranking changes **both absolute numbers and conclusions**
- Two-stage LambdaRank + context + truthful TreeSHAP delivers strong accuracy, speed, and transparency
- **Next:** full 27k Wikipedia backfill → re-run `RQ1` & `E9`; administer `n=10–15` explanation survey; optional multilingual Hindi/Bengali pilot

---

## Backup Slide Q1 — Likely Examiner Questions
- **Q: Why did `E10`/`E8` beat `E9` on `ML-100K`?** Small meta-fit (`~754` users) favors smooth regularized models over trees; GBDT `E9` wins decisively at `ML-1M`/`ML-20M` scale.
- **Q: Why not use Genome scores?** GroupLens computed `genome_scores.csv` from the full timeline, risking future leakage — isolated with `ALLOW_IN_HEADLINE=False`.
- **Q: Why are SHAP shares high for `CROSS_CTX` (`18.94%`) when LOFO drop is small (`-0.00149`)?** Collinearity: `ITEM_CTX` + `USER_CTX` retain raw popularity features so trees reconstruct the difference.
