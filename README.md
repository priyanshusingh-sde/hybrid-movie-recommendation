# Hybrid Movie Recommendation Engine

Two-stage hybrid movie recommender and final-year research project optimizing full-catalogue ranking (**NDCG@10**, `relevant = rating >= 4.0`) under a leak-free per-user chronological **70/10/20** split.

See **[PROJECT.md](PROJECT.md)** for the full specification, research questions (`RQ1`–`RQ5`), rules, and progress checklist.

## Results

MovieLens 20M, **9,801** sampled evaluation users (from `10,000` seeded users, `199` skipped with zero relevant test items), full-catalogue ranking over **27,278** movies, `relevant = rating >= 4.0`, per-user chronological `70/10/20` split (read directly from saved `reports/experiments/*/per_user.parquet` & `reports/MASTER_RESULTS.md`).

| Model | NDCG@10 | Precision@10 | Recall@10 | HR@10 |
| --- | ---: | ---: | ---: | ---: |
| LambdaMART hybrid (`E9`, 5-seed ens) | 0.1606 | 0.1208 | 0.1312 | 58.8% |
| MLP hybrid (`E10`, 5-seed, 12ep) | 0.1492 | 0.1134 | 0.1213 | 56.7% |
| Linear blend (`E7a`) | 0.1370 | 0.1065* | 0.1091 | 52.8%* |
| EASE (best single model, `E3`) | 0.1305 | 0.1020 | 0.1019 | 51.5% |
| Global popularity (`E1`) | 0.0802 | 0.0619 | 0.0598 | 35.0% |

> **Rounding verification note (`*`):** Full unrounded `per_user.parquet` means for `E7a` Linear blend are `Precision@10 = 0.1064483` (`0.10645` in `MASTER_RESULTS.md` → `0.1065`) and `HR@10 = 0.5274972` (`0.52750` in `MASTER_RESULTS.md` → `52.8%`). All other values match to every displayed digit.
> **Note on metrics:** Ranking quality is measured with **NDCG@10** and **hit rate (HR@10)**. **Binary accuracy is not reported**, because almost all movies are negatives for any user across a 27,278-movie catalogue.
> **Statistical significance status:** Completed (paired two-sided Wilcoxon signed-rank + 2,000-bootstrap 95% CIs + Holm-Bonferroni correction across 14 pairs in [capstone_analysis_results.md](reports/capstone_analysis_results.md): `E9` vs `E7a` `Δ = +0.02358`, `p_holm = 1.60e-73`; `13/14` significant at `p_holm < 0.05`). *(The preliminary table above matches the pre-final-refit `test_s10k` benchmark; see [FINAL_REPORT.md](reports/FINAL_REPORT.md) for cross-dataset `RQ4` and final-refit numbers.)*

## Class Structure & Architecture

```text
src/recsys/
├── data/
│   ├── schema.py          DatasetBundle, SplitBundle
│   ├── loaders.py         DatasetLoader (ML-100K, ML-1M, ML-20M)
│   ├── cleaning.py        DataCleaner (deterministic, leak-free)
│   ├── splits.py          DatasetSplitter (per-user chrono 70/10/20 + E6 guard)
│   └── adapter.py         ValidationReport, chunked UTC Parquet ingestion
├── features/
│   ├── content.py         ContentFeatures, Genre/TF-IDF/LLR/Genome/Sentence builders
│   └── wikipedia.py       RateLimiter, PoliteHttpClient, WikiCache, WikipediaCollector
├── models/
│   ├── base.py            BaseRecommender(ABC) (alias: BaseScorer for pickle compat)
│   ├── non_personalized.py _ItemVectorRecommender + E1 baselines
│   ├── baselines.py       RandomScorer, PopularityScorer, ContentCosineScorer, ItemKNNBaseline
│   ├── cf.py              ItemKNNAdjustedCosine, UserKNNPearson, BiasedMFSGD, BPRMFScorer, ImplicitALSScorer, EASEScorer
│   ├── content_profiles.py ProfileMeanCenteredScorer, ProfileRecencyScorer, ProfileMultiInterestKMeansScorer
│   ├── extra_signals.py   CoRatingGraphScorer, GenreJaccardScorer, DemographicSimilarityScorer, TrainTagTFIDFScorer, GenomeAblationScorer
│   └── candidates.py      ScorerSlot, CandidateGenerator
├── fusion/
│   ├── base.py            Stage2Ranker(ABC)
│   ├── features.py        TrainStats, ScoreNormalizer
│   ├── stage2.py          LinearBlendFusion, RRFFusion, LogisticStacker, AdaptiveHistoryWeightFusion
│   ├── lgbm_ranker.py     LGBMLambdaRanker
│   ├── mlp_ranker.py      MetaFeatureScaler, MLPRankerNet, PyTorchMLPRanker
│   └── confidence.py      HMM cold-start scorers, ConfidenceGatedFusion
├── eval/
│   └── protocol.py        EvalReport, FullCatalogEvaluator
└── serve/
    ├── bundle.py          ServingBundle (SHA-256 verified artifact loader)
    └── recommender.py     RecommendationFilters, RecommendationReason, RecommendedItem, OnlineRecommender

app/frontend/src/
├── api/client.ts          RecommendationsCache (TTL-bounded, cleared on mutations)
└── hooks/useToast.ts      Reusable toast + async Undo notification hook
```

## Key Reports
- [Data Validation (30/30 passed)](reports/data_validation.md)
- [Cleaning Log (deterministic SHA-256)](reports/cleaning_log.csv)
- [Descriptive EDA (9 plots, findings & caveats)](reports/eda.md) · [Notebook](notebooks/eda.ipynb)
- [Wikipedia Plot Collection (200-movie live smoke, 50/50 checked)](reports/wiki_collection_report.md)
- [Evaluation Specification (1-page)](reports/evaluation_spec.md)
- [E1 Baselines Report](reports/e1_baselines.md) · [E2/E3 CF & EASE Report](reports/e2_e3_cf.md)
- [E1–E15 Master Results Table](reports/results_e1_e15.md)

## Quickstart (`Makefile` Targets — All Wired)
```bash
cp .env.example .env
make setup                                   # install pinned requirements + editable package
make data CONFIG=configs/ml20m.yaml          # ingest & validate raw -> interim Parquet
make train CONFIG=configs/ml20m.yaml         # train Stage 1 model on train split only
make evaluate CONFIG=configs/ml20m.yaml      # run experiment runner (val/test + provenance)
make test                                    # run pytest suite
make demo                                    # start FastAPI health server on :8000
```
On Windows with MinGW Make, use `mingw32-make` (or run the Python module directly with `PYTHONPATH=src`).
