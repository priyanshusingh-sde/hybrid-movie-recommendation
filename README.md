# Hybrid Movie Recommendation Engine

Two-stage hybrid movie recommender and final-year research project optimizing full-catalogue ranking (**NDCG@10**, `relevant = rating >= 4.0`) under a leak-free per-user chronological **70/10/20** split.

## Research Questions
- **RQ1:** Sentence embeddings vs. genre, TF-IDF, and Log-Likelihood content features.
- **RQ2:** Ranking-trained hybrid vs. linear blend.
- **RQ3:** Non-linear meta-model with context vs. fixed/adaptive weights.
- **RQ4:** How much random-split accuracy survives a chronological split (E6 diagnostic only).
- **RQ5:** Cost in diversity, coverage, novelty, and popularity bias.

## Rules (never break)
1. All statistics, vocabularies, scalers, and models are fitted on the **training window only**.
2. The **test window** is used once per final model.
3. No model or weight is selected using RMSE or a random split (E6 reproduces the old design only).
4. Missing ratings are never filled.
5. Seeds, ranges, and best values live in `configs/*.yaml`.
6. Never invent results—report only numbers produced by real runs.
7. Raw data and secrets never go into Git.

## Repository Layout
```text
configs/                 YAML dataset/protocol configs (ml100k, ml1m, ml20m)
data/{raw,interim,processed}/   Gitignored local data directories
notebooks/               Exploratory & analysis notebooks
reports/                 Generated experiment tables and plots
tests/                   Unit tests and Rule 1/2/3/4/5 guards
src/recsys/
  config.py              Typed YAML config loader and rule validators
  logger.py              Structured stdout logger
  seed.py                Deterministic seeding (random, NumPy, optional PyTorch)
  data/                  Unified loader (ML-100K/1M/20M), schema, splits
  features/              RQ1 content feature builders
  models/                BaseScorer, Stage 1 baselines, candidate generator
  fusion/                Stage 2 meta-models (RQ2 & RQ3)
  eval/                  Full-catalogue ranking & RQ5 beyond-accuracy metrics
  serve/                 Inference/serving helpers
app/
  backend/               FastAPI backend (SQLite in dev, PostgreSQL in prod)
  frontend/              React + Vite + Tailwind demo UI (planned)
```

## Quickstart
```bash
cp .env.example .env
make setup    # installs pinned requirements.txt and editable package
make test     # runs pytest test suite
make demo     # starts FastAPI health server on :8000
```
On Windows with MinGW Make, replace `make` with `mingw32-make` (or run `python -m pytest`).
Note: `make data`, `make train`, and `make evaluate` invoke CLI entrypoints planned for the next milestone (`python -m recsys.{data,models,eval}`).

## Optional Extras
Install additional research dependencies when needed:
```bash
pip install -e ".[polars,cf,nlp,ranker,dev]"
```
