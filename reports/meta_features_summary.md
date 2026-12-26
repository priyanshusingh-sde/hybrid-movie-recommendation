# Stage 2 Meta-Feature Tables Report — ML-20M

> **Leakage controls:** Every `USER`, `ITEM`, `CROSS`, `max_cos_to_liked`, and `ScoreNormalizer` statistic is fitted **without `test` data** (and verified by `test_every_feature_invariant_to_val_and_test_mutation`).
> **Demographics:** excluded on ML-20M (`demographics_included=False`; ML-100K/1M only).

## Saved Parquet Tables (gitignored)

| Table | Path | Size (MB) | Rows | Notes |
| --- | --- | ---: | ---: | --- |
| Meta-train (`val`, neg-sampled) | `data\processed\ml-20m\meta_features\meta_train_val_s20k_neg50.parquet` | 467.16 | 4,261,022 | `17,487` users w/ pos, `neg_per_pos=50` (uniform), `90,924` bin pos, `87` cols |
| Eval `val` (full unsampled) | `data\processed\ml-20m\meta_features\meta_eval_val_s5k.parquet` | 485.73 | 4,052,372 | Enriched `candidates_val_s5k.parquet` |
| Eval `test` (full unsampled) | `data\processed\ml-20m\meta_features\meta_eval_test_s10k.parquet` | 973.77 | 8,137,817 | Enriched `candidates_test_s10k.parquet` (normalized w/ val-fitted scaler) |

## Graded Label Distribution (`max(0, int(2*rating) - 2)` on meta-train)

| Graded Label | Count |
| ---: | ---: |
| `0` | 4,144,335 |
| `1` | 375 |
| `2` | 2,700 |
| `3` | 1,951 |
| `4` | 12,023 |
| `5` | 8,714 |
| `6` | 48,957 |
| `7` | 14,791 |
| `8` | 27,176 |

- **Normalizer:** `artifacts\meta_ml20m\score_normalizer.joblib` (fitted strictly on `val_meta_train_s20k`, `12` score cols; preserves `NaN` missingness).
- **Total columns:** `87` (`BASE` raw+rank+missing+norm+`emb_cos_minilm`+`max_cos_to_liked`, `USER`, `ITEM` + 19 genres + `has_overview`, `CROSS`).
- **Total elapsed:** `766.5s`
