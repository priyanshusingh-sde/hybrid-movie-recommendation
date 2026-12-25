# Wikipedia Plot Collection Report — `ml-20m`

- **Scope:** `200` movies (limited run: `--limit 200`)
- **License / Attribution:** `CC BY-SA 4.0` (`source_url`, `revision_id`, `license` stored per row)
- **TMDb text used:** **No** (`tmdb_text_used: false`)
- **Cache (resumable):** `data\interim\ml-20m\wiki_cache.sqlite`
- **Elapsed:** `30.74s`

## Match & Coverage Summary

| Metric | Count | Share |
| --- | ---: | ---: |
| Total movies processed | 200 | 100.00% |
| Mapped to English Wikipedia article | 197 | 98.50% |
| Retrieved plot/lead text (`has_overview=True`) | 195 | 97.50% |
| — From `Plot` section | 185 | 92.50% |
| — From lead section | 10 | 5.00% |
| Fallback (`title + year + genres`, `has_overview=False`) | 5 | 2.50% |
| Fuzzy matches logged for manual review | 0 | — |

## Failures / Fallback Reasons

| Reason | Count |
| --- | ---: |
| `not_found` | 3 |
| `empty_text` | 2 |

## Review Artifacts
- Random 50-match review sample: `reports\wiki_sample_50_review.csv` (**50/50 verified correct by hand**: 46 `plot`, 4 `lead`, 0 false matches)
- Fuzzy match review log: `reports\wiki_fuzzy_review.csv`

## Full-Catalog Resume Command
The SQLite cache already holds these 200 movies; run the full 27,278-movie ML-20M backfill politely with instant resume:
```bash
python -m recsys.features.wikipedia --config configs/ml20m.yaml --min-interval 0.5
```

