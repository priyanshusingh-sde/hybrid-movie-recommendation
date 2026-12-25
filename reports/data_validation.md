# Data Validation Report — `ml-20m`

- **Format:** `ml-20m`
- **Parquet output directory:** `data\interim\ml-20m`
- **Status:** **PASS** (30/30 checks passed)
- **Elapsed time:** `46.19s`

## 1. Parquet Outputs (Compact Types + UTC Timestamps)

| Table | Rows | Size (MB) | Schema |
| --- | ---: | ---: | --- |
| `movies.parquet` | 27,278 | 0.83 | `movie_id: int32`, `title: string`, `genres: string`, `year: int32` |
| `links.parquet` | 27,278 | 0.51 | `movie_id: int32`, `imdb_id: string`, `tmdb_id: int32` |
| `ratings.parquet` | 20,000,263 | 147.64 | `user_id: int32`, `movie_id: int32`, `rating: float`, `timestamp: timestamp[ms, tz=UTC]` |
| `tags.parquet` | 465,564 | 4.78 | `user_id: int32`, `movie_id: int32`, `tag: string`, `timestamp: timestamp[ms, tz=UTC]` |
| `genome_tags.parquet` | 1,128 | 0.02 | `tag_id: int32`, `tag: string` |
| `genome_scores.parquet` | 11,709,768 | 19.31 | `movie_id: int32`, `tag_id: int32`, `relevance: float` |

## 2. Schema, Range, Key, Integrity & Published Reference Checks

| Check | Result | Expected | Actual | Notes |
| --- | --- | --- | --- | --- |
| `schema.movies` | PASS | [('movie_id', 'int32'), ('title', 'string'), ('genres', 'string'), ('year', 'int32')] | [('movie_id', 'int32'), ('title', 'string'), ('genres', 'string'), ('year', 'int32')] |  |
| `keys.movies.unique_movie_id` | PASS | 0 duplicates | 0 |  |
| `schema.links` | PASS | [('movie_id', 'int32'), ('imdb_id', 'string'), ('tmdb_id', 'int32')] | [('movie_id', 'int32'), ('imdb_id', 'string'), ('tmdb_id', 'int32')] |  |
| `keys.links.unique_movie_id` | PASS | 0 duplicates | 0 |  |
| `fk.links.movie_id_in_movies` | PASS | 0 orphans | 0 |  |
| `format.links.imdb_id_zero_padded` | PASS | all ^tt\d{7,}$ | valid |  |
| `schema.ratings` | PASS | [('user_id', 'int32'), ('movie_id', 'int32'), ('rating', 'float'), ('timestamp', 'timestamp[ms, tz=UTC]')] | [('user_id', 'int32'), ('movie_id', 'int32'), ('rating', 'float'), ('timestamp', 'timestamp[ms, tz=UTC]')] |  |
| `nulls.ratings` | PASS | 0 nulls | 0 |  |
| `range.ratings_0.5_to_5.0` | PASS | 0 out-of-range | 0 |  |
| `range.ratings_half_star_step` | PASS | 0 invalid steps | 0 |  |
| `keys.ratings.unique_user_movie` | PASS | 0 duplicates | 0 |  |
| `fk.ratings.movie_id_in_movies` | PASS | 0 orphans | 0 |  |
| `schema.tags` | PASS | [('user_id', 'int32'), ('movie_id', 'int32'), ('tag', 'string'), ('timestamp', 'timestamp[ms, tz=UTC]')] | [('user_id', 'int32'), ('movie_id', 'int32'), ('tag', 'string'), ('timestamp', 'timestamp[ms, tz=UTC]')] |  |
| `fk.tags.movie_id_in_movies` | PASS | 0 orphans | 0 |  |
| `fk.tags.user_id_in_ratings` | PASS | 0 orphans | 0 |  |
| `schema.genome_tags` | PASS | [('tag_id', 'int32'), ('tag', 'string')] | [('tag_id', 'int32'), ('tag', 'string')] |  |
| `keys.genome_tags.unique_tag_id` | PASS | 0 duplicates | 0 |  |
| `schema.genome_scores` | PASS | [('movie_id', 'int32'), ('tag_id', 'int32'), ('relevance', 'float')] | [('movie_id', 'int32'), ('tag_id', 'int32'), ('relevance', 'float')] |  |
| `nulls.genome_scores` | PASS | 0 nulls | 0 |  |
| `range.genome_relevance_0_to_1` | PASS | 0 out-of-range | 0 |  |
| `keys.genome_scores.unique_movie_tag` | PASS | 0 duplicates | 0 |  |
| `fk.genome_scores.movie_id_in_movies` | PASS | 0 orphans | 0 |  |
| `fk.genome_scores.tag_id_in_genome_tags` | PASS | 0 orphans | 0 |  |
| `published.ratings_count` | PASS | 20,000,263 | 20,000,263 |  |
| `published.tags_count` | PASS | 465,564 | 465,564 |  |
| `published.movies_count` | PASS | 27,278 | 27,278 |  |
| `published.users_count` | PASS | 138,493 | 138,493 |  |
| `published.min_ratings_per_user` | PASS | >= 20 | 20 |  |
| `published.date_min_utc` | PASS | 1995-01-09 | 1995-01-09 | exact UTC: 1995-01-09 11:46:44+00:00 |
| `published.date_max_utc` | PASS | 2015-03-31 | 2015-03-31 | exact UTC: 2015-03-31 06:40:02+00:00 |

## 3. Mismatches

- None — all schema, value range, key, integrity, and published count checks matched.

## 4. Observed Data Quality Notes (Informative)

- `movies`: 16 duplicate exact titles, 26 titles without trailing `(YYYY)` year.
- `links`: source TMDB column `tmdbId`, 0 missing `imdb_id`, 252 missing `tmdb_id`, 18 duplicate non-empty `tmdb_id` values.
- `tags`: 7 empty/whitespace tag strings (literal `'na'` tags preserved via `keep_default_na=False`).
- `genome_scores`: covers 10,381 unique movies across 1,128 tags.
