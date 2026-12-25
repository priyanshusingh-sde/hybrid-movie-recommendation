# Exploratory Data Analysis — MovieLens 20M (Cleaned)

> [!CAUTION]
> **DESCRIPTIVE ANALYSIS ONLY — NOT FOR MODELING OR SELECTION.**
> This report inspects the **entire cleaned dataset** (`train + val + test` combined: `20,000,263` ratings, `27,278` movies, `465,052` normalized tags). Per **Rule 1**, nothing in this document — no global mean, shrunk genre mean, sparsity value, activity quantile, or rising/falling tag list — may feed feature engineering, model selection, hyperparameter tuning, or ranking thresholds.

---

## 1. Overview & Sparsity (Denominators Stated Explicitly)

| Metric | Value | Notes |
| --- | ---: | --- |
| Ratings | `20,000,263` | Observed ratings only (missing ratings are never filled) |
| Users | `138,493` | Min `20` ratings/user (MovieLens inclusion rule) |
| Catalog movies | `27,278` | Includes `534` unrated movies |
| Rated movies | `26,744` | Movies with `>= 1` rating |
| Tags (after cleaning) | `465,052` | `34,975` unique normalized tags (`2005-12-24` to `2015-03-31` UTC) |
| Mean rating | `3.5255` | Std `1.0520`, median `3.5` |
| **Sparsity (rated-movie denominator)** | **`99.4600%`** | Density `0.5400%` = `20,000,263 / (138,493 × 26,744 = 3,703,856,792)` |
| **Sparsity (full-catalog denominator)** | **`99.4706%`** | Density `0.5294%` = `20,000,263 / (138,493 × 27,278 = 3,777,812,054)` |

---

## 2. Rating Distribution & Temporal Volume

### Plot 1 — Rating Distribution & Mean Rating
![ML-20M rating distribution](figures/01_rating_distribution.png)

- **Finding:** Ratings are strongly left-skewed toward whole positive stars (`4.0`: `27.8%`, `3.0`: `21.5%`, `5.0`: `14.5%`), placing `49.98%` of all ratings at or above the `>= 4.0` relevance threshold (mean `3.526`, median `3.5`).
- **Caveat:** Combining pre-2003 integer-only ratings with post-2003 half-star ratings inflates whole-star bars relative to half-stars and masks a scale-granularity shift.

### Plot 2 — Ratings per Year & Mean Rating (1995–2015)
![Ratings per year and mean rating](figures/02_ratings_per_year.png)

- **Finding:** Rating volume peaks in `2000` (`1.95M`) and `2005` (`1.80M`) before declining steadily to `0.56M` in `2014`, while mean rating dips to `3.430` right after half-stars appear (`2004`) and climbs to `3.645` in `2013`.
- **Caveat:** `1995` contains only `4` ratings and `2015` is a partial year (through `2015-03-31`), so edge-year means are not comparable to full-year cohorts.

---

## 3. User/Item Activity & Long Tail

### Plot 3 — User and Item Activity Distributions
![User and item activity distributions](figures/03_user_item_activity.png)

- **Finding:** User activity is heavily right-skewed (`min=20`, `median=68`, `mean=144.4`, `p90=334`, `max=9,254`), while item activity spans nearly five orders of magnitude (`min=1`, `median=18`, `mean=747.8`, `max=67,310`, with `3,972` single-rating movies).
- **Caveat:** The hard `>= 20` ratings-per-user MovieLens filter hides true cold-start users, while the `534` unrated catalog movies are excluded from the log-scale item histogram.

### Plot 4 — Long-Tail Concentration Curve
![Long-tail concentration curve](figures/04_long_tail_concentration.png)

- **Finding:** Interaction density is far more concentrated on items than users: the top `20%` of rated movies generate `95.38%` of all ratings (`top 5% = 71.41%`, `top 1% = 33.48%`), whereas the top `20%` of users generate `63.21%`.
- **Caveat:** Cumulative rating share conflates catalog availability/age with intrinsic user preference—older classics have had up to 20 years to accumulate ratings.

---

## 4. Which Genres Receive the Highest Ratings? (Shrunk Mean)

Using Bayesian shrinkage toward the global descriptive mean $\mu_0 = 3.5255$ with prior strength $m = 10{,}000$ ratings:

$$\mu_{\text{shrunk}}(g) = \frac{\sum_{i \in g} r_i + m \cdot \mu_0}{n_g + m}$$

| Genre | Movies | Ratings | Raw Mean | Shrunk Mean (`m=10,000`) |
| --- | ---: | ---: | ---: | ---: |
| `Film-Noir` | 330 | 216,689 | 3.9654 | **3.9460** |
| `War` | 1,194 | 1,048,618 | 3.8095 | **3.8068** |
| `Documentary` | 2,471 | 244,619 | 3.7397 | **3.7313** |
| `Drama` | 13,344 | 8,857,853 | 3.6743 | **3.6741** |
| `Crime` | 2,939 | 3,298,335 | 3.6745 | **3.6741** |
| `Mystery` | 1,514 | 1,557,282 | 3.6635 | **3.6626** |
| `IMAX` | 196 | 492,366 | 3.6559 | **3.6533** |
| `Animation` | 1,027 | 1,140,476 | 3.6175 | **3.6167** |
| `Western` | 676 | 423,714 | 3.5705 | **3.5695** |
| `Musical` | 1,036 | 870,915 | 3.5581 | **3.5577** |
| `Romance` | 4,127 | 3,802,002 | 3.5418 | **3.5418** |
| `unknown` | 246 | 361 | 3.0069 | **3.5075** |
| `Thriller` | 4,178 | 5,313,506 | 3.5071 | **3.5071** |
| `Fantasy` | 1,412 | 2,111,403 | 3.5059 | **3.5060** |
| `Adventure` | 2,329 | 4,380,351 | 3.5019 | **3.5019** |
| `Action` | 3,520 | 5,614,208 | 3.4439 | **3.4440** |
| `Sci-Fi` | 1,743 | 3,150,141 | 3.4368 | **3.4371** |
| `Comedy` | 8,374 | 7,502,234 | 3.4260 | **3.4261** |
| `Children` | 1,139 | 1,669,249 | 3.4081 | **3.4088** |
| `Horror` | 2,611 | 1,482,737 | 3.2772 | **3.2789** |

### Plot 5 — Shrunk Mean Rating by Genre
![Shrunk mean rating by genre](figures/05_genre_shrunk_mean.png)

- **Finding:** Niche/prestige genres (`Film-Noir` `3.946`, `War` `3.807`, `Documentary` `3.731`) lead the shrunk rankings while high-volume mainstream genres (`Action` `3.444`, `Comedy` `3.426`, `Horror` `3.279`) trail; shrinkage strongly pulls tiny `unknown` (`n=361`) from `3.007` toward `3.508`.
- **Caveat:** Movies are multi-label (mean ~2 genres/movie), so genre averages double-count ratings across overlapping tags (e.g., `Drama|War`, `Crime|Film-Noir`) and reflect self-selected audiences rather than causal genre quality.

---

## 5. Genre Ratings Over Time: Rating Year vs. Release Decade

### Plot 6 — Major Genre Mean Ratings by **Rating Year** (1996–2015)
![Mean rating of major genres by rating year](figures/06_genre_rating_by_rating_year.png)

- **Finding:** All six major genres move nearly in lockstep across rating years—dipping together in `2004–2005` and climbing together through `2013`—with `Drama` consistently highest (`3.59–3.76`) and `Horror` lowest (`3.15–3.52`).
- **Caveat:** Rating-year curves mix platform-wide user-rating drift (e.g., 2003 half-star introduction and evolving MovieLens cohorts) with the changing slate of movies released each year.

### Plot 7 — Major Genre Mean Ratings by **Release Decade** (1930s–2010s)
![Mean rating of major genres by release decade](figures/07_genre_rating_by_release_year.png)

- **Finding:** Mean ratings fall sharply from classic release decades (`1930s–1950s`, often `3.8–4.07`) to `1990s` lows (`Action` `3.30`, `Sci-Fi` `3.28`, `Comedy` `3.37`) before partially rebounding in the `2010s` (`Sci-Fi` `3.61`, `Action` `3.55`).
- **Caveat:** Strong survivorship bias inflates older decades (only enduring classics get watched and rated decades later), and `1940s Sci-Fi` is omitted because it has fewer than `500` ratings.

---

## 6. Genre & Tagging Trends Over Time

### Plot 8 — Major Genre Share of Yearly Ratings (1996–2015)
![Major genre trends over time](figures/08_genre_trends_over_time.png)

- **Finding:** `Drama` dominates consistently (`42.4–47.3%` of yearly ratings), `Sci-Fi` climbs steadily from `11.7%` (`1996`) to `19.2%` (`2015`), and `Comedy` falls from `40.2%` (`2003`) to `32.1%` (`2014`).
- **Caveat:** Percentages sum above `100%` because each rating contributes to every genre assigned to its multi-label movie, so adding more genre labels over time shifts shares upward independently of viewing habits.

### Plot 9 — Tagging Volume & Rising vs. Falling Tags (2011–2014 vs. 2006–2009)
![Tagging volume and rising vs falling tags](figures/09_tagging_trends_rising_falling.png)

- **Finding:** Tagging starts in late `2005` (`29` rows) and stabilizes at `51k–69k` tags/year across `2009–2014`; among tags with `>= 500` total uses, `bd-r` (`+87.0`/10k), `visually appealing` (`+44.5`), `atmospheric` (`+34.4`), and `thought-provoking` (`+30.2`) rose fastest while `betamax` (`-56.1`), `tumey's dvds` (`-41.3`), `less than 300 ratings` (`-35.1`), `classic` (`-33.9`), and `dvd` (`-26.5`) fell fastest.
- **Caveat:** Comparing early vs. late windows is heavily skewed by single power-user vocabularies and physical-media tags (e.g., `bd-r`, `tumey's dvds`, `erlend's dvds`, `betamax`), underscoring why raw user tags need careful noise/user-bias handling *after* the train/val/test split.

---

## Reproducibility
- Regenerate all plots and stats: `python reports/generate_eda.py` (reads `data/processed/ml-20m/`, completed in `5.89s`).
- Interactive notebook copy: [notebooks/eda.ipynb](../notebooks/eda.ipynb).
- Raw computed metrics: [reports/eda_stats.json](eda_stats.json).
