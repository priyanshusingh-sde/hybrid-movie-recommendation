# Versioned Serving Bundle & Online Latency Report (`ML-20M`)

- **Bundle directory:** `artifacts\serve\ml-20m_v1.0.0` (gitignored)
- **Version:** `1.0.0` | **Dataset:** `ml-20m` | **Items:** `27,278`
- **Bundle size:** **`91.06 MB`** (SHA-256 verified on load, zero 138k-user training matrices)
- **Active LambdaMART model:** `lambdamart_model.txt` (`82` features, `uses_demographics=False`)
- **Export time:** `70.1s` | **Cold bundle load (+ SHA-256 verify):** `0.57s`

## 1. Stateless `recommend()` Latency (`n=20` Brand-New Users, Full `27,278`-Movie Catalogue)

| Metric | Value | Target |
| --- | ---: | ---: |
| Mean latency | **`267.3 ms`** | `< 1,000 ms` |
| Median (`p50`) | **`257.8 ms`** | `< 1,000 ms` |
| `p95` latency | **`324.3 ms`** | `< 1,000 ms` |
| Max latency | **`340.9 ms`** | `< 1,000 ms` |
| Empty-rating genre fallback | **`1.7 ms`** | `< 1,000 ms` |

### Mean Per-Stage Breakdown
| Stage | Mean (ms) |
| --- | ---: |
| `stage1_ms` | `19.6` |
| `candidates_ms` | `7.7` |
| `features_ms` | `10.7` |
| `rank_shap_ms` | `228.1` |

## 2. Sample Live Recommendation Output (Brand-New Sci-Fi Fan, Zero Retraining)

> Rated `5` movies (excluded); hidden `[589]` (excluded).

| Rank | Movie | Genres | Score | Truthful Reasons (≤ 3) |
| ---: | --- | --- | ---: | --- |
| 1 | Star Wars: Episode V - The Empire Strikes Back (1980) | Action, Adventure, Sci-Fi | `2.302` | Close to Star Wars: Episode VI - Return of the Jedi (1983) (cosine 0.88) · Shares genres (Action, Adventure) & tags (action, fantasy) · Strong latent-factor match (ALS) (+0.88 SHAP) |
| 2 | Star Wars: Episode I - The Phantom Menace (1999) | Action, Adventure, Sci-Fi | `1.733` | Close to Star Wars: Episode VI - Return of the Jedi (1983) (cosine 0.82) · Shares genres (Action, Adventure) & tags (dvd, fantasy) · Strong latent-factor match (ALS) (+1.16 SHAP) |
| 3 | Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981) | Action, Adventure | `1.427` | Close to Jurassic Park (1993) (cosine 0.56) · Shares genres (Action, Adventure) & tags (action, adventure) · Strong latent-factor match (ALS) (+0.88 SHAP) |
| 4 | Men in Black (a.k.a. MIB) (1997) | Action, Comedy, Sci-Fi | `1.209` | Close to The Matrix (1999) (cosine 0.51) · Shares genres (Action, Sci-Fi) & tags (action, adventure) · Strong latent-factor match (ALS) (+0.84 SHAP) |
| 5 | The Lord of the Rings: The Fellowship of the Ring (2001) | Adventure, Fantasy | `1.094` | Close to Star Wars: Episode VI - Return of the Jedi (1983) (cosine 0.51) · Shares genres (Adventure) & tags (dvd, fantasy) · Strong latent-factor match (ALS) (+0.78 SHAP) |

## 3. Empty-Rating Fallback Demo (`genres=['Sci-Fi']`)

| Rank | Movie | Popularity | Shrunk Mean | Reasons |
| ---: | --- | ---: | ---: | --- |
| 1 | Jurassic Park (1993) | 48,952 | `3.660` | Matches your chosen genre: Sci-Fi · Popular choice (48,952 ratings, 3.66 avg) |
| 2 | Star Wars: Episode IV - A New Hope (1977) | 45,320 | `4.207` | Matches your chosen genre: Sci-Fi · Popular choice (45,320 ratings, 4.21 avg) |
| 3 | The Matrix (1999) | 42,283 | `4.203` | Matches your chosen genre: Sci-Fi · Popular choice (42,283 ratings, 4.20 avg) |
| 4 | Terminator 2: Judgment Day (1991) | 42,250 | `3.936` | Matches your chosen genre: Sci-Fi · Popular choice (42,250 ratings, 3.94 avg) |
| 5 | Star Wars: Episode VI - Return of the Jedi (1983) | 38,536 | `4.012` | Matches your chosen genre: Sci-Fi · Popular choice (38,536 ratings, 4.01 avg) |
