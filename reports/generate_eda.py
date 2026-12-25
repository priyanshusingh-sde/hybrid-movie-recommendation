"""Generate descriptive-only EDA plots and exact stats from data/processed/ml-20m/.

DESCRIPTIVE ONLY: uses the full cleaned dataset (train + val + test).
Outputs must NEVER feed model selection, tuning, or feature engineering (Rule 1).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROC_DIR = Path("data/processed/ml-20m")
FIG_DIR = Path("reports/figures")
STATS_OUT = Path("reports/eda_stats.json")


def main() -> None:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    print("Loading cleaned ML-20M Parquet tables...")
    movies = pq.read_table(
        PROC_DIR / "movies.parquet",
        columns=["movie_idx", "clean_title", "year", "genres", "has_ratings", "has_genome"],
    ).to_pandas()
    ratings = pq.read_table(
        PROC_DIR / "ratings.parquet",
        columns=["user_idx", "movie_idx", "rating", "timestamp"],
    ).to_pandas()
    tags = pq.read_table(
        PROC_DIR / "tags.parquet",
        columns=["user_idx", "movie_idx", "tag", "timestamp"],
    ).to_pandas()

    n_ratings = len(ratings)
    n_users = int(ratings["user_idx"].nunique())
    n_catalog_movies = len(movies)
    n_rated_movies = int(ratings["movie_idx"].nunique())
    r_arr = ratings["rating"].to_numpy(dtype=np.float32)

    global_mean = float(r_arr.mean(dtype=np.float64))
    global_std = float(r_arr.std(dtype=np.float64))
    r_vals, r_cnts = np.unique(r_arr, return_counts=True)
    # Exact median from histogram
    cum = np.cumsum(r_cnts)
    global_median = float(r_vals[np.searchsorted(cum, n_ratings / 2)])

    denom_catalog = n_users * n_catalog_movies
    denom_rated = n_users * n_rated_movies
    density_catalog = n_ratings / denom_catalog
    density_rated = n_ratings / denom_rated

    # Extract rating year cleanly as int16 (compact!)
    r_year = ratings["timestamp"].dt.year.to_numpy(dtype=np.int16)
    m_idx = ratings["movie_idx"].to_numpy(dtype=np.int32)
    u_idx = ratings["user_idx"].to_numpy(dtype=np.int32)

    # User & item activity counts
    u_counts = np.bincount(u_idx, minlength=n_users)
    m_counts_all = np.bincount(m_idx, minlength=n_catalog_movies)
    m_counts_rated = m_counts_all[m_counts_all > 0]

    # --- Plot 1: Rating Distribution & Mean Rating ---
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    colors = ["#2b5c8f" if abs(v - round(v)) < 1e-4 else "#66b2a6" for v in r_vals]
    bars = ax.bar(r_vals, r_cnts / 1e6, width=0.38, color=colors, edgecolor="#1d3557", linewidth=0.5)
    for rect, cnt in zip(bars, r_cnts):
        pct = 100.0 * cnt / n_ratings
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.08, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.axvline(global_mean, color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean = {global_mean:.3f}")
    ax.axvline(global_median, color="#ff7f0e", linestyle=":", linewidth=1.8, label=f"Median = {global_median:.1f}")
    ax.set_xticks(r_vals)
    ax.set_xticklabels([f"{v:.1f}" for v in r_vals])
    ax.set_ylim(0, max(r_cnts / 1e6) * 1.15)
    ax.set_xlabel("Rating (stars)")
    ax.set_ylabel("Count (millions)")
    ax.set_title("ML-20M Rating Distribution (blue = whole stars, teal = half stars)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_rating_distribution.png", dpi=140)
    plt.close(fig)

    # --- Plot 2: Ratings per Year + Mean Rating & Half-Star Share ---
    years_u = np.sort(np.unique(r_year))
    y_cnt = []
    y_mean = []
    y_half = []
    half_mask = np.abs(r_arr - np.floor(r_arr) - 0.5) < 1e-4
    for y in years_u:
        mask = r_year == y
        y_cnt.append(int(mask.sum()))
        y_mean.append(float(r_arr[mask].mean(dtype=np.float64)))
        y_half.append(float(100.0 * half_mask[mask].mean()))

    fig, ax1 = plt.subplots(figsize=(9.2, 4.6))
    ax1.bar(years_u, np.array(y_cnt) / 1e6, color="#54a24b", alpha=0.65, width=0.78, label="Ratings (M)")
    ax1.set_xlabel("Rating year (UTC)")
    ax1.set_ylabel("Ratings (millions)", color="#2e7d32")
    ax1.set_xticks(years_u)
    ax1.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax1.axvline(2003, color="#d62728", linestyle=":", linewidth=1.4)
    ax1.text(2003.15, max(y_cnt) / 1e6 * 0.94, "Half-stars introduced\n(Feb 2003)", fontsize=7.5, color="#b71c1c", va="top")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(years_u, y_mean, color="#7b3f72", marker="o", linewidth=2.0, markersize=4.5, label="Mean rating")
    ax2.set_ylabel("Mean rating (stars)", color="#7b3f72")
    ax2.set_ylim(3.2, 3.9)
    ax2.grid(False)
    ax1.set_title("Ratings Volume and Mean Rating by Rating Year (1995–2015)", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_ratings_per_year.png", dpi=140)
    plt.close(fig)

    # --- Plot 3: User & Item Activity Distributions ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].hist(np.log10(u_counts), bins=40, color="#4c78a8", edgecolor="white", linewidth=0.4)
    axes[0].axvline(np.log10(np.median(u_counts)), color="#e45756", linestyle="--", label=f"Median: {int(np.median(u_counts))}")
    axes[0].axvline(np.log10(u_counts.mean()), color="#222222", linestyle=":", label=f"Mean: {u_counts.mean():.1f}")
    axes[0].set_title("User Activity (Ratings per User)", fontweight="bold")
    axes[0].set_xlabel("Ratings per user (log10 scale)")
    axes[0].set_ylabel("Users")
    axes[0].set_xticks([1, 2, 3, 4])
    axes[0].set_xticklabels(["10", "100", "1k", "10k"])
    axes[0].legend(fontsize=8.5)

    axes[1].hist(np.log10(m_counts_rated), bins=40, color="#f58518", edgecolor="white", linewidth=0.4)
    axes[1].axvline(np.log10(np.median(m_counts_rated)), color="#e45756", linestyle="--", label=f"Median: {int(np.median(m_counts_rated))}")
    axes[1].axvline(np.log10(m_counts_rated.mean()), color="#222222", linestyle=":", label=f"Mean: {m_counts_rated.mean():.1f}")
    axes[1].set_title("Item Activity (Ratings per Rated Movie)", fontweight="bold")
    axes[1].set_xlabel("Ratings per movie (log10 scale)")
    axes[1].set_ylabel("Movies")
    axes[1].set_xticks([0, 1, 2, 3, 4, 5])
    axes[1].set_xticklabels(["1", "10", "100", "1k", "10k", "100k"])
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_user_item_activity.png", dpi=140)
    plt.close(fig)

    # --- Plot 4: Long-Tail Concentration Curve ---
    u_sorted = np.sort(u_counts)[::-1]
    u_cum = np.cumsum(u_sorted) / n_ratings * 100.0
    u_x = np.arange(1, len(u_sorted) + 1) / len(u_sorted) * 100.0

    m_sorted = np.sort(m_counts_rated)[::-1]
    m_cum = np.cumsum(m_sorted) / n_ratings * 100.0
    m_x = np.arange(1, len(m_sorted) + 1) / len(m_sorted) * 100.0

    def _share_at(x: np.ndarray, y: np.ndarray, pct: float) -> float:
        idx = min(len(y) - 1, max(0, int(round(len(y) * pct / 100.0)) - 1))
        return round(float(y[idx]), 2)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(m_x, m_cum, color="#f58518", linewidth=2.2, label=f"Movies (top 20% = {_share_at(m_x, m_cum, 20):.1f}% of ratings)")
    ax.plot(u_x, u_cum, color="#4c78a8", linewidth=2.2, label=f"Users (top 20% = {_share_at(u_x, u_cum, 20):.1f}% of ratings)")
    ax.plot([0, 100], [0, 100], color="#888888", linestyle="--", linewidth=1.0, label="Uniform equality line")
    ax.axvline(20, color="#aaaaaa", linestyle=":", linewidth=1.0)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Top X% of items / users (ranked by activity)")
    ax.set_ylabel("Cumulative share of all ratings (%)")
    ax.set_title("Long-Tail Concentration of Ratings", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_long_tail_concentration.png", dpi=140)
    plt.close(fig)

    # --- Genre Aggregations (exact via per-movie sums & counts — super fast & low RAM!) ---
    m_sum = np.bincount(m_idx, weights=r_arr.astype(np.float64), minlength=n_catalog_movies)
    genre_lists = movies["genres"].astype(str).str.split("|").tolist()
    all_genres = sorted({g for gl in genre_lists for g in gl})

    # Prior strength m for shrunk (Bayesian) genre mean
    prior_m = 10_000.0
    genre_rows = []
    for g in all_genres:
        g_mask = np.array([g in gl for gl in genre_lists], dtype=bool)
        g_n_movies = int(g_mask.sum())
        g_n_ratings = int(m_counts_all[g_mask].sum())
        g_sum = float(m_sum[g_mask].sum())
        raw_mean = g_sum / g_n_ratings if g_n_ratings > 0 else np.nan
        shrunk_mean = (g_sum + prior_m * global_mean) / (g_n_ratings + prior_m)
        genre_rows.append({
            "genre": g,
            "movie_count": g_n_movies,
            "rating_count": g_n_ratings,
            "raw_mean": round(raw_mean, 4),
            "shrunk_mean": round(shrunk_mean, 4),
        })
    genre_df = pd.DataFrame(genre_rows).sort_values("shrunk_mean", ascending=False).reset_index(drop=True)

    # --- Plot 5: Shrunk Mean Rating by Genre (with rating counts) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    gdf_plot = genre_df.sort_values("shrunk_mean", ascending=True)
    y_pos = np.arange(len(gdf_plot))
    ax.barh(y_pos, gdf_plot["shrunk_mean"], color="#4c78a8", alpha=0.88, label=f"Shrunk mean (m={int(prior_m):,})")
    ax.scatter(gdf_plot["raw_mean"], y_pos, color="#d62728", s=24, zorder=4, label="Raw mean")
    ax.axvline(global_mean, color="#222222", linestyle="--", linewidth=1.2, label=f"Global mean ({global_mean:.3f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{g}  (n={c/1e6:.2f}M)" if c >= 100_000 else f"{g}  (n={c:,})" for g, c in zip(gdf_plot["genre"], gdf_plot["rating_count"])], fontsize=8)
    ax.set_xlim(2.9, 4.15)
    ax.set_xlabel("Rating (stars)")
    ax.set_title(f"Shrunk Mean Rating by Genre (Prior m = {int(prior_m):,} ratings)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_genre_shrunk_mean.png", dpi=140)
    plt.close(fig)

    # Select 6 major genres for time-series readability
    focus_genres = ["Drama", "Comedy", "Action", "Thriller", "Sci-Fi", "Horror"]
    genre_palette = {
        "Drama": "#1f77b4",
        "Comedy": "#ff7f0e",
        "Action": "#d62728",
        "Thriller": "#9467bd",
        "Sci-Fi": "#2ca02c",
        "Horror": "#8c564b",
    }

    # --- Plot 6: Genre Mean Rating by RATING YEAR (1996-2015) ---
    ry_years = [int(y) for y in years_u if y >= 1996]
    genre_by_rating_year: dict[str, list[float]] = {g: [] for g in focus_genres}
    genre_share_by_rating_year: dict[str, list[float]] = {g: [] for g in focus_genres}

    # Precompute boolean masks per movie for focus genres
    g_movie_masks = {g: np.array([g in gl for gl in genre_lists], dtype=bool) for g in focus_genres}
    for y in ry_years:
        ymask = r_year == y
        ym_idx = m_idx[ymask]
        yr_val = r_arr[ymask]
        ym_cnt = np.bincount(ym_idx, minlength=n_catalog_movies)
        ym_sum = np.bincount(ym_idx, weights=yr_val.astype(np.float64), minlength=n_catalog_movies)
        total_y = float(ym_cnt.sum())
        for g in focus_genres:
            gm = g_movie_masks[g]
            gc = float(ym_cnt[gm].sum())
            gs = float(ym_sum[gm].sum())
            genre_by_rating_year[g].append(round(gs / gc, 4) if gc >= 50 else np.nan)
            genre_share_by_rating_year[g].append(round(100.0 * gc / total_y, 3) if total_y > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for g in focus_genres:
        ax.plot(ry_years, genre_by_rating_year[g], marker="o", markersize=3.5, linewidth=1.9, color=genre_palette[g], label=g)
    ax.axvline(2003, color="#666666", linestyle=":", linewidth=1.2)
    ax.text(2003.15, 3.83, "half-stars (2003)", fontsize=7.5, color="#555555")
    ax.set_xticks(ry_years[::2] + ([ry_years[-1]] if ry_years[-1] not in ry_years[::2] else []))
    ax.set_xlabel("Rating year (UTC)")
    ax.set_ylabel("Mean rating (stars)")
    ax.set_title("Mean Rating of Major Genres by Rating Year (1996–2015)", fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_genre_rating_by_rating_year.png", dpi=140)
    plt.close(fig)

    # --- Plot 7: Genre Mean Rating by RELEASE DECADE (1930s-2010s) ---
    rel_years = movies["year"].astype("Float64").to_numpy()
    decades = list(range(1930, 2020, 10))
    genre_by_decade: dict[str, list[float]] = {g: [] for g in focus_genres}
    decade_rating_counts: dict[str, int] = {}
    for dec in decades:
        dmask = (rel_years >= dec) & (rel_years < dec + 10)
        dmask = np.nan_to_num(dmask, nan=False).astype(bool)
        decade_rating_counts[f"{dec}s"] = int(m_counts_all[dmask].sum())
        for g in focus_genres:
            gm = dmask & g_movie_masks[g]
            gc = float(m_counts_all[gm].sum())
            gs = float(m_sum[gm].sum())
            genre_by_decade[g].append(round(gs / gc, 4) if gc >= 500 else np.nan)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    dec_labels = [f"{d}s" for d in decades]
    for g in focus_genres:
        ax.plot(dec_labels, genre_by_decade[g], marker="o", markersize=4.5, linewidth=1.9, color=genre_palette[g], label=g)
    ax.set_xlabel("Movie release decade")
    ax.set_ylabel("Mean rating (stars)")
    ax.set_title("Mean Rating of Major Genres by Release Decade (1930s–2010s)", fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_genre_rating_by_release_year.png", dpi=140)
    plt.close(fig)

    # --- Plot 8: Genre Popularity Trends Over Time (Share of Ratings by Rating Year) ---
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for g in focus_genres:
        ax.plot(ry_years, genre_share_by_rating_year[g], marker="o", markersize=3.2, linewidth=1.9, color=genre_palette[g], label=g)
    ax.set_xticks(ry_years[::2] + ([ry_years[-1]] if ry_years[-1] not in ry_years[::2] else []))
    ax.set_xlabel("Rating year (UTC)")
    ax.set_ylabel("Share of yearly ratings (%)")
    ax.set_title("Major Genre Trends Over Time (% of Yearly Ratings, multi-label)", fontweight="bold")
    ax.legend(ncol=3, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_genre_trends_over_time.png", dpi=140)
    plt.close(fig)

    # --- Plot 9: Tagging Volume & Rising vs Falling Tags (2006-2014 full years) ---
    tags["year"] = tags["timestamp"].dt.year.astype(np.int16)
    tag_yearly = tags.groupby("year").size().sort_index()
    # Compare early full years (2006-2009) vs late full years (2011-2014) share (per 10,000 tags)
    early = tags[(tags["year"] >= 2006) & (tags["year"] <= 2009)]
    late = tags[(tags["year"] >= 2011) & (tags["year"] <= 2014)]
    e_total = float(len(early))
    l_total = float(len(late))
    e_vc = early["tag"].value_counts()
    l_vc = late["tag"].value_counts()
    total_vc = tags["tag"].value_counts()
    cand_tags = total_vc[total_vc >= 500].index.tolist()

    tag_shifts = []
    for t in cand_tags:
        ec = float(e_vc.get(t, 0))
        lc = float(l_vc.get(t, 0))
        e_rate = ec / e_total * 10_000.0
        l_rate = lc / l_total * 10_000.0
        tag_shifts.append({
            "tag": t,
            "total_count": int(total_vc[t]),
            "early_2006_2009_rate": round(e_rate, 2),
            "late_2011_2014_rate": round(l_rate, 2),
            "delta_per_10k": round(l_rate - e_rate, 2),
        })
    shift_df = pd.DataFrame(tag_shifts).sort_values("delta_per_10k", ascending=False)
    top_rising = shift_df.head(10).reset_index(drop=True)
    top_falling = shift_df.tail(10).sort_values("delta_per_10k", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    # Left: tagging volume per year
    ty_x = tag_yearly.index.to_numpy()
    ty_v = tag_yearly.to_numpy() / 1000.0
    axes[0].bar(ty_x, ty_v, color="#72b7b2", edgecolor="#2a6f6b", linewidth=0.5)
    axes[0].set_title("Tag Applications per Year (2005–2015)", fontweight="bold")
    axes[0].set_xlabel("Tag year (UTC)")
    axes[0].set_ylabel("Tag applications (thousands)")
    axes[0].set_xticks(ty_x)
    axes[0].tick_params(axis="x", rotation=45, labelsize=8.5)

    # Right: top rising & falling tags (delta per 10,000 tags, count >= 500)
    comb = pd.concat([top_falling.head(8), top_rising.head(8)], ignore_index=True).sort_values("delta_per_10k")
    bar_colors = ["#e45756" if d < 0 else "#54a24b" for d in comb["delta_per_10k"]]
    axes[1].barh(comb["tag"], comb["delta_per_10k"], color=bar_colors, alpha=0.9)
    axes[1].axvline(0, color="#222222", linewidth=1.0)
    axes[1].set_title("Rising vs. Falling Tags (2011–14 vs. 2006–09)\n(tags with >= 500 uses; delta per 10k tags)", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Change in rate per 10,000 tags")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_tagging_trends_rising_falling.png", dpi=140)
    plt.close(fig)

    stats = {
        "descriptive_only": True,
        "dataset": "ml-20m (processed)",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "overview": {
            "n_ratings": n_ratings,
            "n_users": n_users,
            "n_catalog_movies": n_catalog_movies,
            "n_rated_movies": n_rated_movies,
            "n_unrated_movies": n_catalog_movies - n_rated_movies,
            "n_tags": int(len(tags)),
            "n_unique_tags": int(tags["tag"].nunique()),
            "global_mean": round(global_mean, 4),
            "global_std": round(global_std, 4),
            "global_median": global_median,
            "denom_catalog": denom_catalog,
            "density_catalog_pct": round(100.0 * density_catalog, 4),
            "sparsity_catalog_pct": round(100.0 * (1.0 - density_catalog), 4),
            "denom_rated": denom_rated,
            "density_rated_pct": round(100.0 * density_rated, 4),
            "sparsity_rated_pct": round(100.0 * (1.0 - density_rated), 4),
            "user_min": int(u_counts.min()),
            "user_median": int(np.median(u_counts)),
            "user_mean": round(float(u_counts.mean()), 2),
            "user_p90": round(float(np.percentile(u_counts, 90)), 1),
            "user_max": int(u_counts.max()),
            "movie_rated_min": int(m_counts_rated.min()),
            "movie_rated_median": int(np.median(m_counts_rated)),
            "movie_rated_mean": round(float(m_counts_rated.mean()), 2),
            "movie_rated_p90": round(float(np.percentile(m_counts_rated, 90)), 1),
            "movie_rated_max": int(m_counts_rated.max()),
            "movies_with_1_rating": int((m_counts_rated == 1).sum()),
            "movies_lt_10_ratings": int((m_counts_rated < 10).sum()),
            "top_1pct_movies_share_pct": _share_at(m_x, m_cum, 1),
            "top_5pct_movies_share_pct": _share_at(m_x, m_cum, 5),
            "top_10pct_movies_share_pct": _share_at(m_x, m_cum, 10),
            "top_20pct_movies_share_pct": _share_at(m_x, m_cum, 20),
            "top_10pct_users_share_pct": _share_at(u_x, u_cum, 10),
            "top_20pct_users_share_pct": _share_at(u_x, u_cum, 20),
            "prior_m_for_genre_shrinkage": prior_m,
        },
        "rating_distribution": {f"{v:.1f}": {"count": int(c), "pct": round(100.0 * int(c) / n_ratings, 3)} for v, c in zip(r_vals, r_cnts)},
        "yearly_ratings": [
            {"year": int(y), "count": int(c), "mean": round(m, 4), "half_star_pct": round(h, 2)}
            for y, c, m, h in zip(years_u, y_cnt, y_mean, y_half)
        ],
        "genre_shrunk_means": genre_df.to_dict(orient="records"),
        "genre_by_rating_year": {"years": ry_years, "means": genre_by_rating_year, "shares_pct": genre_share_by_rating_year},
        "genre_by_release_decade": {"decades": dec_labels, "rating_counts": decade_rating_counts, "means": genre_by_decade},
        "tag_yearly_counts": {str(int(k)): int(v) for k, v in tag_yearly.items()},
        "top_rising_tags": top_rising.to_dict(orient="records"),
        "top_falling_tags": top_falling.to_dict(orient="records"),
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Done in {stats['elapsed_seconds']}s — 9 figures written to {FIG_DIR}/ and stats to {STATS_OUT}")


if __name__ == "__main__":
    main()
