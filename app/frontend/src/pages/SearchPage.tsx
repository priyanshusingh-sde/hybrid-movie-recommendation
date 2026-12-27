import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { api, ApiError } from "../api/client";
import { ALL_GENRES, type MovieCard, type PaginatedResponse } from "../api/types";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { TitleCard } from "../components/TitleCard";

export function SearchPage() {
  const [query, setQuery] = useState("");
  const [genre, setGenre] = useState("");
  const [minYear, setMinYear] = useState("");
  const [maxYear, setMaxYear] = useState("");
  const [sort, setSort] = useState("popularity");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<PaginatedResponse<MovieCard> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const runSearch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.searchMovies({
        q: query.trim() || undefined,
        genre: genre || undefined,
        min_year: minYear ? Number(minYear) : undefined,
        max_year: maxYear ? Number(maxYear) : undefined,
        sort,
        page,
        page_size: 18,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Search failed. Please retry.");
    } finally {
      setLoading(false);
    }
  }, [query, genre, minYear, maxYear, sort, page]);

  useEffect(() => {
    const id = window.setTimeout(() => void runSearch(), 220);
    return () => window.clearTimeout(id);
  }, [runSearch]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Search Movies</h1>
        <p className="mt-1 text-sm text-slate-400">Browse the full catalog with genre, year, and sort filters.</p>
      </div>

      <div className="grid gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="relative sm:col-span-2">
          <label htmlFor="movie-search-input" className="sr-only">Search movie title</label>
          <Search className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-slate-400" aria-hidden="true" />
          <input
            id="movie-search-input"
            type="search"
            value={query}
            onChange={(e) => { setQuery(e.target.value); setPage(1); }}
            placeholder="Search by title…"
            className="w-full rounded-xl border border-slate-700 bg-slate-950 py-2.5 pr-3 pl-9 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div>
          <label htmlFor="search-genre" className="sr-only">Genre</label>
          <select
            id="search-genre"
            value={genre}
            onChange={(e) => { setGenre(e.target.value); setPage(1); }}
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            <option value="">All genres</option>
            {ALL_GENRES.map((g) => (
              <option key={g} value={g}>{g}</option>
            ))}
          </select>
        </div>

        <div className="flex gap-2">
          <input
            type="number"
            aria-label="Minimum release year"
            placeholder="From yr"
            min={1880}
            max={2100}
            value={minYear}
            onChange={(e) => { setMinYear(e.target.value); setPage(1); }}
            className="w-1/2 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <input
            type="number"
            aria-label="Maximum release year"
            placeholder="To yr"
            min={1880}
            max={2100}
            value={maxYear}
            onChange={(e) => { setMaxYear(e.target.value); setPage(1); }}
            className="w-1/2 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div>
          <label htmlFor="search-sort" className="sr-only">Sort order</label>
          <select
            id="search-sort"
            value={sort}
            onChange={(e) => { setSort(e.target.value); setPage(1); }}
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
          >
            <option value="popularity">Most popular</option>
            <option value="rating">Highest rated</option>
            <option value="year_desc">Newest first</option>
            <option value="title">Title A–Z</option>
          </select>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={runSearch} />}

      {loading ? (
        <CardGridSkeleton count={12} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState title="No movies found" description="Try broadening your search title, genre, or year range." />
      ) : (
        <>
          <p className="text-xs text-slate-400">
            Showing {data.items.length} of {data.total.toLocaleString()} movies (page {data.page} / {data.total_pages})
          </p>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
            {data.items.map((mv) => (
              <Link key={mv.movie_id} to={`/movies/${mv.movie_id}`} className="group block focus-visible:rounded-xl">
                <div className="transition group-hover:-translate-y-0.5">
                  <TitleCard
                    movieId={mv.movie_id}
                    title={mv.title}
                    year={mv.year}
                    genres={mv.genres}
                    badge={`★ ${mv.shrunk_mean.toFixed(1)}`}
                    compact
                  />
                </div>
                <p className="mt-2 truncate text-xs font-semibold text-slate-100 group-hover:text-indigo-300">{mv.title}</p>
              </Link>
            ))}
          </div>

          {data.total_pages > 1 && (
            <div className="flex items-center justify-center gap-3 pt-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
              >
                <ChevronLeft className="h-4 w-4" /> Prev
              </button>
              <span className="text-xs tabular-nums text-slate-400">
                {data.page} / {data.total_pages}
              </span>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
              >
                Next <ChevronRight className="h-4 w-4" />
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
