import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Bookmark, ChevronLeft, ChevronRight, Search, Sparkles, Undo2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import { ALL_GENRES, type MovieCard, type PaginatedResponse, type SemanticSearchResponse } from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { TitleCard } from "../components/TitleCard";
import { useAuth } from "../context/AuthContext";

interface ToastState {
  msg: string;
  undo?: () => Promise<void>;
}

export function SearchPage() {
  const { user, isFeatureEnabled, refreshUser, bumpRatingsVersion } = useAuth();
  const nlEnabled = isFeatureEnabled("nl_search");
  const [mode, setMode] = useState<"title" | "semantic">("title");
  const [watchlistSet, setWatchlistSet] = useState<Set<number>>(new Set());
  const [userRatings, setUserRatings] = useState<Record<number, number>>({});
  const [toast, setToast] = useState<ToastState | null>(null);

  const showToast = (msg: string, undo?: () => Promise<void>) => {
    setToast({ msg, undo });
    window.setTimeout(() => setToast((t) => (t?.msg === msg ? null : t)), 6000);
  };

  useEffect(() => {
    if (!user) return;
    void api
      .listWatchlist(1, 100)
      .then((res) => setWatchlistSet(new Set(res.items.map((w) => w.movie_id))))
      .catch(() => {});
  }, [user]);

  const handleWatchlist = async (movieId: number, title: string) => {
    if (!user) return;
    try {
      if (watchlistSet.has(movieId)) {
        await api.removeFromWatchlist(movieId);
        setWatchlistSet((prev) => {
          const next = new Set(prev);
          next.delete(movieId);
          return next;
        });
        showToast(`Removed "${title}" from watchlist.`, async () => {
          await api.addToWatchlist(movieId);
          setWatchlistSet((prev) => new Set(prev).add(movieId));
        });
      } else {
        await api.addToWatchlist(movieId);
        setWatchlistSet((prev) => new Set(prev).add(movieId));
        showToast(`Saved "${title}" to watchlist.`, async () => {
          await api.removeFromWatchlist(movieId);
          setWatchlistSet((prev) => {
            const next = new Set(prev);
            next.delete(movieId);
            return next;
          });
        });
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update watchlist.");
    }
  };

  const handleRate = async (movieId: number, title: string, rating: number) => {
    if (!user) return;
    const prev = userRatings[movieId] ?? null;
    try {
      await api.rateMovie(movieId, rating);
      setUserRatings((cur) => ({ ...cur, [movieId]: rating }));
      await refreshUser();
      bumpRatingsVersion();
      showToast(`Rated "${title}" ${rating.toFixed(1)}★.`, async () => {
        if (prev !== null) {
          await api.rateMovie(movieId, prev);
          setUserRatings((cur) => ({ ...cur, [movieId]: prev }));
        } else {
          await api.deleteRating(movieId);
          setUserRatings((cur) => {
            const next = { ...cur };
            delete next[movieId];
            return next;
          });
        }
        await refreshUser();
        bumpRatingsVersion();
      });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save rating.");
    }
  };

  // Title search state
  const [query, setQuery] = useState("");
  const [genre, setGenre] = useState("");
  const [minYear, setMinYear] = useState("");
  const [maxYear, setMaxYear] = useState("");
  const [sort, setSort] = useState("popularity");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<PaginatedResponse<MovieCard> | null>(null);
  const [suggestions, setSuggestions] = useState<MovieCard[]>([]);
  const [showSuggest, setShowSuggest] = useState(false);

  // Natural-language search state
  const [nlQuery, setNlQuery] = useState("");
  const [nlRes, setNlRes] = useState<SemanticSearchResponse | null>(null);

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
    if (mode !== "title") return;
    const id = window.setTimeout(() => void runSearch(), 220);
    return () => window.clearTimeout(id);
  }, [mode, runSearch]);

  useEffect(() => {
    const q = query.trim();
    if (mode !== "title" || q.length < 2) {
      setSuggestions([]);
      return;
    }
    const id = window.setTimeout(() => {
      void api
        .suggestMovies(q, 6)
        .then(setSuggestions)
        .catch(() => setSuggestions([]));
    }, 120);
    return () => window.clearTimeout(id);
  }, [query, mode]);

  const runSemantic = async (e: FormEvent) => {
    e.preventDefault();
    if (nlQuery.trim().length < 2) return;
    setLoading(true);
    setError(null);
    try {
      setNlRes(await api.semanticSearch(nlQuery.trim(), 12));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Semantic search failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Search Movies</h1>
          <p className="mt-1 text-sm text-slate-400">
            Browse the full catalog by title, genre &amp; year — or describe a vibe in natural language.
          </p>
        </div>

        {nlEnabled && (
          <div role="tablist" aria-label="Search mode" className="inline-flex rounded-xl bg-slate-900 p-1 ring-1 ring-slate-800">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "title"}
              onClick={() => { setMode("title"); setError(null); }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "title" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Title &amp; Filters
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "semantic"}
              onClick={() => { setMode("semantic"); setError(null); setLoading(false); }}
              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "semantic" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              Describe a Vibe
            </button>
          </div>
        )}
      </div>

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed right-4 bottom-4 z-50 flex items-center gap-3 rounded-xl border border-indigo-500/40 bg-slate-900 px-4 py-2.5 text-xs font-medium text-white shadow-2xl"
        >
          <span>{toast.msg}</span>
          {toast.undo && (
            <button
              type="button"
              onClick={() => {
                const fn = toast.undo;
                setToast(null);
                if (fn) void fn();
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-500/20 px-2 py-1 text-indigo-300 hover:bg-indigo-500/35"
            >
              <Undo2 className="h-3.5 w-3.5" aria-hidden="true" /> Undo
            </button>
          )}
        </div>
      )}

      {mode === "semantic" && nlEnabled ? (
        <div className="space-y-5">
          <form onSubmit={runSemantic} className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-indigo-300">Natural-language plot search</span>
              <StatusBadge status="demo-only" />
            </div>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                aria-label="Describe a movie in natural language"
                value={nlQuery}
                onChange={(e) => setNlQuery(e.target.value)}
                placeholder='e.g. "slow-burn space mystery"'
                className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={loading || nlQuery.trim().length < 2}
                className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                Search vibes
              </button>
            </div>
          </form>

          {error && <ErrorBanner message={error} />}

          {loading ? (
            <CardGridSkeleton count={6} />
          ) : !nlRes ? (
            <EmptyState
              title="Describe any mood, theme, or plot"
              description='Try "slow-burn space mystery", "heist in Paris", or "heartwarming animated adventure".'
            />
          ) : nlRes.items.length === 0 ? (
            <EmptyState title="No semantic matches found" description="Try different keywords or phrases." />
          ) : (
            <div className="space-y-3">
              <p className="text-xs text-slate-400">
                Encoder: <strong className="text-slate-200">{nlRes.encoder_used}</strong> · {nlRes.items.length} matches
              </p>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                {nlRes.items.map(({ movie, score }) => {
                  const saved = watchlistSet.has(movie.movie_id);
                  return (
                    <article key={movie.movie_id} className="group flex flex-col">
                      <Link to={`/movies/${movie.movie_id}`} className="block focus-visible:rounded-xl">
                        <TitleCard
                          movieId={movie.movie_id}
                          title={movie.title}
                          year={movie.year}
                          genres={movie.genres}
                          badge={score.toFixed(2)}
                          compact
                        />
                        <p className="mt-2 truncate text-xs font-semibold text-slate-100 group-hover:text-indigo-300">
                          {movie.title}
                        </p>
                      </Link>
                      {user && (
                        <div className="mt-1.5 flex items-center justify-between gap-1">
                          <HalfStarRating
                            value={userRatings[movie.movie_id] ?? null}
                            onChange={(r) => void handleRate(movie.movie_id, movie.title, r)}
                            movieTitle={movie.title}
                            size="sm"
                          />
                          <button
                            type="button"
                            onClick={() => void handleWatchlist(movie.movie_id, movie.title)}
                            aria-label={saved ? `Remove ${movie.title} from watchlist` : `Save ${movie.title} to watchlist`}
                            aria-pressed={saved}
                            className={`rounded-lg p-1 transition ${
                              saved ? "bg-amber-500/20 text-amber-300" : "text-slate-400 hover:bg-slate-800 hover:text-white"
                            }`}
                          >
                            <Bookmark className={`h-3.5 w-3.5 ${saved ? "fill-amber-300" : ""}`} />
                          </button>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      ) : (
        <>
          <div className="grid gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 sm:grid-cols-2 lg:grid-cols-5">
            <div className="relative sm:col-span-2">
              <label htmlFor="movie-search-input" className="sr-only">Search movie title</label>
              <Search className="pointer-events-none absolute top-3 left-3 h-4 w-4 text-slate-400" aria-hidden="true" />
              <input
                id="movie-search-input"
                type="search"
                autoComplete="off"
                value={query}
                onFocus={() => setShowSuggest(true)}
                onBlur={() => window.setTimeout(() => setShowSuggest(false), 180)}
                onChange={(e) => { setQuery(e.target.value); setPage(1); setShowSuggest(true); }}
                placeholder="Search by title…"
                className="w-full rounded-xl border border-slate-700 bg-slate-950 py-2.5 pr-3 pl-9 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
              {showSuggest && suggestions.length > 0 && (
                <ul
                  role="listbox"
                  aria-label="Search suggestions"
                  className="absolute z-30 mt-1 w-full overflow-hidden rounded-xl border border-slate-700 bg-slate-900 shadow-xl"
                >
                  {suggestions.map((s) => (
                    <li key={s.movie_id}>
                      <Link
                        to={`/movies/${s.movie_id}`}
                        className="flex items-center justify-between gap-2 px-3 py-2 text-xs text-slate-100 hover:bg-indigo-600/25"
                      >
                        <span className="truncate font-medium">{s.title}</span>
                        <span className="shrink-0 text-slate-400">{s.year ?? "—"}</span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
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
                {data.items.map((mv) => {
                  const saved = watchlistSet.has(mv.movie_id);
                  return (
                    <article key={mv.movie_id} className="group flex flex-col">
                      <Link to={`/movies/${mv.movie_id}`} className="block focus-visible:rounded-xl">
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
                      {user && (
                        <div className="mt-1.5 flex items-center justify-between gap-1">
                          <HalfStarRating
                            value={userRatings[mv.movie_id] ?? null}
                            onChange={(r) => void handleRate(mv.movie_id, mv.title, r)}
                            movieTitle={mv.title}
                            size="sm"
                          />
                          <button
                            type="button"
                            onClick={() => void handleWatchlist(mv.movie_id, mv.title)}
                            aria-label={saved ? `Remove ${mv.title} from watchlist` : `Save ${mv.title} to watchlist`}
                            aria-pressed={saved}
                            className={`rounded-lg p-1 transition ${
                              saved ? "bg-amber-500/20 text-amber-300" : "text-slate-400 hover:bg-slate-800 hover:text-white"
                            }`}
                          >
                            <Bookmark className={`h-3.5 w-3.5 ${saved ? "fill-amber-300" : ""}`} />
                          </button>
                        </div>
                      )}
                    </article>
                  );
                })}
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
        </>
      )}
    </div>
  );
}
