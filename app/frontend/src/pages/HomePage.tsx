import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bookmark,
  CheckCheck,
  EyeOff,
  HelpCircle,
  RefreshCw,
  Shuffle,
  SlidersHorizontal,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import {
  ALL_GENRES,
  type FeedbackAction,
  type MoodPresetOut,
  type RecommendationOut,
  type RecommendationsResponse,
  type SurpriseMeResponse,
} from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { TitleCard } from "../components/TitleCard";
import { WhyThisMovieModal } from "../components/WhyThisMovieModal";
import { useAuth } from "../context/AuthContext";

function RecommendationRow({
  title,
  subtitle,
  items,
  feedbackV2Enabled,
  onWhy,
  onRate,
  onFeedback,
  onWatchlist,
  watchlistSet,
}: {
  title: string;
  subtitle: string;
  items: RecommendationOut[];
  feedbackV2Enabled: boolean;
  onWhy: (item: RecommendationOut) => void;
  onRate: (movieId: number, rating: number) => void;
  onFeedback: (movieId: number, action: FeedbackAction) => void;
  onWatchlist: (movieId: number) => void;
  watchlistSet: Set<number>;
}) {
  if (items.length === 0) return null;

  return (
    <section aria-label={title} className="space-y-3">
      <div>
        <h2 className="text-xl font-bold text-white">{title}</h2>
        <p className="text-xs text-slate-400">{subtitle}</p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {items.map((item) => {
          const saved = watchlistSet.has(item.movie_id);
          return (
            <article
              key={`${title}-${item.movie_id}`}
              className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/60 p-3 transition hover:border-indigo-500/40"
            >
              <Link to={`/movies/${item.movie_id}`} className="block focus-visible:rounded-xl">
                <TitleCard movieId={item.movie_id} title={item.title} year={item.year} genres={item.genres} badge={`#${item.rank}`} />
              </Link>

              <div className="mt-3 flex flex-1 flex-col gap-2">
                <div>
                  <Link
                    to={`/movies/${item.movie_id}`}
                    className="line-clamp-1 text-sm font-semibold text-white hover:text-indigo-300"
                  >
                    {item.title}
                  </Link>
                  <p className="mt-0.5 text-xs text-slate-400">
                    {item.year ?? "—"} · {item.genres.slice(0, 2).join(", ") || "Film"}
                  </p>
                </div>

                {item.reasons[0] && (
                  <p className="line-clamp-2 rounded-lg bg-slate-950/70 px-2.5 py-1.5 text-[11px] text-slate-300">
                    {item.reasons[0].text}
                  </p>
                )}

                <button
                  type="button"
                  onClick={() => onWhy(item)}
                  className="inline-flex w-fit items-center gap-1 rounded-lg bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-300 transition hover:bg-indigo-500/25"
                >
                  <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  Why this movie
                </button>

                <div className="mt-auto space-y-2 border-t border-slate-800/80 pt-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-400">Rate:</span>
                    <HalfStarRating value={null} onChange={(r) => onRate(item.movie_id, r)} movieTitle={item.title} size="sm" />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-1">
                    <div className="flex flex-wrap items-center gap-1">
                      <button
                        type="button"
                        onClick={() => onFeedback(item.movie_id, "thumbs_up")}
                        aria-label={`Thumbs up ${item.title}`}
                        className="rounded-lg p-1.5 text-slate-400 transition hover:bg-emerald-500/15 hover:text-emerald-300"
                      >
                        <ThumbsUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onFeedback(item.movie_id, "thumbs_down")}
                        aria-label={`Thumbs down ${item.title}`}
                        className="rounded-lg p-1.5 text-slate-400 transition hover:bg-rose-500/15 hover:text-rose-300"
                      >
                        <ThumbsDown className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onFeedback(item.movie_id, "hide")}
                        aria-label={`Hide ${item.title}`}
                        className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
                      >
                        <EyeOff className="h-3.5 w-3.5" />
                        Hide
                      </button>
                    </div>
                    <button
                      type="button"
                      onClick={() => onWatchlist(item.movie_id)}
                      aria-label={saved ? `Remove ${item.title} from watchlist` : `Save ${item.title} to watchlist`}
                      aria-pressed={saved}
                      className={`rounded-lg p-1.5 transition ${
                        saved ? "bg-amber-500/20 text-amber-300" : "text-slate-400 hover:bg-slate-800 hover:text-white"
                      }`}
                    >
                      <Bookmark className={`h-3.5 w-3.5 ${saved ? "fill-amber-300" : ""}`} />
                    </button>
                  </div>

                  {feedbackV2Enabled && (
                    <div className="flex gap-1.5 pt-0.5">
                      <button
                        type="button"
                        onClick={() => onFeedback(item.movie_id, "not_interested")}
                        aria-label={`Not interested in ${item.title}`}
                        className="flex-1 rounded-lg border border-slate-700/80 bg-slate-950/60 px-2 py-1 text-[10px] font-medium text-slate-300 hover:bg-rose-950/50 hover:text-rose-200"
                      >
                        Not interested
                      </button>
                      <button
                        type="button"
                        onClick={() => onFeedback(item.movie_id, "seen_it")}
                        aria-label={`Seen ${item.title}`}
                        className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg border border-slate-700/80 bg-slate-950/60 px-2 py-1 text-[10px] font-medium text-slate-300 hover:bg-sky-950/50 hover:text-sky-200"
                      >
                        <CheckCheck className="h-3 w-3" aria-hidden="true" />
                        Seen it
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

export function HomePage() {
  const { ratingsVersion, skippedGenres, bumpRatingsVersion, refreshUser, isFeatureEnabled } = useAuth();
  const sliderEnabled = isFeatureEnabled("discovery_slider");
  const moodEnabled = isFeatureEnabled("mood_filters");
  const feedbackV2Enabled = isFeatureEnabled("feedback_v2");
  const surpriseEnabled = isFeatureEnabled("surprise_me");

  const [genreFilter, setGenreFilter] = useState<string>(skippedGenres[0] ?? "");
  const [moodFilter, setMoodFilter] = useState<string>("");
  const [minYear, setMinYear] = useState<string>("");
  const [maxYear, setMaxYear] = useState<string>("");
  const [mmrLambda, setMmrLambda] = useState<number>(1.0);
  const [moods, setMoods] = useState<MoodPresetOut[]>([]);
  const [surprise, setSurprise] = useState<SurpriseMeResponse | null>(null);
  const [surpriseLoading, setSurpriseLoading] = useState(false);

  const [primaryRecs, setPrimaryRecs] = useState<RecommendationsResponse | null>(null);
  const [diverseRecs, setDiverseRecs] = useState<RecommendationOut[]>([]);
  const [watchlistSet, setWatchlistSet] = useState<Set<number>>(new Set());
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [whyItem, setWhyItem] = useState<RecommendationOut | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((t) => (t === msg ? null : t)), 2800);
  };

  useEffect(() => {
    if (!moodEnabled) return;
    void api.moods().then(setMoods).catch(() => setMoods([]));
  }, [moodEnabled]);

  const fetchAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const genresParam = genreFilter || undefined;
      const moodParam = moodEnabled && moodFilter ? moodFilter : undefined;
      const yMin = minYear ? Number(minYear) : undefined;
      const yMax = maxYear ? Number(maxYear) : undefined;
      const lam = sliderEnabled && mmrLambda < 1.0 ? mmrLambda : undefined;

      const [main, div, wl] = await Promise.all([
        api.recommendations({ n: 8, genres: genresParam, mood: moodParam, min_year: yMin, max_year: yMax, diversity_lambda: lam }),
        api.recommendations({ n: 4, genres: genresParam, mood: moodParam, min_year: yMin, max_year: yMax, diversity_lambda: 0.75 }),
        api.listWatchlist(1, 100),
      ]);
      setPrimaryRecs(main);
      setDiverseRecs(div.items);
      setWatchlistSet(new Set(wl.items.map((w) => w.movie_id)));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load recommendations.");
    } finally {
      setLoading(false);
    }
  }, [genreFilter, moodFilter, moodEnabled, minYear, maxYear, sliderEnabled, mmrLambda]);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll, ratingsVersion]);

  const handleRate = async (movieId: number, rating: number) => {
    try {
      await api.rateMovie(movieId, rating);
      showToast(`Rated ${rating.toFixed(1)}★ — refreshing recommendations…`);
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not save rating.");
    }
  };

  const handleFeedback = async (movieId: number, action: FeedbackAction) => {
    try {
      await api.sendFeedback(movieId, action);
      if (action === "hide" || action === "not_interested" || action === "seen_it") {
        showToast(
          action === "seen_it"
            ? "Marked as seen — removed from next list."
            : action === "not_interested"
            ? "Not interested saved — removed from next list."
            : "Hidden from future recommendations."
        );
        bumpRatingsVersion();
      } else {
        showToast(action === "thumbs_up" ? "Feedback saved: thumbs up." : "Feedback saved: thumbs down.");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not send feedback.");
    }
  };

  const handleWatchlist = async (movieId: number) => {
    try {
      if (watchlistSet.has(movieId)) {
        await api.removeFromWatchlist(movieId);
        setWatchlistSet((prev) => {
          const next = new Set(prev);
          next.delete(movieId);
          return next;
        });
        showToast("Removed from watchlist.");
      } else {
        await api.addToWatchlist(movieId);
        setWatchlistSet((prev) => new Set(prev).add(movieId));
        showToast("Added to watchlist.");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update watchlist.");
    }
  };

  const handleSurprise = async () => {
    setSurpriseLoading(true);
    try {
      const res = await api.surpriseMe(genreFilter || undefined);
      setSurprise(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not fetch a surprise pick.");
    } finally {
      setSurpriseLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-indigo-950/35 to-slate-950 p-6 sm:flex-row sm:items-end">
        <div>
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-400">
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            {primaryRecs?.fallback_used ? "Popular Starter Picks" : "Personalized For You"}
          </span>
          <h1 className="mt-1 text-2xl font-bold text-white sm:text-3xl">Your movie recommendations</h1>
          {primaryRecs && (
            <p className="mt-1 text-xs text-slate-400">
              {primaryRecs.fallback_used
                ? "No ratings yet — showing popular movies by genre. Rate 10 movies to unlock full LambdaRank personalization."
                : `Ranked live in ${primaryRecs.latency_ms.toFixed(0)} ms · Excluded ${primaryRecs.excluded_rated_count} rated & ${primaryRecs.excluded_hidden_count} hidden · Bundle v${primaryRecs.bundle_version}`}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {surpriseEnabled && (
            <button
              type="button"
              onClick={handleSurprise}
              disabled={surpriseLoading}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500/20 px-3.5 py-2 text-xs font-semibold text-amber-200 ring-1 ring-amber-500/40 transition hover:bg-amber-500/30 disabled:opacity-50"
            >
              <Shuffle className="h-3.5 w-3.5" aria-hidden="true" />
              {surpriseLoading ? "Picking…" : "Surprise me"}
            </button>
          )}
          <button
            type="button"
            onClick={() => void fetchAll()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Refresh
          </button>
        </div>
      </div>

      {/* Filters & Discovery Slider */}
      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-300">
            <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
            <label htmlFor="home-genre-filter" className="sr-only">Filter by genre</label>
            <select
              id="home-genre-filter"
              value={genreFilter}
              onChange={(e) => setGenreFilter(e.target.value)}
              className="bg-transparent text-xs font-medium text-white focus:outline-none"
            >
              <option value="" className="bg-slate-900">All genres</option>
              {ALL_GENRES.map((g) => (
                <option key={g} value={g} className="bg-slate-900">{g}</option>
              ))}
            </select>
          </div>

          {moodEnabled && (
            <>
              <input
                type="number"
                aria-label="Min release year"
                placeholder="From year"
                min={1880}
                max={2100}
                value={minYear}
                onChange={(e) => setMinYear(e.target.value)}
                className="w-24 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder-slate-500"
              />
              <input
                type="number"
                aria-label="Max release year"
                placeholder="To year"
                min={1880}
                max={2100}
                value={maxYear}
                onChange={(e) => setMaxYear(e.target.value)}
                className="w-24 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder-slate-500"
              />
            </>
          )}

          {sliderEnabled && (
            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs">
              <label htmlFor="mmr-slider" className="font-medium text-slate-300">
                Discovery (MMR λ={mmrLambda.toFixed(2)})
              </label>
              <input
                id="mmr-slider"
                type="range"
                min={0.3}
                max={1.0}
                step={0.05}
                value={mmrLambda}
                onChange={(e) => setMmrLambda(Number(e.target.value))}
                className="w-28 accent-indigo-500"
              />
              <StatusBadge status="evaluated" />
            </div>
          )}
        </div>

        {moodEnabled && moods.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-medium text-slate-400">Mood:</span>
            <button
              type="button"
              onClick={() => setMoodFilter("")}
              aria-pressed={moodFilter === ""}
              className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                moodFilter === "" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              Any
            </button>
            {moods.map((m) => (
              <button
                key={m.key}
                type="button"
                aria-pressed={moodFilter === m.key}
                onClick={() => setMoodFilter(m.key)}
                className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                  moodFilter === m.key ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {m.label}
              </button>
            ))}
            <StatusBadge status="demo-only" />
          </div>
        )}
      </section>

      {/* Surprise Me Spotlight */}
      {surprise && (
        <section
          aria-label="Surprise me long-tail pick"
          className="flex flex-col gap-4 rounded-2xl border border-amber-500/40 bg-amber-950/20 p-5 sm:flex-row sm:items-center"
        >
          <div className="w-24 shrink-0">
            <TitleCard
              movieId={surprise.item.movie_id}
              title={surprise.item.title}
              year={surprise.item.year}
              genres={surprise.item.genres}
              badge="Long-Tail"
              compact
            />
          </div>
          <div className="flex-1 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wide text-amber-300">Surprise Me Pick</span>
              <StatusBadge status="demo-only" />
              <span className="text-[11px] text-slate-400">
                Popularity percentile: {surprise.popularity_percentile.toFixed(0)}% (≤ {Math.round(surprise.long_tail_threshold_pop)} ratings)
              </span>
            </div>
            <Link to={`/movies/${surprise.item.movie_id}`} className="block text-xl font-bold text-white hover:text-amber-300">
              {surprise.item.title} {surprise.item.year ? `(${surprise.item.year})` : ""}
            </Link>
            <p className="text-xs text-slate-300">
              {surprise.item.reasons.map((r) => r.text).join(" · ")}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setWhyItem(surprise.item)}
            className="rounded-xl bg-amber-500/20 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/30"
          >
            Why this movie
          </button>
        </section>
      )}

      {toast && (
        <div role="status" aria-live="polite" className="rounded-xl border border-emerald-500/30 bg-emerald-950/50 px-4 py-2.5 text-xs font-medium text-emerald-200">
          {toast}
        </div>
      )}

      {error && <ErrorBanner message={error} onRetry={fetchAll} />}

      {loading ? (
        <CardGridSkeleton count={8} />
      ) : !primaryRecs || primaryRecs.items.length === 0 ? (
        <EmptyState
          title="No recommendations matched those filters"
          description="Try clearing the genre, mood, or year filters, or rating a few starter movies."
          action={
            <Link to="/onboarding" className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
              Go to onboarding
            </Link>
          }
        />
      ) : (
        <div className="space-y-10">
          <RecommendationRow
            title={primaryRecs.fallback_used ? "Popular Picks" : "Top Picks For You"}
            subtitle="Two-stage hybrid: CF + content + graph candidates ranked by LightGBM LambdaRank."
            items={primaryRecs.items}
            feedbackV2Enabled={feedbackV2Enabled}
            onWhy={setWhyItem}
            onRate={handleRate}
            onFeedback={handleFeedback}
            onWatchlist={handleWatchlist}
            watchlistSet={watchlistSet}
          />
          {!primaryRecs.fallback_used && (
            <RecommendationRow
              title="More Diverse Picks (MMR λ=0.75)"
              subtitle="Re-ranked with Maximal Marginal Relevance to broaden genre variety."
              items={diverseRecs}
              feedbackV2Enabled={feedbackV2Enabled}
              onWhy={setWhyItem}
              onRate={handleRate}
              onFeedback={handleFeedback}
              onWatchlist={handleWatchlist}
              watchlistSet={watchlistSet}
            />
          )}
        </div>
      )}

      <WhyThisMovieModal movie={whyItem} onClose={() => setWhyItem(null)} />
    </div>
  );
}
