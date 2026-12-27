import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, CheckCircle2, Sparkles } from "lucide-react";
import { api, ApiError } from "../api/client";
import { ALL_GENRES, type MovieCard } from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { TitleCard } from "../components/TitleCard";
import { useAuth } from "../context/AuthContext";

const MIN_RATINGS = 10;

export function OnboardingPage() {
  const [movies, setMovies] = useState<MovieCard[]>([]);
  const [ratings, setRatings] = useState<Record<number, number>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [skipMode, setSkipMode] = useState(false);
  const [chosenGenres, setChosenGenres] = useState<string[]>([]);
  const [savingId, setSavingId] = useState<number | null>(null);
  const { refreshUser, bumpRatingsVersion, setSkippedGenres } = useAuth();
  const navigate = useNavigate();

  const loadStarter = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [starter, existing] = await Promise.all([api.onboarding(16), api.listRatings(1, 50)]);
      setMovies(starter);
      const map: Record<number, number> = {};
      for (const r of existing.items) map[r.movie_id] = r.rating;
      setRatings(map);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load onboarding movies.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStarter();
  }, [loadStarter]);

  const handleRate = async (movieId: number, rating: number) => {
    setSavingId(movieId);
    setError(null);
    try {
      await api.rateMovie(movieId, rating);
      setRatings((prev) => ({ ...prev, [movieId]: rating }));
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to save rating.");
    } finally {
      setSavingId(null);
    }
  };

  const ratedCount = Object.keys(ratings).length;
  const pct = Math.min(100, Math.round((ratedCount / MIN_RATINGS) * 100));

  const finishOnboarding = async () => {
    await refreshUser();
    bumpRatingsVersion();
    navigate("/");
  };

  const finishSkip = () => {
    setSkippedGenres(chosenGenres);
    navigate("/");
  };

  const toggleGenre = (g: string) => {
    setChosenGenres((prev) => (prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]));
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 rounded-2xl border border-slate-800 bg-gradient-to-r from-indigo-950/60 via-slate-900 to-slate-900 p-6 sm:flex-row sm:items-center">
        <div>
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-400">
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            Personalize Your Feed
          </span>
          <h1 className="mt-1 text-2xl font-bold text-white">Rate at least 10 movies</h1>
          <p className="mt-1 text-sm text-slate-300">
            Use half-star precision (0.5–5.0). Our recommender folds your ratings in instantly with zero retraining.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => setSkipMode((s) => !s)}
            className="rounded-xl border border-slate-700 bg-slate-800/80 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-slate-700"
          >
            {skipMode ? "Back to rating" : "Skip & pick genres"}
          </button>
          <button
            type="button"
            onClick={finishOnboarding}
            disabled={ratedCount < MIN_RATINGS}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Get recommendations
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Progress bar */}
      {!skipMode && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between text-sm">
            <span className="font-medium text-slate-200">
              {ratedCount >= MIN_RATINGS ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-400">
                  <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                  Ready! {ratedCount} movies rated
                </span>
              ) : (
                `${ratedCount} / ${MIN_RATINGS} movies rated`
              )}
            </span>
            <span className="tabular-nums text-xs text-slate-400">{pct}%</span>
          </div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                ratedCount >= MIN_RATINGS ? "bg-emerald-500" : "bg-indigo-500"
              }`}
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      )}

      {error && <ErrorBanner message={error} onRetry={loadStarter} />}

      {skipMode ? (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <h2 className="text-lg font-semibold text-white">Pick genres to explore popular movies</h2>
          <p className="mt-1 text-sm text-slate-400">
            Without ratings, we start with top popular movies matching your chosen genres. You can rate anytime later.
          </p>
          <div className="mt-5 flex flex-wrap gap-2">
            {ALL_GENRES.map((g) => {
              const active = chosenGenres.includes(g);
              return (
                <button
                  key={g}
                  type="button"
                  aria-pressed={active}
                  onClick={() => toggleGenre(g)}
                  className={`rounded-full px-4 py-2 text-sm font-medium transition ${
                    active ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                  }`}
                >
                  {g}
                </button>
              );
            })}
          </div>
          <div className="mt-6">
            <button
              type="button"
              onClick={finishSkip}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500"
            >
              Continue to Home
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      ) : loading ? (
        <CardGridSkeleton count={12} />
      ) : movies.length === 0 ? (
        <EmptyState title="No starter movies available" description="Make sure the backend serving bundle is loaded." />
      ) : (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
          {movies.map((mv) => {
            const val = ratings[mv.movie_id] ?? null;
            return (
              <div
                key={mv.movie_id}
                className={`flex flex-col rounded-2xl border p-3 transition ${
                  val !== null ? "border-emerald-500/40 bg-slate-900/90" : "border-slate-800 bg-slate-900/50"
                }`}
              >
                <TitleCard
                  movieId={mv.movie_id}
                  title={mv.title}
                  year={mv.year}
                  genres={mv.genres}
                  badge={val !== null ? `★ ${val.toFixed(1)}` : undefined}
                />
                <div className="mt-3 flex flex-col gap-1.5">
                  <p className="truncate text-sm font-semibold text-white">{mv.title}</p>
                  <HalfStarRating
                    value={val}
                    onChange={(r) => handleRate(mv.movie_id, r)}
                    movieTitle={mv.title}
                    size="sm"
                    disabled={savingId === mv.movie_id}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
