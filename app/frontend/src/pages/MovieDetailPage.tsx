import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Bookmark, ExternalLink, EyeOff, Trash2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { MovieDetail, SimilarMovieItem } from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, ErrorBanner } from "../components/StateViews";
import { TitleCard } from "../components/TitleCard";
import { useAuth } from "../context/AuthContext";

export function MovieDetailPage() {
  const { movieId } = useParams();
  const numericId = Number(movieId);
  const { bumpRatingsVersion, refreshUser } = useAuth();

  const [detail, setDetail] = useState<MovieDetail | null>(null);
  const [similar, setSimilar] = useState<SimilarMovieItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!Number.isFinite(numericId) || numericId <= 0) {
      setError("Invalid movie ID.");
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [det, sim] = await Promise.all([
        api.movieDetail(numericId),
        api.similarMovies(numericId, 6),
      ]);
      setDetail(det);
      setSimilar(sim);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load movie details.");
    } finally {
      setLoading(false);
    }
  }, [numericId]);

  useEffect(() => {
    void load();
  }, [load]);

  const handleRate = async (rating: number) => {
    if (!detail) return;
    try {
      await api.rateMovie(detail.movie_id, rating);
      setDetail({ ...detail, user_rating: rating });
      setStatusMsg(`Saved ${rating.toFixed(1)}★ rating — recommendations updated.`);
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to save rating.");
    }
  };

  const handleDeleteRating = async () => {
    if (!detail) return;
    try {
      await api.deleteRating(detail.movie_id);
      setDetail({ ...detail, user_rating: null });
      setStatusMsg("Rating removed.");
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to remove rating.");
    }
  };

  const toggleWatchlist = async () => {
    if (!detail) return;
    try {
      if (detail.in_watchlist) {
        await api.removeFromWatchlist(detail.movie_id);
        setDetail({ ...detail, in_watchlist: false });
        setStatusMsg("Removed from watchlist.");
      } else {
        await api.addToWatchlist(detail.movie_id);
        setDetail({ ...detail, in_watchlist: true });
        setStatusMsg("Added to watchlist.");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update watchlist.");
    }
  };

  const toggleHide = async () => {
    if (!detail) return;
    const isHidden = detail.user_feedback.includes("hide");
    try {
      if (isHidden) {
        await api.deleteFeedback(detail.movie_id, "hide");
        setDetail({ ...detail, user_feedback: detail.user_feedback.filter((f) => f !== "hide") });
        setStatusMsg("Movie unhidden.");
      } else {
        await api.sendFeedback(detail.movie_id, "hide");
        setDetail({ ...detail, user_feedback: [...detail.user_feedback, "hide"] });
        setStatusMsg("Hidden from future recommendations.");
      }
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update feedback.");
    }
  };

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-64 animate-pulse rounded-2xl bg-slate-900" />
        <CardGridSkeleton count={6} />
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="space-y-4">
        <Link to="/" className="inline-flex items-center gap-1.5 text-sm text-indigo-400 hover:underline">
          <ArrowLeft className="h-4 w-4" /> Back to Home
        </Link>
        <ErrorBanner message={error ?? "Movie not found."} onRetry={load} />
      </div>
    );
  }

  const isHidden = detail.user_feedback.includes("hide");

  return (
    <div className="space-y-10">
      <Link to={-1 as unknown as string} className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-white">
        <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
        Back
      </Link>

      {statusMsg && (
        <div role="status" aria-live="polite" className="rounded-xl border border-emerald-500/30 bg-emerald-950/50 px-4 py-2 text-xs text-emerald-200">
          {statusMsg}
        </div>
      )}

      <div className="grid gap-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 md:grid-cols-[240px_1fr]">
        <TitleCard movieId={detail.movie_id} title={detail.title} year={detail.year} genres={detail.genres} />

        <div className="flex flex-col gap-5">
          <div>
            <div className="flex flex-wrap gap-1.5">
              {detail.genres.map((g) => (
                <span key={g} className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs font-medium text-slate-200">
                  {g}
                </span>
              ))}
            </div>
            <h1 className="mt-3 text-3xl font-bold tracking-tight text-white">
              {detail.title} {detail.year ? <span className="text-slate-400">({detail.year})</span> : null}
            </h1>
            <p className="mt-1.5 text-sm text-slate-400">
              {detail.train_pop.toLocaleString()} ratings · Shrunk mean{" "}
              <span className="font-semibold text-amber-300">{detail.shrunk_mean.toFixed(2)}</span> / 5.0
            </p>
          </div>

          {detail.overview_text ? (
            <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
              <p className="text-sm leading-relaxed text-slate-200">{detail.overview_text}</p>
              {detail.overview_source_url && (
                <p className="mt-2.5 text-[11px] text-slate-400">
                  Plot summary from{" "}
                  <a
                    href={detail.overview_source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-indigo-400 hover:underline"
                  >
                    Wikipedia <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>{" "}
                  ({detail.overview_license ?? "CC BY-SA 4.0"})
                </p>
              )}
            </div>
          ) : (
            <p className="text-xs italic text-slate-400">
              No Wikipedia plot summary collected for this movie yet (fallback metadata only; TMDb text is never used).
            </p>
          )}

          {detail.top_tags.length > 0 && (
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">Community tags (pre-cutoff)</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {detail.top_tags.map((t) => (
                  <span key={t} className="rounded-md bg-slate-800/80 px-2 py-0.5 text-xs text-slate-300">
                    #{t}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="mt-auto flex flex-wrap items-center gap-4 border-t border-slate-800 pt-4">
            <div className="flex items-center gap-2">
              <span className="text-xs font-medium text-slate-300">Your rating:</span>
              <HalfStarRating value={detail.user_rating} onChange={handleRate} movieTitle={detail.title} />
              {detail.user_rating !== null && (
                <button
                  type="button"
                  onClick={handleDeleteRating}
                  aria-label="Delete rating"
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-950/60 hover:text-rose-300"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
            </div>

            <button
              type="button"
              onClick={toggleWatchlist}
              aria-pressed={detail.in_watchlist}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                detail.in_watchlist
                  ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                  : "border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
              }`}
            >
              <Bookmark className={`h-3.5 w-3.5 ${detail.in_watchlist ? "fill-amber-300" : ""}`} />
              {detail.in_watchlist ? "In watchlist" : "Add to watchlist"}
            </button>

            <button
              type="button"
              onClick={toggleHide}
              aria-pressed={isHidden}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                isHidden
                  ? "bg-rose-500/20 text-rose-200 ring-1 ring-rose-500/40"
                  : "border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
              }`}
            >
              <EyeOff className="h-3.5 w-3.5" />
              {isHidden ? "Hidden (undo)" : "Hide from feed"}
            </button>
          </div>
        </div>
      </div>

      {/* Similar movies */}
      <section aria-label="Similar movies" className="space-y-4">
        <div>
          <h2 className="text-xl font-bold text-white">Similar movies</h2>
          {similar[0] && (
            <p className="text-xs text-slate-400">Ranked by content cosine similarity ({similar[0].method})</p>
          )}
        </div>
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          {similar.map((s) => (
            <Link key={s.movie.movie_id} to={`/movies/${s.movie.movie_id}`} className="group block focus-visible:rounded-xl">
              <TitleCard
                movieId={s.movie.movie_id}
                title={s.movie.title}
                year={s.movie.year}
                genres={s.movie.genres}
                badge={`${(s.similarity * 100).toFixed(0)}%`}
                compact
              />
              <p className="mt-2 truncate text-xs font-semibold text-slate-100 group-hover:text-indigo-300">
                {s.movie.title}
              </p>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
