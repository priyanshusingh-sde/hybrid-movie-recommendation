import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { PaginatedResponse, RatingResponse } from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { TitleCard } from "../components/TitleCard";
import { useAuth } from "../context/AuthContext";

export function RatingsPage() {
  const { bumpRatingsVersion, refreshUser } = useAuth();
  const [data, setData] = useState<PaginatedResponse<RatingResponse> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.listRatings(1, 50));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load your ratings.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleEdit = async (movieId: number, rating: number) => {
    try {
      const updated = await api.updateRating(movieId, rating);
      setData((prev) =>
        prev
          ? {
              ...prev,
              items: prev.items.map((it) => (it.movie_id === movieId ? updated : it)),
            }
          : prev
      );
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to update rating.");
    }
  };

  const handleDelete = async (movieId: number) => {
    try {
      await api.deleteRating(movieId);
      setData((prev) =>
        prev ? { ...prev, total: prev.total - 1, items: prev.items.filter((i) => i.movie_id !== movieId) } : prev
      );
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete rating.");
    }
  };

  const avg =
    data && data.items.length > 0
      ? data.items.reduce((acc, r) => acc + r.rating, 0) / data.items.length
      : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">My Ratings</h1>
          <p className="mt-1 text-sm text-slate-400">Edit or delete any rating — your recommendations refresh automatically.</p>
        </div>
        {data && (
          <div className="rounded-xl border border-slate-800 bg-slate-900 px-4 py-2 text-xs text-slate-300">
            <span className="font-semibold text-white">{data.total}</span> rated
            {avg !== null && (
              <>
                {" · "}mean <span className="font-semibold text-amber-300">{avg.toFixed(2)}★</span>
              </>
            )}
          </div>
        )}
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}

      {loading ? (
        <CardGridSkeleton count={6} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="You haven't rated any movies yet"
          description="Rate at least 10 starter movies to unlock full two-stage LambdaRank recommendations."
          action={
            <Link to="/onboarding" className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
              Start rating
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {data.items.map((item) => (
            <div key={item.movie_id} className="flex gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
              <Link to={`/movies/${item.movie_id}`} className="w-20 shrink-0">
                <TitleCard movieId={item.movie_id} title={item.movie.title} year={item.movie.year} genres={item.movie.genres} compact />
              </Link>
              <div className="flex min-w-0 flex-1 flex-col justify-between gap-2">
                <div>
                  <Link to={`/movies/${item.movie_id}`} className="line-clamp-2 text-sm font-semibold text-white hover:text-indigo-300">
                    {item.movie.title}
                  </Link>
                  <p className="text-xs text-slate-400">{item.movie.genres.slice(0, 2).join(", ")}</p>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <HalfStarRating
                    value={item.rating}
                    onChange={(r) => handleEdit(item.movie_id, r)}
                    movieTitle={item.movie.title}
                    size="sm"
                  />
                  <button
                    type="button"
                    onClick={() => handleDelete(item.movie_id)}
                    aria-label={`Delete rating for ${item.movie.title}`}
                    className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-950/60 hover:text-rose-300"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
