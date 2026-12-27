import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { PaginatedResponse, WatchlistItemResponse } from "../api/types";
import { HalfStarRating } from "../components/HalfStarRating";
import { CardGridSkeleton, EmptyState, ErrorBanner } from "../components/StateViews";
import { TitleCard } from "../components/TitleCard";
import { useAuth } from "../context/AuthContext";

export function WatchlistPage() {
  const { bumpRatingsVersion, refreshUser } = useAuth();
  const [data, setData] = useState<PaginatedResponse<WatchlistItemResponse> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.listWatchlist(1, 50));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load watchlist.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleRemove = async (movieId: number) => {
    try {
      await api.removeFromWatchlist(movieId);
      setData((prev) =>
        prev ? { ...prev, total: prev.total - 1, items: prev.items.filter((i) => i.movie_id !== movieId) } : prev
      );
      await refreshUser();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to remove movie.");
    }
  };

  const handleRate = async (movieId: number, rating: number) => {
    try {
      await api.rateMovie(movieId, rating);
      await api.removeFromWatchlist(movieId);
      setData((prev) =>
        prev ? { ...prev, total: prev.total - 1, items: prev.items.filter((i) => i.movie_id !== movieId) } : prev
      );
      await refreshUser();
      bumpRatingsVersion();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to rate movie.");
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Watchlist</h1>
        <p className="mt-1 text-sm text-slate-400">Rate a saved movie to move it to your history and refresh recommendations.</p>
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}

      {loading ? (
        <CardGridSkeleton count={6} />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="Your watchlist is empty"
          description="Save movies from your recommendations or search results to watch later."
          action={
            <Link to="/search" className="rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500">
              Browse movies
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {data.items.map(({ movie, movie_id }) => (
            <div key={movie_id} className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
              <Link to={`/movies/${movie_id}`}>
                <TitleCard movieId={movie_id} title={movie.title} year={movie.year} genres={movie.genres} compact />
              </Link>
              <Link to={`/movies/${movie_id}`} className="mt-2 truncate text-sm font-semibold text-white hover:text-indigo-300">
                {movie.title}
              </Link>
              <div className="mt-2 flex items-center justify-between gap-2">
                <HalfStarRating value={null} onChange={(r) => handleRate(movie_id, r)} movieTitle={movie.title} size="sm" />
                <button
                  type="button"
                  onClick={() => handleRemove(movie_id)}
                  aria-label={`Remove ${movie.title} from watchlist`}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-950/60 hover:text-rose-300"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
