import { useEffect } from "react";
import { Sparkles, Tags, Film, TrendingUp, X } from "lucide-react";
import type { ReasonOut, RecommendationOut } from "../api/types";

interface WhyThisMovieModalProps {
  movie: RecommendationOut | null;
  onClose: () => void;
}

function reasonIcon(kind: string) {
  switch (kind) {
    case "closest_liked_movie":
      return <Film className="h-4 w-4 shrink-0 text-indigo-400" aria-hidden="true" />;
    case "shared_genres_and_tags":
    case "shared_genres":
    case "shared_tags":
      return <Tags className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />;
    case "shap_signal":
      return <Sparkles className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />;
    default:
      return <TrendingUp className="h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />;
  }
}

function reasonLabel(r: ReasonOut): string {
  switch (r.kind) {
    case "closest_liked_movie":
      return "Closest movie you liked";
    case "shared_genres_and_tags":
      return "Shared genres & tags";
    case "shared_genres":
      return "Shared genres";
    case "shared_tags":
      return "Shared community tags";
    case "shap_signal":
      return "Model signal (TreeSHAP)";
    default:
      return "Popular baseline";
  }
}

export function WhyThisMovieModal({ movie, onClose }: WhyThisMovieModalProps) {
  useEffect(() => {
    if (!movie) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [movie, onClose]);

  if (!movie) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="why-modal-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-2xl border border-slate-700/80 bg-slate-900 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
              Why this movie?
            </p>
            <h2 id="why-modal-title" className="mt-1 text-lg font-bold text-white">
              {movie.title} {movie.year ? <span className="text-slate-400">({movie.year})</span> : null}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close explanation dialog"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <ul className="mt-5 space-y-3">
          {movie.reasons.map((r, i) => (
            <li key={i} className="flex gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
              {reasonIcon(r.kind)}
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                  {reasonLabel(r)}
                </p>
                <p className="mt-0.5 text-sm text-slate-100">{r.text}</p>
              </div>
            </li>
          ))}
        </ul>

        <div className="mt-5 flex items-center justify-between border-t border-slate-800 pt-3 text-xs text-slate-400">
          <span>Rank #{movie.rank} · Score {movie.score.toFixed(3)}</span>
          <span>{movie.train_pop.toLocaleString()} ratings · {movie.shrunk_mean.toFixed(2)} avg</span>
        </div>
      </div>
    </div>
  );
}
