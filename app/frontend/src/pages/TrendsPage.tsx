import { useEffect, useState } from "react";
import { BarChart3, TrendingDown, TrendingUp } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { TrendsResponse } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";

export function TrendsPage() {
  const [data, setData] = useState<TrendsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .trends()
      .then(setData)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Could not load EDA trends."))
      .finally(() => setLoading(false));
  }, []);

  const maxRatingCnt = data
    ? Math.max(1, ...Object.values(data.rating_distribution).map((v) => Number(v) || 0))
    : 1;

  return (
    <div className="space-y-6">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <BarChart3 className="h-5 w-5 text-amber-400" aria-hidden="true" />
          <h1 className="text-2xl font-bold text-white">Dataset Trends Dashboard</h1>
          <StatusBadge status="evaluated" />
        </div>
        <p className="mt-1 text-xs text-slate-400">
          {data?.note ?? "Descriptive historical EDA statistics from ML-20M (never used for model selection)."}
        </p>
      </div>

      {error && <ErrorBanner message={error} />}

      {loading ? (
        <div className="h-64 animate-pulse rounded-2xl bg-slate-900" />
      ) : data ? (
        <div className="space-y-6">
          {/* KPIs */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {Object.entries(data.overview).slice(0, 4).map(([k, v]) => (
              <div key={k} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <p className="text-[11px] uppercase tracking-wide text-slate-400">{k.replace(/_/g, " ")}</p>
                <p className="mt-1 text-xl font-bold tabular-nums text-white">
                  {typeof v === "number" ? v.toLocaleString() : String(v)}
                </p>
              </div>
            ))}
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            {/* Rating Distribution */}
            <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-lg font-semibold text-white">Rating Distribution</h2>
              <div className="space-y-2">
                {Object.entries(data.rating_distribution).map(([star, cnt]) => (
                  <div key={star} className="grid grid-cols-[44px_1fr_80px] items-center gap-2 text-xs">
                    <span className="font-semibold text-amber-300">{star}★</span>
                    <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-amber-400"
                        style={{ width: `${(Number(cnt) / maxRatingCnt) * 100}%` }}
                      />
                    </div>
                    <span className="text-right tabular-nums text-slate-300">{Number(cnt).toLocaleString()}</span>
                  </div>
                ))}
              </div>
            </section>

            {/* Genre Shrunk Means */}
            <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-lg font-semibold text-white">Genres by Shrunk Mean</h2>
              <div className="space-y-2">
                {data.genre_shrunk_means.slice(0, 10).map((g) => (
                  <div key={g.genre} className="grid grid-cols-[105px_1fr_50px] items-center gap-2 text-xs">
                    <span className="truncate text-slate-300">{g.genre}</span>
                    <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400"
                        style={{ width: `${Math.min(100, (g.shrunk_mean / 5) * 100)}%` }}
                      />
                    </div>
                    <span className="text-right tabular-nums text-emerald-300">{g.shrunk_mean.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </section>
          </div>

          {/* Rising & Falling tags */}
          <div className="grid gap-6 md:grid-cols-2">
            <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center gap-2 text-emerald-400">
                <TrendingUp className="h-4 w-4" aria-hidden="true" />
                <h2 className="text-base font-semibold text-white">Top Rising Tags</h2>
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {data.top_rising_tags.map((t, i) => (
                  <span key={i} className="rounded-full bg-emerald-500/15 px-3 py-1 text-xs text-emerald-200 ring-1 ring-emerald-500/30">
                    #{t.tag}
                  </span>
                ))}
              </div>
            </section>

            <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center gap-2 text-rose-400">
                <TrendingDown className="h-4 w-4" aria-hidden="true" />
                <h2 className="text-base font-semibold text-white">Top Falling Tags</h2>
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {data.top_falling_tags.map((t, i) => (
                  <span key={i} className="rounded-full bg-rose-500/15 px-3 py-1 text-xs text-rose-200 ring-1 ring-rose-500/30">
                    #{t.tag}
                  </span>
                ))}
              </div>
            </section>
          </div>
        </div>
      ) : null}
    </div>
  );
}
