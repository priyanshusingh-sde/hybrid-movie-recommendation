import { useCallback, useEffect, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { TasteProfileResponse } from "../api/types";
import { EmptyState, ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { useAuth } from "../context/AuthContext";

export function TasteProfilePage() {
  const { ratingsVersion } = useAuth();
  const [data, setData] = useState<TasteProfileResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.tasteProfile());
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load taste profile.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, ratingsVersion]);

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center gap-2">
        <Activity className="h-5 w-5 text-indigo-400" aria-hidden="true" />
        <h1 className="text-2xl font-bold text-white">Taste Profile &amp; Drift Detector</h1>
        <StatusBadge status="demo-only" />
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}

      {loading ? (
        <div className="h-64 animate-pulse rounded-2xl bg-slate-900" />
      ) : !data || data.total_ratings === 0 ? (
        <EmptyState
          title="No taste profile yet"
          description="Rate movies to see your genre mix, favorite release eras, and older-vs-recent taste drift."
        />
      ) : (
        <div className="space-y-6">
          {/* Drift Detector Card */}
          <section
            className={`rounded-2xl border p-5 ${
              data.drift_detector.drift_detected
                ? "border-amber-500/40 bg-amber-950/25"
                : "border-emerald-500/30 bg-emerald-950/20"
            }`}
          >
            <div className="flex items-start gap-3">
              {data.drift_detector.drift_detected ? (
                <AlertTriangle className="h-5 w-5 shrink-0 text-amber-400" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" aria-hidden="true" />
              )}
              <div className="space-y-1">
                <h2 className="text-base font-semibold text-white">
                  {data.drift_detector.drift_detected ? "Taste drift detected" : "Stable taste profile"}
                </h2>
                <p className="text-sm text-slate-200">{data.drift_detector.summary}</p>
                <p className="text-xs text-slate-400">
                  Method: {data.drift_detector.method} · JSD ={" "}
                  <strong>{data.drift_detector.js_divergence.toFixed(3)}</strong> · Era shift ={" "}
                  <strong>{data.drift_detector.year_shift >= 0 ? "+" : ""}{data.drift_detector.year_shift.toFixed(1)} yrs</strong>
                </p>
                <div className="flex flex-wrap gap-4 pt-2 text-xs text-slate-300">
                  <span>
                    Older ({data.drift_detector.older_count}):{" "}
                    <strong>{data.drift_detector.older_top_genres.join(", ") || "—"}</strong>
                  </span>
                  <span>
                    Recent ({data.drift_detector.recent_count}):{" "}
                    <strong>{data.drift_detector.recent_top_genres.join(", ") || "—"}</strong>
                  </span>
                </div>
              </div>
            </div>
          </section>

          <div className="grid gap-6 md:grid-cols-2">
            {/* Genre Mix */}
            <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-lg font-semibold text-white">Genre Mix</h2>
              <div className="space-y-2">
                {data.genre_mix.map((g) => (
                  <div key={g.genre} className="grid grid-cols-[100px_1fr_48px] items-center gap-2 text-xs">
                    <span className="truncate text-slate-300">{g.genre}</span>
                    <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-sky-400"
                        style={{ width: `${Math.min(100, g.share_pct * 2)}%` }}
                      />
                    </div>
                    <span className="text-right tabular-nums text-slate-200">{g.share_pct}%</span>
                  </div>
                ))}
              </div>
            </section>

            {/* Favorite Eras */}
            <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-lg font-semibold text-white">Favorite Eras</h2>
              <div className="space-y-2.5">
                {data.favorite_eras.map((e) => (
                  <div key={e.decade} className="flex items-center justify-between rounded-xl bg-slate-950/60 px-3.5 py-2 text-xs">
                    <span className="font-semibold text-white">{e.decade}</span>
                    <span className="text-slate-400">{e.count} ratings</span>
                    <span className="font-semibold tabular-nums text-amber-300">★ {e.mean_rating.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
