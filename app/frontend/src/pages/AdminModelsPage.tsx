import { useEffect, useState } from "react";
import { LayoutGrid } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { AdminModelComparisonResponse } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";

export function AdminModelsPage() {
  const [data, setData] = useState<AdminModelComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api
      .adminModels()
      .then(setData)
      .catch((err) => setError(err instanceof ApiError ? err.message : "Could not load model comparison."))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <LayoutGrid className="h-5 w-5 text-emerald-400" aria-hidden="true" />
          <h1 className="text-2xl font-bold text-white">Admin: Side-by-Side Model Comparison</h1>
          <StatusBadge status="evaluated" />
        </div>
        {data && (
          <p className="mt-1 text-xs text-slate-400">
            {data.protocol} · Source: <code>{data.source}</code>
          </p>
        )}
      </div>

      {error && <ErrorBanner message={error} />}

      {loading ? (
        <div className="h-64 animate-pulse rounded-2xl bg-slate-900" />
      ) : data ? (
        <div className="space-y-6">
          <section className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/60">
            <table className="w-full min-w-[760px] text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/70 text-[11px] uppercase tracking-wide text-slate-400">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-3 py-3">Exp</th>
                  <th className="px-3 py-3 text-right">NDCG@10</th>
                  <th className="px-3 py-3 text-right">Recall@10</th>
                  <th className="px-3 py-3 text-right">Recall@20</th>
                  <th className="px-3 py-3 text-right">Cov@10</th>
                  <th className="px-3 py-3 text-right">ILD@10</th>
                  <th className="px-3 py-3 text-right">Nov@10</th>
                  <th className="px-3 py-3 text-right">Gini@10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {data.models.map((m, i) => (
                  <tr key={`${m.model}-${i}`} className="hover:bg-slate-800/40">
                    <td className="px-4 py-2.5 font-semibold text-white">{m.model}</td>
                    <td className="px-3 py-2.5 text-slate-400">{m.experiment}</td>
                    <td className="px-3 py-2.5 text-right font-bold tabular-nums text-emerald-300">{m.ndcg_display}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">{m["recall@10"]?.toFixed(5) ?? "—"}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-200">{m["recall@20"]?.toFixed(5) ?? "—"}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-300">{m["coverage@10"]?.toFixed(5) ?? "—"}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-300">{m["ild@10"]?.toFixed(4) ?? "—"}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-300">{m["novelty@10"]?.toFixed(3) ?? "—"}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-slate-300">{m["gini@10"]?.toFixed(5) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          {data.pairwise_stats.length > 0 && (
            <section className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="mb-3 text-base font-semibold text-white">Pairwise Wilcoxon Tests (95% Bootstrap CI + Holm)</h2>
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Model A vs. Model B</th>
                    <th className="px-3 py-2 text-right">Δ NDCG@10</th>
                    <th className="px-3 py-2">95% CI</th>
                    <th className="px-3 py-2 text-right">p_holm</th>
                    <th className="py-2 pl-3 text-center">Sig?</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.pairwise_stats.map((r, i) => (
                    <tr key={i}>
                      <td className="py-2 pr-3 font-medium text-white">
                        {r.model_a} <span className="text-slate-400">vs</span> {r.model_b}
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums font-semibold text-indigo-300">
                        {r.mean_diff >= 0 ? "+" : ""}{r.mean_diff.toFixed(5)}
                      </td>
                      <td className="px-3 py-2 tabular-nums text-slate-300">
                        [{r.ci_95_low.toFixed(5)}, {r.ci_95_high.toFixed(5)}]
                      </td>
                      <td className="px-3 py-2 text-right tabular-nums text-slate-300">{r.p_holm.toExponential(2)}</td>
                      <td className="py-2 pl-3 text-center">
                        <span className={r.significant_0_05 ? "text-emerald-400 font-semibold" : "text-slate-400"}>
                          {r.significant_0_05 ? "Yes" : "No"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}
        </div>
      ) : null}
    </div>
  );
}
