import { useEffect, useState } from "react";
import { BookOpen, CheckCircle2, Cpu, ShieldCheck } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { AdminModelComparisonResponse, ModelInfoResponse } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";

export function HowItWorksPage() {
  const [models, setModels] = useState<AdminModelComparisonResponse | null>(null);
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void Promise.allSettled([api.adminModels(), api.modelInfo()])
      .then(([m, i]) => {
        if (m.status === "fulfilled") setModels(m.value);
        else setError(m.reason instanceof ApiError ? m.reason.message : "Could not load evaluation results.");
        if (i.status === "fulfilled") setInfo(i.value);
      });
  }, []);

  const keyModels = models?.models.filter((m) =>
    ["E9_lgbm_lambdarank_5seed", "E10_pytorch_mlp_5seed", "E7a_linear_ndcg10", "ease", "global_popularity"].includes(m.model)
  ) ?? [];

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <BookOpen className="h-5 w-5 text-indigo-400" aria-hidden="true" />
          <h1 className="text-2xl font-bold text-white sm:text-3xl">How CineHybrid Works</h1>
          <StatusBadge status="evaluated" />
        </div>
        <p className="mt-2 text-sm text-slate-300">
          A two-stage hybrid movie recommender evaluated under a leak-free <strong>per-user chronological 70/10/20 split</strong>{" "}
          over the full 27,278-movie catalogue (<code>relevant = rating &ge; 4.0</code>).
        </p>
      </div>

      {error && <ErrorBanner message={error} />}

      {/* Pipeline */}
      <section className="grid gap-4 sm:grid-cols-3">
        {[
          { step: "1. Stage 1 Retrieval", text: "9 diverse base scorers (EASE, Item/User-kNN, ALS, BPR, co-rating graph, TF-IDF, MiniLM, pre-2008Z tags) + global popularity union unseen candidates with zero positive injection." },
          { step: "2. Online Fold-In", text: "Brand-new user ratings are folded into frozen ALS/BPR factors, sparse kNN graphs, and mean-centered content profiles in ~20 ms — no retraining needed." },
          { step: "3. LambdaMART + TreeSHAP", text: "LightGBM LambdaRank scores 82 train-only features and emits exact TreeSHAP contributions for the truthful 'Why this movie?' explanations." },
        ].map((card) => (
          <div key={card.step} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-sm font-bold text-indigo-300">{card.step}</h2>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">{card.text}</p>
          </div>
        ))}
      </section>

      {/* Real Measured NDCG@10 & HR@10 (NO binary accuracy!) */}
      <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Cpu className="h-5 w-5 text-emerald-400" aria-hidden="true" />
            <h2 className="text-lg font-bold text-white">Measured Offline Results (No Binary Accuracy)</h2>
          </div>
          <span className="text-xs text-slate-400">MovieLens 20M · n=9,801 eval users · 27,278 movies</span>
        </div>

        <p className="text-xs text-slate-400">
          Ranking quality is measured with <strong>NDCG@10</strong> and <strong>Hit Rate@10 (HR@10)</strong>. Binary classification accuracy is intentionally omitted because almost all 27,278 movies are negatives for any user.
        </p>

        {keyModels.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[520px] text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="px-3 py-2 text-right">NDCG@10</th>
                  <th className="px-3 py-2 text-right">Recall@10</th>
                  <th className="px-3 py-2 text-right">Recall@20</th>
                  <th className="px-3 py-2 text-right">Coverage@10</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {keyModels.map((m) => (
                  <tr key={m.model}>
                    <td className="py-2 pr-3 font-semibold text-white">{m.model}</td>
                    <td className="px-3 py-2 text-right font-bold tabular-nums text-emerald-300">{m["ndcg@10"].toFixed(4)}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-200">{m["recall@10"]?.toFixed(4) ?? "—"}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-200">{m["recall@20"]?.toFixed(4) ?? "—"}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-300">{m["coverage@10"]?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="text-[11px] text-slate-400">
          Verified HR@10 from saved per-user runs: <strong>LambdaMART E9 = 58.8%</strong>, <strong>MLP E10 (12ep) = 56.7%</strong>, <strong>Linear Blend E7a = 52.8%</strong>, <strong>EASE E3 = 51.5%</strong>, <strong>Global Popularity E1 = 35.0%</strong>. Table values match the 5-decimal figures in <code>reports/MASTER_RESULTS.md</code> (e.g., <code>0.08025</code> displays as <code>0.0803</code> at 4 decimals; raw float <code>0.080246</code> rounds to <code>0.0802</code>).
        </p>
      </section>

      {/* Online vs Offline Parity Honesty Statement */}
      <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <div className="flex items-center gap-2 text-emerald-400">
          <CheckCircle2 className="h-5 w-5" aria-hidden="true" />
          <h2 className="text-lg font-bold text-white">Online-vs-Offline Feature Parity &amp; Honest Differences</h2>
        </div>
        <ul className="list-disc space-y-1.5 pl-5 text-xs leading-relaxed text-slate-300">
          <li>
            <strong>Same model &amp; features:</strong> Serves <code>{info?.active_model_file ?? "lambdamart_model.txt"}</code> ({info?.n_features ?? 82} features, <code>uses_demographics={String(info?.uses_demographics ?? false)}</code>), verified in <code>tests/test_serve_bundle.py</code> to match offline features to <code>atol=1e-4</code>.
          </li>
          <li>
            <strong>Timestamp fallback:</strong> Live ratings without timestamps default <code>u_time_since_last_days = 0.0</code> (active now).
          </li>
          <li>
            <strong>ALS / BPR fold-in:</strong> ALS solves the exact closed-form ridge equation against final item factors <code>Y</code> (correlates <code>&gt; 0.999</code> with offline); BPR performs fast frozen-item gradient fold-in.
          </li>
          <li>
            <strong>Plot coverage:</strong> Only <code>195 / 27,278</code> (0.7%) movies currently have Wikipedia plot text; the rest fall back to <code>title + year + genres</code>.
          </li>
        </ul>
      </section>

      {/* Attribution */}
      <section className="space-y-2 rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-xs text-slate-300">
        <div className="flex items-center gap-2 text-indigo-400">
          <ShieldCheck className="h-5 w-5" aria-hidden="true" />
          <h2 className="text-base font-bold text-white">Credits</h2>
        </div>
        <p>
          <strong>MovieLens 20M:</strong> F. Maxwell Harper &amp; Joseph A. Konstan (2015), <em>ACM TiiS</em> 5(4), Art. 19, DOI <code>10.1145/2827872</code>.
        </p>
        <p>
          <strong>Wikipedia Plot Summaries:</strong> Sourced via Wikidata <code>P345</code>, licensed under <strong>CC BY-SA 4.0</strong>. All title posters are deterministically generated SVG/CSS — zero TMDb posters or text.
        </p>
      </section>
    </div>
  );
}
