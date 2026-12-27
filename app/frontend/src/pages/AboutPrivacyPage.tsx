import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BarChart3, Cpu, ShieldCheck, Trash2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { ModelInfoResponse, TrendsResponse } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { useAuth } from "../context/AuthContext";

export function AboutPrivacyPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [trends, setTrends] = useState<TrendsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    void Promise.allSettled([api.modelInfo(), api.trends()]).then(([m, t]) => {
      if (m.status === "fulfilled") setModelInfo(m.value);
      if (t.status === "fulfilled") setTrends(t.value);
    });
  }, []);

  const handleDeleteAccount = async () => {
    setDeleting(true);
    setError(null);
    try {
      await api.deleteAccount();
      logout();
      navigate("/auth");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not delete account.");
      setDeleting(false);
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-white">Privacy, Attribution &amp; About</h1>
        <p className="mt-1 text-sm text-slate-400">
          Transparent data sources, evaluation methodology, and account privacy controls.
        </p>
      </div>

      {error && <ErrorBanner message={error} />}

      {/* Citations & Attribution */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
        <div className="flex items-center gap-2 text-indigo-400">
          <ShieldCheck className="h-5 w-5" aria-hidden="true" />
          <h2 className="text-lg font-semibold text-white">Citations &amp; Content Attribution</h2>
        </div>

        <div className="space-y-3 text-sm text-slate-300">
          <p>
            <strong className="text-white">MovieLens 20M Dataset (GroupLens Research):</strong>{" "}
            F. Maxwell Harper and Joseph A. Konstan. 2015. <em>The MovieLens Datasets: History and Context.</em>{" "}
            ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015).{" "}
            <a
              href="https://grouplens.org/datasets/movielens/20m/"
              target="_blank"
              rel="noreferrer"
              className="text-indigo-400 hover:underline"
            >
              grouplens.org/datasets/movielens/20m
            </a>
          </p>
          <p>
            <strong className="text-white">Wikipedia Plot Summaries (CC BY-SA 4.0):</strong>{" "}
            Plot texts (where available) are sourced politely from English Wikipedia via Wikidata IMDb property{" "}
            <code className="rounded bg-slate-800 px-1 text-xs">P345</code> and licensed under{" "}
            <a
              href="https://creativecommons.org/licenses/by-sa/4.0/"
              target="_blank"
              rel="noreferrer"
              className="text-indigo-400 hover:underline"
            >
              Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)
            </a>. Source URLs appear on each movie detail page.
          </p>
          <p>
            <strong className="text-white">No TMDb Posters or Text:</strong>{" "}
            All artwork in this demo uses deterministically generated SVG/CSS title cards. No TMDb images or overview text are used anywhere in the models or UI.
          </p>
        </div>
      </section>

      {/* Model Info */}
      {modelInfo && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
          <div className="flex items-center gap-2 text-emerald-400">
            <Cpu className="h-5 w-5" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-white">Loaded Model Bundle</h2>
          </div>
          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Bundle Version</dt>
              <dd className="font-semibold text-white">{modelInfo.bundle_version}</dd>
            </div>
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Dataset</dt>
              <dd className="font-semibold text-white">{modelInfo.dataset_name}</dd>
            </div>
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Catalog Items</dt>
              <dd className="font-semibold text-white">{modelInfo.n_items.toLocaleString()}</dd>
            </div>
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Active Ranker</dt>
              <dd className="truncate font-semibold text-white">{modelInfo.active_model_file}</dd>
            </div>
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Features</dt>
              <dd className="font-semibold text-white">{modelInfo.n_features}</dd>
            </div>
            <div className="rounded-xl bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">Uses Demographics?</dt>
              <dd className="font-semibold text-emerald-300">{modelInfo.uses_demographics ? "Yes" : "No"}</dd>
            </div>
          </dl>
          <p className="text-xs text-slate-400">{modelInfo.headline_metrics_note}</p>
        </section>
      )}

      {/* Descriptive EDA Trends */}
      {trends && trends.genre_shrunk_means.length > 0 && (
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
          <div className="flex items-center gap-2 text-amber-400">
            <BarChart3 className="h-5 w-5" aria-hidden="true" />
            <h2 className="text-lg font-semibold text-white">Historical Dataset Trends (Descriptive Only)</h2>
          </div>
          <p className="text-xs text-slate-400">{trends.note}</p>
          <div className="space-y-2">
            {trends.genre_shrunk_means.slice(0, 8).map((g) => (
              <div key={g.genre} className="grid grid-cols-[110px_1fr_54px] items-center gap-3 text-xs">
                <span className="truncate text-slate-300">{g.genre}</span>
                <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-amber-400"
                    style={{ width: `${Math.min(100, (g.shrunk_mean / 5) * 100)}%` }}
                  />
                </div>
                <span className="text-right tabular-nums text-amber-300">{g.shrunk_mean.toFixed(2)}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Privacy & Account Deletion */}
      <section className="rounded-2xl border border-rose-500/30 bg-rose-950/20 p-6 space-y-4">
        <h2 className="text-lg font-semibold text-white">Privacy &amp; Data Deletion</h2>
        <p className="text-sm text-slate-300">
          Your app account ({user?.username}) is stored separately from MovieLens user IDs. Passwords are hashed with{" "}
          <strong>Argon2id</strong>. You can permanently delete your account, ratings, watchlist, feedback, and recommendation logs below.
        </p>

        {!confirmDelete ? (
          <button
            type="button"
            onClick={() => setConfirmDelete(true)}
            className="inline-flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-950/60 px-4 py-2 text-sm font-semibold text-rose-200 hover:bg-rose-900/60"
          >
            <Trash2 className="h-4 w-4" aria-hidden="true" />
            Delete my account &amp; data
          </button>
        ) : (
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-rose-500/50 bg-rose-950/70 p-4">
            <span className="text-sm font-medium text-rose-100">Are you sure? This action cannot be undone.</span>
            <button
              type="button"
              disabled={deleting}
              onClick={handleDeleteAccount}
              className="rounded-lg bg-rose-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
            >
              {deleting ? "Deleting…" : "Confirm permanent delete"}
            </button>
            <button
              type="button"
              onClick={() => setConfirmDelete(false)}
              className="rounded-lg border border-slate-600 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
            >
              Cancel
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
