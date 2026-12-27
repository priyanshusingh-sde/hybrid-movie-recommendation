import { useState } from "react";
import { Plus, Trash2, Users } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { GroupMemberItem, GroupRecommendResponse } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { StatusBadge } from "../components/StatusBadge";
import { TitleCard } from "../components/TitleCard";

interface MemberDraft {
  name: string;
  movieIdsText: string;
}

const DEFAULT_MEMBERS: MemberDraft[] = [
  { name: "Alice", movieIdsText: "260,1196,2571" },
  { name: "Bob", movieIdsText: "318,296,593" },
];

function parseMemberRatings(text: string) {
  return text
    .split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isInteger(n) && n > 0)
    .map((movie_id) => ({ movie_id, rating: 4.5 }));
}

function GroupList({
  title,
  subtitle,
  items,
  metricKey,
  spread,
}: {
  title: string;
  subtitle: string;
  items: GroupMemberItem[];
  metricKey: "average_score" | "least_misery_score";
  spread: number;
}) {
  return (
    <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-bold text-white">{title}</h2>
          <p className="text-xs text-slate-400">{subtitle}</p>
        </div>
        <span className="rounded-lg bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300">
          Mean spread: <strong className="text-white">{spread.toFixed(3)}</strong>
        </span>
      </div>

      <div className="space-y-2.5">
        {items.map((it) => (
          <div key={it.movie_id} className="flex gap-3 rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
            <div className="w-16 shrink-0">
              <TitleCard movieId={it.movie_id} title={it.title} year={it.year} genres={it.genres} badge={`#${it.rank}`} compact />
            </div>
            <div className="min-w-0 flex-1 space-y-1">
              <p className="truncate text-sm font-semibold text-white">{it.title}</p>
              <p className="text-xs text-slate-400">
                Score: <span className="font-semibold text-emerald-300">{it[metricKey].toFixed(3)}</span> · Spread{" "}
                {it.fairness_spread.toFixed(3)}
              </p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {Object.entries(it.member_scores).map(([name, sc]) => (
                  <span key={name} className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-200">
                    {name}: {sc.toFixed(2)}
                  </span>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function GroupPage() {
  const [members, setMembers] = useState<MemberDraft[]>(DEFAULT_MEMBERS);
  const [result, setResult] = useState<GroupRecommendResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addMember = () => {
    if (members.length < 4) {
      setMembers((m) => [...m, { name: `Guest ${m.length + 1}`, movieIdsText: "589,480" }]);
    }
  };

  const removeMember = (idx: number) => {
    if (members.length > 2) {
      setMembers((m) => m.filter((_, i) => i !== idx));
    }
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.groupRecommendations({
        members: members.map((m) => ({ name: m.name.trim() || "Member", ratings: parseMemberRatings(m.movieIdsText) })),
        n: 6,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not generate group recommendations.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Users className="h-5 w-5 text-indigo-400" aria-hidden="true" />
            <h1 className="text-2xl font-bold text-white">Group Recommendations (2–4 People)</h1>
            <StatusBadge status="demo-only" />
          </div>
          <p className="mt-1 text-sm text-slate-400">
            Compare <strong>Average</strong> satisfaction against <strong>Least-Misery</strong> consensus side by side.
          </p>
        </div>
      </div>

      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="grid gap-3 sm:grid-cols-2">
          {members.map((m, idx) => (
            <div key={idx} className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
              <div className="flex items-center justify-between gap-2">
                <input
                  type="text"
                  aria-label={`Member ${idx + 1} name`}
                  value={m.name}
                  onChange={(e) => setMembers((prev) => prev.map((x, i) => (i === idx ? { ...x, name: e.target.value } : x)))}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-sm font-semibold text-white"
                />
                {members.length > 2 && (
                  <button
                    type="button"
                    aria-label={`Remove ${m.name}`}
                    onClick={() => removeMember(idx)}
                    className="rounded p-1 text-slate-400 hover:text-rose-300"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                )}
              </div>
              <label className="block text-[11px] text-slate-400">
                Favorite MovieLens IDs (comma-separated)
                <input
                  type="text"
                  aria-label={`${m.name} movie IDs`}
                  value={m.movieIdsText}
                  onChange={(e) => setMembers((prev) => prev.map((x, i) => (i === idx ? { ...x, movieIdsText: e.target.value } : x)))}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                />
              </label>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap gap-3">
          {members.length < 4 && (
            <button
              type="button"
              onClick={addMember}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700"
            >
              <Plus className="h-4 w-4" /> Add member
            </button>
          )}
          <button
            type="button"
            disabled={loading}
            onClick={run}
            className="rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {loading ? "Comparing strategies…" : "Compare Average vs. Least-Misery"}
          </button>
        </div>
      </section>

      {error && <ErrorBanner message={error} onRetry={run} />}

      {result && (
        <>
          <p className="text-xs text-slate-400">
            Overlap between top Average and Least-Misery picks:{" "}
            <strong className="text-white">{result.overlap_count}</strong> / {result.average.length}
          </p>
          <div className="grid gap-6 lg:grid-cols-2">
            <GroupList
              title="Average Strategy"
              subtitle="Maximizes mean normalized score across the group."
              items={result.average}
              metricKey="average_score"
              spread={result.avg_mean_spread}
            />
            <GroupList
              title="Least-Misery Strategy"
              subtitle="Maximizes the minimum member score to protect fairness."
              items={result.least_misery}
              metricKey="least_misery_score"
              spread={result.least_misery_mean_spread}
            />
          </div>
        </>
      )}
    </div>
  );
}
