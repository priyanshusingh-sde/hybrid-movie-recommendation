import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Film, Loader2 } from "lucide-react";
import { api, ApiError } from "../api/client";
import { ALL_GENRES } from "../api/types";
import { ErrorBanner } from "../components/StateViews";
import { useAuth } from "../context/AuthContext";

export function AuthPage() {
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [selectedGenres, setSelectedGenres] = useState<string[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [guestLoading, setGuestLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { setSession } = useAuth();
  const navigate = useNavigate();

  const handleGuestDemo = async () => {
    setError(null);
    setGuestLoading(true);
    try {
      const res = await api.guestDemo();
      setSession(res.access_token, res.user);
      navigate("/");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Guest demo unavailable. Please retry.");
    } finally {
      setGuestLoading(false);
    }
  };

  const toggleGenre = (g: string) => {
    setSelectedGenres((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : prev.length < 5 ? [...prev, g] : prev
    );
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === "signup") {
        const res = await api.register({
          email: email.trim(),
          username: username.trim(),
          password,
          preferred_genres: selectedGenres,
        });
        setSession(res.access_token, res.user);
        navigate("/onboarding");
      } else {
        const res = await api.login({ email: email.trim(), password });
        setSession(res.access_token, res.user);
        navigate(res.user.ratings_count > 0 ? "/" : "/onboarding");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not reach server. Please retry.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main className="flex min-h-screen flex-col items-center justify-center bg-slate-950 px-4 py-10">
      <div className="w-full max-w-md">
        <div className="mb-8 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 to-sky-500 shadow-lg shadow-indigo-500/25">
            <Film className="h-6 w-6 text-white" aria-hidden="true" />
          </div>
          <h1 className="mt-4 text-3xl font-extrabold tracking-tight text-white">
            Cine<span className="text-indigo-400">Hybrid</span>
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Explainable two-stage movie recommendations powered by LightGBM LambdaRank &amp; TreeSHAP.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-2xl backdrop-blur">
          <div role="tablist" aria-label="Authentication mode" className="grid grid-cols-2 gap-1 rounded-xl bg-slate-950 p-1">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "signin"}
              onClick={() => { setMode("signin"); setError(null); }}
              className={`rounded-lg py-2 text-sm font-semibold transition ${
                mode === "signin" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Sign in
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "signup"}
              onClick={() => { setMode("signup"); setError(null); }}
              className={`rounded-lg py-2 text-sm font-semibold transition ${
                mode === "signup" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              Sign up
            </button>
          </div>

          <form onSubmit={handleSubmit} className="mt-5 space-y-4">
            {error && <ErrorBanner message={error} />}

            <div>
              <label htmlFor="auth-email" className="block text-xs font-medium text-slate-300">
                Email
              </label>
              <input
                id="auth-email"
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {mode === "signup" && (
              <div>
                <label htmlFor="auth-username" className="block text-xs font-medium text-slate-300">
                  Username
                </label>
                <input
                  id="auth-username"
                  type="text"
                  required
                  minLength={3}
                  maxLength={32}
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="cinema_fan"
                  className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
            )}

            <div>
              <label htmlFor="auth-password" className="block text-xs font-medium text-slate-300">
                Password {mode === "signup" && <span className="text-slate-400">(min 8 chars)</span>}
              </label>
              <input
                id="auth-password"
                type="password"
                required
                minLength={mode === "signup" ? 8 : 1}
                autoComplete={mode === "signup" ? "new-password" : "current-password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {mode === "signup" && (
              <div>
                <span className="block text-xs font-medium text-slate-300">
                  Favorite genres (optional, up to 5)
                </span>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {ALL_GENRES.slice(0, 12).map((g) => {
                    const active = selectedGenres.includes(g);
                    return (
                      <button
                        key={g}
                        type="button"
                        onClick={() => toggleGenre(g)}
                        aria-pressed={active}
                        className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                          active
                            ? "bg-indigo-500 text-white"
                            : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                      >
                        {g}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-500 disabled:opacity-60"
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
              {mode === "signup" ? "Create account" : "Sign in"}
            </button>
          </form>

          <div className="mt-4 border-t border-slate-800 pt-4">
            <button
              type="button"
              disabled={guestLoading}
              onClick={handleGuestDemo}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-2.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-60"
            >
              {guestLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
              Try Guest Demo Account (10 sample ratings)
            </button>
          </div>

          <p className="mt-4 text-center text-[11px] text-slate-400">
            Your app account is completely separate from MovieLens user IDs. You can delete your account and all data anytime.
          </p>
        </div>
      </div>
    </main>
  );
}
