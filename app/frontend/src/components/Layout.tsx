import { useState, type ReactNode } from "react";
import { NavLink, useNavigate } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Bookmark,
  Film,
  Home,
  Info,
  LayoutGrid,
  LogOut,
  Menu,
  Search,
  Sparkles,
  Star,
  Users,
  X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";

const BASE_NAV_ITEMS = [
  { to: "/", label: "Home", icon: Home, flag: null },
  { to: "/search", label: "Search", icon: Search, flag: null },
  { to: "/group", label: "Group", icon: Users, flag: "group_recs" },
  { to: "/profile", label: "Profile", icon: Activity, flag: "taste_profile" },
  { to: "/trends", label: "Trends", icon: BarChart3, flag: "trends_dashboard" },
  { to: "/admin", label: "Models", icon: LayoutGrid, flag: "admin_compare" },
  { to: "/watchlist", label: "Watchlist", icon: Bookmark, flag: null },
  { to: "/ratings", label: "My Ratings", icon: Star, flag: null },
  { to: "/about", label: "Privacy & About", icon: Info, flag: null },
  { to: "/onboarding", label: "Starter", icon: Sparkles, flag: null },
];

export function Layout({ children }: { children: ReactNode }) {
  const { user, logout, isFeatureEnabled } = useAuth();
  const navigate = useNavigate();
  const [mobileOpen, setMobileOpen] = useState(false);
  const NAV_ITEMS = BASE_NAV_ITEMS.filter((it) => !it.flag || isFeatureEnabled(it.flag));

  const handleLogout = () => {
    logout();
    navigate("/auth");
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-indigo-600 focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white"
      >
        Skip to main content
      </a>

      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
          <NavLink to="/" className="flex items-center gap-2.5 font-bold tracking-tight text-white">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-sky-500 shadow-lg shadow-indigo-500/20">
              <Film className="h-5 w-5 text-white" aria-hidden="true" />
            </span>
            <span className="text-lg">
              Cine<span className="text-indigo-400">Hybrid</span>
            </span>
          </NavLink>

          <nav aria-label="Primary navigation" className="hidden items-center gap-1 md:flex">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? "bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                  }`
                }
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            {user && (
              <div className="hidden items-center gap-2 sm:flex">
                <span className="rounded-full bg-slate-900 px-3 py-1 text-xs font-medium text-slate-300 ring-1 ring-slate-700">
                  {user.username}
                </span>
                <button
                  type="button"
                  onClick={handleLogout}
                  aria-label="Sign out"
                  className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
                >
                  <LogOut className="h-4 w-4" aria-hidden="true" />
                  <span className="hidden lg:inline">Sign out</span>
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => setMobileOpen((o) => !o)}
              aria-label={mobileOpen ? "Close menu" : "Open menu"}
              aria-expanded={mobileOpen}
              className="rounded-lg p-2 text-slate-300 transition hover:bg-slate-800 hover:text-white md:hidden"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile navigation drawer */}
        {mobileOpen && (
          <nav
            aria-label="Mobile navigation"
            className="border-t border-slate-800 bg-slate-950 px-4 py-3 md:hidden"
          >
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium ${
                      isActive ? "bg-indigo-500/15 text-indigo-300" : "text-slate-300 hover:bg-slate-800"
                    }`
                  }
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  {label}
                </NavLink>
              ))}
              {user && (
                <button
                  type="button"
                  onClick={handleLogout}
                  className="mt-2 inline-flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-left text-sm font-medium text-rose-300 hover:bg-rose-950/50"
                >
                  <LogOut className="h-4 w-4" aria-hidden="true" />
                  Sign out ({user.username})
                </button>
              )}
            </div>
          </nav>
        )}
      </header>

      <main id="main-content" className="mx-auto max-w-7xl px-4 py-6 pb-20 sm:px-6 sm:py-8">
        {children}
      </main>

      <footer className="border-t border-slate-800/80 bg-slate-950/80 py-6 text-center text-xs text-slate-400">
        <div className="mx-auto max-w-7xl px-4">
          CineHybrid · Built on{" "}
          <NavLink to="/about" className="text-indigo-400 underline-offset-2 hover:underline">
            MovieLens 20M (GroupLens) &amp; Wikipedia CC BY-SA 4.0
          </NavLink>{" "}
          · Generated title cards (no TMDb posters or data)
        </div>
      </footer>
    </div>
  );
}
