import { useEffect, useRef, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Bookmark,
  BookOpen,
  ChevronDown,
  Film,
  Home,
  Info,
  LayoutGrid,
  LogOut,
  Menu,
  Moon,
  Search,
  Sparkles,
  Star,
  Sun,
  Users,
  X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";

const PRIMARY_NAV_ITEMS = [
  { to: "/", label: "Home", icon: Home, flag: null },
  { to: "/search", label: "Search", icon: Search, flag: null },
  { to: "/watchlist", label: "Watchlist", icon: Bookmark, flag: null },
  { to: "/ratings", label: "Ratings", icon: Star, flag: null },
  { to: "/how-it-works", label: "How it works", icon: BookOpen, flag: null },
  { to: "/about", label: "About", icon: Info, flag: null },
];

const MORE_NAV_ITEMS = [
  { to: "/group", label: "Group", icon: Users, flag: "group_recs" },
  { to: "/profile", label: "Profile", icon: Activity, flag: "taste_profile" },
  { to: "/trends", label: "Trends", icon: BarChart3, flag: "trends_dashboard" },
  { to: "/admin", label: "Models", icon: LayoutGrid, flag: "admin_compare" },
  { to: "/onboarding", label: "Starter", icon: Sparkles, flag: null },
];

export function Layout({ children }: { children: ReactNode }) {
  const { user, logout, isFeatureEnabled } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const navigate = useNavigate();
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const moreRef = useRef<HTMLDivElement | null>(null);

  const primaryItems = PRIMARY_NAV_ITEMS.filter((it) => !it.flag || isFeatureEnabled(it.flag));
  const moreItems = MORE_NAV_ITEMS.filter((it) => !it.flag || isFeatureEnabled(it.flag));
  const allItems = [...primaryItems, ...moreItems];
  const isMoreActive = moreItems.some((it) => location.pathname === it.to);

  useEffect(() => {
    setMoreOpen(false);
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!moreOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (moreRef.current && !moreRef.current.contains(e.target as Node)) {
        setMoreOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMoreOpen(false);
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [moreOpen]);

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
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
          <NavLink to="/" className="flex shrink-0 items-center gap-2.5 font-bold tracking-tight text-white whitespace-nowrap">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-sky-500 shadow-lg shadow-indigo-500/20">
              <Film className="h-5 w-5 text-white" aria-hidden="true" />
            </span>
            <span className="text-lg">
              Cine<span className="text-indigo-400">Hybrid</span>
            </span>
          </NavLink>

          <nav aria-label="Primary navigation" className="hidden items-center gap-1 lg:flex">
            {primaryItems.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-2 text-sm font-medium transition ${
                    isActive
                      ? "bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                {label}
              </NavLink>
            ))}

            {moreItems.length > 0 && (
              <div ref={moreRef} className="relative">
                <button
                  type="button"
                  onClick={() => setMoreOpen((o) => !o)}
                  aria-expanded={moreOpen}
                  aria-haspopup="menu"
                  className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-2.5 py-2 text-sm font-medium transition ${
                    isMoreActive || moreOpen
                      ? "bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                  }`}
                >
                  More
                  <ChevronDown className={`h-3.5 w-3.5 transition ${moreOpen ? "rotate-180" : ""}`} aria-hidden="true" />
                </button>
                {moreOpen && (
                  <div
                    role="menu"
                    aria-label="More pages"
                    className="absolute right-0 z-50 mt-2 w-44 rounded-xl border border-slate-700 bg-slate-900 p-1.5 shadow-2xl"
                  >
                    {moreItems.map(({ to, label, icon: Icon }) => (
                      <NavLink
                        key={to}
                        to={to}
                        role="menuitem"
                        className={({ isActive }) =>
                          `flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition ${
                            isActive
                              ? "bg-indigo-500/15 text-indigo-300"
                              : "text-slate-300 hover:bg-slate-800 hover:text-white"
                          }`
                        }
                      >
                        <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                        {label}
                      </NavLink>
                    ))}
                  </div>
                )}
              </div>
            )}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-lg p-2 text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
            </button>
            {user && (
              <div className="hidden items-center gap-2 sm:flex">
                <span className="max-w-[120px] truncate rounded-full bg-slate-900 px-3 py-1 text-xs font-medium text-slate-300 ring-1 ring-slate-700">
                  {user.username}
                </span>
                <button
                  type="button"
                  onClick={handleLogout}
                  aria-label="Sign out"
                  className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
                >
                  <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="hidden xl:inline">Sign out</span>
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => setMobileOpen((o) => !o)}
              aria-label={mobileOpen ? "Close menu" : "Open menu"}
              aria-expanded={mobileOpen}
              className="rounded-lg p-2 text-slate-300 transition hover:bg-slate-800 hover:text-white lg:hidden"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile / tablet navigation drawer */}
        {mobileOpen && (
          <nav
            aria-label="Mobile navigation"
            className="border-t border-slate-800 bg-slate-950 px-4 py-3 lg:hidden"
          >
            <div className="flex flex-col gap-1">
              {allItems.map(({ to, label, icon: Icon }) => (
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
