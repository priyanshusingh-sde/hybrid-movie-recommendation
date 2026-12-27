import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ThemeProvider } from "./context/ThemeContext";
import { AboutPrivacyPage } from "./pages/AboutPrivacyPage";
import { AdminModelsPage } from "./pages/AdminModelsPage";
import { AuthPage } from "./pages/AuthPage";
import { GroupPage } from "./pages/GroupPage";
import { HomePage } from "./pages/HomePage";
import { HowItWorksPage } from "./pages/HowItWorksPage";
import { MovieDetailPage } from "./pages/MovieDetailPage";
import { OnboardingPage } from "./pages/OnboardingPage";
import { RatingsPage } from "./pages/RatingsPage";
import { SearchPage } from "./pages/SearchPage";
import { TasteProfilePage } from "./pages/TasteProfilePage";
import { TrendsPage } from "./pages/TrendsPage";
import { WatchlistPage } from "./pages/WatchlistPage";

function Protected({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-950 text-sm text-slate-400">
        Loading session…
      </div>
    );
  }
  if (!user) return <Navigate to="/auth" replace />;
  return <Layout>{children}</Layout>;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/auth" element={<AuthPage />} />
      <Route path="/about" element={<Layout><AboutPrivacyPage /></Layout>} />
      <Route path="/how-it-works" element={<Layout><HowItWorksPage /></Layout>} />
      <Route path="/trends" element={<Layout><TrendsPage /></Layout>} />
      <Route path="/admin" element={<Layout><AdminModelsPage /></Layout>} />
      <Route path="/group" element={<Layout><GroupPage /></Layout>} />
      <Route path="/" element={<Protected><HomePage /></Protected>} />
      <Route path="/onboarding" element={<Protected><OnboardingPage /></Protected>} />
      <Route path="/search" element={<Protected><SearchPage /></Protected>} />
      <Route path="/movies/:movieId" element={<Protected><MovieDetailPage /></Protected>} />
      <Route path="/profile" element={<Protected><TasteProfilePage /></Protected>} />
      <Route path="/watchlist" element={<Protected><WatchlistPage /></Protected>} />
      <Route path="/ratings" element={<Protected><RatingsPage /></Protected>} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </ThemeProvider>
  );
}
