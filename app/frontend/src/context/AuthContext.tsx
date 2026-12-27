import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, getStoredToken, setStoredToken } from "../api/client";
import type { FeatureFlagOut, UserSummary } from "../api/types";

interface AuthContextValue {
  user: UserSummary | null;
  loading: boolean;
  ratingsVersion: number;
  skippedGenres: string[];
  features: Record<string, FeatureFlagOut>;
  isFeatureEnabled: (key: string) => boolean;
  setSession: (token: string, user: UserSummary) => void;
  refreshUser: () => Promise<void>;
  bumpRatingsVersion: () => void;
  setSkippedGenres: (genres: string[]) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);
const GENRES_KEY = "hmr_skipped_genres";

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [ratingsVersion, setRatingsVersion] = useState<number>(0);
  const [features, setFeatures] = useState<Record<string, FeatureFlagOut>>({});
  const [skippedGenres, setSkippedGenresState] = useState<string[]>(() => {
    try {
      const raw = window.localStorage.getItem(GENRES_KEY);
      return raw ? (JSON.parse(raw) as string[]) : [];
    } catch {
      return [];
    }
  });

  const setSkippedGenres = useCallback((genres: string[]) => {
    setSkippedGenresState(genres);
    try {
      window.localStorage.setItem(GENRES_KEY, JSON.stringify(genres));
    } catch {
      // ignore
    }
  }, []);

  const isFeatureEnabled = useCallback(
    (key: string) => {
      // Default true only if feature endpoint hasn't returned flags yet (tests/older backends)
      if (!(key in features)) return true;
      return features[key].enabled;
    },
    [features]
  );

  const refreshUser = useCallback(async () => {
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const me = await api.me();
      setUser(me);
    } catch {
      setStoredToken(null);
      setUser(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshUser();
    void api
      .features()
      .then((res) => {
        const map: Record<string, FeatureFlagOut> = {};
        for (const f of res.flags) map[f.key] = f;
        setFeatures(map);
      })
      .catch(() => {
        // Keep graceful defaults if feature registry unreachable
      });
  }, [refreshUser]);

  const setSession = useCallback((token: string, nextUser: UserSummary) => {
    setStoredToken(token);
    setUser(nextUser);
    setLoading(false);
  }, []);

  const bumpRatingsVersion = useCallback(() => {
    setRatingsVersion((v) => v + 1);
  }, []);

  const logout = useCallback(() => {
    setStoredToken(null);
    setUser(null);
    setSkippedGenres([]);
    setRatingsVersion(0);
  }, [setSkippedGenres]);

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        ratingsVersion,
        skippedGenres,
        features,
        isFeatureEnabled,
        setSession,
        refreshUser,
        bumpRatingsVersion,
        setSkippedGenres,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
