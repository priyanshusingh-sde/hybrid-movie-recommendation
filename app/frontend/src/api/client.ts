import type {
  AdminModelComparisonResponse,
  FeedbackAction,
  FeedbackResponse,
  FeaturesResponse,
  GroupRecommendResponse,
  ModelInfoResponse,
  MoodPresetOut,
  MovieCard,
  MovieDetail,
  PaginatedResponse,
  RatingResponse,
  RecommendationsResponse,
  SemanticSearchResponse,
  SimilarMovieItem,
  SurpriseMeResponse,
  TasteProfileResponse,
  TokenResponse,
  TrendsResponse,
  UserSummary,
  WatchlistItemResponse,
} from "./types";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");
const TOKEN_KEY = "hmr_access_token";

export class ApiError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function getStoredToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_KEY, token);
    } else {
      window.localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // ignore storage quota / privacy mode errors
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  { auth = true }: { auth?: boolean } = {}
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (auth) {
    const token = getStoredToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }

  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 204) {
    return undefined as unknown as T;
  }

  let body: unknown = null;
  const text = await res.text();
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = { error: { code: "invalid_json", message: text } };
    }
  }

  if (!res.ok) {
    const errObj =
      body && typeof body === "object" && "error" in body
        ? (body as { error: { code?: string; message?: string; details?: unknown } }).error
        : null;
    throw new ApiError(
      res.status,
      errObj?.code ?? "http_error",
      errObj?.message ?? `Request failed (${res.status})`,
      errObj?.details ?? null
    );
  }
  return body as T;
}

/** Short-TTL in-memory cache for recommendation responses, invalidated on any user mutation. */
export class RecommendationsCache {
  private readonly store = new Map<string, { ts: number; data: RecommendationsResponse }>();

  constructor(private readonly ttlMs: number = 60_000) {}

  get(key: string): RecommendationsResponse | null {
    const hit = this.store.get(key);
    if (!hit) return null;
    if (Date.now() - hit.ts >= this.ttlMs) {
      this.store.delete(key);
      return null;
    }
    return hit.data;
  }

  set(key: string, data: RecommendationsResponse): void {
    this.store.set(key, { ts: Date.now(), data });
  }

  clear(): void {
    this.store.clear();
  }
}

const recCache = new RecommendationsCache(60_000);

export function clearRecommendationsCache(): void {
  recCache.clear();
}

export const api = {
  register(payload: {
    email: string;
    username: string;
    password: string;
    preferred_genres?: string[];
  }): Promise<TokenResponse> {
    clearRecommendationsCache();
    return request<TokenResponse>(
      "/api/v1/auth/register",
      { method: "POST", body: JSON.stringify(payload) },
      { auth: false }
    );
  },

  login(payload: { email: string; password: string }): Promise<TokenResponse> {
    clearRecommendationsCache();
    return request<TokenResponse>(
      "/api/v1/auth/login",
      { method: "POST", body: JSON.stringify(payload) },
      { auth: false }
    );
  },

  guestDemo(): Promise<TokenResponse> {
    clearRecommendationsCache();
    return request<TokenResponse>("/api/v1/auth/guest-demo", { method: "POST" }, { auth: false });
  },

  me(): Promise<UserSummary> {
    return request<UserSummary>("/api/v1/auth/me");
  },

  deleteAccount(): Promise<{ deleted: boolean; user_id: number; message: string }> {
    return request("/api/v1/auth/me", { method: "DELETE" });
  },

  onboarding(count = 16): Promise<MovieCard[]> {
    return request<MovieCard[]>(`/api/v1/onboarding?count=${count}`, {}, { auth: false });
  },

  searchMovies(params: {
    q?: string;
    genre?: string;
    min_year?: number;
    max_year?: number;
    has_overview?: boolean;
    sort?: string;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedResponse<MovieCard>> {
    const qs = new URLSearchParams();
    if (params.q) qs.set("q", params.q);
    if (params.genre) qs.set("genre", params.genre);
    if (params.min_year) qs.set("min_year", String(params.min_year));
    if (params.max_year) qs.set("max_year", String(params.max_year));
    if (params.has_overview !== undefined) qs.set("has_overview", String(params.has_overview));
    if (params.sort) qs.set("sort", params.sort);
    qs.set("page", String(params.page ?? 1));
    qs.set("page_size", String(params.page_size ?? 20));
    return request<PaginatedResponse<MovieCard>>(`/api/v1/movies/search?${qs.toString()}`);
  },

  suggestMovies(q: string, limit = 6): Promise<MovieCard[]> {
    return request<MovieCard[]>(
      `/api/v1/movies/suggest?q=${encodeURIComponent(q)}&limit=${limit}`,
      {},
      { auth: false }
    );
  },

  movieDetail(movieId: number): Promise<MovieDetail> {
    return request<MovieDetail>(`/api/v1/movies/${movieId}`);
  },

  similarMovies(movieId: number, limit = 10): Promise<SimilarMovieItem[]> {
    return request<SimilarMovieItem[]>(`/api/v1/movies/${movieId}/similar?limit=${limit}`, {}, { auth: false });
  },

  listRatings(page = 1, pageSize = 20): Promise<PaginatedResponse<RatingResponse>> {
    return request<PaginatedResponse<RatingResponse>>(`/api/v1/ratings?page=${page}&page_size=${pageSize}`);
  },

  rateMovie(movieId: number, rating: number): Promise<RatingResponse> {
    clearRecommendationsCache();
    return request<RatingResponse>("/api/v1/ratings", {
      method: "POST",
      body: JSON.stringify({ movie_id: movieId, rating }),
    });
  },

  updateRating(movieId: number, rating: number): Promise<RatingResponse> {
    clearRecommendationsCache();
    return request<RatingResponse>(`/api/v1/ratings/${movieId}`, {
      method: "PATCH",
      body: JSON.stringify({ rating }),
    });
  },

  deleteRating(movieId: number): Promise<void> {
    clearRecommendationsCache();
    return request<void>(`/api/v1/ratings/${movieId}`, { method: "DELETE" });
  },

  async recommendations(params: {
    n?: number;
    genres?: string;
    mood?: string;
    min_year?: number;
    max_year?: number;
    has_overview_only?: boolean;
    diversity_lambda?: number;
    calibration_beta?: number;
    bypassCache?: boolean;
  } = {}): Promise<RecommendationsResponse> {
    const qs = new URLSearchParams();
    qs.set("n", String(params.n ?? 12));
    if (params.genres) qs.set("genres", params.genres);
    if (params.mood) qs.set("mood", params.mood);
    if (params.min_year) qs.set("min_year", String(params.min_year));
    if (params.max_year) qs.set("max_year", String(params.max_year));
    if (params.has_overview_only) qs.set("has_overview_only", "true");
    if (params.diversity_lambda !== undefined) qs.set("diversity_lambda", String(params.diversity_lambda));
    if (params.calibration_beta !== undefined) qs.set("calibration_beta", String(params.calibration_beta));
    const cacheKey = `${getStoredToken() ?? "anon"}|${qs.toString()}`;
    if (!params.bypassCache) {
      const hit = recCache.get(cacheKey);
      if (hit) {
        return hit;
      }
    }
    const data = await request<RecommendationsResponse>(`/api/v1/recommendations?${qs.toString()}`);
    recCache.set(cacheKey, data);
    return data;
  },

  listWatchlist(page = 1, pageSize = 20): Promise<PaginatedResponse<WatchlistItemResponse>> {
    return request<PaginatedResponse<WatchlistItemResponse>>(`/api/v1/watchlist?page=${page}&page_size=${pageSize}`);
  },

  addToWatchlist(movieId: number): Promise<WatchlistItemResponse> {
    return request<WatchlistItemResponse>("/api/v1/watchlist", {
      method: "POST",
      body: JSON.stringify({ movie_id: movieId }),
    });
  },

  removeFromWatchlist(movieId: number): Promise<void> {
    return request<void>(`/api/v1/watchlist/${movieId}`, { method: "DELETE" });
  },

  listFeedback(action?: string, page = 1, pageSize = 50): Promise<PaginatedResponse<FeedbackResponse>> {
    const qs = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
    if (action) qs.set("action", action);
    return request<PaginatedResponse<FeedbackResponse>>(`/api/v1/feedback?${qs.toString()}`);
  },

  sendFeedback(movieId: number, action: FeedbackAction, note?: string): Promise<FeedbackResponse> {
    clearRecommendationsCache();
    return request<FeedbackResponse>("/api/v1/feedback", {
      method: "POST",
      body: JSON.stringify({ movie_id: movieId, action, note }),
    });
  },

  deleteFeedback(movieId: number, action?: string): Promise<void> {
    clearRecommendationsCache();
    const qs = action ? `?action=${encodeURIComponent(action)}` : "";
    return request<void>(`/api/v1/feedback/${movieId}${qs}`, { method: "DELETE" });
  },

  trends(): Promise<TrendsResponse> {
    return request<TrendsResponse>("/api/v1/trends", {}, { auth: false });
  },

  modelInfo(): Promise<ModelInfoResponse> {
    return request<ModelInfoResponse>("/api/v1/model/info", {}, { auth: false });
  },

  features(): Promise<FeaturesResponse> {
    return request<FeaturesResponse>("/api/v1/features", {}, { auth: false });
  },

  moods(): Promise<MoodPresetOut[]> {
    return request<MoodPresetOut[]>("/api/v1/moods", {}, { auth: false });
  },

  semanticSearch(query: string, limit = 12): Promise<SemanticSearchResponse> {
    return request<SemanticSearchResponse>(
      "/api/v1/search/semantic",
      { method: "POST", body: JSON.stringify({ query, limit }) },
      { auth: false }
    );
  },

  groupRecommendations(payload: {
    members: Array<{ name: string; ratings: Array<{ movie_id: number; rating: number }> }>;
    n?: number;
    genres?: string[];
  }): Promise<GroupRecommendResponse> {
    return request<GroupRecommendResponse>(
      "/api/v1/group/recommendations",
      { method: "POST", body: JSON.stringify(payload) },
      { auth: false }
    );
  },

  tasteProfile(): Promise<TasteProfileResponse> {
    return request<TasteProfileResponse>("/api/v1/taste-profile");
  },

  adminModels(): Promise<AdminModelComparisonResponse> {
    return request<AdminModelComparisonResponse>("/api/v1/admin/models", {}, { auth: false });
  },

  surpriseMe(genres?: string): Promise<SurpriseMeResponse> {
    const qs = genres ? `?genres=${encodeURIComponent(genres)}` : "";
    return request<SurpriseMeResponse>(`/api/v1/recommendations/surprise${qs}`);
  },
};
