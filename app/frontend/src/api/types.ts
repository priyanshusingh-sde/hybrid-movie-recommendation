export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface UserSummary {
  id: number;
  email: string;
  username: string;
  preferred_genres: string[];
  created_at: string;
  ratings_count: number;
  watchlist_count: number;
  hidden_count: number;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_seconds: number;
  user: UserSummary;
}

export interface MovieCard {
  movie_id: number;
  title: string;
  year: number | null;
  genres: string[];
  has_overview: boolean;
  train_pop: number;
  shrunk_mean: number;
  imdb_id?: string | null;
  tmdb_id?: string | null;
  top_tags: string[];
}

export interface MovieDetail extends MovieCard {
  overview_text: string | null;
  overview_source_url: string | null;
  overview_license: string | null;
  user_rating: number | null;
  in_watchlist: boolean;
  user_feedback: string[];
}

export interface SimilarMovieItem {
  movie: MovieCard;
  similarity: number;
  method: string;
}

export interface RatingResponse {
  movie_id: number;
  rating: number;
  updated_at: string;
  movie: MovieCard;
}

export interface ReasonOut {
  kind: string;
  text: string;
  detail: Record<string, unknown>;
}

export interface RecommendationOut {
  rank: number;
  movie_id: number;
  title: string;
  year: number | null;
  genres: string[];
  score: number;
  has_overview: boolean;
  train_pop: number;
  shrunk_mean: number;
  reasons: ReasonOut[];
}

export interface RecommendationsResponse {
  items: RecommendationOut[];
  fallback_used: boolean;
  excluded_rated_count: number;
  excluded_hidden_count: number;
  latency_ms: number;
  bundle_version: string;
  model_file: string;
}

export interface WatchlistItemResponse {
  movie_id: number;
  created_at: string;
  movie: MovieCard;
}

export interface FeedbackResponse {
  id: number;
  movie_id: number;
  action: string;
  note: string | null;
  created_at: string;
}

export type FeedbackAction =
  | "hide"
  | "not_interested"
  | "seen_it"
  | "like"
  | "thumbs_up"
  | "thumbs_down"
  | "click";

export interface FeatureFlagOut {
  key: string;
  label: string;
  enabled: boolean;
  status: "evaluated" | "demo-only";
  description: string;
}

export interface FeaturesResponse {
  flags: FeatureFlagOut[];
}

export interface MoodPresetOut {
  key: string;
  label: string;
  tags: string[];
  genres: string[];
}

export interface SemanticSearchResponse {
  status: "demo-only" | "evaluated";
  query: string;
  encoder_used: string;
  items: Array<{ movie: MovieCard; score: number }>;
}

export interface GroupMemberItem {
  rank: number;
  movie_id: number;
  title: string;
  year: number | null;
  genres: string[];
  average_score: number;
  least_misery_score: number;
  fairness_spread: number;
  member_scores: Record<string, number>;
  train_pop: number;
}

export interface GroupRecommendResponse {
  status: "demo-only";
  members: string[];
  average: GroupMemberItem[];
  least_misery: GroupMemberItem[];
  overlap_count: number;
  avg_mean_spread: number;
  least_misery_mean_spread: number;
}

export interface TasteProfileResponse {
  status: "demo-only";
  total_ratings: number;
  mean_rating: number;
  genre_mix: Array<{ genre: string; count: number; share_pct: number; liked_count: number }>;
  favorite_eras: Array<{ decade: string; count: number; mean_rating: number }>;
  drift_detector: {
    method: string;
    js_divergence: number;
    year_shift: number;
    drift_detected: boolean;
    summary: string;
    older_count: number;
    recent_count: number;
    older_top_genres: string[];
    recent_top_genres: string[];
  };
}

export interface AdminModelRow {
  stage: string;
  experiment: string;
  model: string;
  "ndcg@10": number;
  ndcg_display: string;
  "recall@10": number | null;
  "recall@20": number | null;
  "coverage@10": number | null;
  "ild@10": number | null;
  "novelty@10": number | null;
  "gini@10": number | null;
}

export interface AdminModelComparisonResponse {
  status: "evaluated";
  protocol: string;
  source: string;
  models: AdminModelRow[];
  pairwise_stats: Array<{
    model_a: string;
    model_b: string;
    mean_diff: number;
    ci_95_low: number;
    ci_95_high: number;
    p_holm: number;
    significant_0_05: boolean;
  }>;
}

export interface SurpriseMeResponse {
  status: "demo-only";
  long_tail_threshold_pop: number;
  popularity_percentile: number;
  item: RecommendationOut;
}

export interface ModelInfoResponse {
  bundle_version: string;
  dataset_name: string;
  n_items: number;
  n_users_trained: number;
  active_model_file: string;
  uses_demographics: boolean;
  n_features: number;
  slot_names: string[];
  total_size_mb: number | null;
  created_at_utc: string | null;
  headline_metrics_note: string;
}

export interface TrendsResponse {
  descriptive_only: boolean;
  dataset: string;
  note: string;
  overview: Record<string, number | string>;
  rating_distribution: Record<string, number>;
  yearly_ratings: Array<Record<string, number | string>>;
  genre_shrunk_means: Array<{ genre: string; count: number; shrunk_mean: number; raw_mean?: number }>;
  top_rising_tags: Array<{ tag: string; early_count?: number; late_count?: number; delta?: number }>;
  top_falling_tags: Array<{ tag: string; early_count?: number; late_count?: number; delta?: number }>;
}

export const ALL_GENRES = [
  "Action",
  "Adventure",
  "Animation",
  "Children",
  "Comedy",
  "Crime",
  "Documentary",
  "Drama",
  "Fantasy",
  "Film-Noir",
  "Horror",
  "IMAX",
  "Musical",
  "Mystery",
  "Romance",
  "Sci-Fi",
  "Thriller",
  "War",
  "Western",
] as const;
