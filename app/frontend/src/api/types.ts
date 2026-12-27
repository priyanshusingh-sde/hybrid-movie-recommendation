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
  | "like"
  | "thumbs_up"
  | "thumbs_down"
  | "click";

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
