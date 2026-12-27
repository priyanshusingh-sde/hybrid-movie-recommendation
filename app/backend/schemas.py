"""Pydantic v2 request/response schemas with strict validation & pagination."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

FEEDBACK_ACTIONS = ("hide", "not_interested", "seen_it", "like", "thumbs_up", "thumbs_down", "click")
FeedbackAction = Literal["hide", "not_interested", "seen_it", "like", "thumbs_up", "thumbs_down", "click"]


class PaginatedResponse(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int


def make_page(items: list[T], total: int, page: int, page_size: int) -> PaginatedResponse[T]:
    tp = max(1, math.ceil(total / max(1, page_size)))
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, total_pages=tp)


# --- Auth ---
class RegisterRequest(BaseModel):
    email: str = Field(..., max_length=255)
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)
    preferred_genres: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("email")
    @classmethod
    def _val_email(cls, v: str) -> str:
        s = v.strip().lower()
        if not _EMAIL_RE.match(s):
            raise ValueError("Invalid email address format.")
        return s

    @field_validator("username")
    @classmethod
    def _val_username(cls, v: str) -> str:
        s = v.strip()
        if not _USERNAME_RE.match(s):
            raise ValueError("Username must be 3-32 chars (letters, numbers, _, ., -).")
        return s


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=255)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _norm_email(cls, v: str) -> str:
        return v.strip().lower()


class UserSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    username: str
    preferred_genres: list[str]
    created_at: datetime
    ratings_count: int = 0
    watchlist_count: int = 0
    hidden_count: int = 0


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserSummary


class AccountDeletedResponse(BaseModel):
    deleted: bool
    user_id: int
    message: str


# --- Movies ---
class MovieCard(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    has_overview: bool = False
    train_pop: float = 0.0
    shrunk_mean: float = 0.0
    imdb_id: str | None = None
    tmdb_id: str | None = None
    top_tags: list[str] = Field(default_factory=list)


class MovieDetail(MovieCard):
    overview_text: str | None = None
    overview_source_url: str | None = None
    overview_license: str | None = None
    user_rating: float | None = None
    in_watchlist: bool = False
    user_feedback: list[str] = Field(default_factory=list)


class SimilarMovieItem(BaseModel):
    movie: MovieCard
    similarity: float
    method: str


# --- Ratings ---
def _check_half_star(val: float) -> float:
    if not math.isfinite(val) or val < 0.5 or val > 5.0:
        raise ValueError("Rating must be between 0.5 and 5.0.")
    if abs((val * 2.0) - round(val * 2.0)) > 1e-6:
        raise ValueError("Rating must be in 0.5-star increments (e.g. 0.5, 1.0, ..., 5.0).")
    return round(val * 2.0) / 2.0


class RatingCreateRequest(BaseModel):
    movie_id: int = Field(..., ge=1)
    rating: float = Field(..., ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def _val_rating(cls, v: float) -> float:
        return _check_half_star(v)


class RatingUpdateRequest(BaseModel):
    rating: float = Field(..., ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def _val_rating(cls, v: float) -> float:
        return _check_half_star(v)


class RatingResponse(BaseModel):
    movie_id: int
    rating: float
    updated_at: datetime
    movie: MovieCard


# --- Recommendations ---
class ReasonOut(BaseModel):
    kind: str
    text: str
    detail: dict[str, Any] = Field(default_factory=dict)


class RecommendationOut(BaseModel):
    rank: int
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str]
    score: float
    has_overview: bool
    train_pop: float
    shrunk_mean: float
    reasons: list[ReasonOut]


class RecommendationsResponse(BaseModel):
    items: list[RecommendationOut]
    fallback_used: bool
    excluded_rated_count: int
    excluded_hidden_count: int
    latency_ms: float
    bundle_version: str
    model_file: str


# --- Watchlist ---
class WatchlistAddRequest(BaseModel):
    movie_id: int = Field(..., ge=1)


class WatchlistItemResponse(BaseModel):
    movie_id: int
    created_at: datetime
    movie: MovieCard


# --- Feedback ---
class FeedbackCreateRequest(BaseModel):
    movie_id: int = Field(..., ge=1)
    action: FeedbackAction
    note: str | None = Field(default=None, max_length=280)


class FeedbackResponse(BaseModel):
    id: int
    movie_id: int
    action: str
    note: str | None = None
    created_at: datetime


# --- Health / Model Info / Trends ---
class HealthResponse(BaseModel):
    status: str
    service: str
    database_ok: bool
    model_loaded: bool
    bundle_version: str | None = None


class ModelInfoResponse(BaseModel):
    bundle_version: str
    dataset_name: str
    n_items: int
    n_users_trained: int
    active_model_file: str
    uses_demographics: bool
    n_features: int
    slot_names: list[str]
    total_size_mb: float | None = None
    created_at_utc: str | None = None
    headline_metrics_note: str


class TrendsResponse(BaseModel):
    descriptive_only: bool
    dataset: str
    note: str
    overview: dict[str, Any] = Field(default_factory=dict)
    rating_distribution: dict[str, Any] = Field(default_factory=dict)
    yearly_ratings: list[dict[str, Any]] = Field(default_factory=list)
    genre_shrunk_means: list[dict[str, Any]] = Field(default_factory=list)
    top_rising_tags: list[dict[str, Any]] = Field(default_factory=list)
    top_falling_tags: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "evaluated"


# --- Feature Flags & 9 Optional Features ---
class FeatureFlagOut(BaseModel):
    key: str
    label: str
    enabled: bool
    status: Literal["evaluated", "demo-only"]
    description: str


class FeaturesResponse(BaseModel):
    flags: list[FeatureFlagOut]


class MoodPresetOut(BaseModel):
    key: str
    label: str
    tags: list[str]
    genres: list[str]


class SemanticSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=240)
    limit: int = Field(default=12, ge=1, le=50)


class SemanticSearchItem(BaseModel):
    movie: MovieCard
    score: float


class SemanticSearchResponse(BaseModel):
    status: str
    query: str
    encoder_used: str
    items: list[SemanticSearchItem]


class GroupMemberInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    ratings: list[RatingCreateRequest] = Field(default_factory=list, max_length=100)


class GroupRecommendRequest(BaseModel):
    members: list[GroupMemberInput] = Field(..., min_length=2, max_length=4)
    n: int = Field(default=8, ge=1, le=30)
    genres: list[str] = Field(default_factory=list, max_length=5)
    min_year: int | None = Field(default=None, ge=1880, le=2100)
    max_year: int | None = Field(default=None, ge=1880, le=2100)


class SurpriseMeResponse(BaseModel):
    status: str
    long_tail_threshold_pop: float
    popularity_percentile: float
    item: RecommendationOut
