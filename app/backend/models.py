"""SQLAlchemy ORM models for the HMR demo app (6 tables).

App users (``users``) are strictly separate from MovieLens user IDs.
Deleting a user cascades cleanly across ``ratings``, ``watchlist``, ``feedback``,
and ``recommendation_logs``.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.backend.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Application account table (completely disjoint from MovieLens user IDs)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    preferred_genres: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    ratings: Mapped[list[Rating]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)
    watchlist_items: Mapped[list[WatchlistItem]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)
    feedback_items: Mapped[list[Feedback]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)
    recommendation_logs: Mapped[list[RecommendationLog]] = relationship(back_populates="user", cascade="all, delete-orphan", passive_deletes=True)


class Movie(Base):
    """Catalog metadata seeded from the versioned serving bundle."""

    __tablename__ = "movies"

    movie_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    movie_idx: Mapped[int] = mapped_column(Integer, unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(512), index=True, nullable=False)
    clean_title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    year: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    genres: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    has_overview: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    overview_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    imdb_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    tmdb_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    top_tags: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    train_pop: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, index=True)
    shrunk_mean: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class Rating(Base):
    """App user rating (0.5 to 5.0 in half-star steps)."""

    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="uq_ratings_user_movie"),
        CheckConstraint("rating >= 0.5 AND rating <= 5.0", name="ck_ratings_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    movie_id: Mapped[int] = mapped_column(Integer, ForeignKey("movies.movie_id", ondelete="CASCADE"), index=True, nullable=False)
    rating: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    user: Mapped[User] = relationship(back_populates="ratings")
    movie: Mapped[Movie] = relationship()


class WatchlistItem(Base):
    """Saved movies a user wants to watch later."""

    __tablename__ = "watchlist"
    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_watchlist_user_movie"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    movie_id: Mapped[int] = mapped_column(Integer, ForeignKey("movies.movie_id", ondelete="CASCADE"), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    user: Mapped[User] = relationship(back_populates="watchlist_items")
    movie: Mapped[Movie] = relationship()


class Feedback(Base):
    """Explicit/implicit user feedback (hide, not_interested, like, thumbs_up, thumbs_down, click)."""

    __tablename__ = "feedback"
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", "action", name="uq_feedback_user_movie_action"),
        Index("ix_feedback_user_action", "user_id", "action"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    movie_id: Mapped[int] = mapped_column(Integer, ForeignKey("movies.movie_id", ondelete="CASCADE"), index=True, nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str | None] = mapped_column(String(280), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    user: Mapped[User] = relationship(back_populates="feedback_items")
    movie: Mapped[Movie] = relationship()


class RecommendationLog(Base):
    """Audit log of every served recommendation list (never stores secrets)."""

    __tablename__ = "recommendation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    bundle_version: Mapped[str] = mapped_column(String(32), nullable=False)
    n_requested: Mapped[int] = mapped_column(Integer, nullable=False)
    n_returned: Mapped[int] = mapped_column(Integer, nullable=False)
    filters_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    recommended_movie_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    user: Mapped[User] = relationship(back_populates="recommendation_logs")
