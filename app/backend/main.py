"""FastAPI backend for the Hybrid Movie Recommendation Engine demo app.

- Models & serving bundle are loaded ONCE at start-up via ``lifespan``.
- App users (``users`` table) are strictly separate from MovieLens user IDs.
- Argon2id password hashing, expiring JWT tokens, CORS allow-list, rate limiting,
  pagination, structured JSON errors, secrets from environment variables.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from app.backend.db import Base, get_db, make_engine, make_session_factory
from app.backend.errors import register_error_handlers
from app.backend.features import require_feature
from app.backend.logging_mw import RequestLoggingMiddleware
from app.backend.models import Feedback, Movie, Rating, RecommendationLog, User, WatchlistItem
from app.backend.rate_limit import RateLimitMiddleware, SlidingWindowRateLimiter
from app.backend.schemas import (
    AccountDeletedResponse,
    FeatureFlagOut,
    FeaturesResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    GroupRecommendRequest,
    HealthResponse,
    LoginRequest,
    ModelInfoResponse,
    MoodPresetOut,
    MovieCard,
    MovieDetail,
    PaginatedResponse,
    RatingCreateRequest,
    RatingResponse,
    RatingUpdateRequest,
    ReasonOut,
    RecommendationOut,
    RecommendationsResponse,
    RegisterRequest,
    SemanticSearchItem,
    SemanticSearchRequest,
    SemanticSearchResponse,
    SimilarMovieItem,
    SurpriseMeResponse,
    TokenResponse,
    TrendsResponse,
    UserSummary,
    WatchlistAddRequest,
    WatchlistItemResponse,
    make_page,
)
from app.backend.security import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    verify_password,
)
from app.backend.services import (
    compute_similar_movies,
    get_onboarding_movies,
    load_trends_payload,
    movie_to_card,
    seed_movies_if_empty,
    split_pipe,
)
from app.backend.services_features import (
    MOOD_PRESETS,
    compute_group_recommendations,
    compute_taste_profile,
    filter_movie_ids_by_mood,
    load_admin_model_comparison,
    pick_surprise_movie,
    semantic_search_movies,
)
from app.backend.settings import Settings, get_settings
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import and_, delete, func, or_, select, text
from sqlalchemy.orm import Session

from recsys.logger import get_logger
from recsys.serve import OnlineRecommender, RecommendationFilters, ServingBundle, load_serving_bundle

logger = get_logger("app.backend.main")


def _build_user_summary(db: Session, user: User) -> UserSummary:
    r_cnt = int(db.scalar(select(func.count(Rating.id)).where(Rating.user_id == user.id)) or 0)
    w_cnt = int(db.scalar(select(func.count(WatchlistItem.id)).where(WatchlistItem.user_id == user.id)) or 0)
    h_cnt = int(
        db.scalar(
            select(func.count(Feedback.id)).where(
                and_(Feedback.user_id == user.id, Feedback.action.in_(("hide", "not_interested")))
            )
        )
        or 0
    )
    return UserSummary(
        id=user.id,
        email=user.email,
        username=user.username,
        preferred_genres=split_pipe(user.preferred_genres),
        created_at=user.created_at,
        ratings_count=r_cnt,
        watchlist_count=w_cnt,
        hidden_count=h_cnt,
    )


def _require_recommender(request: Request) -> tuple[ServingBundle, OnlineRecommender]:
    bundle: ServingBundle | None = getattr(request.app.state, "bundle", None)
    recommender: OnlineRecommender | None = getattr(request.app.state, "recommender", None)
    if bundle is None or recommender is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation model bundle is not loaded on this server.",
        )
    return bundle, recommender


def create_app(
    *,
    settings: Settings | None = None,
    bundle_override: ServingBundle | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    limiter = SlidingWindowRateLimiter(window_seconds=60.0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(cfg.database_url)
        session_factory = make_session_factory(engine)
        # Ensure tables exist in dev/test; prod deploys run `alembic upgrade head`.
        Base.metadata.create_all(bind=engine)

        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.rate_limiter = limiter
        app.state.bundle = None
        app.state.recommender = None

        # Load versioned serving bundle ONCE at start-up
        bundle: ServingBundle | None = bundle_override
        if bundle is None and cfg.serve_bundle_dir.exists():
            try:
                bundle = load_serving_bundle(
                    cfg.serve_bundle_dir,
                    require_no_demographics=cfg.require_no_demographics,
                    verify_hashes=False,
                )
                logger.info(
                    "Loaded serving bundle %s v%s (%s, uses_demo=%s)",
                    bundle.dataset_name,
                    bundle.bundle_version,
                    bundle.active_model_file,
                    bundle.active_model_uses_demographics,
                )
            except Exception as exc:
                logger.error("Failed to load serving bundle from %s: %s", cfg.serve_bundle_dir, exc)

        if bundle is not None:
            app.state.bundle = bundle
            app.state.recommender = OnlineRecommender(bundle)
            if cfg.auto_seed_movies:
                with session_factory() as db:
                    seed_movies_if_empty(db, bundle, overviews_parquet=cfg.overviews_parquet)
        else:
            logger.warning("Serving bundle not found at %s; recommendation endpoints will return 503.", cfg.serve_bundle_dir)

        yield
        engine.dispose()

    app = FastAPI(
        title="Hybrid Movie Recommendation Engine API",
        version="1.0.0",
        description=(
            "Final-year research demo backend serving a two-stage hybrid movie recommender "
            "(Stage 1 CF + content + graph -> Stage 2 LightGBM LambdaRank + TreeSHAP reasons). "
            "App users are strictly separate from MovieLens user IDs."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.rate_limiter = limiter

    register_error_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    app.add_middleware(
        RateLimitMiddleware,
        limiter=limiter,
        default_limit=cfg.rate_limit_per_minute,
        auth_limit=cfg.auth_rate_limit_per_minute,
    )
    app.add_middleware(RequestLoggingMiddleware)

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    def _health_impl(request: Request, db: Session) -> HealthResponse:
        db_ok = True
        try:
            db.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        b: ServingBundle | None = getattr(request.app.state, "bundle", None)
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            service="hybrid-movie-recommendation",
            database_ok=db_ok,
            model_loaded=b is not None,
            bundle_version=b.bundle_version if b is not None else None,
        )

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_root(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
        """Liveness & readiness check."""
        return _health_impl(request, db)

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
    def health_v1(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
        """Versioned liveness & readiness check."""
        return _health_impl(request, db)

    # ------------------------------------------------------------------
    # Auth & Account Lifecycle
    # ------------------------------------------------------------------
    @app.post("/api/v1/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED, tags=["Auth"])
    def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)) -> TokenResponse:
        """Create a brand-new app user account (disjoint from MovieLens IDs) with Argon2id password hash."""
        existing = db.scalar(
            select(User).where(or_(User.email == payload.email, User.username == payload.username))
        )
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with that email or username already exists.",
            )
        user = User(
            email=payload.email,
            username=payload.username,
            password_hash=hash_password(payload.password),
            preferred_genres="|".join(g.strip() for g in payload.preferred_genres if g.strip()),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        token, ttl = create_access_token(user.id, request.app.state.settings)
        return TokenResponse(access_token=token, expires_in_seconds=ttl, user=_build_user_summary(db, user))

    @app.post("/api/v1/auth/login", response_model=TokenResponse, tags=["Auth"])
    def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)) -> TokenResponse:
        """Authenticate an app user and issue an expiring JWT bearer token."""
        user = db.scalar(select(User).where(User.email == payload.email))
        if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        token, ttl = create_access_token(user.id, request.app.state.settings)
        return TokenResponse(access_token=token, expires_in_seconds=ttl, user=_build_user_summary(db, user))

    @app.post("/api/v1/auth/guest-demo", response_model=TokenResponse, tags=["Auth"])
    def guest_demo_login(request: Request, db: Session = Depends(get_db)) -> TokenResponse:
        """Create or refresh a dedicated guest demo account with 10 curated sample ratings for the viva."""
        import secrets as _sec

        demo_email = "guest.demo@cinehybrid.local"
        user = db.scalar(select(User).where(User.email == demo_email))
        if user is None:
            user = User(
                email=demo_email,
                username="guest_demo",
                password_hash=hash_password(_sec.token_urlsafe(24)),
                preferred_genres="Sci-Fi|Adventure|Drama",
            )
            db.add(user)
            db.commit()
            db.refresh(user)
        # Ensure sample ratings exist across popular Sci-Fi/Adventure/Drama titles
        existing_cnt = int(db.scalar(select(func.count(Rating.id)).where(Rating.user_id == user.id)) or 0)
        if existing_cnt == 0:
            starters = db.scalars(select(Movie).order_by(Movie.train_pop.desc()).limit(10)).all()
            sample_scores = [5.0, 4.5, 5.0, 4.0, 4.5, 3.5, 4.5, 2.5, 4.0, 5.0]
            for mv, sc in zip(starters, sample_scores, strict=False):
                db.add(Rating(user_id=user.id, movie_id=mv.movie_id, rating=sc))
            db.commit()
        token, ttl = create_access_token(user.id, request.app.state.settings)
        return TokenResponse(access_token=token, expires_in_seconds=ttl, user=_build_user_summary(db, user))

    @app.get("/api/v1/auth/me", response_model=UserSummary, tags=["Auth"])
    def get_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> UserSummary:
        """Return the authenticated user's profile and interaction counts."""
        return _build_user_summary(db, user)

    @app.delete("/api/v1/auth/me", response_model=AccountDeletedResponse, tags=["Auth"])
    def delete_me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> AccountDeletedResponse:
        """Permanently delete the authenticated user account and all associated data."""
        uid = user.id
        # Explicit child deletes for safety on dialects/configs without FK cascade enabled
        db.execute(delete(RecommendationLog).where(RecommendationLog.user_id == uid))
        db.execute(delete(Feedback).where(Feedback.user_id == uid))
        db.execute(delete(WatchlistItem).where(WatchlistItem.user_id == uid))
        db.execute(delete(Rating).where(Rating.user_id == uid))
        db.delete(user)
        db.commit()
        return AccountDeletedResponse(
            deleted=True,
            user_id=uid,
            message="Account and all associated ratings, watchlist items, feedback, and logs deleted.",
        )

    # ------------------------------------------------------------------
    # Movies, Similar Movies & Onboarding
    # ------------------------------------------------------------------
    @app.get("/api/v1/movies/search", response_model=PaginatedResponse[MovieCard], tags=["Movies"])
    def search_movies(
        q: str | None = Query(default=None, max_length=120),
        genre: str | None = Query(default=None, max_length=40),
        min_year: int | None = Query(default=None, ge=1880, le=2100),
        max_year: int | None = Query(default=None, ge=1880, le=2100),
        has_overview: bool | None = Query(default=None),
        sort: str = Query(default="popularity", pattern="^(popularity|rating|year_desc|title)$"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        db: Session = Depends(get_db),
    ) -> PaginatedResponse[MovieCard]:
        """Search and filter the movie catalog with pagination."""
        if min_year is not None and max_year is not None and min_year > max_year:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="min_year cannot exceed max_year.")
        stmt = select(Movie)
        cnt_stmt = select(func.count(Movie.movie_id))
        conds = []
        if q and q.strip():
            like = f"%{q.strip().lower()}%"
            conds.append(func.lower(Movie.title).like(like))
        if genre and genre.strip():
            conds.append(func.lower(Movie.genres).like(f"%{genre.strip().lower()}%"))
        if min_year is not None:
            conds.append(Movie.year >= min_year)
        if max_year is not None:
            conds.append(Movie.year <= max_year)
        if has_overview is not None:
            conds.append(Movie.has_overview == has_overview)
        if conds:
            stmt = stmt.where(*conds)
            cnt_stmt = cnt_stmt.where(*conds)

        order_map = {
            "popularity": (Movie.train_pop.desc(), Movie.shrunk_mean.desc()),
            "rating": (Movie.shrunk_mean.desc(), Movie.train_pop.desc()),
            "year_desc": (Movie.year.desc(), Movie.train_pop.desc()),
            "title": (Movie.title.asc(),),
        }
        total = int(db.scalar(cnt_stmt) or 0)
        offset = (page - 1) * page_size
        rows = db.scalars(stmt.order_by(*order_map[sort]).offset(offset).limit(page_size)).all()
        return make_page([movie_to_card(m) for m in rows], total, page, page_size)

    @app.get("/api/v1/movies/suggest", response_model=list[MovieCard], tags=["Movies"])
    def suggest_movies(
        q: str = Query(..., min_length=1, max_length=80),
        limit: int = Query(default=6, ge=1, le=12),
        db: Session = Depends(get_db),
    ) -> list[MovieCard]:
        """Fast instant-search title suggestions ordered by popularity."""
        like = f"%{q.strip().lower()}%"
        rows = db.scalars(
            select(Movie)
            .where(func.lower(Movie.title).like(like))
            .order_by(Movie.train_pop.desc(), Movie.shrunk_mean.desc())
            .limit(limit)
        ).all()
        return [movie_to_card(m) for m in rows]

    @app.get("/api/v1/onboarding", response_model=list[MovieCard], tags=["Movies"])
    def onboarding_movies(
        count: int = Query(default=12, ge=4, le=36),
        db: Session = Depends(get_db),
    ) -> list[MovieCard]:
        """Curated genre-diverse starter movies for brand-new user onboarding."""
        return get_onboarding_movies(db, count=count)

    @app.get("/api/v1/movies/{movie_id}", response_model=MovieDetail, tags=["Movies"])
    def get_movie_detail(
        movie_id: int,
        user: User | None = Depends(get_optional_user),
        db: Session = Depends(get_db),
    ) -> MovieDetail:
        """Movie detail with plot attribution (CC BY-SA 4.0 when Wikipedia overview exists)."""
        mv = db.get(Movie, movie_id)
        if mv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found.")
        u_rating: float | None = None
        in_wl = False
        u_fb: list[str] = []
        if user is not None:
            rt = db.scalar(select(Rating).where(and_(Rating.user_id == user.id, Rating.movie_id == movie_id)))
            u_rating = float(rt.rating) if rt is not None else None
            wl = db.scalar(select(WatchlistItem).where(and_(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == movie_id)))
            in_wl = wl is not None
            fb_rows = db.scalars(select(Feedback).where(and_(Feedback.user_id == user.id, Feedback.movie_id == movie_id))).all()
            u_fb = sorted({f.action for f in fb_rows})

        card = movie_to_card(mv)
        return MovieDetail(
            **card.model_dump(),
            overview_text=mv.overview_text,
            overview_source_url=mv.source_url,
            overview_license="CC BY-SA 4.0" if mv.has_overview and mv.source_url else None,
            user_rating=u_rating,
            in_watchlist=in_wl,
            user_feedback=u_fb,
        )

    @app.get("/api/v1/movies/{movie_id}/similar", response_model=list[SimilarMovieItem], tags=["Movies"])
    def get_similar_movies(
        movie_id: int,
        limit: int = Query(default=10, ge=1, le=50),
        request: Request = None,  # type: ignore[assignment]
        db: Session = Depends(get_db),
    ) -> list[SimilarMovieItem]:
        """Return content-similar movies (MiniLM embeddings cosine, fallback TF-IDF)."""
        mv = db.get(Movie, movie_id)
        if mv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found.")
        bundle, _ = _require_recommender(request)
        return compute_similar_movies(db, bundle, movie_id, limit=limit)

    # ------------------------------------------------------------------
    # Ratings (create/upsert, list, edit, delete)
    # ------------------------------------------------------------------
    @app.get("/api/v1/ratings", response_model=PaginatedResponse[RatingResponse], tags=["Ratings"])
    def list_ratings(
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> PaginatedResponse[RatingResponse]:
        total = int(db.scalar(select(func.count(Rating.id)).where(Rating.user_id == user.id)) or 0)
        rows = db.execute(
            select(Rating, Movie)
            .join(Movie, Rating.movie_id == Movie.movie_id)
            .where(Rating.user_id == user.id)
            .order_by(Rating.updated_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
        items = [
            RatingResponse(movie_id=rt.movie_id, rating=rt.rating, updated_at=rt.updated_at, movie=movie_to_card(mv))
            for rt, mv in rows
        ]
        return make_page(items, total, page, page_size)

    @app.post("/api/v1/ratings", response_model=RatingResponse, status_code=status.HTTP_201_CREATED, tags=["Ratings"])
    def upsert_rating(
        payload: RatingCreateRequest,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> RatingResponse:
        mv = db.get(Movie, payload.movie_id)
        if mv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {payload.movie_id} not found.")
        rt = db.scalar(select(Rating).where(and_(Rating.user_id == user.id, Rating.movie_id == payload.movie_id)))
        if rt is None:
            rt = Rating(user_id=user.id, movie_id=payload.movie_id, rating=payload.rating)
            db.add(rt)
        else:
            rt.rating = payload.rating
        db.commit()
        db.refresh(rt)
        return RatingResponse(movie_id=rt.movie_id, rating=rt.rating, updated_at=rt.updated_at, movie=movie_to_card(mv))

    @app.patch("/api/v1/ratings/{movie_id}", response_model=RatingResponse, tags=["Ratings"])
    def update_rating(
        movie_id: int,
        payload: RatingUpdateRequest,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> RatingResponse:
        rt = db.scalar(select(Rating).where(and_(Rating.user_id == user.id, Rating.movie_id == movie_id)))
        if rt is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Rating for movie {movie_id} not found.")
        rt.rating = payload.rating
        db.commit()
        db.refresh(rt)
        mv = db.get(Movie, movie_id)
        assert mv is not None
        return RatingResponse(movie_id=rt.movie_id, rating=rt.rating, updated_at=rt.updated_at, movie=movie_to_card(mv))

    @app.delete("/api/v1/ratings/{movie_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Ratings"])
    def delete_rating(
        movie_id: int,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> None:
        rt = db.scalar(select(Rating).where(and_(Rating.user_id == user.id, Rating.movie_id == movie_id)))
        if rt is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Rating for movie {movie_id} not found.")
        db.delete(rt)
        db.commit()

    # ------------------------------------------------------------------
    # Recommendations (stateless online fold-in + truthful reasons + audit log)
    # ------------------------------------------------------------------
    @app.get("/api/v1/recommendations", response_model=RecommendationsResponse, tags=["Recommendations"])
    def get_recommendations(
        request: Request,
        n: int = Query(default=10, ge=1, le=50),
        genres: str | None = Query(default=None, description="Comma-separated genre filter, e.g. Sci-Fi,Thriller"),
        mood: str | None = Query(default=None, description="Tag-based mood/theme preset key (feature-flagged)"),
        min_year: int | None = Query(default=None, ge=1880, le=2100),
        max_year: int | None = Query(default=None, ge=1880, le=2100),
        has_overview_only: bool = Query(default=False),
        diversity_lambda: float | None = Query(default=None, gt=0.0, le=1.0),
        calibration_beta: float | None = Query(default=None, ge=0.0, le=1.0),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> RecommendationsResponse:
        if min_year is not None and max_year is not None and min_year > max_year:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="min_year cannot exceed max_year.")
        if diversity_lambda is not None and diversity_lambda < 1.0:
            require_feature(request, "discovery_slider")
        if mood and mood.strip():
            require_feature(request, "mood_filters")
        bundle, recommender = _require_recommender(request)

        # Pull current app user's ratings (strictly separate from MovieLens user IDs!)
        r_rows = db.scalars(select(Rating).where(Rating.user_id == user.id)).all()
        user_ratings = [
            {
                "movie_id": r.movie_id,
                "rating": float(r.rating),
                "timestamp": int(r.updated_at.timestamp()) if r.updated_at else None,
            }
            for r in r_rows
        ]
        # Exclude hidden / not_interested / seen_it feedback movies
        hidden_rows = db.scalars(
            select(Feedback.movie_id).where(
                and_(Feedback.user_id == user.id, Feedback.action.in_(("hide", "not_interested", "seen_it")))
            )
        ).all()
        hidden_ids = sorted({int(mid) for mid in hidden_rows})

        genre_list = [g.strip() for g in genres.split(",") if g.strip()] if genres else None
        if not genre_list and not user_ratings and user.preferred_genres and not (mood and mood.strip()):
            genre_list = split_pipe(user.preferred_genres)

        # If mood preset given, restrict candidates by excluding movies outside that mood set
        effective_hidden = list(hidden_ids)
        if mood and mood.strip():
            if mood.strip().lower() not in MOOD_PRESETS:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unknown mood preset '{mood}'.")
            allowed_mood = filter_movie_ids_by_mood(bundle, mood)
            if allowed_mood:
                mood_excluded = [int(mid) for mid in bundle.movie_id_to_idx if mid not in allowed_mood]
                effective_hidden = sorted(set(effective_hidden).union(mood_excluded))

        flt = RecommendationFilters(
            genres=genre_list,
            min_year=min_year,
            max_year=max_year,
            hidden_movie_ids=effective_hidden,
            has_overview_only=has_overview_only,
            diversity_lambda=diversity_lambda,
            calibration_beta=calibration_beta,
        )
        items = recommender.recommend(user_ratings, filters=flt, n=n)
        fallback_used = len(user_ratings) == 0

        # Audit log
        log = RecommendationLog(
            user_id=user.id,
            bundle_version=bundle.bundle_version,
            n_requested=n,
            n_returned=len(items),
            filters_json=json.dumps(
                {
                    "genres": genre_list,
                    "min_year": min_year,
                    "max_year": max_year,
                    "has_overview_only": has_overview_only,
                    "diversity_lambda": diversity_lambda,
                    "calibration_beta": calibration_beta,
                }
            ),
            recommended_movie_ids_json=json.dumps([it.movie_id for it in items]),
            latency_ms=float(recommender.last_latency_ms_),
            fallback_used=fallback_used,
        )
        db.add(log)
        db.commit()

        return RecommendationsResponse(
            items=[
                RecommendationOut(
                    rank=it.rank,
                    movie_id=it.movie_id,
                    title=it.title,
                    year=it.year,
                    genres=it.genres,
                    score=it.score,
                    has_overview=it.has_overview,
                    train_pop=it.train_pop,
                    shrunk_mean=it.shrunk_mean,
                    reasons=[ReasonOut(kind=r.kind, text=r.text, detail=r.detail) for r in it.reasons],
                )
                for it in items
            ],
            fallback_used=fallback_used,
            excluded_rated_count=len(user_ratings),
            excluded_hidden_count=len(hidden_ids),
            latency_ms=float(recommender.last_latency_ms_),
            bundle_version=bundle.bundle_version,
            model_file=bundle.active_model_file,
        )

    # ------------------------------------------------------------------
    # Watchlist
    # ------------------------------------------------------------------
    @app.get("/api/v1/watchlist", response_model=PaginatedResponse[WatchlistItemResponse], tags=["Watchlist"])
    def list_watchlist(
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> PaginatedResponse[WatchlistItemResponse]:
        total = int(db.scalar(select(func.count(WatchlistItem.id)).where(WatchlistItem.user_id == user.id)) or 0)
        rows = db.execute(
            select(WatchlistItem, Movie)
            .join(Movie, WatchlistItem.movie_id == Movie.movie_id)
            .where(WatchlistItem.user_id == user.id)
            .order_by(WatchlistItem.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
        items = [WatchlistItemResponse(movie_id=wl.movie_id, created_at=wl.created_at, movie=movie_to_card(mv)) for wl, mv in rows]
        return make_page(items, total, page, page_size)

    @app.post("/api/v1/watchlist", response_model=WatchlistItemResponse, status_code=status.HTTP_201_CREATED, tags=["Watchlist"])
    def add_to_watchlist(
        payload: WatchlistAddRequest,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> WatchlistItemResponse:
        mv = db.get(Movie, payload.movie_id)
        if mv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {payload.movie_id} not found.")
        wl = db.scalar(select(WatchlistItem).where(and_(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == payload.movie_id)))
        if wl is None:
            wl = WatchlistItem(user_id=user.id, movie_id=payload.movie_id)
            db.add(wl)
            db.commit()
            db.refresh(wl)
        return WatchlistItemResponse(movie_id=wl.movie_id, created_at=wl.created_at, movie=movie_to_card(mv))

    @app.delete("/api/v1/watchlist/{movie_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Watchlist"])
    def remove_from_watchlist(
        movie_id: int,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> None:
        wl = db.scalar(select(WatchlistItem).where(and_(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == movie_id)))
        if wl is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} is not on watchlist.")
        db.delete(wl)
        db.commit()

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------
    @app.get("/api/v1/feedback", response_model=PaginatedResponse[FeedbackResponse], tags=["Feedback"])
    def list_feedback(
        action: str | None = Query(default=None, max_length=32),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> PaginatedResponse[FeedbackResponse]:
        conds = [Feedback.user_id == user.id]
        if action:
            conds.append(Feedback.action == action)
        total = int(db.scalar(select(func.count(Feedback.id)).where(*conds)) or 0)
        rows = db.scalars(
            select(Feedback).where(*conds).order_by(Feedback.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
        ).all()
        items = [
            FeedbackResponse(id=f.id, movie_id=f.movie_id, action=f.action, note=f.note, created_at=f.created_at)
            for f in rows
        ]
        return make_page(items, total, page, page_size)

    @app.post("/api/v1/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED, tags=["Feedback"])
    def create_feedback(
        payload: FeedbackCreateRequest,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> FeedbackResponse:
        mv = db.get(Movie, payload.movie_id)
        if mv is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {payload.movie_id} not found.")
        fb = db.scalar(
            select(Feedback).where(
                and_(Feedback.user_id == user.id, Feedback.movie_id == payload.movie_id, Feedback.action == payload.action)
            )
        )
        if fb is None:
            fb = Feedback(user_id=user.id, movie_id=payload.movie_id, action=payload.action, note=payload.note)
            db.add(fb)
        else:
            fb.note = payload.note
        db.commit()
        db.refresh(fb)
        return FeedbackResponse(id=fb.id, movie_id=fb.movie_id, action=fb.action, note=fb.note, created_at=fb.created_at)

    @app.delete("/api/v1/feedback/{movie_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Feedback"])
    def delete_feedback(
        movie_id: int,
        action: str | None = Query(default=None, max_length=32),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> None:
        conds = [Feedback.user_id == user.id, Feedback.movie_id == movie_id]
        if action:
            conds.append(Feedback.action == action)
        rows = db.scalars(select(Feedback).where(*conds)).all()
        if not rows:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No feedback found for movie {movie_id}.")
        for r in rows:
            db.delete(r)
        db.commit()

    # ------------------------------------------------------------------
    # Trends & Model Info
    # ------------------------------------------------------------------
    @app.get("/api/v1/trends", response_model=TrendsResponse, tags=["Insights"])
    def get_trends(request: Request, db: Session = Depends(get_db)) -> TrendsResponse:
        """Descriptive historical EDA trends from ML-20M (never fed to model selection)."""
        require_feature(request, "trends_dashboard")
        return load_trends_payload(request.app.state.settings.eda_stats_json, db)

    # ------------------------------------------------------------------
    # Feature Flags & 9 Optional Features
    # ------------------------------------------------------------------
    @app.get("/api/v1/features", response_model=FeaturesResponse, tags=["Features"])
    def get_features(request: Request) -> FeaturesResponse:
        """Return active feature flags and their evaluation status ('evaluated' vs 'demo-only')."""
        flags = request.app.state.settings.features
        return FeaturesResponse(flags=[FeatureFlagOut(**item) for item in flags.to_payload()])

    @app.get("/api/v1/moods", response_model=list[MoodPresetOut], tags=["Features"])
    def get_moods(request: Request) -> list[MoodPresetOut]:
        """Curated tag-driven mood/theme presets (feature: mood_filters, demo-only)."""
        require_feature(request, "mood_filters")
        return [
            MoodPresetOut(key=k, label=v["label"], tags=list(v["tags"]), genres=list(v["genres"]))
            for k, v in MOOD_PRESETS.items()
        ]

    @app.post("/api/v1/search/semantic", response_model=SemanticSearchResponse, tags=["Features"])
    def post_semantic_search(
        payload: SemanticSearchRequest,
        request: Request,
        db: Session = Depends(get_db),
    ) -> SemanticSearchResponse:
        """Natural-language movie search via sentence embeddings over plots (demo-only)."""
        require_feature(request, "nl_search")
        bundle, _ = _require_recommender(request)
        enc_override = getattr(request.app.state, "nl_encoder_override", None)
        use_st = getattr(request.app.state, "use_sentence_encoder", True)
        rows, enc_used = semantic_search_movies(
            db,
            bundle,
            payload.query,
            limit=payload.limit,
            use_sentence_encoder=use_st,
            encoder_override=enc_override,
        )
        return SemanticSearchResponse(
            status="demo-only",
            query=payload.query,
            encoder_used=enc_used,
            items=[SemanticSearchItem(**r) for r in rows],
        )

    @app.post("/api/v1/group/recommendations", tags=["Features"])
    def post_group_recommendations(
        payload: GroupRecommendRequest,
        request: Request,
    ) -> dict[str, Any]:
        """Group recommendations for 2–4 people comparing Average vs. Least-Misery (demo-only)."""
        require_feature(request, "group_recs")
        _, recommender = _require_recommender(request)
        members = [
            {"name": m.name, "ratings": [{"movie_id": r.movie_id, "rating": r.rating} for r in m.ratings]}
            for m in payload.members
        ]
        return compute_group_recommendations(
            recommender,
            members,
            genres=payload.genres or None,
            min_year=payload.min_year,
            max_year=payload.max_year,
            n=payload.n,
        )

    @app.get("/api/v1/taste-profile", tags=["Features"])
    def get_taste_profile(
        request: Request,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        """User genre mix, favorite release eras, and older-vs-recent taste drift (demo-only)."""
        require_feature(request, "taste_profile")
        bundle, _ = _require_recommender(request)
        rows = db.execute(
            select(Rating, Movie)
            .join(Movie, Rating.movie_id == Movie.movie_id)
            .where(Rating.user_id == user.id)
            .order_by(Rating.created_at.asc(), Rating.id.asc())
        ).all()
        items = [
            (float(rt.rating), mv.year, split_pipe(mv.genres), float(rt.created_at.timestamp()))
            for rt, mv in rows
        ]
        return compute_taste_profile(items, genre_vocab=bundle.genre_vocab)

    @app.get("/api/v1/admin/models", tags=["Insights"])
    def get_admin_models(request: Request) -> dict[str, Any]:
        """Side-by-side verified model metrics & Holm-corrected Wilcoxon tests (evaluated)."""
        require_feature(request, "admin_compare")
        repo_root = Path(__file__).resolve().parents[2]
        return load_admin_model_comparison(repo_root)

    @app.get("/api/v1/recommendations/surprise", response_model=SurpriseMeResponse, tags=["Recommendations"])
    def get_surprise_me(
        request: Request,
        genres: str | None = Query(default=None),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SurpriseMeResponse:
        """Return a relevant long-tail recommendation (feature: surprise_me, demo-only)."""
        require_feature(request, "surprise_me")
        _, recommender = _require_recommender(request)
        r_rows = db.scalars(select(Rating).where(Rating.user_id == user.id)).all()
        user_ratings = [{"movie_id": r.movie_id, "rating": float(r.rating)} for r in r_rows]
        hidden_rows = db.scalars(
            select(Feedback.movie_id).where(
                and_(Feedback.user_id == user.id, Feedback.action.in_(("hide", "not_interested", "seen_it")))
            )
        ).all()
        g_list = [g.strip() for g in genres.split(",") if g.strip()] if genres else None
        picked = pick_surprise_movie(recommender, user_ratings, sorted({int(m) for m in hidden_rows}), genres=g_list)
        if picked is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No suitable long-tail surprise movie found.")
        return SurpriseMeResponse(
            status=picked["status"],
            long_tail_threshold_pop=picked["long_tail_threshold_pop"],
            popularity_percentile=picked["popularity_percentile"],
            item=RecommendationOut(
                **{k: v for k, v in picked["item"].items() if k != "reasons"},
                reasons=[ReasonOut(**r) for r in picked["item"]["reasons"]],
            ),
        )

    @app.get("/api/v1/model/info", response_model=ModelInfoResponse, tags=["Insights"])
    def get_model_info(request: Request) -> ModelInfoResponse:
        """Metadata about the loaded versioned serving bundle and active LambdaMART ranker."""
        bundle, _ = _require_recommender(request)
        m = bundle.manifest
        return ModelInfoResponse(
            bundle_version=bundle.bundle_version,
            dataset_name=bundle.dataset_name,
            n_items=bundle.n_items,
            n_users_trained=int(m.get("n_users_trained", 0)),
            active_model_file=bundle.active_model_file,
            uses_demographics=bundle.active_model_uses_demographics,
            n_features=len(bundle.feature_cols),
            slot_names=list(bundle.slot_names),
            total_size_mb=m.get("total_size_mb"),
            created_at_utc=m.get("created_at_utc"),
            headline_metrics_note=(
                "Headline ML-20M protocol: per-user chronological 70/10/20 split, "
                "full-catalogue unseen ranking, relevant >= 4.0. "
                "See reports/MASTER_RESULTS.md and reports/rq_h_synthesis.md."
            ),
        )

    return app


def health() -> dict[str, str]:
    """Backwards-compatible liveness helper."""
    return {"status": "ok", "service": "hybrid-movie-recommendation"}


app = create_app()
