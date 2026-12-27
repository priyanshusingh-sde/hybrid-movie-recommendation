"""Environment-driven backend settings (zero hardcoded production secrets)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.backend.features import FeatureFlags

from recsys.logger import get_logger

logger = get_logger("app.backend.settings")


def _load_dotenv_if_present(env_path: Path) -> None:
    """Minimal stdlib .env loader (never overrides variables already in os.environ)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class Settings:
    database_url: str
    jwt_secret_key: str
    jwt_algorithm: str
    jwt_expire_minutes: int
    cors_origins: tuple[str, ...]
    serve_bundle_dir: Path
    overviews_parquet: Path
    eda_stats_json: Path
    rate_limit_per_minute: int
    auth_rate_limit_per_minute: int
    auto_seed_movies: bool
    require_no_demographics: bool
    app_env: str
    features: FeatureFlags = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.features is None:
            object.__setattr__(self, "features", FeatureFlags.from_env())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    repo_root = Path(__file__).resolve().parents[2]
    _load_dotenv_if_present(repo_root / ".env")

    app_env = os.environ.get("APP_ENV", "development").strip().lower()
    jwt_secret = os.environ.get("JWT_SECRET_KEY", "").strip()
    if not jwt_secret:
        if app_env == "production":
            raise RuntimeError("JWT_SECRET_KEY environment variable must be set in production!")
        # Ephemeral dev/test secret so no real secret is ever checked into Git.
        jwt_secret = secrets.token_urlsafe(32)
        logger.warning("JWT_SECRET_KEY not set; generated ephemeral %s secret (tokens reset on restart).", app_env)

    raw_origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip() and o.strip() != "*")
    if not origins:
        origins = ("http://localhost:5173",)

    bundle_raw = os.environ.get("SERVE_BUNDLE_DIR", "artifacts/serve/ml-20m_v1.0.0")
    ov_raw = os.environ.get("OVERVIEWS_PARQUET", "data/processed/ml-20m/movie_overviews.parquet")
    eda_raw = os.environ.get("EDA_STATS_JSON", "reports/eda_stats.json")

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (repo_root / p)

    return Settings(
        database_url=os.environ.get("DATABASE_URL", f"sqlite:///{(repo_root / 'app_dev.db').as_posix()}"),
        jwt_secret_key=jwt_secret,
        jwt_algorithm=os.environ.get("JWT_ALGORITHM", "HS256"),
        jwt_expire_minutes=max(1, int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))),
        cors_origins=origins,
        serve_bundle_dir=_resolve(bundle_raw),
        overviews_parquet=_resolve(ov_raw),
        eda_stats_json=_resolve(eda_raw),
        rate_limit_per_minute=max(1, int(os.environ.get("RATE_LIMIT_PER_MINUTE", "120"))),
        auth_rate_limit_per_minute=max(1, int(os.environ.get("AUTH_RATE_LIMIT_PER_MINUTE", "30"))),
        auto_seed_movies=os.environ.get("AUTO_SEED_MOVIES", "true").strip().lower() in {"1", "true", "yes"},
        require_no_demographics=os.environ.get("REQUIRE_NO_DEMOGRAPHICS", "true").strip().lower() in {"1", "true", "yes"},
        app_env=app_env,
        features=FeatureFlags.from_env(),
    )
