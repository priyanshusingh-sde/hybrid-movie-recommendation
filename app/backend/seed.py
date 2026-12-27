"""Idempotent database seed CLI (movies from mounted serving bundle + optional demo user)."""

from __future__ import annotations

import os
from pathlib import Path

from app.backend.db import Base, make_engine, make_session_factory
from app.backend.models import User
from app.backend.security import hash_password
from app.backend.services import seed_movies_if_empty
from app.backend.settings import get_settings
from sqlalchemy import select

from recsys.logger import get_logger
from recsys.serve import load_serving_bundle

logger = get_logger("app.backend.seed")


def seed_database(*, bundle_dir: Path | None = None) -> dict[str, int | bool]:
    settings = get_settings()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(bind=engine)
    sf = make_session_factory(engine)

    bdir = bundle_dir or settings.serve_bundle_dir
    movies_count = 0
    if bdir.exists() and (bdir / "manifest.json").exists():
        bundle = load_serving_bundle(
            bdir,
            require_no_demographics=settings.require_no_demographics,
            verify_hashes=False,
        )
        with sf() as db:
            movies_count = seed_movies_if_empty(db, bundle, overviews_parquet=settings.overviews_parquet)
    else:
        logger.warning("Serving bundle not found at %s; skipping movie catalog seed.", bdir)

    demo_created = False
    if os.environ.get("SEED_DEMO_USER", "false").strip().lower() in {"1", "true", "yes"}:
        demo_email = os.environ.get("DEMO_USER_EMAIL", "demo@example.com").strip().lower()
        demo_password = os.environ.get("DEMO_USER_PASSWORD", "").strip()
        if len(demo_password) < 8:
            logger.warning("SEED_DEMO_USER=true ignored because DEMO_USER_PASSWORD is missing or < 8 chars.")
        else:
            with sf() as db:
                existing = db.scalar(select(User).where(User.email == demo_email))
                if existing is None:
                    db.add(
                        User(
                            email=demo_email,
                            username=os.environ.get("DEMO_USER_NAME", "demo_viewer"),
                            password_hash=hash_password(demo_password),
                            preferred_genres="Sci-Fi|Drama",
                        )
                    )
                    db.commit()
                    demo_created = True
                    logger.info("Seeded optional demo user '%s'.", demo_email)

    engine.dispose()
    return {"movies_count": movies_count, "demo_user_created": demo_created}


if __name__ == "__main__":
    res = seed_database()
    logger.info("Seed complete: %s", res)
