"""Comprehensive API tests for app/backend (success, invalid input, auth, rate limit, Alembic, OpenAPI)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select

from app.backend.main import create_app
from app.backend.models import Feedback, Rating, RecommendationLog, User, WatchlistItem
from app.backend.security import create_access_token
from app.backend.settings import Settings
from recsys.serve import load_serving_bundle
from tests.test_serve_bundle import _build_fixture_bundle


def _make_test_settings(tmp_dir: Path, bundle_dir: Path, *, auth_limit: int = 30, default_limit: int = 120) -> Settings:
    db_path = tmp_dir / "test_app.db"
    return Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        jwt_secret_key="test-only-ephemeral-secret-key-at-least-32-chars!!",
        jwt_algorithm="HS256",
        jwt_expire_minutes=60,
        cors_origins=("http://localhost:5173",),
        serve_bundle_dir=bundle_dir,
        overviews_parquet=tmp_dir / "nonexistent_overviews.parquet",
        eda_stats_json=Path("reports/eda_stats.json"),
        rate_limit_per_minute=default_limit,
        auth_rate_limit_per_minute=auth_limit,
        auto_seed_movies=True,
        require_no_demographics=True,
        app_env="test",
    )


class TestBackendAPI(unittest.TestCase):
    def test_alembic_upgrade_and_downgrade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_url = f"sqlite:///{(Path(td) / 'mig.db').as_posix()}"
            old = os.environ.get("DATABASE_URL")
            os.environ["DATABASE_URL"] = db_url
            try:
                cfg = AlembicConfig("app/backend/alembic.ini")
                alembic_command.upgrade(cfg, "head")
                from sqlalchemy import create_engine

                eng = create_engine(db_url)
                tables = set(inspect(eng).get_table_names())
                expected = {"users", "movies", "ratings", "watchlist", "feedback", "recommendation_logs"}
                self.assertTrue(expected.issubset(tables), f"Missing tables: {expected - tables}")
                eng.dispose()

                alembic_command.downgrade(cfg, "base")
                eng2 = create_engine(db_url)
                tables_after = set(inspect(eng2).get_table_names())
                self.assertFalse(expected & tables_after)
                eng2.dispose()
            finally:
                if old is None:
                    os.environ.pop("DATABASE_URL", None)
                else:
                    os.environ["DATABASE_URL"] = old

    def test_full_api_lifecycle_errors_auth_and_cascade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            settings = _make_test_settings(tmp, bdir, auth_limit=30, default_limit=200)
            app = create_app(settings=settings, bundle_override=bundle)

            with TestClient(app) as client:
                # 1. OpenAPI schema correctness
                oa = client.get("/openapi.json")
                self.assertEqual(oa.status_code, 200)
                paths = set(oa.json()["paths"].keys())
                for expected_path in (
                    "/health",
                    "/api/v1/health",
                    "/api/v1/auth/register",
                    "/api/v1/auth/login",
                    "/api/v1/auth/me",
                    "/api/v1/movies/search",
                    "/api/v1/movies/{movie_id}",
                    "/api/v1/movies/{movie_id}/similar",
                    "/api/v1/onboarding",
                    "/api/v1/ratings",
                    "/api/v1/ratings/{movie_id}",
                    "/api/v1/recommendations",
                    "/api/v1/watchlist",
                    "/api/v1/watchlist/{movie_id}",
                    "/api/v1/feedback",
                    "/api/v1/feedback/{movie_id}",
                    "/api/v1/trends",
                    "/api/v1/model/info",
                ):
                    self.assertIn(expected_path, paths, f"Missing OpenAPI route: {expected_path}")

                # 2. Health & Insights
                h = client.get("/health")
                self.assertEqual(h.status_code, 200)
                self.assertTrue(h.json()["database_ok"])
                self.assertTrue(h.json()["model_loaded"])

                mi = client.get("/api/v1/model/info")
                self.assertEqual(mi.status_code, 200)
                self.assertFalse(mi.json()["uses_demographics"])

                tr = client.get("/api/v1/trends")
                self.assertEqual(tr.status_code, 200)
                self.assertTrue(tr.json()["descriptive_only"])

                # 3. CORS allow-list check
                cors_ok = client.options(
                    "/api/v1/movies/search",
                    headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
                )
                self.assertEqual(cors_ok.headers.get("access-control-allow-origin"), "http://localhost:5173")
                cors_bad = client.options(
                    "/api/v1/movies/search",
                    headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
                )
                self.assertIsNone(cors_bad.headers.get("access-control-allow-origin"))

                # 4. Unauthorized access checks
                self.assertEqual(client.get("/api/v1/auth/me").status_code, 401)
                self.assertEqual(client.get("/api/v1/recommendations").status_code, 401)
                self.assertEqual(client.post("/api/v1/ratings", json={"movie_id": 1000, "rating": 4.0}).status_code, 401)
                bad_tok = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"})
                self.assertEqual(bad_tok.status_code, 401)
                self.assertEqual(bad_tok.json()["error"]["code"], "unauthorized")

                # 5. Auth invalid input, register, duplicate, login
                bad_reg = client.post("/api/v1/auth/register", json={"email": "not-an-email", "username": "x", "password": "123"})
                self.assertEqual(bad_reg.status_code, 422)
                self.assertEqual(bad_reg.json()["error"]["code"], "validation_error")

                reg = client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": "alice@example.com",
                        "username": "alice_dev",
                        "password": "StrongPassword!123",
                        "preferred_genres": ["Sci-Fi"],
                    },
                )
                self.assertEqual(reg.status_code, 201)
                tok = reg.json()["access_token"]
                uid = reg.json()["user"]["id"]
                headers = {"Authorization": f"Bearer {tok}"}

                # Verify Argon2id password hash stored (never plaintext!)
                with app.state.session_factory() as db:
                    u_row = db.get(User, uid)
                    assert u_row is not None
                    self.assertTrue(u_row.password_hash.startswith("$argon2"))
                    self.assertNotIn("StrongPassword", u_row.password_hash)

                # Duplicate conflict
                dup = client.post(
                    "/api/v1/auth/register",
                    json={"email": "alice@example.com", "username": "alice2", "password": "StrongPassword!123"},
                )
                self.assertEqual(dup.status_code, 409)

                # Wrong password
                self.assertEqual(
                    client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "wrong"}).status_code,
                    401,
                )
                # Valid login
                lg = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "StrongPassword!123"})
                self.assertEqual(lg.status_code, 200)

                # Expired token rejected
                exp_tok, _ = create_access_token(uid, settings, expires_minutes=-5)
                self.assertEqual(client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {exp_tok}"}).status_code, 401)

                # 6. Movies search, invalid range, detail, similar, onboarding
                sr = client.get("/api/v1/movies/search", params={"genre": "Sci-Fi", "page": 1, "page_size": 5})
                self.assertEqual(sr.status_code, 200)
                self.assertGreater(sr.json()["total"], 0)
                self.assertEqual(client.get("/api/v1/movies/search", params={"min_year": 2020, "max_year": 1990}).status_code, 400)

                ob = client.get("/api/v1/onboarding", params={"count": 6})
                self.assertEqual(ob.status_code, 200)
                self.assertEqual(len(ob.json()), 6)

                m0 = ob.json()[0]["movie_id"]
                self.assertEqual(client.get("/api/v1/movies/999999").status_code, 404)
                det = client.get(f"/api/v1/movies/{m0}", headers=headers)
                self.assertEqual(det.status_code, 200)
                sim = client.get(f"/api/v1/movies/{m0}/similar", params={"limit": 5})
                self.assertEqual(sim.status_code, 200)
                self.assertNotIn(m0, [x["movie"]["movie_id"] for x in sim.json()])

                # 7. Empty-rating recommendation fallback uses preferred genre
                rec_fb = client.get("/api/v1/recommendations", params={"n": 5}, headers=headers)
                self.assertEqual(rec_fb.status_code, 200)
                self.assertTrue(rec_fb.json()["fallback_used"])
                for it in rec_fb.json()["items"]:
                    self.assertIn("Sci-Fi", it["genres"])

                # 8. Ratings CRUD + invalid half-star / out-of-range
                self.assertEqual(client.post("/api/v1/ratings", json={"movie_id": m0, "rating": 3.3}, headers=headers).status_code, 422)
                self.assertEqual(client.post("/api/v1/ratings", json={"movie_id": m0, "rating": 6.0}, headers=headers).status_code, 422)
                r_c = client.post("/api/v1/ratings", json={"movie_id": m0, "rating": 4.5}, headers=headers)
                self.assertEqual(r_c.status_code, 201)
                r_u = client.patch(f"/api/v1/ratings/{m0}", json={"rating": 5.0}, headers=headers)
                self.assertEqual(r_u.status_code, 200)
                self.assertEqual(r_u.json()["rating"], 5.0)
                self.assertEqual(client.get("/api/v1/ratings", headers=headers).json()["total"], 1)

                # Rate 2 more movies
                m1 = ob.json()[1]["movie_id"]
                m2 = ob.json()[2]["movie_id"]
                client.post("/api/v1/ratings", json={"movie_id": m1, "rating": 4.0}, headers=headers)
                client.post("/api/v1/ratings", json={"movie_id": m2, "rating": 2.0}, headers=headers)

                # 9. Watchlist & Feedback (hide one candidate)
                wl_add = client.post("/api/v1/watchlist", json={"movie_id": 1004}, headers=headers)
                self.assertEqual(wl_add.status_code, 201)
                self.assertEqual(client.get("/api/v1/watchlist", headers=headers).json()["total"], 1)

                self.assertEqual(client.post("/api/v1/feedback", json={"movie_id": 1003, "action": "bogus"}, headers=headers).status_code, 422)
                hide_mid = rec_fb.json()["items"][0]["movie_id"]
                if hide_mid in {m0, m1, m2}:
                    hide_mid = 1005
                fb_add = client.post("/api/v1/feedback", json={"movie_id": hide_mid, "action": "hide"}, headers=headers)
                self.assertEqual(fb_add.status_code, 201)

                # 10. Personalized recommendations exclude rated & hidden, return <=3 reasons, log audit row
                rec_p = client.get("/api/v1/recommendations", params={"n": 5, "diversity_lambda": 0.9}, headers=headers)
                self.assertEqual(rec_p.status_code, 200)
                body = rec_p.json()
                self.assertFalse(body["fallback_used"])
                rec_ids = [it["movie_id"] for it in body["items"]]
                for banned in (m0, m1, m2, hide_mid):
                    self.assertNotIn(banned, rec_ids)
                for it in body["items"]:
                    self.assertGreaterEqual(len(it["reasons"]), 1)
                    self.assertLessEqual(len(it["reasons"]), 3)

                with app.state.session_factory() as db:
                    n_logs = len(db.scalars(select(RecommendationLog).where(RecommendationLog.user_id == uid)).all())
                    self.assertEqual(n_logs, 2)

                # Edit & delete rating / watchlist / feedback
                self.assertEqual(client.delete(f"/api/v1/ratings/{m2}", headers=headers).status_code, 204)
                self.assertEqual(client.delete("/api/v1/watchlist/1004", headers=headers).status_code, 204)
                # Keep one rating + feedback to test cascade on account deletion!
                del_acc = client.delete("/api/v1/auth/me", headers=headers)
                self.assertEqual(del_acc.status_code, 200)
                self.assertTrue(del_acc.json()["deleted"])
                self.assertEqual(client.get("/api/v1/auth/me", headers=headers).status_code, 401)

                with app.state.session_factory() as db:
                    self.assertIsNone(db.get(User, uid))
                    self.assertEqual(len(db.scalars(select(Rating).where(Rating.user_id == uid)).all()), 0)
                    self.assertEqual(len(db.scalars(select(WatchlistItem).where(WatchlistItem.user_id == uid)).all()), 0)
                    self.assertEqual(len(db.scalars(select(Feedback).where(Feedback.user_id == uid)).all()), 0)
                    self.assertEqual(len(db.scalars(select(RecommendationLog).where(RecommendationLog.user_id == uid)).all()), 0)

    def test_guest_demo_and_suggest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            settings = _make_test_settings(tmp, bdir, auth_limit=30, default_limit=200)
            app = create_app(settings=settings, bundle_override=bundle)

            with TestClient(app) as client:
                # Instant-search suggest endpoint
                sg = client.get("/api/v1/movies/suggest", params={"q": "m", "limit": 5})
                self.assertEqual(sg.status_code, 200)
                self.assertIsInstance(sg.json(), list)
                self.assertLessEqual(len(sg.json()), 5)
                self.assertEqual(client.get("/api/v1/movies/suggest", params={"q": ""}).status_code, 422)

                # Guest demo account creation & idempotency
                g1 = client.post("/api/v1/auth/guest-demo")
                self.assertEqual(g1.status_code, 200)
                d1 = g1.json()
                self.assertEqual(d1["user"]["username"], "guest_demo")
                self.assertEqual(d1["user"]["ratings_count"], 10)
                self.assertTrue(d1["access_token"])

                # Calling again reuses the same guest_demo user and keeps 10 ratings
                g2 = client.post("/api/v1/auth/guest-demo")
                self.assertEqual(g2.status_code, 200)
                self.assertEqual(g2.json()["user"]["id"], d1["user"]["id"])
                self.assertEqual(g2.json()["user"]["ratings_count"], 10)

                # Guest token works on /recommendations immediately
                hdr = {"Authorization": f"Bearer {d1['access_token']}"}
                rec = client.get("/api/v1/recommendations", params={"n": 5}, headers=hdr)
                self.assertEqual(rec.status_code, 200)
                self.assertFalse(rec.json()["fallback_used"])

    def test_auth_rate_limiting_returns_429(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            settings = _make_test_settings(tmp, bdir, auth_limit=2, default_limit=50)
            app = create_app(settings=settings, bundle_override=bundle)

            with TestClient(app) as client:
                r1 = client.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
                r2 = client.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
                r3 = client.post("/api/v1/auth/login", json={"email": "x@example.com", "password": "bad"})
                self.assertEqual(r1.status_code, 401)
                self.assertEqual(r2.status_code, 401)
                self.assertEqual(r3.status_code, 429)
                self.assertEqual(r3.json()["error"]["code"], "rate_limited")
                self.assertIn("retry-after", r3.headers)


if __name__ == "__main__":
    unittest.main()
