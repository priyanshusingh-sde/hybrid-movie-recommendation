"""Dedicated API tests for all 9 feature-flagged capabilities (enabled, disabled, evaluated/demo-only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.backend.features import FeatureFlags
from app.backend.main import create_app
from app.backend.settings import Settings
from recsys.serve import load_serving_bundle
from tests.test_serve_bundle import _build_fixture_bundle


class _FakeEncoder:
    """Deterministic unit-vector encoder stub matching fixture 16-d MiniLM embeddings."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        del texts, normalize_embeddings
        vec = np.zeros((1, 16), dtype=np.float32)
        vec[0, 0] = 1.0
        return vec


def _settings(tmp: Path, bdir: Path, *, flags: FeatureFlags | None = None) -> Settings:
    return Settings(
        database_url=f"sqlite:///{(tmp / 'feat.db').as_posix()}",
        jwt_secret_key="test-feature-flags-secret-key-long-enough-123456",
        jwt_algorithm="HS256",
        jwt_expire_minutes=60,
        cors_origins=("http://localhost:5173",),
        serve_bundle_dir=bdir,
        overviews_parquet=tmp / "missing.parquet",
        eda_stats_json=Path("reports/eda_stats.json"),
        rate_limit_per_minute=300,
        auth_rate_limit_per_minute=100,
        auto_seed_movies=True,
        require_no_demographics=True,
        app_env="test",
        features=flags,
    )


class TestNineFlaggedFeatures(unittest.TestCase):
    def test_all_nine_features_work_and_carry_status_labels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            app = create_app(settings=_settings(tmp, bdir), bundle_override=bundle)

            with TestClient(app) as client:
                app.state.nl_encoder_override = _FakeEncoder()

                # Registry exposes all 9 flags with evaluated / demo-only labels
                reg_f = client.get("/api/v1/features")
                self.assertEqual(reg_f.status_code, 200)
                flags_list = reg_f.json()["flags"]
                self.assertEqual(len(flags_list), 9)
                by_key = {f["key"]: f for f in flags_list}
                self.assertEqual(by_key["discovery_slider"]["status"], "evaluated")
                self.assertEqual(by_key["admin_compare"]["status"], "evaluated")
                self.assertEqual(by_key["trends_dashboard"]["status"], "evaluated")
                for demo_k in ("feedback_v2", "mood_filters", "nl_search", "group_recs", "taste_profile", "surprise_me"):
                    self.assertEqual(by_key[demo_k]["status"], "demo-only")

                # Register a brand-new user
                u = client.post(
                    "/api/v1/auth/register",
                    json={"email": "f@example.com", "username": "feat_user", "password": "StrongPassword!123"},
                )
                headers = {"Authorization": f"Bearer {u.json()['access_token']}"}

                # Rate 6 movies spanning two genres/eras so taste drift & rec logic have data
                for mid, r in [(1000, 5.0), (1001, 4.5), (1002, 4.0), (1003, 5.0), (1004, 2.5), (1005, 4.5)]:
                    self.assertEqual(client.post("/api/v1/ratings", json={"movie_id": mid, "rating": r}, headers=headers).status_code, 201)

                # Feature 1: "not_interested" and "seen_it" feedback changes the next recommendation list
                base = client.get("/api/v1/recommendations", params={"n": 8}, headers=headers)
                self.assertEqual(base.status_code, 200)
                first_id = base.json()["items"][0]["movie_id"]
                second_id = base.json()["items"][1]["movie_id"]
                self.assertEqual(client.post("/api/v1/feedback", json={"movie_id": first_id, "action": "not_interested"}, headers=headers).status_code, 201)
                self.assertEqual(client.post("/api/v1/feedback", json={"movie_id": second_id, "action": "seen_it"}, headers=headers).status_code, 201)
                after = client.get("/api/v1/recommendations", params={"n": 8}, headers=headers).json()
                after_ids = [it["movie_id"] for it in after["items"]]
                self.assertNotIn(first_id, after_ids)
                self.assertNotIn(second_id, after_ids)

                # Feature 2: Discovery slider (MMR lambda=0.4)
                mmr_res = client.get("/api/v1/recommendations", params={"n": 6, "diversity_lambda": 0.4}, headers=headers)
                self.assertEqual(mmr_res.status_code, 200)
                self.assertEqual(len(mmr_res.json()["items"]), 6)

                # Feature 3: Mood/theme presets + mood + year + genre filter
                moods = client.get("/api/v1/moods")
                self.assertEqual(moods.status_code, 200)
                self.assertGreaterEqual(len(moods.json()), 5)
                mf = client.get("/api/v1/recommendations", params={"n": 5, "mood": "dark", "min_year": 1995, "max_year": 2015}, headers=headers)
                self.assertEqual(mf.status_code, 200)
                self.assertEqual(client.get("/api/v1/recommendations", params={"mood": "nonexistent_mood"}, headers=headers).status_code, 400)

                # Feature 4: Natural-language semantic search using sentence encoder
                nl = client.post("/api/v1/search/semantic", json={"query": "slow-burn space mystery", "limit": 5})
                self.assertEqual(nl.status_code, 200)
                self.assertEqual(nl.json()["status"], "demo-only")
                self.assertEqual(nl.json()["encoder_used"], "all-MiniLM-L6-v2_cosine")
                self.assertEqual(len(nl.json()["items"]), 5)

                # Feature 4 fallback when encoder unavailable (still returns honest lexical_fallback!)
                app.state.nl_encoder_override = None
                app.state.use_sentence_encoder = False
                nl_fb = client.post("/api/v1/search/semantic", json={"query": "space sci-fi", "limit": 5})
                self.assertEqual(nl_fb.status_code, 200)
                self.assertEqual(nl_fb.json()["encoder_used"], "lexical_fallback")

                # Feature 5: Group recommendations (2–4 people, Average vs Least-Misery)
                grp = client.post(
                    "/api/v1/group/recommendations",
                    json={
                        "members": [
                            {"name": "Alice", "ratings": [{"movie_id": 1000, "rating": 5.0}, {"movie_id": 1005, "rating": 4.5}]},
                            {"name": "Bob", "ratings": [{"movie_id": 1001, "rating": 5.0}, {"movie_id": 1006, "rating": 4.0}]},
                            {"name": "Carol", "ratings": [{"movie_id": 1002, "rating": 4.5}]},
                        ],
                        "n": 4,
                    },
                )
                self.assertEqual(grp.status_code, 200)
                self.assertEqual(grp.json()["status"], "demo-only")
                self.assertEqual(len(grp.json()["average"]), 4)
                self.assertEqual(len(grp.json()["least_misery"]), 4)
                # Rated by any group member must be excluded
                banned = {1000, 1001, 1002, 1005, 1006}
                for it in grp.json()["average"] + grp.json()["least_misery"]:
                    self.assertNotIn(it["movie_id"], banned)

                # Feature 6: Taste profile + drift detector
                tp = client.get("/api/v1/taste-profile", headers=headers)
                self.assertEqual(tp.status_code, 200)
                self.assertEqual(tp.json()["status"], "demo-only")
                self.assertGreater(len(tp.json()["genre_mix"]), 0)
                self.assertIn("js_divergence", tp.json()["drift_detector"])
                self.assertIn("drift_detected", tp.json()["drift_detector"])

                # Feature 7: Trends dashboard (real descriptive EDA)
                tr = client.get("/api/v1/trends")
                self.assertEqual(tr.status_code, 200)
                self.assertTrue(tr.json()["descriptive_only"])
                self.assertEqual(tr.json()["status"], "evaluated")

                # Feature 8: Admin side-by-side model comparison
                adm = client.get("/api/v1/admin/models")
                self.assertEqual(adm.status_code, 200)
                self.assertEqual(adm.json()["status"], "evaluated")
                self.assertGreater(len(adm.json()["models"]), 5)
                self.assertGreater(len(adm.json()["pairwise_stats"]), 0)

                # Feature 9: Surprise me (relevant long-tail pick)
                sp = client.get("/api/v1/recommendations/surprise", headers=headers)
                self.assertEqual(sp.status_code, 200)
                self.assertEqual(sp.json()["status"], "demo-only")
                self.assertNotIn(sp.json()["item"]["movie_id"], {1000, 1001, 1002, 1003, 1004, 1005, first_id, second_id})

    def test_disabled_feature_flags_block_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            all_off = FeatureFlags(enabled={k: False for k in (
                "feedback_v2", "discovery_slider", "mood_filters", "nl_search",
                "group_recs", "taste_profile", "trends_dashboard", "admin_compare", "surprise_me",
            )})
            app = create_app(settings=_settings(tmp, bdir, flags=all_off), bundle_override=bundle)

            with TestClient(app) as client:
                u = client.post(
                    "/api/v1/auth/register",
                    json={"email": "off@example.com", "username": "off_user", "password": "StrongPassword!123"},
                )
                headers = {"Authorization": f"Bearer {u.json()['access_token']}"}

                self.assertEqual(client.get("/api/v1/moods").status_code, 404)
                self.assertEqual(client.post("/api/v1/search/semantic", json={"query": "space"}).status_code, 404)
                self.assertEqual(
                    client.post("/api/v1/group/recommendations", json={"members": [{"name": "A", "ratings": []}, {"name": "B", "ratings": []}]}).status_code,
                    404,
                )
                self.assertEqual(client.get("/api/v1/taste-profile", headers=headers).status_code, 404)
                self.assertEqual(client.get("/api/v1/trends").status_code, 404)
                self.assertEqual(client.get("/api/v1/admin/models").status_code, 404)
                self.assertEqual(client.get("/api/v1/recommendations/surprise", headers=headers).status_code, 404)
                self.assertEqual(client.get("/api/v1/recommendations", params={"diversity_lambda": 0.5}, headers=headers).status_code, 404)
                self.assertEqual(client.get("/api/v1/recommendations", params={"mood": "dark"}, headers=headers).status_code, 404)


if __name__ == "__main__":
    unittest.main()
