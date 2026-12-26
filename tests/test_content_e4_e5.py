"""Tests for E4a-E4c encoders, chunking, E5(a/b/c) profiles, zero-centred edge case, and leakage."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.data.schema import SplitBundle
from recsys.features.encoders import (
    build_movie_texts,
    chunk_text,
    encode_genre_multihot,
    encode_llr_word2vec,
    encode_tfidf,
)
from recsys.models.content_profiles import (
    ProfileMeanCenteredScorer,
    ProfileMultiInterestKMeansScorer,
    ProfileRecencyScorer,
)


def _make_content_split(*, val_rating: float = 1.0) -> SplitBundle:
    items = pd.DataFrame({
        "item_id": [1, 2, 3, 4, 5, 6],
        "item_idx": [0, 1, 2, 3, 4, 5],
        "title": [
            "Space Odyssey",
            "Alien Planet",
            "Romantic Paris",
            "Love Story",
            "Horror Castle",
            "Cold Sci-Fi",
        ],
        "genres": [
            "Sci-Fi|Adventure",
            "Sci-Fi|Action",
            "Romance|Drama",
            "Romance|Comedy",
            "Horror|Thriller",
            "Sci-Fi|Mystery",
        ],
        "year": pd.array([1968, 1986, 2001, 1970, 1992, 2015], dtype="Int32"),
    })
    overviews = pd.DataFrame({
        "movie_idx": [0, 1, 2, 3],
        "overview_text": [
            "Astronauts travel across deep space galaxy aboard a futuristic spaceship mission.",
            "Marines fight alien monsters on a dark distant planet colony in space.",
            "Two lovers meet in Paris cafes for a gentle romantic summer adventure.",
            "College sweethearts fall deeply in love despite family differences and drama.",
        ],
        "has_overview": [True, True, True, True],
    })
    day = 86_400
    # User 0: varied ratings (loves sci-fi, dislikes romance)
    # User 1: ALL ratings identical (4.0) -> ZERO centred weights edge case!
    # Item 5: cold item (zero train ratings)
    train = pd.DataFrame({
        "user_idx": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
        "item_idx": np.array([0, 2, 4, 0, 1, 2], dtype=np.int32),
        "rating": np.array([5.0, 1.5, 2.0, 4.0, 4.0, 4.0], dtype=np.float32),
        "timestamp": np.array([10 * day, 20 * day, 100 * day, 5 * day, 6 * day, 7 * day], dtype=np.int64),
    })
    val = pd.DataFrame({
        "user_idx": np.array([0], dtype=np.int32),
        "item_idx": np.array([1], dtype=np.int32),
        "rating": np.array([val_rating], dtype=np.float32),
        "timestamp": np.array([200 * day], dtype=np.int64),
    })
    test = pd.DataFrame({
        "user_idx": np.array([0], dtype=np.int32),
        "item_idx": np.array([5], dtype=np.int32),
        "rating": np.array([5.0], dtype=np.float32),
        "timestamp": np.array([300 * day], dtype=np.int64),
    })
    return SplitBundle(
        name="e4-e5-unit",
        strategy="chronological_user",
        is_diagnostic_e6=False,
        train=train,
        val=val,
        test=test,
        items=items,
        n_users=2,
        n_items=6,
        relevant_threshold=4.0,
        user_train_cutoff={0: 100 * day, 1: 7 * day},
        genome_scores=None,
        genome_tags=None,
        links=overviews,  # carrier not used by encoders
    )


class TestContentE4E5(unittest.TestCase):
    def test_chunk_text_overlap(self) -> None:
        long_txt = " ".join(f"w{i}" for i in range(450))
        chunks = chunk_text(long_txt, max_words=180, overlap_words=30)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0].split()), 180)
        # Overlap check: chunk 1 starts with last 30 words of chunk 0
        self.assertEqual(chunks[0].split()[-30:], chunks[1].split()[:30])

    def test_e4a_e4b_e4c_encoders_l2_cached_and_leak_free(self) -> None:
        s1 = _make_content_split(val_rating=1.0)
        s2 = _make_content_split(val_rating=5.0)
        ov = s1.links
        tb_full = build_movie_texts(s1.items, ov, mode="title_plot")
        tb_title = build_movie_texts(s1.items, ov, mode="title_only")
        self.assertEqual(tb_full.n_with_overview, 4)
        self.assertEqual(int(tb_full.has_overview[5]), 0)
        self.assertNotEqual(tb_full.texts[0], tb_title.texts[0])

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            f_g, _ = encode_genre_multihot(s1, cache_dir=cdir)
            self.assertAlmostEqual(float(np.linalg.norm(f_g.matrix[0].toarray())), 1.0, places=5)

            f_t1, _ = encode_tfidf(s1, tb_full.texts, input_mode="title_plot", min_df=1, cache_dir=cdir)
            f_t2, _ = encode_tfidf(s2, tb_full.texts, input_mode="title_plot", min_df=1)
            np.testing.assert_allclose(f_t1.matrix.toarray(), f_t2.matrix.toarray())

            f_w1, meta_w = encode_llr_word2vec(s1, tb_full.texts, input_mode="title_plot", vector_size=16, min_df=1, cache_dir=cdir)
            f_w2, _ = encode_llr_word2vec(s2, tb_full.texts, input_mode="title_plot", vector_size=16, min_df=1)
            np.testing.assert_allclose(f_w1.matrix, f_w2.matrix, atol=1e-6)
            self.assertIn("backend", meta_w)
            self.assertTrue((cdir / "e4c_llr_w2v_title_plot.meta.json").exists())

    def test_e5_profiles_and_zero_centered_user_fallback(self) -> None:
        s = _make_content_split()
        f_g, _ = encode_genre_multihot(s)

        # E5a: mean-centred rating-weighted mean
        e5a = ProfileMeanCenteredScorer(f_g).fit(s)
        self.assertEqual(e5a.n_zero_centered_fallback_users_, 1)  # user 1 rated all 4.0!
        sc_u0 = e5a.score_all(0)
        sc_u1 = e5a.score_all(1)
        # User 0 loved Sci-Fi (item 0) and hated Romance (item 2) -> cold Sci-Fi (item 5) > Romance (item 3)
        self.assertGreater(sc_u0[5], sc_u0[3])
        # User 1 had zero centred weights -> fallback MUST produce non-zero valid finite scores
        self.assertTrue(np.all(np.isfinite(sc_u1)))
        self.assertGreater(float(np.max(np.abs(sc_u1))), 0.0)

        # E5b: recency-weighted profile
        e5b = ProfileRecencyScorer(f_g, half_life_days=30.0).fit(s)
        sc_b = e5b.score_batch(np.array([0, 1], dtype=np.int32))
        self.assertEqual(sc_b.shape, (2, 6))
        self.assertTrue(np.all(np.isfinite(sc_b)))

        # E5c: multi-interest k-means (k=3)
        e5c = ProfileMultiInterestKMeansScorer(f_g, k_clusters=3, seed=42).fit(s)
        sc_c = e5c.score_batch(np.array([0, 1], dtype=np.int32))
        self.assertEqual(sc_c.shape, (2, 6))
        self.assertTrue(np.all(np.isfinite(sc_c)))
        np.testing.assert_allclose(sc_c[0], e5c.score_all(0), atol=1e-6)
        np.testing.assert_allclose(sc_c[1], e5c.score_all(1), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
