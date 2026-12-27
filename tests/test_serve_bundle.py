"""Parity, fallback, exclusion, explanation, demographic-guard, and latency tests for src/recsys/serve."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from recsys.data.schema import DatasetBundle, SplitBundle
from recsys.features.content import ContentFeatures
from recsys.fusion.features import (
    ScoreNormalizer,
    build_train_stats,
    enrich_candidates_with_features,
    sample_meta_negatives,
)
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.models.cf import BPRMFScorer, EASEScorer, ImplicitALSScorer, ItemKNNAdjustedCosine, UserKNNPearson
from recsys.models.content_profiles import ProfileMeanCenteredScorer
from recsys.models.extra_signals import CoRatingGraphScorer, TrainTagTFIDFScorer
from recsys.models.non_personalized import GlobalPopularityScorer
from recsys.serve import (
    BUNDLE_VERSION,
    OnlineRecommender,
    RecommendationFilters,
    export_serving_bundle,
    load_serving_bundle,
)


def _make_synthetic_split(n_users: int = 14, n_items: int = 24, seed: int = 42) -> tuple[SplitBundle, pd.DataFrame, np.ndarray, sparse.csr_matrix]:
    rng = np.random.default_rng(seed)
    genres_pool = ["Action|Sci-Fi", "Drama|Romance", "Comedy|Family", "Thriller|Crime", "Animation|Comedy"]
    movies = pd.DataFrame({
        "movie_id": np.arange(1000, 1000 + n_items, dtype=np.int32),
        "movie_idx": np.arange(n_items, dtype=np.int32),
        "title": [f"Movie {i}" for i in range(n_items)],
        "clean_title": [f"Movie {i}" for i in range(n_items)],
        "year": np.array([1995 + (i % 20) for i in range(n_items)], dtype=np.float32),
        "genres": [genres_pool[i % len(genres_pool)] for i in range(n_items)],
    })

    rows = []
    base_ts = 1_100_000_000
    for u in range(n_users):
        # Strongly structured taste clusters so scorers & ranker have real signal
        fav_g = u % len(genres_pool)
        for j in range(10):
            if j < 6:
                it = (fav_g + j * len(genres_pool)) % n_items
                r = float(rng.choice([4.0, 4.5, 5.0]))
            else:
                it = int((u * 3 + j * 5) % n_items)
                r = float(rng.choice([2.0, 2.5, 3.0, 4.0]))
            rows.append((u, it, r, base_ts + u * 1000 + j * 86_400))
    ratings = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"]).drop_duplicates(["user_idx", "item_idx"]).reset_index(drop=True)

    # Simple 70/10/20 per-user split
    tr_parts, va_parts, te_parts = [], [], []
    for _, grp in ratings.groupby("user_idx"):
        g = grp.sort_values("timestamp")
        n = len(g)
        n_tr = max(4, int(n * 0.7))
        n_va = max(1, int(n * 0.1))
        tr_parts.append(g.iloc[:n_tr])
        va_parts.append(g.iloc[n_tr : n_tr + n_va])
        te_parts.append(g.iloc[n_tr + n_va :])

    # Add synthetic pre-cutoff tags
    tag_vocab = ["space", "romance", "funny", "dark", "kids", "classic", "heist", "emotional"]
    tag_rows = []
    for it in range(n_items):
        t1 = tag_vocab[it % len(tag_vocab)]
        t2 = tag_vocab[(it + 2) % len(tag_vocab)]
        tag_rows.append((0, it, t1, base_ts - 50_000))
        tag_rows.append((1, it, t2, base_ts - 40_000))
    raw_tags = pd.DataFrame(tag_rows, columns=["user_idx", "item_idx", "tag", "timestamp"])

    emb = normalize(rng.normal(size=(n_items, 16)).astype(np.float32), norm="l2", axis=1).astype(np.float32)
    tf_raw = rng.uniform(0.0, 1.0, size=(n_items, 20)).astype(np.float32)
    tf_mat = sparse.csr_matrix(normalize(tf_raw, norm="l2", axis=1).astype(np.float32))

    # Align movie_id col in ratings for completeness
    tr_df = pd.concat(tr_parts, ignore_index=True)
    cutoffs = tr_df.groupby("user_idx")["timestamp"].max().astype(int).to_dict()
    split = SplitBundle(
        name="synthetic_serve",
        strategy="per_user_chrono",
        is_diagnostic_e6=False,
        train=tr_df,
        val=pd.concat(va_parts, ignore_index=True),
        test=pd.concat(te_parts, ignore_index=True),
        items=movies.rename(columns={"movie_idx": "item_idx"}),
        n_users=n_users,
        n_items=n_items,
        relevant_threshold=4.0,
        user_train_cutoff=cutoffs,
    )
    return split, raw_tags, emb, tf_mat


def _build_fixture_bundle(tmp_dir: Path, *, include_demo_primary: bool = False) -> tuple[Path, SplitBundle, dict[str, object], pd.DataFrame, dict[str, np.ndarray]]:
    split, raw_tags, emb, tf_mat = _make_synthetic_split()
    global_t1 = "2008-01-01T00:00:00Z"

    ease = EASEScorer(l2_reg=10.0, max_items=split.n_items).fit(split)
    ease.name = "ease"
    iknn = ItemKNNAdjustedCosine(k_neighbors=8, shrinkage=1.0, min_overlap=1).fit(split)
    iknn.name = "item_knn"
    uknn = UserKNNPearson(k_neighbors=8, shrinkage=1.0, min_overlap=1, max_ref_users=50).fit(split)
    uknn.name = "user_knn"
    als = ImplicitALSScorer(factors=8, alpha=10.0, reg=1.0, iterations=4, seed=42).fit(split)
    als.name = "implicit_als"
    bpr = BPRMFScorer(factors=8, lr=0.01, reg=0.01, epochs=4, seed=42).fit(split)
    bpr.name = "bpr_mf"
    graph = CoRatingGraphScorer(min_coratings=1, max_hops=1, top_k_neighbors=10, max_active_items=split.n_items, name="graph_L30_h1").fit(split)

    tf_feats = ContentFeatures("tfidf_title_plot", tf_mat, tuple(f"tf_{i}" for i in range(tf_mat.shape[1])), np.ones(split.n_items, dtype=bool))
    tf_sc = ProfileMeanCenteredScorer(tf_feats, name="tfidf_title_plot").fit(split)
    em_feats = ContentFeatures("minilm_full", emb, tuple(f"em_{i}" for i in range(emb.shape[1])), np.ones(split.n_items, dtype=bool))
    em_sc = ProfileMeanCenteredScorer(em_feats, name="minilm_full").fit(split)
    tag_sc = TrainTagTFIDFScorer(raw_tags, global_cutoff=global_t1, max_features=32, min_df=1, enforce_user_cutoff=False, name="train_tags_tfidf").fit(split)
    pop_sc = GlobalPopularityScorer().fit(split)
    pop_sc.name = "global_pop"

    scorers = [ease, iknn, uknn, als, bpr, graph, tf_sc, em_sc, tag_sc]
    masks = {s.name: infer_scorable_item_mask(s, split) for s in scorers + [pop_sc]}
    slot_names = tuple(s.name for s in scorers) + (pop_sc.name,)

    gen = CandidateGenerator(scorers, per_scorer_k=10, max_candidates=None, popular_scorer=pop_sc, popular_k=5, scorable_masks=masks)
    seen_val = split.seen_items_by_user(include_val=False)
    rel_val = split.relevant_items_by_user("val", threshold=4.0)
    cand_df, _ = gen.generate_batch(list(range(split.n_users)), seen_map=seen_val, rel_map=rel_val, part="val", inject_positives=False, recall_k=10)

    stats = build_train_stats(split, dataset_name="ml-20m", shrunk_m=5.0)
    val_lookup = {(int(r.user_idx), int(r.item_idx)): float(r.rating) for r in split.val.itertuples(index=False)}
    enr = enrich_candidates_with_features(cand_df, stats, emb_matrix=emb, val_ratings_lookup=val_lookup, relevant_threshold=4.0)
    norm = ScoreNormalizer().fit(enr, part_label="val_meta_train")
    enr = norm.transform(enr)

    # Guarantee at least some positives exist for tiny synthetic training
    if int(enr["label_bin"].sum()) < 2:
        enr.loc[:2, "label_bin"] = 1

    f_cols = select_feature_columns(enr)
    rk_nd = LGBMLambdaRanker(num_boost_round=15, num_leaves=7, min_data_in_leaf=1, early_stopping_rounds=10, seed=42).fit(enr, enr, feature_cols=f_cols)

    # Optional demographic-primary model for testing demographics-unavailable guard
    if include_demo_primary:
        enr_d = enr.copy()
        enr_d["u_age"] = np.float32(25.0)
        enr_d["u_gender_m"] = np.int8(1)
        d_cols = select_feature_columns(enr_d)
        rk_demo = LGBMLambdaRanker(num_boost_round=10, num_leaves=7, min_data_in_leaf=1, early_stopping_rounds=10, seed=42).fit(enr_d, enr_d, feature_cols=d_cols)
        primary_b, primary_c = rk_demo.booster_, d_cols
        nd_b, nd_c = rk_nd.booster_, f_cols
    else:
        primary_b, primary_c = rk_nd.booster_, f_cols
        nd_b, nd_c = None, None

    movies_df = split.items.rename(columns={"item_idx": "movie_idx"})
    bdir = export_serving_bundle(
        tmp_dir / "bundle",
        dataset_name="ml-20m",
        movies_df=movies_df,
        train_stats=stats,
        booster=primary_b,
        feature_cols=primary_c,
        normalizer=norm,
        scorable_masks=masks,
        slot_names=slot_names,
        raw_tags_df=raw_tags,
        global_t1=global_t1,
        relevant_threshold=4.0,
        als_scorer=als,
        bpr_scorer=bpr,
        ease_scorer=ease,
        item_knn_scorer=iknn,
        user_knn_scorer=uknn,
        graph_scorer=graph,
        global_pop_scores=pop_sc.scores_,
        tfidf_matrix=tf_mat,
        tags_matrix=tag_sc.features_.matrix if tag_sc.features_ is not None else None,
        minilm_embeddings=emb,
        no_demo_booster=nd_b,
        no_demo_feature_cols=nd_c,
        per_scorer_k=10,
        popular_k=5,
        bundle_version=BUNDLE_VERSION,
    )
    objs = {
        "ease": ease, "item_knn": iknn, "user_knn": uknn, "als": als,
        "bpr": bpr, "graph": graph, "tf_sc": tf_sc, "em_sc": em_sc,
        "tag_sc": tag_sc, "pop_sc": pop_sc, "gen": gen, "stats": stats, "norm": norm, "rk_nd": rk_nd,
    }
    return bdir, split, objs, enr, masks


class TestServeBundleAndRecommender(unittest.TestCase):
    def test_online_offline_feature_and_prediction_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir, split, objs, enr_offline, _ = _build_fixture_bundle(Path(td))
            bundle = load_serving_bundle(bdir, verify_hashes=True)
            rec = OnlineRecommender(bundle)

            u = 0
            u_tr = split.train.loc[split.train["user_idx"] == u]
            m_map = dict(zip(bundle.movies["movie_idx"].astype(int), bundle.movies["movie_id"].astype(int)))
            u_ratings = [
                {"movie_id": m_map[int(r.item_idx)], "rating": float(r.rating), "timestamp": int(r.timestamp)}
                for r in u_tr.itertuples(index=False)
            ]

            item_idxs = u_tr["item_idx"].to_numpy(dtype=np.int32)
            ratings = u_tr["rating"].to_numpy(dtype=np.float32)
            ts_arr = u_tr["timestamp"].to_numpy(dtype=np.int64)

            # 1. Stage 1 online vs offline exact parity for every closed-form/deterministic scorer!
            online_s1 = rec.score_all_stage1(item_idxs, ratings)
            # ALS fold-in solves exact ridge equation against final Y_ (matches _als_step to 1e-5, correlates >0.999 w/ X_{T-1}Y_T)
            r_ui = split.to_sparse_matrix(part="train", binary_relevant=True, dtype=np.float32)
            als_obj = objs["als"]
            expected_als_fp = (
                ImplicitALSScorer._als_step(r_ui[u : u + 1], als_obj.Y_, als_obj.alpha, als_obj.reg) @ als_obj.Y_.T  # type: ignore[union-attr]
            ).ravel()
            np.testing.assert_allclose(online_s1["implicit_als"], expected_als_fp, atol=1e-5, rtol=1e-5)
            self.assertGreater(float(np.corrcoef(online_s1["implicit_als"], als_obj.score_all(u))[0, 1]), 0.999)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["ease"], objs["ease"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["item_knn"], objs["item_knn"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["user_knn"], objs["user_knn"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["graph_L30_h1"], objs["graph"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["tfidf_title_plot"], objs["tf_sc"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["minilm_full"], objs["em_sc"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["train_tags_tfidf"], objs["tag_sc"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(online_s1["global_pop"], objs["pop_sc"].score_all(u), atol=1e-4, rtol=1e-4)  # type: ignore[union-attr]

            # 2. Online vs offline enriched meta-features parity (using exact same candidate set)
            off_u = enr_offline.loc[enr_offline["user_idx"] == u].sort_values("item_idx").reset_index(drop=True)
            cand_arr = off_u["item_idx"].to_numpy(dtype=np.int32)
            rrf_map = dict(zip(cand_arr.tolist(), off_u["rrf_score"].tolist()))
            pop_set = set(cand_arr[off_u["from_popular"].to_numpy() == 1].tolist())
            on_df, _, _ = rec._build_online_feature_frame(
                item_idxs, ratings, ts_arr, cand_arr, online_s1, rrf_map, pop_set, item_idxs.astype(np.int64)
            )

            # Check every deterministic non-factor feature matches offline within 1e-4 (preserving NaNs!)
            for col in bundle.feature_cols:
                if "bpr_mf" in col or "implicit_als" in col or col in {"rrf_rank"}:
                    continue
                np.testing.assert_allclose(
                    on_df[col].to_numpy(dtype=np.float32),
                    off_u[col].to_numpy(dtype=np.float32),
                    atol=1e-4,
                    rtol=1e-4,
                    equal_nan=True,
                    err_msg=f"Parity mismatch on feature '{col}'",
                )

            # 3. End-to-end recommend() succeeds, obeys latency target, returns <= 3 truthful reasons
            t0 = time.perf_counter()
            recs = rec.recommend(u_ratings, n=5)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 1.0)
            self.assertEqual(len(recs), 5)
            rated_ids = {x["movie_id"] for x in u_ratings}
            for item in recs:
                self.assertNotIn(item.movie_id, rated_ids)
                self.assertGreaterEqual(len(item.reasons), 1)
                self.assertLessEqual(len(item.reasons), 3)
                for r in item.reasons:
                    if r.kind == "closest_liked_movie":
                        self.assertIn(r.detail["liked_movie_id"], rated_ids)

    def test_empty_ratings_fallback_hidden_exclusion_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir, _, _, _, _ = _build_fixture_bundle(Path(td))
            bundle = load_serving_bundle(bdir)
            rec = OnlineRecommender(bundle)

            # No ratings -> popular movies filtered by chosen genre
            res = rec.recommend({}, filters=RecommendationFilters(genres=["Sci-Fi"]), n=5)
            self.assertGreater(len(res), 0)
            for it in res:
                self.assertIn("Sci-Fi", it.genres)
                self.assertLessEqual(len(it.reasons), 3)

            # Exclude hidden movie IDs strictly
            hide = [res[0].movie_id]
            res2 = rec.recommend({}, filters={"genres": ["Sci-Fi"], "hidden_movie_ids": hide}, n=5)
            self.assertNotIn(hide[0], [x.movie_id for x in res2])

    def test_demographics_unavailable_selects_no_demo_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir, _, _, _, _ = _build_fixture_bundle(Path(td), include_demo_primary=True)

            # Default loads primary (with demographics)
            b_demo = load_serving_bundle(bdir, require_no_demographics=False)
            self.assertTrue(b_demo.active_model_uses_demographics)

            # When demographics are unavailable -> automatically serves model trained WITHOUT them!
            b_nodemo = load_serving_bundle(bdir, require_no_demographics=True)
            self.assertFalse(b_nodemo.active_model_uses_demographics)
            self.assertNotIn("u_age", b_nodemo.feature_cols)
            self.assertNotIn("u_gender_m", b_nodemo.feature_cols)
            self.assertEqual(b_nodemo.active_model_file, "lambdamart_model_no_demo.txt")

            rec = OnlineRecommender(b_nodemo)
            mid0 = int(b_nodemo.idx_to_movie_id[0])
            mid1 = int(b_nodemo.idx_to_movie_id[1])
            out = rec.recommend({mid0: 5.0, mid1: 4.0}, n=5)
            self.assertEqual(len(out), 5)

    def test_checksum_tamper_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir, _, _, _, _ = _build_fixture_bundle(Path(td))
            (bdir / "lambdamart_model.txt").write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_serving_bundle(bdir, verify_hashes=True)


if __name__ == "__main__":
    unittest.main()
