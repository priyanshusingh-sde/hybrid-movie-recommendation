"""WBS 8.1: One-command reproducible end-to-end prototype pipeline (raw data -> ranked lists).

Usage:
    python -m recsys.prototype --config configs/ml100k.yaml
    make prototype CONFIG=configs/ml100k.yaml

Reuses existing canonical adapters, cleaning/splits, Stage 1 scorers, CandidateGenerator,
meta-features, Stage 2 rankers (E6-E10), and shared full-catalogue evaluator.
No new features added. Strictly Rule 1-7 compliant.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.checkpoint import CheckpointManager
from recsys.config import PipelineConfig, load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import SplitBundle
from recsys.data.splits import split_dataset
from recsys.features.content import ContentFeatures
from recsys.fusion.features import (
    ScoreNormalizer,
    build_train_stats,
    enrich_candidates_with_features,
    sample_meta_negatives,
)
from recsys.fusion.lgbm_ranker import LGBMLambdaRanker, select_feature_columns, split_users_for_inner_val
from recsys.fusion.mlp_ranker import PyTorchMLPRanker
from recsys.fusion.stage2 import (
    AdaptiveHistoryWeightFusion,
    LogisticStacker,
    RRFFusion,
    evaluate_candidate_predictions,
    fast_ndcg_at_10_from_candidates,
    fit_linear_blend_ndcg,
    fit_linear_blend_rmse,
    yang_et_al_style_blend,
)
from recsys.logger import get_logger
from recsys.models.base import BaseScorer
from recsys.models.candidates import CandidateGenerator, infer_scorable_item_mask
from recsys.models.cf import BPRMFScorer, EASEScorer, ImplicitALSScorer, ItemKNNAdjustedCosine, UserKNNPearson
from recsys.models.content_profiles import ProfileMeanCenteredScorer
from recsys.models.extra_signals import CoRatingGraphScorer, GenreJaccardScorer
from recsys.models.non_personalized import (
    GlobalPopularityScorer,
    RecentPopularityScorer,
    ShrunkMeanRatingScorer,
    UserItemBiasScorer,
)
from recsys.seed import set_seed

logger = get_logger("recsys.prototype")


def _parse_genres(g_str: str) -> set[str]:
    return {
        t.strip()
        for t in str(g_str).split("|")
        if t.strip() and t.strip() not in {"(no genres listed)", "unknown"}
    }


def _build_tfidf_content(split: SplitBundle) -> ContentFeatures:
    items = split.items.sort_values("item_idx").reset_index(drop=True)
    docs = [
        f"{getattr(r, 'title', '')} {str(getattr(r, 'genres', '')).replace('|', ' ')}".strip()
        for r in items.itertuples(index=False)
    ]
    train_items = np.sort(split.train["item_idx"].unique())
    train_docs = [docs[int(i)] for i in train_items]
    vec = TfidfVectorizer(max_features=5000, min_df=1, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    vec.fit(train_docs)
    mat = normalize(vec.transform(docs).tocsr(), norm="l2", axis=1).astype(np.float32)
    has_c = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
    return ContentFeatures("tfidf_title_genres", mat, tuple(vec.get_feature_names_out().tolist()), has_c)


def _build_genre_features(split: SplitBundle) -> ContentFeatures:
    items = split.items.sort_values("item_idx").reset_index(drop=True)
    vocab: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    has_c = np.zeros(split.n_items, dtype=bool)
    for idx, r in enumerate(items.itertuples(index=False)):
        gs = sorted(_parse_genres(getattr(r, "genres", "")))
        if not gs:
            continue
        has_c[idx] = True
        for g in gs:
            col = vocab.setdefault(g, len(vocab))
            rows.append(idx)
            cols.append(col)
    from scipy import sparse

    mat = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(split.n_items, max(1, len(vocab))),
        dtype=np.float32,
    )
    mat = normalize(mat, norm="l2", axis=1).astype(np.float32)
    names = tuple(k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1]))
    return ContentFeatures("genre_multihot", mat, names, has_c)


def explain_top10_with_reasons(
    test_df: pd.DataFrame,
    preds: np.ndarray,
    split: SplitBundle,
    content_feats: ContentFeatures,
    *,
    top_k: int = 10,
    max_users: int | None = None,
) -> pd.DataFrame:
    """Build top-K ranked recommendations per user with closest liked movie & shared genres."""
    items_sorted = split.items.sort_values("item_idx").reset_index(drop=True)
    titles = items_sorted["title"].astype(str).tolist()
    genre_sets = [_parse_genres(g) for g in items_sorted["genres"].astype(str).tolist()]
    genres_raw = items_sorted["genres"].astype(str).tolist()

    # Liked train items strictly from split.train (Rule 1)
    tr = split.train
    pos_tr = tr.loc[tr["rating"] >= split.relevant_threshold]
    liked_by_u: dict[int, np.ndarray] = {}
    for u_val, grp in pos_tr.groupby("user_idx"):
        liked_by_u[int(u_val)] = grp["item_idx"].to_numpy(dtype=np.int32)
    # Fallback to all train items if user has no >=4 rating
    for u_val, grp in tr.groupby("user_idx"):
        ui = int(u_val)
        if ui not in liked_by_u:
            liked_by_u[ui] = grp["item_idx"].to_numpy(dtype=np.int32)

    mat_dense = content_feats.matrix.toarray().astype(np.float32) if hasattr(content_feats.matrix, "toarray") else np.asarray(content_feats.matrix, dtype=np.float32)

    df_work = test_df[["user_idx", "item_idx"]].copy()
    df_work["pred_score"] = np.asarray(preds, dtype=np.float32)
    users = sorted(int(u) for u in df_work["user_idx"].unique().tolist())
    if max_users is not None:
        users = users[:max_users]

    rows: list[dict[str, Any]] = []
    grouped = {int(u): grp for u, grp in df_work.groupby("user_idx")}
    for u in users:
        grp = grouped[u].sort_values(["pred_score", "item_idx"], ascending=[False, True]).head(top_k)
        liked = liked_by_u.get(u, np.empty(0, dtype=np.int32))
        liked_vecs = mat_dense[liked] if liked.size > 0 else None

        for rank, r in enumerate(grp.itertuples(index=False), start=1):
            it = int(r.item_idx)
            sc = float(r.pred_score)
            closest_id = -1
            closest_title = ""
            closest_sim = 0.0
            shared_g = ""
            if liked_vecs is not None and liked.size > 0:
                sims = liked_vecs @ mat_dense[it]
                best_pos = int(np.argmax(sims))
                closest_id = int(liked[best_pos])
                closest_title = titles[closest_id]
                closest_sim = round(float(sims[best_pos]), 4)
                common = sorted(genre_sets[it] & genre_sets[closest_id])
                shared_g = ", ".join(common)
            rows.append({
                "user_idx": u,
                "rank": rank,
                "item_idx": it,
                "title": titles[it],
                "genres": genres_raw[it],
                "pred_score": round(sc, 6),
                "closest_liked_item_idx": closest_id,
                "closest_liked_title": closest_title,
                "closest_liked_cosine": closest_sim,
                "shared_genres": shared_g,
            })
    return pd.DataFrame(rows)


def run_prototype_pipeline(
    cfg: PipelineConfig,
    *,
    out_artifacts_dir: str | Path = "artifacts/ml100k_v01",
    out_reports_dir: str | Path = "reports",
    per_scorer_k: int | None = None,
    popular_k: int = 30,
    seed: int | None = None,
    run_mlp: bool = True,
    mlp_epochs: int = 12,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run raw data -> cleaning -> chronological split -> Stage 1 -> candidates -> Stage 2 -> test once."""
    t_all = time.perf_counter()
    use_seed = int(cfg.split.seed if seed is None else seed)
    set_seed(use_seed)
    k_cand = int(per_scorer_k if per_scorer_k is not None else cfg.candidates.per_scorer_k)

    art_dir = Path(out_artifacts_dir)
    rep_dir = Path(out_reports_dir)
    ckpt = CheckpointManager(art_dir / "checkpoints", keep_last=5, fmt="pt")

    logger.info("Loading dataset '%s' from %s...", cfg.dataset.name, cfg.dataset.data_dir)
    bundle = load_dataset(cfg.dataset)
    split = split_dataset(bundle, cfg.split, relevant_threshold=cfg.eval.relevant_threshold)
    genre_feats = _build_genre_features(split)
    tfidf_feats = _build_tfidf_content(split)

    # --- Stage 1: Fit diverse headline-safe base scorers strictly on train (Rule 1) ---
    n_items = split.n_items
    pop_sc = GlobalPopularityScorer().fit(split)
    pop_sc.name = "global_pop"
    rec_pop = RecentPopularityScorer(window_days=365).fit(split)
    shrunk = ShrunkMeanRatingScorer(prior_strength=20.0).fit(split)
    bias = UserItemBiasScorer(reg_item=20.0, reg_user=10.0).fit(split)

    max_ease = min(1500, n_items)
    ease = EASEScorer(l2_reg=250.0, max_items=max_ease).fit(split)
    item_knn = ItemKNNAdjustedCosine(k_neighbors=40, shrinkage=20.0, min_overlap=2).fit(split)
    item_knn.name = "item_knn"
    user_knn = UserKNNPearson(k_neighbors=40, shrinkage=20.0, min_overlap=2, seed=use_seed).fit(split)
    user_knn.name = "user_knn"
    als = ImplicitALSScorer(factors=32, alpha=15.0, reg=10.0, iterations=8, seed=use_seed).fit(split)
    als.name = "implicit_als"
    bpr = BPRMFScorer(factors=32, lr=0.01, reg=0.01, epochs=10, seed=use_seed).fit(split)
    bpr.name = "bpr_mf"
    graph = CoRatingGraphScorer(min_coratings=min(20, max(1, split.n_users // 20)), max_hops=1, top_k_neighbors=80, max_active_items=max_ease, name="graph_L20_h1").fit(split)
    content_tf = ProfileMeanCenteredScorer(tfidf_feats, name="tfidf_title_genres").fit(split)
    genre_jac = GenreJaccardScorer(name="genre_jaccard").fit(split)

    cand_scorers: list[BaseScorer] = [ease, item_knn, user_knn, als, bpr, graph, content_tf, genre_jac]
    cand_names = tuple(s.name for s in cand_scorers) + (pop_sc.name,)
    masks = {s.name: infer_scorable_item_mask(s, split) for s in cand_scorers + [pop_sc]}

    # --- Candidate generation (NO positive injection!) ---
    gen = CandidateGenerator(
        cand_scorers,
        per_scorer_k=k_cand,
        max_candidates=None,
        popular_scorer=pop_sc,
        popular_k=popular_k,
        scorable_masks=masks,
    )
    val_users = split.eval_users("val")
    test_users = split.eval_users("test")
    rel_val_map = split.relevant_items_by_user("val", threshold=cfg.eval.relevant_threshold)
    rel_test_map = split.relevant_items_by_user("test", threshold=cfg.eval.relevant_threshold)

    val_cand, val_cst = gen.generate_batch(
        val_users, seen_map=split.seen_items_by_user(include_val=False),
        rel_map=rel_val_map, part="val", inject_positives=False, recall_k=200,
    )
    test_cand, test_cst = gen.generate_batch(
        test_users, seen_map=split.seen_items_by_user(include_val=True),
        rel_map=rel_test_map, part="test", inject_positives=False, recall_k=200,
    )

    # Candidate recall summary
    def _fmt_cand_stats(st: dict[str, Any]) -> dict[str, Any]:
        pa_arr = np.asarray(st["pool_sizes"], dtype=np.float64) if st["pool_sizes"] else np.zeros(1)
        return {
            "n_users_evaluated": len(st["union_recalls"]),
            "n_users_skipped_no_relevant": int(st["n_users_skipped_no_relevant"]),
            "pool_size_mean": round(float(pa_arr.mean()), 2),
            "pool_size_median": round(float(np.median(pa_arr)), 1),
            "union_recall": round(float(np.mean(st["union_recalls"])), 5) if st["union_recalls"] else 0.0,
            "rrf_combined_recall@200": round(float(np.mean(st["rrf_recalls_k"])), 5) if st["rrf_recalls_k"] else 0.0,
            "per_scorer_recall@200": {
                k: round(float(np.mean(v)), 5) if v else 0.0 for k, v in st["per_scorer_recalls"].items()
            },
        }

    cand_summary = {"val": _fmt_cand_stats(val_cst), "test": _fmt_cand_stats(test_cst)}

    # --- Stage 2 meta-features (strictly train-only stats + val-only normalizer!) ---
    stats = build_train_stats(split, dataset_name=cfg.dataset.name, shrunk_m=20.0)
    val_lookup = {
        (int(uu), int(ii)): float(rr)
        for uu, ii, rr in zip(
            split.val["user_idx"].to_numpy(dtype=np.int32),
            split.val["item_idx"].to_numpy(dtype=np.int32),
            split.val["rating"].to_numpy(dtype=np.float32),
        )
    }
    emb_dense = tfidf_feats.matrix.toarray().astype(np.float32)
    val_feat_raw = enrich_candidates_with_features(val_cand, stats, emb_matrix=emb_dense, val_ratings_lookup=val_lookup, relevant_threshold=cfg.eval.relevant_threshold)
    test_feat_raw = enrich_candidates_with_features(test_cand, stats, emb_matrix=emb_dense, val_ratings_lookup=None)

    # Split val USERS into meta-fit (80%) and meta-select (20%) for honest zero-overlap selection
    fit_full, sel_df, fit_u_list, sel_u_list = split_users_for_inner_val(val_feat_raw, val_frac=0.20, seed=use_seed)
    fit_sampled = sample_meta_negatives(fit_full, neg_per_pos=50, strategy="uniform", label_col="label_bin", seed=use_seed)

    norm = ScoreNormalizer().fit(fit_sampled, part_label="val_meta_train")
    fit_df = norm.transform(fit_sampled)
    sel_df_n = norm.transform(sel_df)
    test_df_n = norm.transform(test_feat_raw)

    feature_cols = [c for c in select_feature_columns(fit_df) if c in test_df_n.columns]
    # Split meta-fit USERS for early stopping (disjoint from sel_df & test!)
    in_tr, in_va, _, _ = split_users_for_inner_val(fit_df, val_frac=0.20, seed=use_seed)

    # --- Fit Stage 2 models ---
    fit_ratings = np.array(
        [val_lookup.get((int(uu), int(ii)), np.nan) for uu, ii in zip(fit_df["user_idx"].to_numpy(dtype=np.int32), fit_df["item_idx"].to_numpy(dtype=np.int32))],
        dtype=np.float32,
    )
    m_e6a, _ = fit_linear_blend_rmse(fit_df, fit_ratings, cand_names)
    m_e6b, yang_info = yang_et_al_style_blend(cand_names, has_demographics=False)
    m_e7a, _ = fit_linear_blend_ndcg(sel_df_n, rel_val_map, cand_names, n_random_trials=25, seed=use_seed)
    m_e7b = RRFFusion(k_rrf=40.0, scorer_names=cand_names, name="E7b_rrf")
    m_e8 = LogisticStacker(cand_names, c_reg=1.0, include_missing=True, include_ranks=True).fit(fit_df)
    cf_in = tuple(n for n in ("ease", "item_knn", "user_knn", "implicit_als", "bpr_mf", "graph_L20_h1") if n in cand_names)
    cp_in = tuple(n for n in ("tfidf_title_genres", "genre_jaccard", "global_pop") if n in cand_names)
    m_rq3 = AdaptiveHistoryWeightFusion(kappa=10.0, cf_scorers=cf_in, content_pop_scorers=cp_in)

    m_e9 = LGBMLambdaRanker(
        num_boost_round=400, num_leaves=31, learning_rate=0.05, min_data_in_leaf=20,
        early_stopping_rounds=30, label_col="label_bin", seed=use_seed,
    ).fit(in_tr, in_va, feature_cols=feature_cols)

    stage2_models: dict[str, tuple[str, np.ndarray]] = {
        "E6a_linear_rmse_diag": ("diag_rmse", m_e6a.predict(test_df_n)),
        "E6b_yang_style_diag": ("diag_yang", m_e6b.predict(test_df_n)),
        "E7a_linear_ndcg10": ("headline", m_e7a.predict(test_df_n)),
        "E7b_rrf": ("headline", m_e7b.predict(test_df_n)),
        "E8_logreg_stacker": ("headline", m_e8.predict(test_df_n)),
        "RQ3_adaptive_n_kappa": ("rq3_baseline", m_rq3.predict(test_df_n)),
        "E9_lgbm_lambdarank": ("headline", m_e9.predict(test_df_n)),
    }

    if run_mlp:
        m_e10 = PyTorchMLPRanker(
            hidden_sizes=(64, 32), dropout=0.2, learning_rate=0.003,
            loss_mode="listwise", max_epochs=mlp_epochs, patience=4, users_per_batch=64, seed=use_seed,
        ).fit(in_tr, in_va, feature_cols=feature_cols, checkpoint_dir=ckpt.dir / "e10_mlp", keep_last_epochs=5)
        stage2_models["E10_pytorch_mlp"] = ("headline", m_e10.predict(test_df_n))

    # --- ONE single TEST evaluation per final model (Rule 2) ---
    test_results: dict[str, dict[str, Any]] = {}
    stage1_baselines: list[tuple[str, BaseScorer]] = [
        ("E1_global_popularity", pop_sc),
        ("E1_recent_popularity", rec_pop),
        ("E1_shrunk_mean", shrunk),
        ("E1_user_item_bias", bias),
        ("E2_item_knn", item_knn),
        ("E2_user_knn", user_knn),
        ("E3_implicit_als", als),
        ("E3_bpr_mf", bpr),
        ("E3_ease", ease),
        ("E4_tfidf_title_genres", content_tf),
    ]
    from recsys.eval.protocol import FullCatalogEvaluator

    fc_eval = FullCatalogEvaluator(cfg.eval, diversity_features=genre_feats, batch_size=256)
    for m_name, sc in stage1_baselines:
        rep = fc_eval.evaluate(sc, split, part="test")
        test_results[m_name] = {"role": "stage1_base", **rep.to_summary_dict()}

    best_s2_name = ""
    best_s2_ndcg = -1.0
    best_s2_preds: np.ndarray | None = None
    for m_name, (role, preds) in stage2_models.items():
        rep = evaluate_candidate_predictions(
            test_df_n, preds, split, cfg.eval,
            model_name=m_name, part="test", diversity_features=genre_feats,
            is_diagnostic_e6=role.startswith("diag"),
            sample_seed=use_seed,
        )
        test_results[m_name] = {"role": role, **rep.to_summary_dict()}
        if role == "headline" and rep.metrics["ndcg@10"] > best_s2_ndcg:
            best_s2_ndcg = rep.metrics["ndcg@10"]
            best_s2_name = m_name
            best_s2_preds = preds

    assert best_s2_preds is not None
    top10_df = explain_top10_with_reasons(test_df_n, best_s2_preds, split, tfidf_feats, top_k=10)

    payload = {
        "dataset": cfg.dataset.name,
        "seed": use_seed,
        "n_users": split.n_users,
        "n_items": split.n_items,
        "n_train": int(len(split.train)),
        "n_val": int(len(split.val)),
        "n_test": int(len(split.test)),
        "best_stage2_model": best_s2_name,
        "best_stage2_test_ndcg@10": best_s2_ndcg,
        "candidate_recall": cand_summary,
        "models": test_results,
        "yang_cannot_reproduce": yang_info["cannot_reproduce"],
        "n_features": len(feature_cols),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    if save_outputs:
        art_dir.mkdir(parents=True, exist_ok=True)
        rep_dir.mkdir(parents=True, exist_ok=True)
        top10_df.to_parquet(art_dir / "top10_recommendations.parquet", index=False, compression="zstd")
        # Save clean compact sample for demo.ipynb (no raw data!)
        (rep_dir / "ml100k_v01_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        lines = [
            f"# ML-100K Prototype v0.1 Results (WBS 8.1–8.3)",
            "",
            f"> **Command:** `python -m recsys.prototype --config configs/ml100k.yaml` | **Seed:** `{use_seed}` | **Elapsed:** `{payload['elapsed_s']}s`",
            f"> **Protocol:** per-user chronological `70/10/20`, full-catalogue unseen ranking, `relevant = rating >= {cfg.eval.relevant_threshold}` (`{len(split.train):,}` train / `{len(split.val):,}` val / `{len(split.test):,}` test).",
            f"> **Candidate pool (`test`):** mean `{cand_summary['test']['pool_size_mean']}`, union recall **`{cand_summary['test']['union_recall']:.5f}`**, RRF `Recall@200` **`{cand_summary['test']['rrf_combined_recall@200']:.5f}`** (zero positive injection).",
            "",
            "## Test Leaderboard (One Test-Window Run per Final Model, Rule 2)",
            "",
            "| Model | Role | **NDCG@10** | Recall@10 | Recall@20 | Precision@10 | F1@10 | HR@10 | Coverage@10 | ILD@10 | Novelty@10 | Gini@10 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mn, info in sorted(test_results.items(), key=lambda kv: kv[1]["metrics"]["ndcg@10"], reverse=True):
            mt = info["metrics"]
            ild_v = f"{mt.get('ild@10', 0.0):.4f}" if mt.get("ild@10") else "—"
            lines.append(
                f"| `{mn}` | `{info['role']}` | **{mt['ndcg@10']:.5f}** | {mt['recall@10']:.5f} | "
                f"{mt['recall@20']:.5f} | {mt['precision@10']:.5f} | {mt['f1@10']:.5f} | {mt['hit_rate@10']:.5f} | "
                f"{mt['coverage@10']:.5f} | {ild_v} | {mt['novelty@10']:.3f} | {mt['gini@10']:.5f} |"
            )
        lines.extend([
            "",
            f"- **Best Stage 2 headline model:** **`{best_s2_name}`** (`NDCG@10 = {best_s2_ndcg:.5f}`).",
            f"- **Ranked top-10 lists w/ reasons saved to:** `{art_dir / 'top10_recommendations.parquet'}` (`{len(top10_df):,}` rows).",
            "",
        ])
        (rep_dir / "ml100k_v01_results.md").write_text("\n".join(lines), encoding="utf-8")

    return {"summary": payload, "top10_df": top10_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="WBS 8.1 one-command prototype pipeline")
    parser.add_argument("--config", type=Path, default=Path("configs/ml100k.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = run_prototype_pipeline(cfg)
    logger.info(
        "Prototype v0.1 DONE in %.1fs | Best Stage 2: %s (test NDCG@10=%.5f)",
        res["summary"]["elapsed_s"],
        res["summary"]["best_stage2_model"],
        res["summary"]["best_stage2_test_ndcg@10"],
    )


if __name__ == "__main__":
    main()
