"""Equal-budget Optuna hyperparameter tuning selecting on validation NDCG@10 (Rules 2, 3, 5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from recsys.config import PipelineConfig
from recsys.data.schema import SplitBundle
from recsys.eval.protocol import FullCatalogEvaluator
from recsys.features.content import (
    GenomeFeatureBuilder,
    GenreFeatureBuilder,
    LogLikelihoodFeatureBuilder,
    TfidfContentBuilder,
)
from recsys.models.base import BaseScorer
from recsys.models.baselines import (
    ContentCosineScorer,
    ItemKNNBaseline,
    PopularityScorer,
    RandomScorer,
)
from recsys.models.cf import (
    BiasedMFSGD,
    BPRMFScorer,
    EASEScorer,
    ImplicitALSScorer,
    ItemKNNAdjustedCosine,
    UserKNNPearson,
)
from recsys.models.non_personalized import (
    GlobalPopularityScorer,
    RecentPopularityScorer,
    ShrunkMeanRatingScorer,
    UserItemBiasScorer,
)

SUPPORTED_MODELS: tuple[str, ...] = (
    "random",
    "popularity",
    "global_popularity",
    "recent_popularity",
    "shrunk_mean",
    "user_item_bias",
    "item_knn",
    "item_knn_adj_cosine",
    "user_knn_pearson",
    "biased_mf_sgd",
    "bpr_mf",
    "implicit_als",
    "ease",
    "content_genre",
    "content_tfidf",
    "content_llr",
    "content_genome",
)


def build_model_from_params(
    model_name: str,
    params: dict[str, Any],
    split: SplitBundle,
    *,
    seed: int = 42,
) -> BaseScorer:
    """Instantiate and fit a Stage 1 scorer strictly on ``split.train`` (Rule 1)."""
    if model_name == "random":
        return RandomScorer(seed=int(params.get("seed", seed))).fit(split)
    if model_name == "popularity":
        return PopularityScorer(
            mode=str(params.get("mode", "positive_count")),
            prior_strength=float(params.get("prior_strength", 20.0)),
        ).fit(split)
    if model_name == "global_popularity":
        return GlobalPopularityScorer(
            mode=str(params.get("mode", "positive_count")),
        ).fit(split)
    if model_name == "recent_popularity":
        return RecentPopularityScorer(
            window_days=int(params.get("window_days", 365)),
            mode=str(params.get("mode", "positive_count")),
        ).fit(split)
    if model_name == "shrunk_mean":
        return ShrunkMeanRatingScorer(
            prior_strength=float(params.get("prior_strength", 25.0)),
        ).fit(split)
    if model_name == "user_item_bias":
        return UserItemBiasScorer(
            reg_item=float(params.get("reg_item", 25.0)),
            reg_user=float(params.get("reg_user", 10.0)),
            n_iters=int(params.get("n_iters", 10)),
        ).fit(split)
    if model_name == "item_knn":
        return ItemKNNBaseline(
            k_neighbors=int(params.get("k_neighbors", 100)),
            shrinkage=float(params.get("shrinkage", 20.0)),
        ).fit(split)
    if model_name == "item_knn_adj_cosine":
        return ItemKNNAdjustedCosine(
            k_neighbors=int(params.get("k_neighbors", 40)),
            shrinkage=float(params.get("shrinkage", 25.0)),
            min_overlap=int(params.get("min_overlap", 2)),
        ).fit(split)
    if model_name == "user_knn_pearson":
        return UserKNNPearson(
            k_neighbors=int(params.get("k_neighbors", 40)),
            shrinkage=float(params.get("shrinkage", 25.0)),
            min_overlap=int(params.get("min_overlap", 2)),
            max_ref_users=int(params.get("max_ref_users", 3000)),
            seed=int(params.get("seed", seed)),
        ).fit(split)
    if model_name == "biased_mf_sgd":
        return BiasedMFSGD(
            factors=int(params.get("factors", 50)),
            lr=float(params.get("lr", 0.005)),
            reg=float(params.get("reg", 0.05)),
            epochs=int(params.get("epochs", 20)),
            seed=int(params.get("seed", seed)),
        ).fit(split)
    if model_name == "bpr_mf":
        return BPRMFScorer(
            factors=int(params.get("factors", 64)),
            lr=float(params.get("lr", 0.005)),
            reg=float(params.get("reg", 0.01)),
            epochs=int(params.get("epochs", 10)),
            seed=int(params.get("seed", seed)),
        ).fit(split)
    if model_name == "implicit_als":
        return ImplicitALSScorer(
            factors=int(params.get("factors", 32)),
            alpha=float(params.get("alpha", 15.0)),
            reg=float(params.get("reg", 10.0)),
            iterations=int(params.get("iterations", 6)),
            seed=int(params.get("seed", seed)),
        ).fit(split)
    if model_name == "ease":
        return EASEScorer(
            l2_reg=float(params.get("l2_reg", 500.0)),
            max_items=int(params.get("max_items", 3000)),
        ).fit(split)
    if model_name == "content_genre":
        feats = GenreFeatureBuilder().fit_transform(split)
        return ContentCosineScorer(feats, name="content_genre").fit(split)
    if model_name == "content_tfidf":
        feats = TfidfContentBuilder(
            max_features=int(params.get("max_features", 10000)),
            min_df=int(params.get("min_df", 2)),
        ).fit_transform(split)
        return ContentCosineScorer(feats, name="content_tfidf").fit(split)
    if model_name == "content_llr":
        feats = LogLikelihoodFeatureBuilder(
            top_k_tokens=int(params.get("top_k_tokens", 1000)),
            min_df=int(params.get("min_df", 2)),
        ).fit_transform(split)
        return ContentCosineScorer(feats, name="content_llr").fit(split)
    if model_name == "content_genome":
        feats = GenomeFeatureBuilder(
            center=bool(params.get("center", True)),
            zscore=bool(params.get("zscore", False)),
        ).fit_transform(split)
        return ContentCosineScorer(feats, name="content_genome").fit(split)
    raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")


def _suggest_params(trial: optuna.Trial, model_name: str, cfg: PipelineConfig) -> dict[str, Any]:
    t = cfg.tuning
    if model_name == "random":
        return {"seed": t.seed}
    if model_name == "popularity":
        mode = trial.suggest_categorical("mode", ["positive_count", "interaction_count", "bayesian_mean"])
        lo, hi = t.popularity_prior_range
        prior = trial.suggest_float("prior_strength", lo, hi)
        return {"mode": mode, "prior_strength": prior}
    if model_name == "global_popularity":
        return {"mode": trial.suggest_categorical("mode", ["positive_count", "interaction_count"])}
    if model_name == "recent_popularity":
        return {
            "window_days": trial.suggest_categorical("window_days", [90, 180, 365, 730, 1095, 1825, 2555, 3650]),
            "mode": trial.suggest_categorical("mode", ["positive_count", "interaction_count"]),
        }
    if model_name == "shrunk_mean":
        lo, hi = t.popularity_prior_range
        return {"prior_strength": trial.suggest_float("prior_strength", lo, hi)}
    if model_name == "user_item_bias":
        return {
            "reg_item": trial.suggest_float("reg_item", 1.0, 200.0),
            "reg_user": trial.suggest_float("reg_user", 1.0, 100.0),
            "n_iters": 10,
        }
    if model_name == "item_knn":
        k_lo, k_hi = t.item_knn_k_range
        s_lo, s_hi = t.item_knn_shrinkage_range
        return {
            "k_neighbors": trial.suggest_int("k_neighbors", k_lo, k_hi),
            "shrinkage": trial.suggest_float("shrinkage", s_lo, s_hi),
        }
    if model_name in ("item_knn_adj_cosine", "user_knn_pearson"):
        return {
            "k_neighbors": trial.suggest_categorical("k_neighbors", [10, 20, 40, 60, 80]),
            "shrinkage": trial.suggest_categorical("shrinkage", [5.0, 25.0, 100.0]),
            "min_overlap": trial.suggest_categorical("min_overlap", [2, 5]),
        }
    if model_name == "biased_mf_sgd":
        return {
            "factors": trial.suggest_categorical("factors", [20, 50, 100]),
            "lr": trial.suggest_categorical("lr", [0.002, 0.005, 0.01]),
            "reg": trial.suggest_categorical("reg", [0.02, 0.05, 0.1]),
            "epochs": trial.suggest_int("epochs", 20, 50),
        }
    if model_name == "bpr_mf":
        return {
            "factors": trial.suggest_categorical("factors", [32, 64, 128]),
            "lr": trial.suggest_categorical("lr", [0.001, 0.005, 0.01]),
            "reg": trial.suggest_categorical("reg", [0.001, 0.01, 0.1]),
            "epochs": 10,
        }
    if model_name == "implicit_als":
        return {
            "factors": trial.suggest_categorical("factors", [16, 32, 64]),
            "alpha": trial.suggest_categorical("alpha", [5.0, 15.0, 40.0]),
            "reg": trial.suggest_categorical("reg", [1.0, 10.0, 50.0]),
            "iterations": 6,
        }
    if model_name == "ease":
        return {
            "l2_reg": trial.suggest_categorical("l2_reg", [100.0, 250.0, 500.0, 1000.0, 2000.0]),
            "max_items": 3000,
        }
    if model_name == "content_genre":
        return {}
    if model_name == "content_tfidf":
        m_lo, m_hi = t.tfidf_min_df_range
        return {
            "max_features": trial.suggest_categorical("max_features", list(t.tfidf_max_features_choices)),
            "min_df": trial.suggest_int("min_df", m_lo, m_hi),
        }
    if model_name == "content_llr":
        k_lo, k_hi = t.llr_top_k_range
        m_lo, m_hi = t.tfidf_min_df_range
        return {
            "top_k_tokens": trial.suggest_int("top_k_tokens", k_lo, k_hi),
            "min_df": trial.suggest_int("min_df", m_lo, m_hi),
        }
    if model_name == "content_genome":
        return {
            "center": trial.suggest_categorical("center", [True, False]),
            "zscore": trial.suggest_categorical("zscore", [True, False]),
        }
    raise ValueError(f"Unsupported model '{model_name}' for Optuna tuning.")


@dataclass(frozen=True)
class TuningResult:
    """Output of an equal-budget Optuna study optimizing validation NDCG@10."""

    model_name: str
    budget_mode: str
    n_trials_requested: int
    n_trials_completed: int
    tune_sample_users: int | None
    tune_sample_seed: int
    best_params: dict[str, Any]
    best_val_ndcg10: float
    trials_df: pd.DataFrame


def tune_model_optuna(
    model_name: str,
    cfg: PipelineConfig,
    split: SplitBundle,
    evaluator: FullCatalogEvaluator,
    *,
    budget_override: int | None = None,
    tune_sample_users_override: int | None = None,
    trials_csv_path: Path | None = None,
) -> TuningResult:
    """Tune a model with Optuna selecting STRICTLY on validation NDCG@10 (Rules 2 & 3).

    Every method receives the SAME trial budget:
      - prototype: cfg.tuning.prototype_trials (default 20)
      - final:     cfg.tuning.final_trials     (default 50)
    """
    n_trials = cfg.tuning.active_trial_budget if budget_override is None else int(budget_override)
    if n_trials <= 0:
        raise ValueError(f"Trial budget must be positive, got {n_trials}")

    sample_n = (
        cfg.tuning.tune_sample_users
        if tune_sample_users_override is None
        else tune_sample_users_override
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=cfg.tuning.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def _objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name, cfg)
        scorer = build_model_from_params(model_name, params, split, seed=cfg.tuning.seed)
        # Strictly evaluate on VALIDATION split (Rule 2), NEVER test, NEVER RMSE (Rule 3)!
        rep = evaluator.evaluate(
            scorer,
            split,
            part="val",
            sample_n_users=sample_n,
            sample_seed=cfg.tuning.tune_sample_seed,
        )
        score = float(rep.metrics.get("ndcg@10", 0.0))
        trial.set_user_attr("eval_label", rep.evaluation_label)
        return score

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    trials_df = study.trials_dataframe()
    if trials_csv_path is not None:
        trials_csv_path.parent.mkdir(parents=True, exist_ok=True)
        trials_df.to_csv(trials_csv_path, index=False, encoding="utf-8")

    return TuningResult(
        model_name=model_name,
        budget_mode=cfg.tuning.budget_mode,
        n_trials_requested=n_trials,
        n_trials_completed=len(study.trials),
        tune_sample_users=sample_n,
        tune_sample_seed=cfg.tuning.tune_sample_seed,
        best_params=dict(study.best_params),
        best_val_ndcg10=float(study.best_value),
        trials_df=trials_df,
    )
