"""Typed YAML configuration schema and validation guards (Rule 5)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DatasetFormat = Literal["ml-100k", "ml-1m", "ml-20m"]
SplitStrategy = Literal["chronological_user", "random_user_e6"]
DedupeStrategy = Literal["keep_latest", "error"]


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset selection and parsing configuration."""

    name: str
    format: DatasetFormat
    data_dir: Path
    has_tags: bool = False
    has_genome: bool = False
    has_links: bool = False
    min_user_interactions: int = 5
    dedupe_strategy: DedupeStrategy = "keep_latest"


@dataclass(frozen=True)
class SplitConfig:
    """Train/val/test split configuration."""

    strategy: SplitStrategy = "chronological_user"
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    seed: int = 42
    is_diagnostic_e6: bool = False
    enforce_tag_train_cutoff: bool = True
    global_t1: str | None = None
    global_t2: str | None = None
    e6_random_seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    cold_user_ks: tuple[int, ...] = (5, 10, 20)

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0:
            raise ValueError("All split ratios must be strictly positive.")
        if self.strategy == "random_user_e6" and not self.is_diagnostic_e6:
            raise ValueError(
                "Rule 3 violation: random_user_e6 is allowed only with is_diagnostic_e6=True."
            )


@dataclass(frozen=True)
class EvalConfig:
    """Full-catalogue ranking evaluation protocol configuration."""

    primary_metric: str = "ndcg@10"
    relevant_threshold: float = 4.0
    ks: tuple[int, ...] = (5, 10, 20)
    mask_val_in_test: bool = True
    exclude_no_relevant_users: bool = True
    n_bootstrap: int = 0
    seed: int = 42

    def __post_init__(self) -> None:
        lower = self.primary_metric.lower()
        if lower in {"rmse", "mae", "mse"}:
            raise ValueError(
                f"Rule 3 violation: primary_metric cannot be '{self.primary_metric}'."
            )
        if not self.ks or any(k <= 0 for k in self.ks):
            raise ValueError(f"Evaluation ks must be positive integers, got {self.ks}")


@dataclass(frozen=True)
class CandidateConfig:
    """Stage 1 -> Stage 2 candidate generation configuration."""

    per_scorer_k: int = 100
    max_candidates: int = 300


@dataclass(frozen=True)
class FeatureConfig:
    """RQ1 content feature configuration."""

    tfidf_max_features: int = 10000
    tfidf_min_df: int = 2
    llr_top_k_tags: int = 1000
    genome_center: bool = True
    genome_zscore: bool = False
    sentence_model_name: str = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class TuningConfig:
    """Hyperparameter search ranges and equal-budget Optuna settings (Rule 5)."""

    n_trials: int = 20
    budget_mode: Literal["prototype", "final"] = "prototype"
    prototype_trials: int = 20
    final_trials: int = 50
    tune_sample_users: int | None = None
    tune_sample_seed: int = 42
    seed: int = 42
    item_knn_k_range: tuple[int, int] = (20, 200)
    item_knn_shrinkage_range: tuple[float, float] = (0.0, 200.0)
    popularity_prior_range: tuple[float, float] = (1.0, 100.0)
    tfidf_max_features_choices: tuple[int, ...] = (5000, 10000, 20000)
    tfidf_min_df_range: tuple[int, int] = (1, 10)
    llr_top_k_range: tuple[int, int] = (250, 3000)
    lgbm_num_leaves_range: tuple[int, int] = (15, 63)
    lgbm_learning_rate_range: tuple[float, float] = (0.01, 0.1)

    @property
    def active_trial_budget(self) -> int:
        if self.budget_mode == "prototype":
            return self.prototype_trials
        if self.budget_mode == "final":
            return self.final_trials
        raise ValueError(f"Unsupported budget_mode: {self.budget_mode}")


@dataclass(frozen=True)
class CleaningConfig:
    """Deterministic cleaning flags (Rule 5: unusual-user filtering OFF by default)."""

    filter_burst_users: bool = False
    burst_ratings_per_hour_threshold: int = 1000
    dedupe_ratings_keep: str = "last"
    dedupe_tags_keep: str = "last"


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration object for HMR."""

    dataset: DatasetConfig
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    best_params: dict[str, Any] = field(default_factory=dict)


def _as_pair_int(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    return (int(value[0]), int(value[1]))


def _as_pair_float(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    return (float(value[0]), float(value[1]))


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict) or "dataset" not in raw:
        raise ValueError(f"Invalid config file '{cfg_path}': missing 'dataset' section.")

    ds_raw = raw["dataset"]
    dataset = DatasetConfig(
        name=str(ds_raw["name"]),
        format=ds_raw["format"],
        data_dir=Path(ds_raw["data_dir"]),
        has_tags=bool(ds_raw.get("has_tags", False)),
        has_genome=bool(ds_raw.get("has_genome", False)),
        has_links=bool(ds_raw.get("has_links", False)),
        min_user_interactions=int(ds_raw.get("min_user_interactions", 5)),
        dedupe_strategy=ds_raw.get("dedupe_strategy", "keep_latest"),
    )

    cl_raw = raw.get("cleaning") or {}
    cleaning = CleaningConfig(
        filter_burst_users=bool(cl_raw.get("filter_burst_users", False)),
        burst_ratings_per_hour_threshold=int(
            cl_raw.get("burst_ratings_per_hour_threshold", 1000)
        ),
        dedupe_ratings_keep=str(cl_raw.get("dedupe_ratings_keep", "last")),
        dedupe_tags_keep=str(cl_raw.get("dedupe_tags_keep", "last")),
    )

    sp_raw = raw.get("split") or {}
    split = SplitConfig(
        strategy=sp_raw.get("strategy", "chronological_user"),
        train_ratio=float(sp_raw.get("train_ratio", 0.70)),
        val_ratio=float(sp_raw.get("val_ratio", 0.10)),
        test_ratio=float(sp_raw.get("test_ratio", 0.20)),
        seed=int(sp_raw.get("seed", 42)),
        is_diagnostic_e6=bool(sp_raw.get("is_diagnostic_e6", False)),
        enforce_tag_train_cutoff=bool(sp_raw.get("enforce_tag_train_cutoff", True)),
        global_t1=str(sp_raw["global_t1"]) if sp_raw.get("global_t1") else None,
        global_t2=str(sp_raw["global_t2"]) if sp_raw.get("global_t2") else None,
        e6_random_seeds=tuple(int(s) for s in sp_raw.get("e6_random_seeds", [42, 43, 44, 45, 46])),
        cold_user_ks=tuple(int(k) for k in sp_raw.get("cold_user_ks", [5, 10, 20])),
    )

    ev_raw = raw.get("eval") or {}
    eval_cfg = EvalConfig(
        primary_metric=str(ev_raw.get("primary_metric", "ndcg@10")),
        relevant_threshold=float(ev_raw.get("relevant_threshold", 4.0)),
        ks=tuple(int(k) for k in ev_raw.get("ks", [5, 10, 20])),
        mask_val_in_test=bool(ev_raw.get("mask_val_in_test", True)),
        exclude_no_relevant_users=bool(ev_raw.get("exclude_no_relevant_users", True)),
        n_bootstrap=int(ev_raw.get("n_bootstrap", 0)),
        seed=int(ev_raw.get("seed", 42)),
    )

    cand_raw = raw.get("candidates") or {}
    candidates = CandidateConfig(
        per_scorer_k=int(cand_raw.get("per_scorer_k", 100)),
        max_candidates=int(cand_raw.get("max_candidates", 300)),
    )

    feat_raw = raw.get("features") or {}
    features = FeatureConfig(
        tfidf_max_features=int(feat_raw.get("tfidf_max_features", 10000)),
        tfidf_min_df=int(feat_raw.get("tfidf_min_df", 2)),
        llr_top_k_tags=int(feat_raw.get("llr_top_k_tags", 1000)),
        genome_center=bool(feat_raw.get("genome_center", True)),
        genome_zscore=bool(feat_raw.get("genome_zscore", False)),
        sentence_model_name=str(feat_raw.get("sentence_model_name", "all-MiniLM-L6-v2")),
    )

    tun_raw = raw.get("tuning") or {}
    tuning = TuningConfig(
        n_trials=int(tun_raw.get("n_trials", 20)),
        budget_mode=tun_raw.get("budget_mode", "prototype"),
        prototype_trials=int(tun_raw.get("prototype_trials", 20)),
        final_trials=int(tun_raw.get("final_trials", 50)),
        tune_sample_users=(
            int(tun_raw["tune_sample_users"])
            if tun_raw.get("tune_sample_users") is not None
            else None
        ),
        tune_sample_seed=int(tun_raw.get("tune_sample_seed", 42)),
        seed=int(tun_raw.get("seed", 42)),
        item_knn_k_range=_as_pair_int(tun_raw.get("item_knn_k_range"), (20, 200)),
        item_knn_shrinkage_range=_as_pair_float(
            tun_raw.get("item_knn_shrinkage_range"), (0.0, 200.0)
        ),
        popularity_prior_range=_as_pair_float(
            tun_raw.get("popularity_prior_range"), (1.0, 100.0)
        ),
        tfidf_max_features_choices=tuple(
            int(v) for v in tun_raw.get("tfidf_max_features_choices", [5000, 10000, 20000])
        ),
        tfidf_min_df_range=_as_pair_int(tun_raw.get("tfidf_min_df_range"), (1, 10)),
        llr_top_k_range=_as_pair_int(tun_raw.get("llr_top_k_range"), (250, 3000)),
        lgbm_num_leaves_range=_as_pair_int(
            tun_raw.get("lgbm_num_leaves_range"), (15, 63)
        ),
        lgbm_learning_rate_range=_as_pair_float(
            tun_raw.get("lgbm_learning_rate_range"), (0.01, 0.1)
        ),
    )

    return PipelineConfig(
        dataset=dataset,
        cleaning=cleaning,
        split=split,
        eval=eval_cfg,
        candidates=candidates,
        features=features,
        tuning=tuning,
        best_params=dict(raw.get("best_params") or {}),
    )
