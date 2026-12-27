"""Feature flags & evaluation-status registry for all 9 optional demo features."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import HTTPException, Request, status

FeatureStatus = Literal["evaluated", "demo-only"]


@dataclass(frozen=True)
class FeatureSpec:
    key: str
    env_var: str
    label: str
    status: FeatureStatus
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        key="feedback_v2",
        env_var="FEATURE_FEEDBACK_V2",
        label="Not interested & Seen it feedback",
        status="demo-only",
        description="Immediate exclusion of 'not_interested' and 'seen_it' items on the next recommendation list.",
    ),
    FeatureSpec(
        key="discovery_slider",
        env_var="FEATURE_DISCOVERY_SLIDER",
        label="Discovery slider (MMR)",
        status="evaluated",
        description="Relevance-to-diversity trade-off slider using MMR (RQ5 frontier in capstone_analysis_results.md).",
    ),
    FeatureSpec(
        key="mood_filters",
        env_var="FEATURE_MOOD_FILTERS",
        label="Mood, theme, year & genre filters",
        status="demo-only",
        description="Tag-driven mood/theme presets combined with release-year and genre filters.",
    ),
    FeatureSpec(
        key="nl_search",
        env_var="FEATURE_NL_SEARCH",
        label="Natural-language semantic search",
        status="demo-only",
        description="Free-text plot/theme search using all-MiniLM-L6-v2 sentence embeddings (lexical fallback when offline).",
    ),
    FeatureSpec(
        key="group_recs",
        env_var="FEATURE_GROUP_RECS",
        label="Group recommendations (2–4 people)",
        status="demo-only",
        description="Side-by-side Average vs. Least-Misery aggregation across 2–4 user profiles.",
    ),
    FeatureSpec(
        key="taste_profile",
        env_var="FEATURE_TASTE_PROFILE",
        label="Taste profile & drift detector",
        status="demo-only",
        description="Genre mix, favorite release eras, and Jensen-Shannon taste drift between older and recent ratings.",
    ),
    FeatureSpec(
        key="trends_dashboard",
        env_var="FEATURE_TRENDS_DASHBOARD",
        label="EDA Trends dashboard",
        status="evaluated",
        description="Descriptive historical EDA statistics from ML-20M (never fed into model selection).",
    ),
    FeatureSpec(
        key="admin_compare",
        env_var="FEATURE_ADMIN_COMPARE",
        label="Admin model comparison",
        status="evaluated",
        description="Side-by-side comparison of verified test_s10k metrics and Holm-corrected Wilcoxon tests.",
    ),
    FeatureSpec(
        key="surprise_me",
        env_var="FEATURE_SURPRISE_ME",
        label="Surprise me (long-tail pick)",
        status="demo-only",
        description="Selects a relevant long-tail recommendation outside the head popularity tier.",
    ),
)


def _parse_bool(val: str | None, default: bool = True) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class FeatureFlags:
    enabled: dict[str, bool]

    @classmethod
    def from_env(cls) -> FeatureFlags:
        return cls(enabled={sp.key: _parse_bool(os.environ.get(sp.env_var), default=True) for sp in FEATURE_SPECS})

    def is_enabled(self, key: str) -> bool:
        return bool(self.enabled.get(key, False))

    def to_payload(self) -> list[dict[str, Any]]:
        return [
            {
                "key": sp.key,
                "label": sp.label,
                "enabled": self.is_enabled(sp.key),
                "status": sp.status,
                "description": sp.description,
            }
            for sp in FEATURE_SPECS
        ]


def require_feature(request: Request, key: str) -> None:
    flags: FeatureFlags = request.app.state.settings.features
    if not flags.is_enabled(key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature '{key}' is currently disabled by feature flag.",
        )
