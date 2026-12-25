"""Stage 1 -> Stage 2 candidate generation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from recsys.models.base import BaseScorer


class CandidateGenerator:
    """Union top-K unseen candidates from multiple Stage 1 base scorers."""

    def __init__(
        self,
        scorers: Sequence[BaseScorer],
        per_scorer_k: int = 100,
        max_candidates: int = 300,
    ) -> None:
        if not scorers:
            raise ValueError("CandidateGenerator requires at least one scorer.")
        self.scorers = list(scorers)
        self.per_scorer_k = per_scorer_k
        self.max_candidates = max_candidates

    def generate_for_user(
        self,
        user_idx: int,
        exclude_items: Iterable[int] | None = None,
    ) -> pd.DataFrame:
        """Build a candidate feature table for Stage 2 meta-model training/inference."""
        exc_set = set(int(i) for i in exclude_items) if exclude_items is not None else set()
        scorer_arrays: dict[str, np.ndarray] = {}
        candidate_set: set[int] = set()
        rrf_scores: dict[int, float] = {}

        for scorer in self.scorers:
            all_scores = np.asarray(scorer.score_all(user_idx), dtype=np.float32)
            scorer_arrays[scorer.name] = all_scores
            top_items, _ = scorer.recommend(
                user_idx, k=self.per_scorer_k, exclude_items=exc_set
            )
            for rank_idx, item_idx in enumerate(top_items.tolist(), start=1):
                candidate_set.add(item_idx)
                rrf_scores[item_idx] = rrf_scores.get(item_idx, 0.0) + 1.0 / (60.0 + rank_idx)

        if not candidate_set:
            cols = ["user_idx", "item_idx", *[f"score_{s.name}" for s in self.scorers]]
            return pd.DataFrame(columns=cols)

        ordered_cands = sorted(candidate_set, key=lambda iid: (-rrf_scores[iid], iid))
        if len(ordered_cands) > self.max_candidates:
            ordered_cands = ordered_cands[: self.max_candidates]

        cand_arr = np.asarray(ordered_cands, dtype=np.int32)
        data: dict[str, np.ndarray] = {
            "user_idx": np.full(cand_arr.size, user_idx, dtype=np.int32),
            "item_idx": cand_arr,
        }
        for s in self.scorers:
            data[f"score_{s.name}"] = scorer_arrays[s.name][cand_arr]
        return pd.DataFrame(data)
