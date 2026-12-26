"""Stage 1 -> Stage 2 candidate generation with full base scores, ranks, missing flags, and recall@200.

Rules enforced:
- Never inject validation or test positives into evaluation candidates (hard guard).
- Never allow leaky ablation scorers (``ALLOW_IN_HEADLINE = False``, e.g. Genome) into
  headline candidate pools (hard guard).
- Never fill unscorable entries with 0.0 (Rule 4): emit ``score=NaN``, ``rank=-1``, ``missing=1``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from recsys.data.schema import SplitBundle
from recsys.models.base import BaseScorer


@dataclass(frozen=True)
class ScorerSlot:
    """Wrapper attaching an optional boolean scorable-item mask per scorer."""

    scorer: BaseScorer
    name: str
    item_scorable_mask: np.ndarray | None = None  # shape (n_items,), True if scorer can score item
    is_popular_share: bool = False


def infer_scorable_item_mask(scorer: BaseScorer, split: SplitBundle) -> np.ndarray:
    """Infer which items ``scorer`` can genuinely score (False for cold / zero-content items)."""
    n_items = split.n_items
    name_low = scorer.name.lower()

    # Content / profile scorers exposing .features.has_content
    feats = getattr(scorer, "features", None)
    if feats is not None and hasattr(feats, "has_content"):
        return np.asarray(feats.has_content, dtype=bool).copy()
    feats_tr = getattr(scorer, "features_", None)
    if feats_tr is not None and hasattr(feats_tr, "has_content"):
        return np.asarray(feats_tr.has_content, dtype=bool).copy()

    # Genre Jaccard: scorable if item has at least one known genre
    item_deg = getattr(scorer, "_item_deg", None)
    if item_deg is not None and len(item_deg) == n_items:
        return np.asarray(item_deg, dtype=np.float32) > 0.0

    # Popularity / CF models: only train-observed items (cold items cannot be scored)
    if any(k in name_low for k in ("ease", "knn", "als", "bpr", "biased_mf", "graph", "pop", "shrunk", "bias")):
        mask = np.zeros(n_items, dtype=bool)
        tr_items = np.unique(split.train["item_idx"].to_numpy(dtype=np.int32))
        mask[tr_items] = True
        # Further restrict graph to active nodes if graph_stats_ / transition exists
        trans = getattr(scorer, "_transition", None)
        if trans is not None and hasattr(trans, "getnnz"):
            # An item is scorable by graph if it has at least one incoming/outgoing edge
            out_nz = np.asarray(trans.getnnz(axis=1) > 0, dtype=bool)
            in_nz = np.asarray(trans.getnnz(axis=0) > 0, dtype=bool)
            mask &= (out_nz | in_nz)
        # Further restrict EASE to its active top-N item pool
        ease_items = getattr(scorer, "_top_items", None)
        if ease_items is not None:
            ease_mask = np.zeros(n_items, dtype=bool)
            ease_mask[np.asarray(ease_items, dtype=np.int32)] = True
            mask &= ease_mask
        return mask

    return np.ones(n_items, dtype=bool)


def _check_headline_allowed(scorer: BaseScorer) -> None:
    if not getattr(scorer, "ALLOW_IN_HEADLINE", True):
        raise ValueError(
            f"Rule violation: scorer '{scorer.name}' has ALLOW_IN_HEADLINE=False "
            "(leaky ablation) and cannot enter headline candidate generation."
        )


def _top_k_unseen_from_row(
    scores: np.ndarray,
    scorable_mask: np.ndarray,
    exclude_idx: np.ndarray,
    k: int,
) -> np.ndarray:
    """Return top-k unseen scorable item indices ordered descending by score (ties by item_idx)."""
    work = scores.astype(np.float32, copy=True)
    invalid = (~scorable_mask) | (~np.isfinite(work))
    work[invalid] = -np.inf
    if exclude_idx.size > 0:
        work[exclude_idx] = -np.inf
    n_valid = int(np.sum(np.isfinite(work)))
    eff_k = min(k, n_valid)
    if eff_k <= 0:
        return np.empty(0, dtype=np.int32)
    idx = np.argpartition(work, -eff_k)[-eff_k:]
    order = np.lexsort((idx, -work[idx]))
    return idx[order].astype(np.int32)


def _unseen_ranks_for_candidates(
    scores: np.ndarray,
    scorable_mask: np.ndarray,
    exclude_idx: np.ndarray,
    cand_arr: np.ndarray,
) -> np.ndarray:
    """Exact 1-based unseen ranks for ``cand_arr`` (-1 if unscorable/missing)."""
    n_cand = cand_arr.size
    out = np.full(n_cand, -1, dtype=np.int32)
    if n_cand == 0:
        return out
    work = scores.astype(np.float32, copy=True)
    valid = scorable_mask & np.isfinite(work)
    if exclude_idx.size > 0:
        valid[exclude_idx] = False
    valid_scores = work[valid]
    if valid_scores.size == 0:
        return out

    # Sort descending once; rank(x) = 1 + count(strictly greater) for deterministic speed
    sorted_desc = np.sort(valid_scores)[::-1]
    neg_sorted = -sorted_desc
    cand_scores = work[cand_arr]
    cand_valid = valid[cand_arr]
    if np.any(cand_valid):
        # searchsorted(side='left') on negated descending array gives 0-based rank
        pos = np.searchsorted(neg_sorted, -cand_scores[cand_valid], side="left")
        out[cand_valid] = (pos + 1).astype(np.int32)
    return out


class CandidateGenerator:
    """Union top-K unseen candidates from multiple Stage 1 base scorers (+ popular share)."""

    def __init__(
        self,
        scorers: Sequence[BaseScorer],
        per_scorer_k: int = 100,
        max_candidates: int | None = 300,
        *,
        popular_scorer: BaseScorer | None = None,
        popular_k: int = 0,
        scorable_masks: dict[str, np.ndarray] | None = None,
        rrf_c: float = 60.0,
    ) -> None:
        if not scorers:
            raise ValueError("CandidateGenerator requires at least one scorer.")
        for s in scorers:
            _check_headline_allowed(s)
        if popular_scorer is not None:
            _check_headline_allowed(popular_scorer)

        self.scorers = list(scorers)
        self.popular_scorer = popular_scorer
        self.per_scorer_k = int(per_scorer_k)
        self.popular_k = int(popular_k)
        self.max_candidates = int(max_candidates) if max_candidates is not None else None
        self.rrf_c = float(rrf_c)
        self.scorable_masks = dict(scorable_masks or {})

        self.slots: list[ScorerSlot] = [
            ScorerSlot(
                scorer=s,
                name=s.name,
                item_scorable_mask=self.scorable_masks.get(s.name),
                is_popular_share=False,
            )
            for s in self.scorers
        ]
        if self.popular_scorer is not None and all(s.name != self.popular_scorer.name for s in self.scorers):
            self.slots.append(
                ScorerSlot(
                    scorer=self.popular_scorer,
                    name=self.popular_scorer.name,
                    item_scorable_mask=self.scorable_masks.get(self.popular_scorer.name),
                    is_popular_share=True,
                )
            )

    def _mask_for_slot(self, slot: ScorerSlot, n_items: int) -> np.ndarray:
        if slot.item_scorable_mask is not None:
            return slot.item_scorable_mask
        return np.ones(n_items, dtype=bool)

    def generate_for_user(
        self,
        user_idx: int,
        exclude_items: Iterable[int] | None = None,
    ) -> pd.DataFrame:
        """Build a candidate feature table for one user (backwards-compatible API)."""
        exc = np.array(sorted({int(i) for i in exclude_items}), dtype=np.int64) if exclude_items is not None else np.empty(0, dtype=np.int64)
        df, _ = self.generate_batch(
            [int(user_idx)],
            seen_map={int(user_idx): set(exc.tolist())},
            rel_map=None,
            part="inference",
            inject_positives=False,
        )
        return df

    def generate_batch(
        self,
        user_idxs: Sequence[int],
        *,
        seen_map: dict[int, set[int]],
        rel_map: dict[int, set[int]] | None = None,
        part: str = "val",
        inject_positives: bool = False,
        recall_k: int = 200,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Generate candidate table & recall@K/pool stats for a batch of users.

        Never injects validation/test positives into evaluation candidates.
        """
        if inject_positives and part in {"val", "test"}:
            raise ValueError(
                f"Leakage violation: inject_positives=True is strictly forbidden on '{part}' split!"
            )

        u_arr = np.asarray(user_idxs, dtype=np.int32)
        n_b = len(u_arr)
        if n_b == 0:
            return pd.DataFrame(), {"n_users": 0}

        # Score all slots in one fast batch matrix pass each
        slot_mats: dict[str, np.ndarray] = {}
        for slot in self.slots:
            slot_mats[slot.name] = np.asarray(slot.scorer.score_batch(u_arr), dtype=np.float32)

        n_items = next(iter(slot_mats.values())).shape[1]
        pop_name = self.popular_scorer.name if self.popular_scorer is not None else None

        rows_frames: list[dict[str, np.ndarray]] = []
        pool_sizes: list[int] = []
        per_scorer_recalls: dict[str, list[float]] = {slot.name: [] for slot in self.slots}
        union_recalls: list[float] = []
        rrf_recalls_k: list[float] = []
        union_hrs: list[float] = []
        rrf_hrs_k: list[float] = []
        missing_counts: dict[str, int] = {slot.name: 0 for slot in self.slots}
        total_cand_rows = 0
        n_skipped_no_rel = 0

        for ri, u_raw in enumerate(u_arr.tolist()):
            u = int(u_raw)
            exc_set = seen_map.get(u, set())
            exc_arr = np.fromiter(exc_set, dtype=np.int64, count=len(exc_set)) if exc_set else np.empty(0, dtype=np.int64)
            rel_set = rel_map.get(u, set()) if rel_map is not None else None

            cand_set: set[int] = set()
            pop_cand_set: set[int] = set()
            rrf_scores: dict[int, float] = {}
            topk_by_slot: dict[str, np.ndarray] = {}

            for slot in self.slots:
                s_row = slot_mats[slot.name][ri]
                mask = self._mask_for_slot(slot, n_items)
                # Compute top-max(per_scorer_k, recall_k) once per scorer for union + recall@recall_k
                fetch_k = max(self.per_scorer_k, recall_k, self.popular_k if slot.name == pop_name else 0)
                top_full = _top_k_unseen_from_row(s_row, mask, exc_arr, fetch_k)
                topk_by_slot[slot.name] = top_full

                # Add to union according to whether this slot is base scorer or popular share
                if slot.is_popular_share:
                    take_k = self.popular_k
                    pop_items = top_full[:take_k]
                    pop_cand_set.update(pop_items.tolist())
                    for rk, iid in enumerate(pop_items.tolist(), start=1):
                        cand_set.add(iid)
                        rrf_scores[iid] = rrf_scores.get(iid, 0.0) + 1.0 / (self.rrf_c + rk)
                else:
                    take_k = self.per_scorer_k
                    base_items = top_full[:take_k]
                    for rk, iid in enumerate(base_items.tolist(), start=1):
                        cand_set.add(iid)
                        rrf_scores[iid] = rrf_scores.get(iid, 0.0) + 1.0 / (self.rrf_c + rk)
                    if pop_name is not None and slot.name == pop_name and self.popular_k > 0:
                        pop_cand_set.update(top_full[: self.popular_k].tolist())

            if not cand_set:
                continue

            ordered = sorted(cand_set, key=lambda iid: (-rrf_scores[iid], iid))
            if self.max_candidates is not None and len(ordered) > self.max_candidates:
                ordered = ordered[: self.max_candidates]
            cand_arr = np.asarray(ordered, dtype=np.int32)
            n_c = cand_arr.size
            pool_sizes.append(n_c)
            total_cand_rows += n_c

            # Recall metrics (strictly against rel_set without EVER injecting rel_set!)
            if rel_set is not None:
                if len(rel_set) == 0:
                    n_skipped_no_rel += 1
                else:
                    denom = float(len(rel_set))
                    for slot in self.slots:
                        hits_s = sum(1 for x in topk_by_slot[slot.name][:recall_k].tolist() if x in rel_set)
                        per_scorer_recalls[slot.name].append(hits_s / denom)
                    u_hits = sum(1 for x in ordered if x in rel_set)
                    union_recalls.append(u_hits / denom)
                    union_hrs.append(1.0 if u_hits > 0 else 0.0)
                    r_hits = sum(1 for x in ordered[:recall_k] if x in rel_set)
                    rrf_recalls_k.append(r_hits / denom)
                    rrf_hrs_k.append(1.0 if r_hits > 0 else 0.0)

            rec: dict[str, np.ndarray] = {
                "user_idx": np.full(n_c, u, dtype=np.int32),
                "item_idx": cand_arr,
                "rrf_score": np.asarray([rrf_scores[int(x)] for x in ordered], dtype=np.float32),
                "rrf_rank": np.arange(1, n_c + 1, dtype=np.int32),
                "from_popular": np.asarray([1 if int(x) in pop_cand_set else 0 for x in ordered], dtype=np.int8),
            }
            if rel_set is not None:
                rec["label"] = np.asarray([1 if int(x) in rel_set else 0 for x in ordered], dtype=np.int8)

            for slot in self.slots:
                s_row = slot_mats[slot.name][ri]
                mask = self._mask_for_slot(slot, n_items)
                raw_sc = s_row[cand_arr].astype(np.float32, copy=True)
                miss = (~mask[cand_arr]) | (~np.isfinite(raw_sc))
                # Rule 4: keep NaN for missing scores (never fill with 0!)
                raw_sc[miss] = np.nan
                ranks = _unseen_ranks_for_candidates(s_row, mask, exc_arr, cand_arr)
                ranks[miss] = -1
                rec[f"score_{slot.name}"] = raw_sc
                rec[f"rank_{slot.name}"] = ranks
                rec[f"missing_{slot.name}"] = miss.astype(np.int8)
                missing_counts[slot.name] += int(miss.sum())

            rows_frames.append(rec)

        if rows_frames:
            combined: dict[str, np.ndarray] = {
                col: np.concatenate([rf[col] for rf in rows_frames])
                for col in rows_frames[0]
            }
            df = pd.DataFrame(combined)
        else:
            df = pd.DataFrame()

        stats: dict[str, Any] = {
            "n_users_requested": n_b,
            "n_users_with_pool": len(pool_sizes),
            "n_users_skipped_no_relevant": n_skipped_no_rel,
            "total_cand_rows": total_cand_rows,
            "pool_sizes": pool_sizes,
            "per_scorer_recalls": per_scorer_recalls,
            "union_recalls": union_recalls,
            "union_hrs": union_hrs,
            "rrf_recalls_k": rrf_recalls_k,
            "rrf_hrs_k": rrf_hrs_k,
            "missing_counts": missing_counts,
        }
        return df, stats
