"""RQ1 content feature builders fitted strictly on the training window (Rule 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.schema import SplitBundle


@dataclass
class ContentFeatures:
    """Item-by-feature matrix aligned with ``item_idx`` in ``[0, n_items)``."""

    kind: str
    matrix: sparse.csr_matrix | np.ndarray
    feature_names: tuple[str, ...]
    has_content_mask: np.ndarray  # bool array of length n_items

    @property
    def n_items(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.matrix.shape[1])


def _aggregate_tags_by_item(
    n_items: int,
    train_tags: pd.DataFrame | None,
) -> list[str]:
    """Aggregate lowercased train-window tags per item_idx (empty string if none)."""
    buckets: list[list[str]] = [[] for _ in range(n_items)]
    if train_tags is None or train_tags.empty:
        return [""] * n_items
    for idx, tag in zip(
        train_tags["item_idx"].to_numpy(dtype=np.int64),
        train_tags["tag"].astype(str).tolist(),
        strict=True,
    ):
        cleaned = tag.strip().lower()
        if cleaned:
            buckets[int(idx)].append(cleaned)
    return [" ".join(tokens) for tokens in buckets]


def _build_item_documents(split: SplitBundle, *, include_tags: bool = True) -> list[str]:
    """Build text documents per item_idx from catalog metadata + train-only tags."""
    items_sorted = split.items.sort_values("item_idx")
    titles = items_sorted["title"].astype(str).tolist()
    genres = [
        "" if g == "(no genres listed)" else g.replace("|", " ")
        for g in items_sorted["genres"].astype(str).tolist()
    ]
    tag_docs = (
        _aggregate_tags_by_item(split.n_items, split.train_tags)
        if include_tags
        else [""] * split.n_items
    )
    return [f"{t} {g} {tg}".strip() for t, g, tg in zip(titles, genres, tag_docs, strict=True)]


def _dunning_signed_llr(
    k11: np.ndarray,
    k12: np.ndarray,
    k21: np.ndarray,
    k22: np.ndarray,
) -> np.ndarray:
    """Compute signed Dunning log-likelihood ratio (G^2) for 2x2 contingency tables."""
    k11 = k11.astype(np.float64)
    k12 = k12.astype(np.float64)
    k21 = k21.astype(np.float64)
    k22 = k22.astype(np.float64)

    n = k11 + k12 + k21 + k22
    r1 = k11 + k12
    r2 = k21 + k22
    c1 = k11 + k21
    c2 = k12 + k22

    def _term(k: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
        expected = (r * c) / np.maximum(n, 1e-12)
        out = np.zeros_like(k, dtype=np.float64)
        mask = (k > 0) & (expected > 0)
        out[mask] = k[mask] * np.log(k[mask] / expected[mask])
        return out

    g2 = 2.0 * (
        _term(k11, r1, c1)
        + _term(k12, r1, c2)
        + _term(k21, r2, c1)
        + _term(k22, r2, c2)
    )
    e11 = (r1 * c1) / np.maximum(n, 1e-12)
    sign = np.where(k11 >= e11, 1.0, -1.0)
    return sign * np.maximum(g2, 0.0)


class GenreFeatureBuilder:
    """Multi-hot L2-normalized genre vectors (catalog metadata only)."""

    def fit_transform(self, split: SplitBundle) -> ContentFeatures:
        items_sorted = split.items.sort_values("item_idx")
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        has_content = np.zeros(split.n_items, dtype=bool)

        for idx, g_str in enumerate(items_sorted["genres"].astype(str).tolist()):
            if not g_str or g_str == "(no genres listed)":
                continue
            tokens = [g.strip() for g in g_str.split("|") if g.strip() and g.strip() != "(no genres listed)"]
            if not tokens:
                continue
            has_content[idx] = True
            for tok in tokens:
                col = vocab.setdefault(tok, len(vocab))
                rows.append(idx)
                cols.append(col)

        vals = np.ones(len(rows), dtype=np.float32)
        mat = sparse.csr_matrix(
            (vals, (rows, cols)),
            shape=(split.n_items, max(1, len(vocab))),
            dtype=np.float32,
        )
        mat = normalize(mat, norm="l2", axis=1)
        ordered_names = tuple(k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1]))
        return ContentFeatures(
            kind="genre",
            matrix=mat,
            feature_names=ordered_names,
            has_content_mask=has_content,
        )


class TfidfContentBuilder:
    """TF-IDF over title + genres + train-window tags (Rule 1)."""

    def __init__(self, max_features: int = 10000, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer: TfidfVectorizer | None = None

    def fit_transform(self, split: SplitBundle) -> ContentFeatures:
        docs = _build_item_documents(split, include_tags=True)
        # Fit vocabulary strictly on items observed in train (Rule 1)
        train_item_idxs = np.sort(split.train["item_idx"].unique())
        train_docs = [docs[int(i)] for i in train_item_idxs]

        # Clamp min_df for tiny synthetic or prototype splits
        effective_min_df = min(self.min_df, max(1, len(train_docs)))
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=effective_min_df,
            lowercase=True,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.vectorizer.fit(train_docs)
        mat = self.vectorizer.transform(docs).tocsr()
        has_content = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
        names = tuple(self.vectorizer.get_feature_names_out().tolist())
        return ContentFeatures(
            kind="tfidf",
            matrix=mat,
            feature_names=names,
            has_content_mask=has_content,
        )


class LogLikelihoodFeatureBuilder:
    """Dunning Log-Likelihood Ratio (G^2) weighted content vectors (RQ1).

    Token weights reflect how strongly each token (from genres + title +
    train-window tags) is enriched in positively rated ``train`` interactions
    relative to non-positive ``train`` interactions. Zero val/test access.
    """

    def __init__(self, top_k_tokens: int = 1000, min_df: int = 2) -> None:
        self.top_k_tokens = top_k_tokens
        self.min_df = min_df
        self.vectorizer: CountVectorizer | None = None
        self.token_llr_: np.ndarray | None = None

    def fit_transform(self, split: SplitBundle) -> ContentFeatures:
        docs = _build_item_documents(split, include_tags=True)
        train_item_idxs = np.sort(split.train["item_idx"].unique())
        train_docs = [docs[int(i)] for i in train_item_idxs]

        effective_min_df = min(self.min_df, max(1, len(train_docs)))
        self.vectorizer = CountVectorizer(min_df=effective_min_df, lowercase=True, binary=True)
        self.vectorizer.fit(train_docs)
        x_bin = self.vectorizer.transform(docs).tocsr().astype(np.float64)

        # Item-level positive and negative interaction counts from train ONLY
        pos_mask = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
        item_arr = split.train["item_idx"].to_numpy(dtype=np.int32)
        pos_counts = np.bincount(item_arr[pos_mask], minlength=split.n_items).astype(np.float64)
        neg_counts = np.bincount(item_arr[~pos_mask], minlength=split.n_items).astype(np.float64)

        total_pos = float(pos_counts.sum())
        total_neg = float(neg_counts.sum())

        k11 = np.asarray(x_bin.T @ pos_counts).ravel()
        k21 = np.asarray(x_bin.T @ neg_counts).ravel()
        k12 = np.maximum(0.0, total_pos - k11)
        k22 = np.maximum(0.0, total_neg - k21)

        signed_llr = _dunning_signed_llr(k11, k12, k21, k22)
        vocab_names = np.asarray(self.vectorizer.get_feature_names_out())

        # Select top-K most informative tokens by |G^2|
        k = min(self.top_k_tokens, len(signed_llr))
        top_idx = np.argsort(np.abs(signed_llr))[::-1][:k]
        weights = np.maximum(signed_llr[top_idx], 0.0)
        # If all selected tokens have 0 positive LLR (degenerate tiny split), fall back to abs(G^2) + eps
        if not np.any(weights > 0):
            weights = np.abs(signed_llr[top_idx]) + 1e-6

        self.token_llr_ = signed_llr
        x_sel = x_bin[:, top_idx].tocsr()
        w_diag = sparse.diags(np.log1p(weights), format="csr")
        mat = (x_sel @ w_diag).astype(np.float32)
        mat = normalize(mat, norm="l2", axis=1)
        has_content = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
        return ContentFeatures(
            kind="llr",
            matrix=mat,
            feature_names=tuple(vocab_names[top_idx].tolist()),
            has_content_mask=has_content,
        )


class GenomeFeatureBuilder:
    """Dense genome relevance matrix with train-only centering/z-scoring (Rule 1)."""

    def __init__(self, center: bool = True, zscore: bool = False) -> None:
        self.center = center
        self.zscore = zscore
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit_transform(self, split: SplitBundle) -> ContentFeatures:
        if split.genome_scores is None or split.genome_tags is None:
            raise ValueError("Dataset split does not include genome_scores/genome_tags.")

        tag_ids = np.sort(split.genome_tags["tag_id"].unique())
        tag_id_to_col = {int(tid): idx for idx, tid in enumerate(tag_ids)}
        n_tags = len(tag_ids)

        gs = split.genome_scores
        rows = gs["item_idx"].to_numpy(dtype=np.int32)
        cols = gs["tag_id"].map(tag_id_to_col).to_numpy(dtype=np.int32)
        vals = gs["relevance"].to_numpy(dtype=np.float32)

        dense = np.zeros((split.n_items, n_tags), dtype=np.float32)
        dense[rows, cols] = vals

        has_content = np.zeros(split.n_items, dtype=bool)
        has_content[np.unique(rows)] = True

        # Fit scaler strictly on genome-covered items seen in TRAIN (Rule 1)
        train_items = np.unique(split.train["item_idx"].to_numpy(dtype=np.int32))
        fit_mask = np.zeros(split.n_items, dtype=bool)
        fit_mask[train_items] = True
        fit_mask &= has_content
        if not fit_mask.any():
            fit_mask = has_content

        if self.center or self.zscore:
            self.mean_ = dense[fit_mask].mean(axis=0, dtype=np.float64).astype(np.float32)
            self.std_ = dense[fit_mask].std(axis=0, dtype=np.float64).astype(np.float32)
            self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
            if self.center:
                dense[has_content] -= self.mean_
            if self.zscore:
                dense[has_content] /= self.std_

        # L2-normalize covered rows only; uncovered rows remain exact zeros
        norms = np.linalg.norm(dense[has_content], axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        dense[has_content] /= norms

        names = tuple(
            split.genome_tags.sort_values("tag_id")["tag"].astype(str).tolist()
        )
        return ContentFeatures(
            kind="genome",
            matrix=dense,
            feature_names=names,
            has_content_mask=has_content,
        )


class SentenceEmbeddingBuilder:
    """Optional sentence-transformers embedding builder for RQ1."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

    def fit_transform(self, split: SplitBundle) -> ContentFeatures:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install optional extra "
                "`pip install .[nlp]` to run RQ1 sentence-embedding experiments."
            ) from exc

        docs = _build_item_documents(split, include_tags=True)
        model = SentenceTransformer(self.model_name, device="cpu")
        emb = model.encode(
            docs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)
        has_content = np.asarray([bool(d) for d in docs], dtype=bool)
        dim_names = tuple(f"emb_{i}" for i in range(emb.shape[1]))
        return ContentFeatures(
            kind="sentence_embedding",
            matrix=emb,
            feature_names=dim_names,
            has_content_mask=has_content,
        )
