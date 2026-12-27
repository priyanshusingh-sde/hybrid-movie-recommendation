"""E4a-E4d content encoders with chunking, L2 normalization, caching, and version metadata.

All encoders obey Rule 1 (no val/test ratings used in any vocabulary, LLR weight,
Word2Vec corpus, or scaler).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.schema import SplitBundle
from recsys.features.content import ContentFeatures, _dunning_signed_llr
from recsys.logger import get_logger

logger = get_logger("recsys.features.encoders")

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def _lib_version(pkg: str) -> str | None:
    try:
        mod = importlib.import_module(pkg)
        return getattr(mod, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        return None


def _l2_normalize_dense(mat: np.ndarray) -> np.ndarray:
    mat = mat.astype(np.float32, copy=False)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def chunk_text(text: str, *, max_words: int = 180, overlap_words: int = 30) -> list[str]:
    """Split long plot text into overlapping word chunks for transformer encoding."""
    words = text.split()
    if not words:
        return [""]
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


@dataclass(frozen=True)
class MovieTextBundle:
    texts: list[str]
    has_overview: np.ndarray
    n_with_overview: int
    input_mode: str


def build_movie_texts(
    items_df: pd.DataFrame,
    overviews_df: pd.DataFrame | None,
    *,
    mode: str = "full",
) -> MovieTextBundle:
    """Construct aligned text strings per ``item_idx`` for ``title_only``, ``title_plot``, or ``full``."""
    if mode not in {"title_only", "title_plot", "full"}:
        raise ValueError(f"Unsupported text mode '{mode}'.")
    items = items_df.sort_values("item_idx").reset_index(drop=True)
    n_items = len(items)

    ov_text: dict[int, str] = {}
    has_ov = np.zeros(n_items, dtype=bool)
    if overviews_df is not None and not overviews_df.empty:
        col_idx = "movie_idx" if "movie_idx" in overviews_df.columns else "item_idx"
        for r in overviews_df.itertuples(index=False):
            idx = int(getattr(r, col_idx))
            if 0 <= idx < n_items:
                flag = bool(getattr(r, "has_overview", False))
                txt = str(getattr(r, "overview_text", "") or "").strip()
                if flag and txt:
                    ov_text[idx] = txt
                    has_ov[idx] = True

    texts: list[str] = []
    for row in items.itertuples(index=False):
        idx = int(row.item_idx)
        title = str(getattr(row, "title", "") or getattr(row, "clean_title", "") or "").strip()
        genres = str(getattr(row, "genres", "") or "unknown").replace("|", ", ").strip()
        year_raw = getattr(row, "year", None)
        year_str = f" ({int(year_raw)})" if year_raw is not None and not pd.isna(year_raw) else ""
        plot = ov_text.get(idx, "")
        fallback_plot = f"{title}{year_str} — {genres}".strip()

        if mode == "title_only":
            texts.append(title)
        elif mode == "title_plot":
            texts.append(f"{title}. {plot}".strip() if plot else title)
        else:  # "full": title, year, genres, plot (or fallback text)
            body = plot if plot else fallback_plot
            texts.append(f"{title}{year_str}. Genres: {genres}. {body}".strip())

    return MovieTextBundle(
        texts=texts,
        has_overview=has_ov,
        n_with_overview=int(has_ov.sum()),
        input_mode=mode,
    )


def _save_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def encode_genre_multihot(
    split: SplitBundle,
    *,
    cache_dir: Path | None = None,
) -> tuple[ContentFeatures, dict[str, Any]]:
    """E4a: L2-normalized genre multi-hot matrix."""
    t0 = time.perf_counter()
    items_sorted = split.items.sort_values("item_idx")
    vocab: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    has_content = np.zeros(split.n_items, dtype=bool)
    for idx, g_str in enumerate(items_sorted["genres"].astype(str).tolist()):
        toks = [g.strip() for g in g_str.split("|") if g.strip() and g.strip() not in {"(no genres listed)", "unknown"}]
        if not toks:
            continue
        has_content[idx] = True
        for t in sorted(set(toks)):
            col = vocab.setdefault(t, len(vocab))
            rows.append(idx)
            cols.append(col)
    mat = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(split.n_items, max(1, len(vocab))),
        dtype=np.float32,
    )
    mat = normalize(mat, norm="l2", axis=1).astype(np.float32)
    names = tuple(k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1]))
    meta = {
        "encoder": "E4a_genre_multihot",
        "shape": list(mat.shape),
        "nnz": int(mat.nnz),
        "sklearn_version": _lib_version("sklearn"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(cache_dir / "e4a_genre_multihot.npz", mat, compressed=False)
        _save_meta(cache_dir / "e4a_genre_multihot.meta.json", meta)
    return ContentFeatures("e4a_genre", mat, names, has_content), meta


def encode_tfidf(
    split: SplitBundle,
    texts: list[str],
    *,
    input_mode: str = "title_plot",
    max_features: int = 20_000,
    min_df: int = 2,
    ngram_range: tuple[int, int] = (1, 2),
    cache_dir: Path | None = None,
) -> tuple[ContentFeatures, dict[str, Any]]:
    """E4b: L2-normalized TF-IDF fitted strictly on train-visible item texts (Rule 1)."""
    t0 = time.perf_counter()
    train_items = np.sort(split.train["item_idx"].unique())
    train_docs = [texts[int(i)] for i in train_items]
    eff_min_df = min(min_df, max(1, len(train_docs)))

    vec = TfidfVectorizer(
        max_features=max_features,
        min_df=eff_min_df,
        ngram_range=ngram_range,
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )
    vec.fit(train_docs)
    mat = normalize(vec.transform(texts).tocsr(), norm="l2", axis=1).astype(np.float32)
    has_content = np.asarray(mat.getnnz(axis=1) > 0, dtype=bool)
    names = tuple(vec.get_feature_names_out().tolist())
    slug = f"e4b_tfidf_{_safe_slug(input_mode)}"
    meta = {
        "encoder": slug,
        "input_mode": input_mode,
        "shape": list(mat.shape),
        "nnz": int(mat.nnz),
        "max_features": max_features,
        "min_df": eff_min_df,
        "ngram_range": list(ngram_range),
        "sklearn_version": _lib_version("sklearn"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(cache_dir / f"{slug}.npz", mat, compressed=False)
        _save_meta(cache_dir / f"{slug}.meta.json", meta)
    return ContentFeatures(slug, mat, names, has_content), meta


def encode_llr_word2vec(
    split: SplitBundle,
    texts: list[str],
    *,
    input_mode: str = "title_plot",
    vector_size: int = 128,
    min_df: int = 2,
    window: int = 5,
    epochs: int = 8,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> tuple[ContentFeatures, dict[str, Any]]:
    """E4c: Log-Likelihood weighted Word2Vec (Yang et al. 2025 style, train-only Rule 1).

    Token weights are signed Dunning G^2 scores computed strictly from ``split.train``
    positive vs non-positive ratings. Uses ``gensim.models.Word2Vec`` when available,
    else deterministic co-occurrence TruncatedSVD word vectors (backend recorded in meta).
    """
    t0 = time.perf_counter()
    train_items = np.sort(split.train["item_idx"].unique())
    train_docs = [texts[int(i)] for i in train_items]
    eff_min_df = min(min_df, max(1, len(train_docs)))

    cv = CountVectorizer(min_df=eff_min_df, lowercase=True, binary=True, token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b")
    cv.fit(train_docs)
    x_bin = cv.transform(texts).tocsr().astype(np.float64)
    vocab_names = np.asarray(cv.get_feature_names_out())

    # Signed Dunning LLR strictly from split.train ratings (Rule 1)
    pos_mask = split.train["rating"].to_numpy(dtype=np.float32) >= split.relevant_threshold
    item_arr = split.train["item_idx"].to_numpy(dtype=np.int32)
    pos_cnt = np.bincount(item_arr[pos_mask], minlength=split.n_items).astype(np.float64)
    neg_cnt = np.bincount(item_arr[~pos_mask], minlength=split.n_items).astype(np.float64)
    k11 = np.asarray(x_bin.T @ pos_cnt).ravel()
    k21 = np.asarray(x_bin.T @ neg_cnt).ravel()
    k12 = np.maximum(0.0, float(pos_cnt.sum()) - k11)
    k22 = np.maximum(0.0, float(neg_cnt.sum()) - k21)
    signed_llr = _dunning_signed_llr(k11, k12, k21, k22)
    token_weights = {
        tok: float(np.log1p(max(0.0, w)))
        for tok, w in zip(vocab_names.tolist(), signed_llr.tolist(), strict=True)
    }

    # Tokenize train-visible texts only for Word2Vec training (Rule 1)
    train_tokens = [_TOKEN_RE.findall(texts[int(i)].lower()) for i in train_items]
    all_tokens = [_TOKEN_RE.findall(t.lower()) for t in texts]

    backend = "gensim_word2vec"
    word_vecs: dict[str, np.ndarray] = {}
    gensim_ver = _lib_version("gensim")
    if gensim_ver is not None:
        from gensim.models import Word2Vec  # type: ignore[import-not-found]

        w2v = Word2Vec(
            sentences=train_tokens,
            vector_size=vector_size,
            window=window,
            min_count=eff_min_df,
            workers=1,
            sg=1,
            epochs=epochs,
            seed=seed,
        )
        for tok in w2v.wv.index_to_key:
            word_vecs[tok] = w2v.wv[tok].astype(np.float32)
        dim = vector_size
    else:
        backend = "svd_cooccurrence_fallback"
        # Build token-by-doc SVD embeddings strictly from train_docs
        x_train = cv.transform(train_docs).tocsr().astype(np.float32)
        dim = min(vector_size, max(2, min(x_train.shape) - 1))
        svd = TruncatedSVD(n_components=dim, random_state=seed)
        tok_mat = svd.fit_transform(x_train.T).astype(np.float32)
        tok_mat = _l2_normalize_dense(tok_mat)
        for idx_tok, tok in enumerate(vocab_names.tolist()):
            word_vecs[tok] = tok_mat[idx_tok]

    # Aggregate LLR-weighted movie vectors -> L2 normalize
    dense = np.zeros((split.n_items, dim), dtype=np.float32)
    has_content = np.zeros(split.n_items, dtype=bool)
    for idx, toks in enumerate(all_tokens):
        if not toks:
            continue
        acc = np.zeros(dim, dtype=np.float32)
        w_sum = 0.0
        for tok in toks:
            vec = word_vecs.get(tok)
            if vec is None:
                continue
            w = token_weights.get(tok, 0.0)
            if w > 0.0:
                acc += w * vec
                w_sum += w
        if w_sum <= 1e-8:
            # Fallback to unweighted mean if movie has no positive-LLR tokens
            vecs = [word_vecs[t] for t in toks if t in word_vecs]
            if vecs:
                acc = np.mean(vecs, axis=0, dtype=np.float32)
                w_sum = 1.0
        if w_sum > 1e-8:
            dense[idx] = acc / np.float32(w_sum)
            has_content[idx] = True

    dense[has_content] = _l2_normalize_dense(dense[has_content])
    slug = f"e4c_llr_w2v_{_safe_slug(input_mode)}"
    meta = {
        "encoder": slug,
        "backend": backend,
        "gensim_version": gensim_ver,
        "input_mode": input_mode,
        "shape": list(dense.shape),
        "vector_size": dim,
        "min_df": eff_min_df,
        "window": window,
        "epochs": epochs,
        "seed": seed,
        "sha256": _array_sha256(dense),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / f"{slug}.npy", dense)
        _save_meta(cache_dir / f"{slug}.meta.json", meta)
    names = tuple(f"w2v_{i}" for i in range(dim))
    return ContentFeatures(slug, dense, names, has_content), meta


def encode_sentence_embeddings(
    model_name: str,
    texts: list[str],
    *,
    input_mode: str = "full",
    cache_dir: Path | None = None,
    batch_size: int = 64,
    max_words: int = 180,
    overlap_words: int = 30,
) -> tuple[ContentFeatures, dict[str, Any]]:
    """E4d: Sentence embeddings with long-plot chunking, mean pooling, L2 norm, and caching."""
    slug = f"e4d_{_safe_slug(model_name)}_{_safe_slug(input_mode)}"
    npy_path = (cache_dir / f"{slug}.npy") if cache_dir is not None else None
    meta_path = (cache_dir / f"{slug}.meta.json") if cache_dir is not None else None

    if npy_path is not None and meta_path is not None and npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mat = np.load(npy_path).astype(np.float32)
        if mat.shape[0] == len(texts):
            has_content = np.asarray([bool(t.strip()) for t in texts], dtype=bool)
            names = tuple(f"emb_{i}" for i in range(mat.shape[1]))
            logger.info("Loaded cached embeddings %s (%s)", slug, mat.shape)
            return ContentFeatures(slug, mat, names, has_content), meta

    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    logger.info("Loading sentence encoder '%s' on CPU...", model_name)
    model = SentenceTransformer(model_name, device="cpu")

    # Flatten overlapping chunks across all movies, encode in one fast batch pass, mean-pool back
    flat_chunks: list[str] = []
    spans: list[tuple[int, int]] = []
    for txt in texts:
        chunks = chunk_text(txt, max_words=max_words, overlap_words=overlap_words)
        s = len(flat_chunks)
        flat_chunks.extend(chunks)
        spans.append((s, len(flat_chunks)))

    logger.info("Encoding %d chunks for %d movies (%s)...", len(flat_chunks), len(texts), model_name)
    macro_size = max(batch_size * 16, 2048)
    parts: list[np.ndarray] = []
    t_enc = time.perf_counter()
    for start in range(0, len(flat_chunks), macro_size):
        end = min(len(flat_chunks), start + macro_size)
        part = model.encode(
            flat_chunks[start:end],
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        parts.append(part)
        elapsed = time.perf_counter() - t_enc
        rate = end / max(elapsed, 1e-6)
        eta = (len(flat_chunks) - end) / max(rate, 1e-6)
        logger.info("  [%s] %d/%d chunks (%.1f chunks/s, elapsed=%.1fs, ETA=%.1fs)", model_name, end, len(flat_chunks), rate, elapsed, eta)
    chunk_embs = np.vstack(parts).astype(np.float32) if len(parts) > 1 else parts[0]

    dim = int(chunk_embs.shape[1])
    pooled = np.empty((len(texts), dim), dtype=np.float32)
    for i, (s, e) in enumerate(spans):
        pooled[i] = chunk_embs[s] if (e - s == 1) else chunk_embs[s:e].mean(axis=0)
    pooled = _l2_normalize_dense(pooled)

    has_content = np.asarray([bool(t.strip()) for t in texts], dtype=bool)
    meta = {
        "encoder": slug,
        "model_name": model_name,
        "input_mode": input_mode,
        "shape": list(pooled.shape),
        "n_movies": len(texts),
        "n_chunks_encoded": len(flat_chunks),
        "max_words": max_words,
        "overlap_words": overlap_words,
        "torch_version": _lib_version("torch"),
        "sentence_transformers_version": _lib_version("sentence_transformers"),
        "transformers_version": _lib_version("transformers"),
        "sha256": _array_sha256(pooled),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if npy_path is not None and meta_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, pooled)
        _save_meta(meta_path, meta)

    names = tuple(f"emb_{i}" for i in range(dim))
    return ContentFeatures(slug, pooled, names, has_content), meta
