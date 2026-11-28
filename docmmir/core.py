"""Shared helpers: paths, data loading, query/text cleaning, chunking, metrics and the BM25 baseline."""
from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(os.environ.get("DOCMMIR_HOME", "workdir"))                                   # artifacts live here (put on Drive in Colab)
DATA = Path(os.environ.get("DOCMMIR_DATA", HOME / "data"))                                # parquet files (~0.5 GB)
ART = HOME / "artifacts"                                                                  # cached features, models, results
TMP = Path(os.environ.get("DOCMMIR_TMP", Path(tempfile.gettempdir()) / "docmmir_parts"))  # transient archive parts (local disk!)


def ensure_dirs() -> None:
    for p in (DATA, ART, TMP):
        p.mkdir(parents=True, exist_ok=True)


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------- data loading
def _read(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no parquet files match {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_split(split: str) -> pd.DataFrame:
    """Official DocMMIR split: 'train' | 'valid' | 'test' (parquet files only, no images)."""
    return _read(str(DATA / "main" / split / "*" / "*.parquet"))


def load_sample() -> pd.DataFrame:
    """Official DocMMIR_sample (35k documents, train parquet only)."""
    return _read(str(DATA / "sample" / "*.parquet"))


def clean_query(q) -> str:
    """Queries are LLM-generated and start with 'Q:'; strip it. Tolerates list-valued query fields."""
    if isinstance(q, (list, tuple, np.ndarray)):
        q = q[0] if len(q) else ""
    q = str(q).strip()
    return q[2:].strip() if q.startswith("Q:") else q


def queries(df: pd.DataFrame) -> list[str]:
    return [clean_query(q) for q in df["query"]]


def doc_texts(df: pd.DataFrame) -> list[str]:
    return [" ".join(str(t) for t in ts if t is not None) for ts in df["texts"]]


def chunk_text(texts, words_per_chunk: int = 180, max_chunks: int = 8) -> list[str]:
    """Concatenate paragraphs, cut into <=180-word chunks (MiniLM reads <=256 word-pieces), keep <=8 chunks."""
    words = " ".join(str(t) for t in texts if t is not None).split()
    if not words:
        return [""]
    chunks = [" ".join(words[i:i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]
    return chunks[:max_chunks]


def pick_paths(paths, k: int = 8) -> list[str]:
    """At most k image paths per document, evenly spaced over the document."""
    paths = list(paths)
    if len(paths) <= k:
        return paths
    return [paths[i] for i in np.unique(np.linspace(0, len(paths) - 1, k).round().astype(int))]


def stratified_sample(df: pd.DataFrame, quota: dict[str, int], seed: int = 42) -> pd.DataFrame:
    parts = []
    for dom, n in quota.items():
        pool = df[df["domain"] == dom]
        parts.append(pool.sample(n=min(n, len(pool)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def assign_split(df: pd.DataFrame, seed: int = 42, frac_test: float = 0.1, frac_valid: float = 0.1) -> np.ndarray:
    """Domain-stratified train/valid/test assignment for the sample dataset."""
    rng = np.random.default_rng(seed)
    split = np.array(["train"] * len(df), dtype=object)
    for dom in df["domain"].unique():
        idx = rng.permutation(np.where(df["domain"].values == dom)[0])
        n_test, n_valid = int(len(idx) * frac_test), int(len(idx) * frac_valid)
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_valid]] = "valid"
    return split


# ----------------------------------------------------------------------------- metrics
def rank_of_gold(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """rank = 1 + number of candidates scoring strictly higher than the relevant one."""
    g = scores[np.arange(len(gold)), gold][:, None]
    return 1 + (scores > g).sum(axis=1)


def ranks_dense(Qe: np.ndarray, De: np.ndarray, gold: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Exact ranking of the full pool for every query. gold[i] = row of De holding query i's document."""
    out = np.empty(len(gold), dtype=np.int64)
    for s in range(0, len(Qe), chunk):
        out[s:s + chunk] = rank_of_gold(Qe[s:s + chunk] @ De.T, gold[s:s + chunk])
    return out


def metrics_from_ranks(ranks: np.ndarray, ks=(1, 5, 10, 100)) -> dict[str, float]:
    """One relevant document per query: Recall@k == HIT@k and nDCG@k = 1/log2(rank+1) if rank <= k."""
    m = {f"Recall@{k}": float((ranks <= k).mean()) for k in ks}
    m["MRR"] = float((1.0 / ranks).mean())
    m["MRR@10"] = float(np.where(ranks <= 10, 1.0 / ranks, 0.0).mean())
    for k in (10, 100):
        m[f"nDCG@{k}"] = float(np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0).mean())
    return m


def bootstrap_ci(ranks: np.ndarray, stat=lambda r: float((1.0 / r).mean()), n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = [stat(ranks[rng.integers(0, len(ranks), len(ranks))]) for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])


# ----------------------------------------------------------------------------- BM25 baseline
def bm25_ranks(docs: list[str], qs: list[str], gold: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Full BM25 ranking of the pool (bm25s) for every query; returns the rank of each query's gold document."""
    import bm25s

    ret = bm25s.BM25()
    ret.index(bm25s.tokenize(docs, stopwords="en", show_progress=False), show_progress=False)
    ranks = np.empty(len(qs), dtype=np.int64)
    for s in range(0, len(qs), chunk):
        res, _ = ret.retrieve(bm25s.tokenize(qs[s:s + chunk], stopwords="en", show_progress=False),
                              k=len(docs), show_progress=False)
        ranks[s:s + chunk] = (res == gold[s:s + chunk, None]).argmax(axis=1) + 1
    return ranks