"""Inference bundle + retriever (exact cosine search or a local Chroma HNSW index). Torch-free at query time
except for the MiniLM query encoder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .core import clean_query

HNSW = {"space": "cosine", "ef_construction": 200, "ef_search": 200, "max_neighbors": 32}


def save_bundle(out_dir, doc_vectors, ids, titles, domains, W, b) -> None:
    """doc_vectors: fused, L2-normalised (N, 384). W, b: the trained query projection (text_proj)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "doc_vectors.npy", np.asarray(doc_vectors, dtype=np.float16))
    np.savez(d / "query_proj.npz", W=np.asarray(W, dtype=np.float32), b=np.asarray(b, dtype=np.float32))
    with open(d / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"ids": [str(i) for i in ids], "titles": [str(t) for t in titles],
                   "domains": [str(x) for x in domains]}, f)


def build_chroma(path, D: np.ndarray, ids: list[str], name: str = "docmmir"):
    import chromadb

    client = chromadb.PersistentClient(path=str(path))
    try:
        col = client.get_collection(name)
        if col.count() == len(ids):
            return col
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, configuration={"hnsw": HNSW})
    batch = min(client.get_max_batch_size(), 4000)
    for s in range(0, len(ids), batch):
        col.add(ids=ids[s:s + batch], embeddings=D[s:s + batch].tolist())
    return col


def _default_encoder() -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return lambda strings: model.encode(list(strings), convert_to_numpy=True, normalize_embeddings=True)


class Retriever:
    def __init__(self, bundle_dir, backend: str = "exact", encoder: Callable | None = None):
        d = Path(bundle_dir)
        self.D = np.load(d / "doc_vectors.npy").astype("float32")
        meta = json.load(open(d / "meta.json", encoding="utf-8"))
        self.ids, self.titles, self.domains = meta["ids"], meta["titles"], meta["domains"]
        self.pos = {i: k for k, i in enumerate(self.ids)}
        proj = np.load(d / "query_proj.npz")
        self.W, self.b = proj["W"], proj["b"]
        self.backend, self._encoder = backend, encoder
        self.col = build_chroma(d / "chroma", self.D, self.ids) if backend == "chroma" else None

    def encode_query(self, query: str) -> np.ndarray:
        if self._encoder is None:
            self._encoder = _default_encoder()
        q = np.asarray(self._encoder([clean_query(query)]), dtype="float32")[0]
        q = q @ self.W.T + self.b
        return q / np.linalg.norm(q)

    def search(self, query: str, k: int = 10) -> list[dict]:
        q, k = self.encode_query(query), min(k, len(self.ids))
        if self.backend == "chroma":
            res = self.col.query(query_embeddings=[q.tolist()], n_results=k)
            hits = [(self.pos[i], 1.0 - dist) for i, dist in zip(res["ids"][0], res["distances"][0])]
        else:
            s = self.D @ q
            top = np.argpartition(-s, k - 1)[:k]
            top = top[np.argsort(-s[top])]
            hits = [(int(i), float(s[i])) for i in top]
        return [{"rank": r + 1, "doc_id": self.ids[i], "title": self.titles[i], "domain": self.domains[i],
                 "score": round(float(sc), 4)} for r, (i, sc) in enumerate(hits)]